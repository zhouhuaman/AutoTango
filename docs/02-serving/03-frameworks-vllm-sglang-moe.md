# 2.3 vLLM-Ascend、SGLang-NPU 与双卡推理

[上一章](02-graph-prefix-speculative.md)讨论了如何重用图和历史状态。如果现在多给一张卡，应该把矩阵切成两半，还是再起一个完整副本？以 S10 为例，作决定前先算单卡能否容纳模型和最长请求，再算每轮有多少次跨卡等待。测量时还要确保两种执行方案给用户返回了相同的结果。

## 从请求入口追到注意力内核

两种框架都需要维护请求状态、模型执行状态和返回流。下表给出查代码时的入口。类名和进程划分随版本变化，定位时先从实际加载的后端追踪调用栈。

| 观察点 | SGLang-NPU 常见入口 | vLLM-Ascend 常见入口 | 要记录的事件 |
|---|---|---|---|
| 请求进入 | TokenizerManager | API 前端与异步引擎 | 分词结束、入队 |
| 形成批次 | Scheduler、Extend 与 Decode | EngineCore、Scheduler | 准入、分块、抢占 |
| 管理页面 | RadixCache、请求到槽位映射 | KVCacheManager、块表 | 获取引用、写入、回收 |
| 提交设备工作 | ModelRunner 与 NPU 图后端 | NPU Worker 与 ModelRunner | 命中图桶或回退 |
| 注意力 | AscendAttnBackend | Ascend Attention 后端 | 实际查询长度、掩码和 tiling |
| 采样与返回 | 采样器与 DetokenizerManager | 采样器与输出处理器 | 采样完成、首个有效 SSE 事件 |
| 多卡执行 | DP 控制和 TP 组 | 分布式执行器和专家组 | 小包归约、路由与负载偏斜 |

```mermaid
flowchart LR
    A["分词和入队"] --> S["调度器"]
    S --> M["批次元数据"]
    M --> N["设备执行和采样"]
    N --> D["增量反分词"]
    D --> E["流式返回"]
    N -->|"完成和剩余预算"| S
```

若 NPU 采样结束很早，客户端却迟迟收不到首个字，按图逐段打时间戳。异步队列可以把 UTF-8 拼接、停止串处理和 SSE 编码移出调度线程。队列应有容量限制，按请求 ID、代次和输出序号恢复顺序。遇到慢客户端，应施加背压或按协议取消，不能让输出队列无限保留设备张量。断连后要继续处理已发出的设备事件，防止旧结果写进复用槽位。

### FIA 与分页解码怎样选择

先检查批内每条请求本轮的查询行数。纯单行解码且页表、头维与数据类型受支持时，可以测试专用分页解码核。多行 Prefill、命中前缀后的 Extend、投机验证则需要支持多查询和正确因果对齐的路径，例如匹配版本的 `npu_fused_infer_attention_score`。FIA 也可以覆盖某些单行场景。分流条件应来自内核能力和实测时间。

同一步的主机长度、页表和写槽通常可以在层间复用。`tensor.shape` 多数时候只读元数据，真正要防的是在每层把设备长度张量 `.tolist()` 取回主机。以下上下文使用已提交的主机快照，混合模型另取各层自己的缓存视图。

```python
class AscendStepAttentionContext:
    def __init__(self, q_lens, kv_lens, block_table, slot_mapping, paged_supported):
        self.q_lens = tuple(q_lens)
        self.kv_lens = tuple(kv_lens)
        assert self.q_lens and len(self.q_lens) == len(self.kv_lens)
        assert all(0 < q <= k for q, k in zip(self.q_lens, self.kv_lens))
        self.max_seq_len = max(self.kv_lens)
        self.block_table = block_table
        self.slot_mapping = slot_mapping
        self.single_query = paged_supported and max(self.q_lens) == 1
```

本例 `kv_lens` 包含新写入的位置，已移除填充行。若算子要求累计查询段末，还需对 `q_lens` 求前缀和。工作区可按最大允许形状预分配，跨流共享前必须等待上次使用结束。压缩掩码的尺寸取决于具体 sparse mode，不能把某个训练核的掩码直接传给推理核。

### 融合前先写一个可比较的参考

Qwen3-8B 投影输出每行有 $4096+1024+1024=6144$ 个元素。若把 Q、K 的归一化结果落到 HBM，再读回来做 RoPE，每行额外写读 $2\times5120\times2=20480$ B。2048 行就是 40 MiB。融合的目标是保留这部分中间结果。下面用普通 PyTorch 实现参考，输入是连续拼接的 Q、K、V，旋转表只存半个头维。

```python
import torch

def qkv_norm_rope(qkv, nq, nk, dim, q_scale, k_scale, cos, sin, pos, eps=1e-6):
    assert dim % 2 == 0 and nq % nk == 0
    assert qkv.ndim == 2 and pos.shape == (qkv.size(0),)
    q, k, v = qkv.split([nq * dim, nk * dim, nk * dim], dim=-1)
    c, s = cos[pos].float()[:, None, :], sin[pos].float()[:, None, :]
    assert c.shape == s.shape == (qkv.size(0), 1, dim // 2)

    def rotate(x, scale):
        h = x.reshape(x.size(0), -1, dim).float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
        a, b = (h * scale.float()).chunk(2, dim=-1)
        return torch.cat((a * c - b * s, b * c + a * s), -1).to(x.dtype)

    return rotate(q, q_scale), rotate(k, k_scale), v.reshape(-1, nk, dim)
```

该参考按 NeoX 半维配对，先在 FP32 中归约，最后转回。若目标实现中间先转 BF16，应在参考中复现该舍入点再比较。测试时加入重复位置、非连续位置和第一行非零偏移。遇到仅 TP2 出错的情况，先确认本地 Q 与 KV 头顺序，再查归约精度。

残差和 RMSNorm 融合时，后续层可能同时需要相加结果及其归一化结果，先确认 `npu_add_rms_norm` 的返回值与别名。SwiGLU 的 Gate 和 Up 顺序也要检查。词表大小 151936，64 行 FP32 logits 为 37.09 MiB，贪婪解码可在设备侧做 argmax，只传 64 个 ID。随机采样必须保留温度、TopK、TopP、惩罚与随机流，分片词表还需全局候选合并。

对于 [MLA 吸收态](01-prefill-decode-and-kv-cache.md)，键上投影可提前与查询投影组合。若缓存采用 FRACTAL_NZ，写入和分页读取要共享同一物理步长。检查末页不足一个分形块时掩码是否生效，同时测量每轮布局转换时间，避免为减少读量而增加反复转置。

## 单卡 8B 的两组对照

S07、S08 的三档分别是并发 32 的 2048 输入 / 64 输出，共 448 条，并发 64 的 512 / 256，共 640 条，以及并发 64 的 128 / 512，共 512 条。8B 权重约 15.26 GiB，按 144 KiB/位置，第一档即使 32 条都占足 2112 个位置，逻辑 KV 也只有 9.28 GiB。若设备报告占用远高于这个数，先查看预分配池、页对齐和图工作区。

以下是仓内 `agents/v50_serving_rl/serving_s07_s08_s10_s11_s13/results/TABLES.md` 和 `audit.json` 的本地对照。该组有按模型形状构造的测试检查点，适合执行路径比较，不能推断公开权重的任务质量。`evaluate.py` 对同一配置的两轮速率取几何均值，再对档位比加权。检查要求四轮齐备、相对首轮输出 ID 完整一致、数值抽检最大绝差不超过 0.02。

| 档位 | S07 原始比 | 最低 token 一致率 | S08 原始比 | 最低 token 一致率 |
|---|---:|---:|---:|---:|
| Prefill | 1.2881× | 67.67578% | 1.6533× | 100% |
| Balanced | 1.8935× | 46.78162% | 2.8221× | 100% |
| Decode | 2.3819× | 33.52547% | 3.4537× | 100% |
| 三档几何均值 | 1.7977× | 未通过 | 2.5258× | 通过 |

两列各自有自己的基线。S07 部分档位连第二次 A 都与第一次 A 不同，排查时应先做同配置重复运行。若第一次分歧发生在换槽之后，保存换槽前的页表与采样索引。若更换图桶后从第一步就不同，固定同一批输入，依次比对投影、归一化、RoPE 和注意力输出。

## S10 的双卡决策

```mermaid
flowchart TB
    A["计算每卡峰值"] --> B["单副本可容纳"]
    A --> C["必须切分"]
    B --> D["比较 DP2 和 TP2"]
    C --> E["稠密层 TP"]
    C --> F["专家层 EP 或 TP"]
    D --> G["核对相同请求与输出"]
    E --> G
    F --> G
```

### 第一步，确认单卡装得下

14B 是 40 层、隐藏宽度 5120、40 个 Q 头、8 个 KV 头、头维 128，BF16 权重约 27.508 GiB。总并发 32 分给两个副本，每卡 16 条。长输入档每条按 2048 加 64 预留，逻辑 KV 为 $16\times2112\times160$ KiB，即 5.15625 GiB。按 128 个位置一页，则每条 17 页，每卡 272 页，共 5.3125 GiB。加 3.9 GiB 示例工作区仍低于 60 GiB。单卡容纳使 DP2 成为候选，实际仍要测预填充峰值。

### 第二步，算 TP2 的归约成本

在常见列切、行切配对下，注意力输出和 MLP 输出每层各一次 AllReduce。全批每步 $2L=80$ 次，**不能再乘 32 条请求**。每次 BF16 消息大小为

$$
A=32\times5120\times2=327680\ {\rm B}=320\ {\rm KiB}.
$$

双卡 ring 每卡发送量等于完整消息大小，每轮发 25 MiB，接收另计。若小包固定项假设为 25–45 μs，仅启动就需 2.0–3.6 ms。再假设有效注入带宽为 40 GB/s，传输项为 $80A/(40\times10^9)=0.65536$ ms。全部串行约 2.66–4.26 ms。这里的启动与带宽都是示例，v4.5 微基准最小档是 4 MiB，无法直接验证 320 KiB 的延迟。若已有同尺寸 AR 的实测耗时，就不能再加传输项。

双卡 TP 也减少每卡权重读取。若忽略复制和缓存，一轮完整读 14B 权重约 29.54 GB，按 1.2 TB/s 需 24.61 ms，理想均分后只需 12.31 ms。上面的通信估算不足以单独抵消这项差距。应实测分片矩阵效率、排队、图回放和实际可见通信。

### 第三步，在相同总并发下求比

令 $t_1(b)$ 为单副本处理 $b$ 条请求的步时，$t_2(B)$ 为 TP2 处理全批的步时，单位秒。稳定且均衡的纯解码中

$$
R_{\rm DP2}=2\frac{B/2}{t_1(B/2)},\quad
R_{\rm TP2}=\frac B{t_2(B)},\quad
\frac{R_{\rm DP2}}{R_{\rm TP2}}=\frac{t_2(B)}{t_1(B/2)}.
$$

两副本合计仍只产生 $B$ 个 token。若两边不均衡，用 $\sum_i b_i/t_i$ 估计独立稳态速率。对有限请求集则用总完成数除以完整墙钟时间。交替到达的长输入和长输出若按奇偶轮询，会被分到两个不同副本。可以成对路由，或按剩余提示、解码负载和前缀位置估计最早完成的副本。

1P1D 分离还需转交 KV。一个 2048 位置提示要传 320 MiB，假设 40 GB/s 有效带宽，单次约 8.39 ms，未计打包、同步和排队。双卡下要看两阶段能否稳定重叠，不能只比较各自的峰值。

### 第四步，检查真实对照改了什么

S10 的每档有 256 条请求，mixed 交替 2048/64 和 128/512，balanced 为 512/256。下面按原始回执列出 req/s。

| 档位 | A1 | B1 | B2 | A2 | B/A | 最低 token 一致率 |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 0.9162 | 2.4209 | 2.7208 | 1.1156 | 2.5386× | 14.39480% |
| balanced | 1.5235 | 3.5822 | 3.7889 | 1.5521 | 2.3958× | 13.99841% |

原始几何倍率为 $\sqrt{2.5386\times2.3958}\approx2.4662$。两档数值最大绝差分别为 0.466780 与 0.062773，**均未通过，审计没有给出有效倍率**。A 使用 TP2，B 使用双 TP1 副本。`sgbench.py` 同时改变图回放、调度重叠和预填充预算，mixed 按相邻请求对分派。把 2.4662× 全部解释为省掉 80 次 AR 没有实验依据。要隔离拓扑影响，固定分块、图模式、输入顺序和总并发，先让输出通过，再测同尺寸 AR 与每轮暴露时间。

## S11 的专家容量和偏斜

[Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) 有 48 层、隐藏宽度 2048、32 个 Q 头、4 个 KV 头、128 个专家，每 token 选 8 个，专家中间宽度 768。按该无偏置配置，专家权重每层 $128\times3\times2048\times768$ 个，48 层 BF16 恰为 54 GiB。再加注意力、路由器、归一化及独立词表，共 30532122624 个参数，约 56.87 GiB。激活约 3B 参数不能用来估算权重容量。

稳态档并发 64，输入 128、输出 512。每位置 96 KiB，整批 KV 为 3.75 GiB。DP2 每卡若放 32 条，KV 为 1.875 GiB，权重加 KV 已达 58.75 GiB，图和工作区余量很小。若按 EP2 均分专家并复制其余权重，每卡约 29.87 GiB。还需为 AllToAll 缓冲、路由索引和热点复制留空间。

```mermaid
flowchart LR
    X["本地 token"] --> G["TopK 路由"]
    G --> A["按目的卡分组"]
    A --> D["Dispatch"]
    D --> M["专家分组矩阵乘"]
    M --> C["Combine"]
    C --> Y["逆置换和加权"]
```

### 四域切换时记录接收直方图

稳态占一半权重，四个 Prefill 域各占 1/8。并发 64 的解码轮最多产生 $64\times8=512$ 份专家分派。定义两卡偏斜 $\sigma=|n_0-n_1|/(n_0+n_1)$，则最忙卡接收比例为 $(1+\sigma)/2$。若 $\sigma=0.68$，最忙卡处理 84%，按行数线性估计比均分慢 1.68 倍。这里用的是构造的偏斜场景，实际小矩阵效率和网络路径还会改变结果。

在设备上按时间窗累计专家行数、跨卡字节和最慢卡时长。复制一个热点专家每层约需 9 MiB。若负载变化比复制时间更快，迁移会消耗更多带宽。发布新映射前等待权重就绪，同一轮 Dispatch 与 Combine 必须使用同一版本。对于大 Prefill 可测试普通 AllToAllV 与分层路由，对于小 Decode 可测试融合 Dispatch / Combine。双微批重叠时，比较不同通信 AIV 配额，例如 8 和 16，观察计算流是否同时变慢。16 只是试验点。

仓内 S11 的 `audit.json` 有一组首轮基线。稳态输出 196608 个 token，耗时 551.09 s，约 356.76 tok/s。四个域各输出 12288 个 token，速率依次为 136.15、138.17、137.92、141.83 tok/s。仅凭这五个 A1 观测无法计算配对倍率，也无法判断路由优化是否有效。验证拓扑时应保留无偏斜对照和四域切换日志，尤其检查路由逆置换、空专家和容量溢出。

## S12 的短卷积状态必须独占

LFM2.5-1.2B 只有 6 层 GQA，另 10 层保存 `B * x` 的最近两项。用原始层号到紧凑池索引的映射，避免给 16 层都预留 KV。每条请求的 BF16 卷积状态为 $10\times2048\times2\times2=80$ KiB，64 路共 5 MiB。小容量也可能引起严重错误，因为每一步都会原地覆写。

```mermaid
flowchart TB
    A["已完成的前缀"] --> K["只读 KV 页"]
    A --> V["冻结卷积快照"]
    K --> X["请求 A 私有后缀"]
    K --> Y["请求 B 私有后缀"]
    V --> C["复制到槽 A"]
    V --> D["复制到槽 B"]
    C --> X
    D --> Y
```

全新请求从零历史开始，后续分块从上一块末尾开始，命中前缀从该位置的冻结快照开始。只有第一种情况可以直接清零。若缓存只保留 KV 没有对应的卷积状态，要重算缺失历史或放弃这次命中。示例只管理卷积槽，页池由调用者提供。异步调用者须在最后一次读写结束后再调用 `release`。

```python
import torch

class HybridLfm2StatePool:
    def __init__(self, max_seqs, paged_kv_pool, device, hidden_size=2048):
        self.paged_kv_pool = paged_kv_pool  # 仅包含六个注意力层
        self.slots = torch.zeros(max_seqs, 10, hidden_size, 2,
                                 dtype=torch.bfloat16, device=device)
        self.free = list(reversed(range(max_seqs)))
        self.active = set()

    def admit(self, snapshot=None):
        if not self.free:
            raise BufferError("no free convolution slot")
        i = self.free[-1]
        if snapshot is None:
            self.slots[i].zero_()
        else:
            assert snapshot.shape == self.slots[i].shape
            assert snapshot.dtype == self.slots.dtype
            self.slots[i].copy_(snapshot)
        self.free.pop()
        self.active.add(i)
        return i

    def freeze(self, i):
        assert i in self.active
        return self.slots[i].clone()

    def release(self, i):
        self.active.remove(i)
        self.free.append(i)

def shard_lfm2_in_proj_tp(weight, rank, size):
    h = weight.shape[1]
    assert weight.shape == (3 * h, h) and 0 <= rank < size and h % size == 0
    lo, hi = rank * h // size, (rank + 1) * h // size
    return torch.cat([w[lo:hi] for w in weight.chunk(3, dim=0)], dim=0)
```

用两条请求从同一快照分叉，只修改第一条，确认第二条和原快照逐元素不变。TP2 还要按同一通道顺序切深度卷积核和输出投影的输入轴。把各 rank 的三路权重分别拼回，检查与加载前逐位相等。

本地 `SERVING_A_REPORT.md` 中，纯增量路径曾得到 38.1375× 和 26.5749×，但完整匹配仅 62/96 和 60/192，已排除。复核版每 8 个位置用因果全序列验证，遇到首个分歧就提交修正 token 并回滚。B1 的 Prefill 在 84 次复核中纠正 39 次，Decode 在 725 次中纠正 393 次。计入验证和快照后，两个档位合计 3.7947×。它以分块方式交付确认输出，分母是本地每步全序列前向，不能当成标准增量引擎上的同比收益。

## 把实验假设写入 ServingFSIR

| 仓内字段组 | 可控变量 | 对照时另记 |
|---|---|---|
| RequestSchedIR | 连续批处理、短优先、分块和总 token 预算 | 到达序列与排空时间 |
| BatchGraphIR | eager、整图、分段图、草稿长度与接受率 | 图命中、填充、真实回滚成本 |
| KVCacheIR | Radix、容量和卷积状态 | 引用寿命、分叉和复核 |
| ParallelMoEIR | 单卡、DP2、TP2、EP2 和四域偏斜 | 每卡行数与实际通信 |
| ServingKirIR | QKV 归一化与旋转融合 | 布局、精度和中间张量 |

S10 的离线模型主指标 MAPE 为 154.58%，耗时 MAPE 为 51.76%。即使模拟器能生成同名配置，也可能遗漏图回退或并发路径。保留预测值、原始观测和正确性结论三列，才能判断下一次应该修模型还是修代码。

[在线强化学习](../03-rl/01-grpo-ppo-math-and-lifecycle.md)继续使用这些采样与缓存机制，但每次更新后模型都可能改变。下一章将解释为何版本号、行为概率和 EOS 掩码必须跟随每条轨迹。
