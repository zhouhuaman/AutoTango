# 2.1 Prefill、Decode 与 KV Cache 容量规划

同一个 14B 模型，单卡可以装下权重，却未必能同时容纳 64 条长请求。模型加载后，调度器还要决定每轮处理多少个新位置、为旧请求保留多少页、哪些请求可以等待。沿用[硬件章](../00-foundations/01-ascend-hardware-architecture.md)的 Roofline 模型，先分别估算矩阵乘和注意力。

## 技术点全景关系与组合决策

按一次请求的先后顺序读实线。虚线说明选中某条路径还要检查哪些条件。调度额度按本轮新增行计，容量按所有在途历史的整页计。两本账都能通过，才可接纳新请求。

```mermaid
flowchart TB
    A["请求排队"] --> B["分块 Prefill"] --> C["分页 KV 写入"] --> D["本地或远端交接"] --> E["连续 Decode"] --> F["回收与 SLO"]
    B -.->|"依赖 requires"| X00["本轮剩余行数"]
    B -.->|"协同 synergy"| X01["短请求优先"]
    B -.->|"互斥 excludes"| X02["整段独占执行"]
    C -.->|"依赖 requires"| X10["有效块表与空页"]
    C -.->|"协同 synergy"| X11["整页前缀共享"]
    C -.->|"互斥 excludes"| X12["提前复用在读页"]
    D -.->|"依赖 requires"| X20["两端布局一致"]
    D -.->|"协同 synergy"| X21["逐层预取"]
    D -.->|"互斥 excludes"| X22["混合池叠加 KVPP"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| 分块 Prefill | 本轮剩余行数 | 短请求优先 | 整段独占执行 |
| 分页 KV 写入 | 有效块表与空页 | 整页前缀共享 | 提前复用在读页 |
| 本地或远端交接 | 两端布局一致 | 逐层预取 | 混合池叠加 KVPP |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 14B 长上下文无法准入 | 先算整页，再限活跃数，最后看卸载 | 比较空闲页低水位与回填暴露时间 |
| 长提示打断短回复 | 连续批处理、分块、S05 防饥饿 | 同时检查短 TTFT 和长请求最长等待 |
| 同一前缀跨副本反复计算 | 本机复用后再试 Ascend Store 或 HiCache | 远端恢复慢于重算就回退 |
| 视觉编码或长提示挤占解码 | 先测 PD 交接，视觉热点另拆 E | 同流量看第二个 token 与 S09 全部护栏 |

## 请求生命周期与算术强度

### 首个输出与缓存进度

#### 解决什么问题

统计 128 个输出时，多算一次 Decode 会把首字延迟记进稳态步时。

#### 原理与机制

提示有 $S$ 个 token。Prefill 并行处理这些位置，写入各层 K、V，通常从末位置的 logits 采样第一个输出。之后每轮 Decode 消费上一个输出，写入一个新位置并预测下一项。若生成 $N$ 项且无投机、多步合并或额外刷新，常见路径只需 $N-1$ 轮 Decode。最后一个已发出的 token 可能还没进入 KV。

```mermaid
flowchart LR
    A["请求到达"] --> Q["等待槽位"]
    Q --> P["Prefill 写入提示 KV"]
    P --> F["发出首个 token"]
    F --> D["Decode 读取历史"]
    D --> W["追加 KV 并采样"]
    W -->|"继续"| D
    W -->|"结束"| R["释放引用"]
    F -->|"立即结束"| R
```

#### 适用场景与边界

提前结束、投机验证和流式返回需要分别记录已输出数与已写入数。

#### 框架中的使用方式

以 `vllm serve Qwen/Qwen3-8B --max-model-len 8192 --max-num-seqs 32` 为例，4096 输入、128 输出会产生 1 次末位采样和 127 轮单步更新。切块会把前一阶段拆成多次前向。下文的命令以两仓快照为准，模型名可替换成已备好的本地目录。标为参数片段的选项需并入各自服务，实机结果沿用报告记录的历史版本。

> **官方参考文档**：[启动服务](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start.md) · [昇腾快速入门](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/quick_start.mdx)

### Prefill 的计算拐点

#### 解决什么问题

用 Roofline 判断 2048 行预填充的瓶颈。多行可以复用权重。只看模型参数量，无法估计这批投影会被算力还是带宽限制。

#### 原理与机制

设一次前向处理 $T$ 行，输入和输出宽度为 $K,N$，每元素 $d$ 字节，按每份输入读一次、输出写一次计。

$$
F=2TKN,\qquad Q=d(KN+TK+TN),\qquad
I=\frac{2/d}{1/T+1/K+1/N}.
$$

Prefill 的 $T$ 是本轮所有提示分块行数之和。普通 Decode 中 $T$ 等于活跃请求数 $B$。当 $B\ll K,N$ 时，BF16 的强度约为 $B$ FLOP/B。即使无限增大批量，强度上限仍为 $KN/(K+N)$。窄投影可能永远达不到目标拐点。

910B2 的标称模型用 320 TFLOP/s 和 1.6 TB/s，交点为 200 FLOP/B。若按 198.4 TFLOP/s 和 1.2 TB/s 做有效速率算例，交点为 165.33。前者来自仓内解析模型，后者是效率假设。4B GateUp 在 2048 行上的实测约 276.48 TFLOP/s，只适用于该形状。

以 [报告 B 的 Qwen3-14B 配置](../06-benchmarks/04-serving-s01-s13.md)为例，GateUp 的 $K=5120,N=34816$。解 $I=200$ 得 $T=1/(1/200-1/5120-1/34816)\approx209.38$，整数至少取 210。32 路解码的理想强度仅 31.77。继续增加并发虽能摊薄权重读取，却会增加每轮等待和历史 KV 读取。

```mermaid
flowchart LR
    W["一次读入 GateUp 权重"] --> D["Decode 32 行复用"]
    W --> P["Prefill 2048 行复用"]
    D --> M["31.77 FLOP/B"]
    P --> C["约 1404 FLOP/B"]
```

#### 适用场景与边界

大矩阵应再看实测 Cube 利用率。小投影先算强度上限，再决定是否继续加行。

#### 框架中的使用方式

把 `--max-num-batched-tokens` 从 2048 增到 4096 只提高了行数上限。若流量始终只有 32 路单步解码，投影实际仍只有 32 行。采集时间线时按实际行数聚合，避免把预算变化误判成算子加速。

vLLM 压测先固定请求长度，用 `--max-num-batched-tokens 2048` 建立对照。

> **官方参考文档**：[性能调优](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/optimization_and_tuning.md) · [批量与显存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx)

### Decode 带宽与批量拐点

#### 解决什么问题

14B 单步 32 行约 31.77 FLOP/B，离标称交点还有六倍多。

#### 原理与机制

按上式，单步估时下界取 $\max(F/P_{\rm peak},Q/B_{\rm HBM})$。同一个 GateUp 从 32 路升到 64 路，权重项不变，强度约升到 63.1。查询独享的历史读量却近似翻倍。

#### 适用场景与边界

210 行仅是这个线性层的标称交点。实际服务可能先触及显存上限或 P99 延迟红线。

#### 框架中的使用方式

SGLang 依次用 `--max-running-requests 16`、`32`、`64`，保持相同到达流，按真实活跃数画每步耗时与输出吞吐曲线。

> **官方参考文档**：[性能调优](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/optimization_and_tuning.md) · [批量与显存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx)

### GQA 历史读取强度

#### 解决什么问题

同批 32 条请求共享投影权重，各自要读的历史却不同。按查询头数估页还会把 8B 的 KV 多算四倍。

#### 原理与机制

令 $L$ 为注意力层数，$n_q,n_{kv}$ 为 Q 和 KV 头数，$d_h$ 为头维度，$b_e$ 为元素字节数。普通 MHA 取 $n_q=n_{kv}$。GQA 的缓存按 KV 头存储，不按 Q 头展开。

$$
k=2Ln_{kv}d_h b_e,\qquad M_{\rm KV}=k\sum_i S_i.
$$

$S_i$ 是第 $i$ 条请求已写入缓存的位置数。下表按 TP1、BF16、无共享、无页内浪费计算。

以 8B 为例，36 层各存一份 K 和 V，每份含 8 个 128 维的头，故 $k=2\times36\times8\times128\times2=147456$ B。再乘 16384 个位置并除以 $2^{30}$，一条请求占 2.25 GiB。下表中的层数只计 GQA 层。

| 模型 | 层数 | Q / KV 头 | 头维 | 每位置字节 | 每位置 KiB | 16384 位置 GiB |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 16 / 8 | 128 | 114688 | 112 | 1.75 |
| Qwen3-4B | 36 | 32 / 8 | 128 | 147456 | 144 | 2.25 |
| Qwen3-8B | 36 | 32 / 8 | 128 | 147456 | 144 | 2.25 |
| Qwen3-14B | 40 | 40 / 8 | 128 | 163840 | 160 | 2.50 |
| Qwen3-30B-A3B | 48 | 32 / 4 | 128 | 98304 | 96 | 1.50 |
| LFM2.5-1.2B | 6 | 32 / 8 | 64 | 12288 | 12 | 0.1875 |

LFM 的卷积状态另计。若每层只存两个历史向量，单序列为 $10\times2\times2048\times2=81920$ B，即 80 KiB。若实现保留三个位置的滚动缓冲，则是 120 KiB。两者都不随历史长度线性增长。

忽略当前步 Q、输出、Softmax 和写回开销，假定每组 Q 共用读入的 KV。一次 QK 和一次概率乘 V，各需约 $2n_qd_h\sum_i S_i$ FLOP/层，因此

$$
I_{\rm GQA}\simeq
\frac{4Ln_qd_h\sum_i S_i}{2Ln_{kv}d_h b_e\sum_i S_i}
=\frac{2n_q}{n_{kv}b_e}.
$$

8B 在 BF16 下约 4 FLOP/B。若 32 条请求各有 4096 个历史位置，每轮读取 $32\times4096\times144$ KiB，即 18 GiB。在有效带宽 1.2 TB/s 假设下，仅这部分就约 16.11 ms。批量翻倍时计算与读取一起增长。共享物理页可以节省容量，只有实际跨请求复用读入的数据才能省去这部分带宽。

```mermaid
flowchart LR
    T["8B 每层 32 个 Q 头"] --> G["每 4 个 Q 组成一组"]
    G --> K["共用 1 个 K 头"]
    G --> V["共用 1 个 V 头"]
    K --> H["8 组历史共 4096 B/token"]
    V --> H
```

#### 适用场景与边界

因果 Prefill 只计算下三角时，每头有 $S(S+1)/2$ 对可见位置，QK 和 PV 共 $2d_h S(S+1)$ FLOP。按 Q、O 各读写一次，K、V 各传一次，忽略分块重读，核心强度为 $n_q(S+1)/[(n_q+n_{kv})b_e]$。8B 的 2048 行约为 819.6 FLOP/B。另写一份持久 KV 或多次回读分块会降低该值。用 `--enable-chunked-prefill --max-num-batched-tokens 2048` 测量时，已有前缀 $H$ 的块还要加 $SH$ 对，不能把第二块当成冷启动。

#### 框架中的使用方式

用 vLLM `--block-size 128 --max-model-len 16384` 对表验算。8B 单条恰好 128 页，比较日志中的可用块数和实测并发。

> **官方参考文档**：[FIA与分页注意力](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/attention_v1.py) · [注意力后端](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/attention_backend.mdx)

### GQA 与 MLA 算术强度

#### 解决什么问题

把 8B 的 4 FLOP/B 外推到 MLA 会漏掉跨查询头复用潜变量的收益。

#### 原理与机制

MLA 的一种解码实现只存每个位置的低秩向量 $c^{KV}$ 和解耦旋转键，维度分别为 $d_c,d_r$。缓存占 $L(d_c+d_r)S b_e$ B。以 $d_c=512,d_r=64$ 为例，每层每位置 1152 B，若有 61 层，16384 个位置共 1098 MiB。若运行时又缓存展开的 K、V，需要另计。

把键的上投影吸收到查询侧，把值的上投影移到加权求和之后。每个头对一个历史位置做长度 $d_c+d_r$ 的点积，并累加长度 $d_c$ 的值。若所有头共享一次历史读取，核心循环强度约为

$$
I_{\text{attn, MLA}}^{\text{decode}} \approx \frac{2 \cdot n_q \cdot (2 d_c + d_r)}{\left(d_c + d_r\right) \cdot b_e} \approx \frac{4 n_q}{b_e} \quad (d_c \gg d_r)
$$

64 个 Q 头得到 120.89 FLOP/B，128 个得到 241.78。这里只计算随历史增长的部分，未计吸收前后的投影、尺度和分块重复读。增加算术强度有时来自更多乘法，仍需用目标长度的实际延迟比较。

```mermaid
flowchart LR
    Q["查询和吸收后的键投影"] --> S["与潜变量及旋转键点积"]
    K["缓存 512 加 64 维"] --> S
    S --> A["按概率累加潜变量"]
    K --> A
    A --> O["值上投影与输出"]
```

#### 适用场景与边界

吸收态的投影代价在短历史时不可忽略。量化比例因子和 TP 复制会改变实际读量。

#### 框架中的使用方式

可用 `bytes_per_layer = (512 + 64) * 2 * 16384` 检查每层 18 MiB。把它换成展开布局再做同一长度的 Decode，分别记录持久池、临时展开缓冲与每步读量。选择 `--tensor-parallel-size 2` 时尤其要检查潜变量是否在两个 rank 重复保存。

在兼容 MLA 模型的 vLLM 服务用 `--tensor-parallel-size 1` 先确认单份布局，再切 TP2 对照各 rank 的缓存字节。

> **官方参考文档**：[MLA缓存分布](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/kvpp.md) · [DeepSeek部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_r1.mdx)

## KV 内存池与整页分配

### PagedAttention 块表

#### 解决什么问题

把 64 条请求都按最长上下文预留，会让已经结束的短序列无法及时让出空间。

#### 原理与机制

若为每条请求连续预留最大长度，短请求会长期占着空槽。分页把逻辑位置映射到可独立回收的物理块。每页 $P$ 个位置，逻辑位置 $t$ 从零开始。

$$
j=\lfloor t/P\rfloor,\qquad
\operatorname{slot}(i,t)=P\,\operatorname{table}[i,j]+(t\bmod P).
$$

例如 $P=128$，块表为 $[7,2]$，位置 127 对应槽 1023，位置 128 切到槽 256。无需在物理上连续。每个独立序列最多浪费 $P-1$ 个末页槽，若余数均匀则平均浪费 $(P-1)/2$。更小的页能减少浪费和前缀截断，但会增加页表访问与分配次数。

```mermaid
flowchart TB
    A["请求 A"] --> X["共享前缀页 7"]
    B["请求 B"] --> X
    A --> Y["私有尾页 2"]
    B --> Z["私有尾页 9"]
    X --> R["引用清零后可回收"]
```

#### 适用场景与边界

在 PagedAttention 中，注意力内核沿块表依次访问各段，用分块最大值、归一化分母与加权和合并结果。先把页复制到一大块连续空间再算，会额外支付整段读写。以 8B 的 18 MiB 页为例，搬两页要再读写共 72 MiB。可用 `--block-size 128` 固定页长做对照。

#### 框架中的使用方式

SGLang 设置 `--page-size 128`，用长度 127、128、129 的提示对照物理写槽。vLLM 对应页长入口为 `--block-size 128`。

> **官方参考文档**：[分页执行](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/attention_v1.py) · [allocator_npu.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/allocator_npu.py)

### 910B2 64 GiB 整页预算

#### 解决什么问题

64 GiB 除以单位置开销会高估并发，权重、图和尾页都要先扣除。

#### 原理与机制

按物理容量的 92% 设置本例总预算 $C=58.88$ GiB，低于约 60–61 GiB 的可分配规划值。若直接从设备空闲量出发，已经分配的运行时内存不要再扣一遍。设 $W$ 是权重，$U$ 是预算内另行预留的图池、运行时和工作区，先统一换成字节。

$$
N_{\rm pages}=\left\lfloor\frac{C-W-U}{Pk}\right\rfloor,\qquad
S_{\rm equal}=P\left\lfloor\frac{N_{\rm pages}}{B}\right\rfloor.
$$

下表取 $P=128,B=64$，权重按完整参数量乘 2，$U$ 是教学假设。剩余列展示四舍五入结果，页数按未舍入值计算。

| TP1 模型 | 权重 GiB | $U$ GiB | 剩余 GiB | 整页 | 总槽位 | 每请求等分页槽位 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1.110 | 3.50 | 54.270 | 3969 | 508032 | 7936 |
| Qwen3-8B | 15.256 | 3.80 | 39.824 | 2265 | 289920 | 4480 |
| Qwen3-14B | 27.508 | 3.90 | 27.472 | 1406 | 179968 | 2688 |

14B 有 14768307200 个参数，每页 $160\times128$ KiB，即 20 MiB。1406 页分给 64 条请求，每条只有 21 个整页，余 62 页。若每条都要 2048 输入加 1024 输出，保守预留每条 24 页，合计 1536 页，缺 130 页。可以降至 58 条，或根据输出增长动态准入。DP2 时这是每副本的账。TP2 时还要检查词表和 KV 头是否真正均分。

```mermaid
flowchart LR
    C["64 GiB 乘 0.92"] --> W["扣权重和工作区"]
    W --> P["向下取整 1406 页"]
    P --> A["58 条各占 24 页"]
    P --> R["剩余 14 页"]
```

#### 适用场景与边界

按最满的 rank 做准入。预留页、跨页验证和未完成的异步释放会降低当轮可用量。

#### 框架中的使用方式

```python
capacity = (64 * 2**30 * 92) // 100
pages = (capacity - 14768307200 * 2 - int(3.9 * 2**30)) // (20 * 2**20)
assert (pages, pages // 24, pages % 24) == (1406, 58, 14)
```

`--gpu-memory-utilization 0.92 --max-num-seqs 58 --max-model-len 3072` 表达同一规划目标。启动后以实测可用块数重算，图池增长、不同 rank 的冗余权重和安全余量都可能迫使并发继续下调。

> **官方参考文档**：[昇腾附加配置](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/additional_config.md) · [内存调优](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx)

### allocator_npu 边界页

#### 解决什么问题

页满时按旧长度判断新槽，容易让第 129 项覆盖上一页。

#### 原理与机制

已有长度 $l$，预计再写 $a$ 个位置，若没有额外预留，新增页数为

$$
\Delta(l,a)=\lceil(l+a)/P\rceil-\lceil l/P\rceil.
$$

普通单步写入时，旧长度为 0、128、256 才需要新页。旧长度为 127 时最后一个位置仍在本页，但一次验证 4 个位置就会跨页。主机镜像若落后一个提交批次，先修正长度和页表，再决定能否跳过分配。共享未满尾页还要为写时复制单独预留。

SGLang 的 `allocator_npu.py` 在单步 `alloc_decode` 中传入更新后的长度。页长 128 时，`seq_lens % 128 == 1` 才需要新页。对新长度 [128,129,257] 得 [0,1,1]，前缀和为 [0,1,2]，后两行依次领取空闲表中的第 0、1 项。整批都不跨页时直接取 `last_loc + 1`。Extend 可一次跨多页，应使用上面的差分式。

#### 适用场景与边界

为在途请求预留未来 $h$ 步的增长 $G_h=\sum_i\Delta(l_i,h)$。新请求需要 $K$ 页，安全余量为 $R$，仅在 $N_{\rm free}\ge K+G_h+R$ 时准入。紧张时先回收无引用前缀，再暂停准入。若不得不回撤，记录被丢弃的 KV 行数和重算时长。恢复准入的空闲页阈值应高于暂停阈值，否则同一批请求可能反复回撤。

```mermaid
flowchart LR
    L["新长度 128 / 129 / 257"] --> M["跨页标记 0 / 1 / 1"]
    M --> P["扫描后领取两个空闲页"]
    P --> W["写槽并等待完成事件"]
    W --> C["提交页表和有效长度"]
```

#### 框架中的使用方式

用 `--page-size 128 --max-running-requests 3` 启动 SGLang，在 `alloc_decode` 跟踪这三行的空闲页游标，期望只前移两项。

> **官方参考文档**：[边界页分配](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/allocator_npu.py) · [NPU内存池](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py)

### 非连续 KV 视图

#### 解决什么问题

相同的物理块号在不同填充布局中可以相差 96 B。

#### 原理与机制

请求是否占连续页、张量是否连续、单个物理页是否含填充是三个独立问题。vLLM-Ascend 的 `non_contiguous_kv_cache` 设计保留调度器块号，在创建缓存时为 K、V 和混合模型状态分别设置偏移与步长。例如 BF16 页占 128 B，K、V 各用 48 B，其余 32 B 对齐。块号 3 的 V 起点在 $3\times128+48=432$ B。若按 96 B 紧排会读到 336 B。以下用小页复现，实际池还要乘头数和每头宽度。

```mermaid
flowchart TB
    P["物理页 128 B"] --> K["K 从 0 B 开始"]
    P --> V["V 从 48 B 开始"]
    P --> G["末尾 32 B 跳过"]
    V --> S["下一页 V 加 128 B"]
    S --> T["内核接受 stride 或先打包"]
```

#### 适用场景与边界

导出到远端时要核验序列化格式。只要一端按紧排恢复，第二页起就可能错位。

#### 框架中的使用方式

在 vLLM-Ascend 的 `non_contiguous_kv_cache` 设计下先验证张量视图，以下是步长检查。

```python
import torch
pool = torch.zeros(4 * 64, dtype=torch.bfloat16)
k = pool.as_strided((4, 24), (64, 1), 0)
v = pool.as_strided((4, 24), (64, 1), 24)
assert v[3].data_ptr() - pool.data_ptr() == 432
```

> **官方参考文档**：[跨步视图](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/non_contiguous_kv_cache.md)

### NPU 内存池惰性清零

#### 解决什么问题

给 8B 页池整体写零可能产生近 40 GiB 额外写流量。

#### 原理与机制

惰性清零把初始化推迟到第一次可能读取旧值之前。块表代次阻止旧请求再次寻址，清零或完整覆盖阻止新请求读出残留。页尾填充同样要计入检查。

```mermaid
flowchart LR
    A["解除旧映射并等待最后一次读取"] --> B["页槽换代"]
    B --> C{"新请求是否覆盖所有可读区域"}
    C -->|"是"| D["完整写入后发布"]
    C -->|"否"| E["先清未覆盖区域"]
    E --> D
```

#### 适用场景与边界

`memory_pool_npu.py` 中 HiCache 的部分 K/V 缓冲使用 `torch.zeros`，部分区域用 `torch.empty`。分配未初始化内存并不能证明实现了惰性清零。若给 8B 的 2265 页逐页写零，单次就要写约 39.81 GiB。可选设计是回收时撤销映射并递增代次，首次复用只清可能先读后写的区域，完整覆盖的行省掉清零。先用非零哨兵填满旧页，再让新租户只写一行，测试填充行、图回放、拷出到外存、取消再分配四条路径。任何内核会读未覆盖区域、导出整页或隔离策略要求擦除时，都应在交付前清零。

#### 框架中的使用方式

以 `--device npu --attention-backend ascend --page-size 128` 启动隔离的 SGLang Worker，在 `memory_pool_npu.py` 调试分支用 `buf.fill_(7)` 给待回收测试页注入哨兵，再走原分配路径。仅限隔离测试池，检查未写区域绝不外泄。

> **官方参考文档**：[跨步视图](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/non_contiguous_kv_cache.md) · [memory_pool_npu.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py)

## 多级缓存与分层卸载

### KV 驻留与回填路径

#### 解决什么问题

同样少一页，已结束前缀可重算，正在解码的请求却可能丢失进度。

#### 原理与机制

一页 KV 至少有三种用途。已完成请求留下的前缀可以丢，正在等待恢复的请求需要完整进度，稀疏注意力需要按本步索引找回少数行。下面各例是独立配置，只有文档明确给出的组合才使用 `MultiConnector`。

```mermaid
flowchart LR
    A["8B 设备池少一页"] --> B["可重算的前缀可驱逐 18 MiB"]
    A --> C["活跃请求先保存再恢复"]
    A --> D["稀疏模型按索引缩减常驻行"]
```

#### 适用场景与边界

若回填和计算争用同一链路，先把等待拆成排队、传输和重建块表三段。

#### 框架中的使用方式

SGLang 从 `--enable-hierarchical-cache --hicache-ratio 1.2` 的分层配置起测，按下文指定 NPU I/O 后端。

> **官方参考文档**：[多级存储](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/KV_Cache_Pool_Guide.md) · [分层架构](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)

### KV 缓存 CPU 卸载

#### 解决什么问题

主机命中也可能比重算慢。需要给每组页确定传输成本。

#### 原理与机制

先把若干设备页组成可传输块，绑定模型与前缀标识，再异步写入主机。读取时分配新页，拷贝完成后发布块表，原来的设备地址没有复用保证。

```mermaid
flowchart LR
    A["设备页"] -->|"冷前缀"| B["OffloadingConnector"]
    A -->|"D 侧被抢占"| C["PreemptOffloadConnector"]
    A -->|"跨进程复用"| D["LMCache MP 服务"]
    B --> H["主机页和完成事件"]
    C --> H
    D --> H
    H -->|"恢复后校验代次"| R["新 HBM 块号"]
```

#### 适用场景与边界

普通 CPU 卸载按块组转移。以下命令给 8B 预留 8 GiB 主机预算，8 页一组是 144 MiB，忽略元数据能放 56 个完整组。假设有效链路 25 GB/s，读回一组至少 6.04 ms。若重算 1024 个位置只用 5 ms，且传输不能重叠，命中也会拖慢首字。再加文件层可用 `TieringOffloadingSpec`，应把首次磁盘读取单独计时。

#### 框架中的使用方式

vLLM-Ascend 的 `kv_cache_cpu_offload` 路径按如下方式选择连接器。

```bash
vllm serve Qwen/Qwen3-8B --block-size 128 \
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":8589934592,"blocks_per_chunk":8,"spec_name":"CPUOffloadingSpec"}}'
```

> **官方参考文档**：[CPU卸载](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kv_cache_cpu_offload.md)

### 抢占请求的进度恢复

#### 解决什么问题

14B 的一条 2048 位置请求被逐出，D 端缺少整段重算预算。

#### 原理与机制

先冻结块表并拷出，传输完成后释放设备页。重新准入时分配新页，读回完成后才交给下一轮。

#### 适用场景与边界

若 D 到主机的往返比退回 P 更慢，优先重算。

#### 框架中的使用方式

分离部署的 D 节点常常只有单步预算。若抢占 14B 的 2048 位置请求，保存再恢复 320 MiB 各一次，按同一带宽共需 26.84 ms。把它与回送 P、排队、重算和再次传 KV 的总耗时比较。在 D 上用 `--additional-config '{"scheduler_config":{"recompute_scheduler_enable":true}}'`，并将下列对象放入已有 `MultiConnector` 的 `connectors` 列表。检查每 rank 共享内存余量，拷出完成前不能把原页给新请求。若保存失败则回到重算路径。

```json
{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":17179869184}}
```

> **官方参考文档**：[抢占恢复](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/preempt_offload_connector.md)

### LMCache 独立缓存

#### 解决什么问题

同一 2048 位置提示在两个进程各重算一次，8B 会重复生成约 288 MiB KV。

#### 原理与机制

MP 进程持有可复用块，服务端经连接器查询和安装。命中时仍需本地计算槽位。

#### 适用场景与边界

先关闭引擎内前缀命中，分离外部缓存收益。检查冷、热两轮的回填时间。

#### 框架中的使用方式

LMCache 的 MP 模式让单独进程持有主机缓存。在两个终端依次启动服务，重复提交同一个 2048 token 提示。128 token 一块至多形成 16 块。关闭进程内前缀复用后，检查第二次的 `External prefix cache hit rate` 和 TTFT，再换一个首块做阴性对照。

```bash
lmcache server --chunk-size 128 --l1-size-gb 50 --eviction-policy LRU
# 另一个终端
vllm serve Qwen/Qwen3-8B --block-size 128 --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both"}'
```

> **官方参考文档**：[CPU卸载](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kv_cache_cpu_offload.md) · [抢占恢复](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/preempt_offload_connector.md) · [LMCache部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/lmcache_deployment.md)

### Ascend Store 缓存池

#### 解决什么问题

本机缓存被驱逐后，其他副本无法直接复用同一前缀。

#### 原理与机制

在 `KV_Cache_Pool` 设计中先查连续命中，再按层搬运。

本地块未命中时，连接器向远端查询连续可用的前缀，在调度前为命中段预分配本地块。保存完成后才发布对象。设计稿描述早期 Mooncake Store 接口，部署指南使用 `AscendStoreConnector`，可选 Mooncake、Memcache 或 Yuanrong。远端命中只省去对应位置的 Prefill 算力，设备侧工作集仍占页。按存储后端配置 DRAM 与 SSD，升级跨步 MLA 序列化格式时换命名空间，不能按对象总字节相同推断可互读。

```mermaid
sequenceDiagram
    participant S as 调度器
    participant M as 远端对象池
    participant C as 传输流
    participant N as 计算流
    S->>M: 查询前缀和所有缓存组
    M-->>S: 返回可恢复边界
    S->>C: 分配本地页并预取首层
    C-->>N: 首层数据可用
    par 加载下一层
        C->>M: 读取对象中的下一层区间
    and 消费当前层
        N->>N: 只计算未命中后缀
    end
    C-->>N: 下一层就绪
```

#### 适用场景与边界

混合注意力需要同时恢复全注意力页、窗口末段与递归状态。若全注意力命中 2048，递归状态只在 1536 有快照，且该点所需窗口仍在，最多从 1536 继续。缺任何必需组就退到更早的共同边界。此处逐层池化仍保留各层设备缓冲，混合池化不支持叠加 KVPP。

#### 框架中的使用方式

已部署 Mooncake Store 后，P 端可用以下传输配置。D 端按角色改为 `kv_consumer`，分别核对 `enable_lookup` 与 `save_decode_cache`。逐层池化把每个存储 rank、阶段、块的多层数据放进同一对象，按层访问其区间。假设 36 层每层取回 0.4 ms、计算 0.6 ms，完全串行需 36 ms，理想流水线需 $0.4+36\times0.6=22$ ms。预取两层能吸收小抖动，持续带宽不足仍会阻塞。

```json
{
  "kv_connector":"AscendStoreConnector","kv_role":"kv_producer",
  "kv_load_failure_policy":"recompute",
  "kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0",
    "use_layerwise":true,"layerwise_prefetch_layers":2}
}
```

> **官方参考文档**：[缓存池设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/KV_Cache_Pool_Guide.md) · [AscendStore](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md) · [逐层传输](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md) · [混合注意力](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/mooncake_hybrid_attention.md) · [缓存池诊断](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md)

### HiCache 三级缓存

#### 解决什么问题

设备页不足时，再次访问的前缀会触发整段重算。

#### 原理与机制

```mermaid
flowchart LR
    R["Radix 树查前缀"] --> L["L1 NPU"]
    L -->|"缺页"| H["L2 主机内存"]
    H -->|"未驻留"| S["L3 外部存储"]
    S -->|"按前缀预取"| H
    H -->|"按层搬入"| L
    L --> F["Extend 从有效边界开始"]
```

Radix 树同时记录设备和主机驻留状态。L1 驱逐后，已有备份的节点可从 L2 恢复。直写增加后台流量，换来更早可用的备份。延后写回则应测驱逐时是否堵塞。昇腾初始化会按模型选择主机布局。以下先只测 L2，再按存储指南添加 `--hicache-storage-backend mooncake --hicache-storage-prefetch-policy wait_complete`，把 L3 等待时间也计入首字。

#### 适用场景与边界

若 L1 有 2000 个 18 MiB 页，按 1.2 倍估算 L2 载荷约 42.19 GiB。两级会保存重复内容，独有容量不能直接相加。若命中 16 页，前 8 页在 L1、后 8 页仅在 L2，恢复字节为 144 MiB。统计时分别报首次命中的层级、真实搬移字节和因此省下的前向行数。

#### 框架中的使用方式

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --device npu \
  --attention-backend ascend --page-size 128 --enable-hierarchical-cache \
  --hicache-io-backend kernel_ascend --hicache-ratio 1.2 \
  --hicache-write-policy write_through
```

> **官方参考文档**：[HiCache入口](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache.mdx) · [分层设计](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx) · [昇腾配置](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_best_practices.mdx) · [运行时挂载](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_storage_runtime_attach_detach.mdx)

### 逐层 KV 缓冲复用

#### 解决什么问题

36 层同时留在设备要 9 GiB。可复用的层缓冲和可以不读的历史行是两个不同的节省来源。

#### 原理与机制

Layerwise Prefill 将生命周期不相交的层映射到相同的物理槽。层间推进前同时等本层计算和向外发送结束，独占层不参加轮转。

```mermaid
flowchart TB
    P["P 端层间复用"] --> B["等保存完成再覆盖共享槽"]
    D["D 端索引选行"] --> R["查询 Resident 与 Hot"]
    R -->|"未命中行"| H["Host 镜像回填 Hot"]
    R -->|"已命中行"| A["稀疏注意力"]
    H --> A
    T["TP 内按层指定 KV 属主"] --> G["计算前取回本层历史"]
```

#### 适用场景与边界

这些算例只比较存储量。SFA Remote D2H 文档给出 A3 的 BF16 主缓存条件，HiSparse 是实验功能，A3 和 950 的数据类型不同。不要在 910B2 上直接照搬其格式或把稀疏率当成加速比。KVPP 面向非混合 MLA/SFA，使用 eager 或 PIECEWISE，不能与 DCP 或全图组合，PD 场景只在 P 开启。SGLang 的 HiSparse 也要单独检查模型及平台支持。

#### 框架中的使用方式

P 端在 `MultiConnector` 内将逐层 PD 与 Store 配对。对支持 MemCache 的模型，Store 子连接器的 `kv_connector_extra_config` 可设为 `{"backend":"memcache","use_layerwise":true,"layerwise_num_shared_buffers":4,"layerwise_prefetch_layers":4,"layerwise_independent_layers":[0]}`。检查第 5 个复用层写入前，第 1 个复用层是否已存出。下表按角色比较四条路径。

| 改动位置 | 可核对的配置片段 | 用 910B2 容量做的独立算例 |
|---|---|---|
| P 端逐层卸载 | 在逐层 Store 子连接器中设 `"layerwise_num_shared_buffers":4,"layerwise_prefetch_layers":4,"layerwise_independent_layers":[0]`，另配逐层 PD | 36 层等大且都可复用时，第 0 层独占，其余轮转 4 槽。每层 256 MiB，载荷从 9 GiB 降至 1.25 GiB。若存出落后 4 层就要等待 |
| D 端稀疏卸载 | `--additional-config '{"sparse_kv_offload_config":{"enabled":true,"dram_size_per_dp_GB":110}}'`，按指南配 `SfaRemoteD2HConnector` | 主 KV 完整保存在主机，若 65536 行只选 2048 行，选中占 3.125%。索引器仍需单独预算 |
| HiSparse | Model Runner V2 的 `HiSparseConnector` 与 `hisparse_config.eager_host_mirror` | 2048 个唯一索引中 Resident 命中 1024，Hot 另命中 768，缺 256。按假设的 1152 B/行仅回填 288 KiB/层。多候选先合并需求，再决定可驱逐行 |
| KVPP | `--tensor-parallel-size 2 --additional-config '{"enable_kvpp":true}' --compilation-config '{"cudagraph_mode":"PIECEWISE"}'` | 60 层 MLA 每层历史 18 MiB，原本每 rank 1080 MiB。按层二分后持久量各 540 MiB，另加广播和两块轮转暂存。预取下一层时，要等当前读者放开目标槽。模型计算仍按原 TP 执行 |

> **官方参考文档**：[逐层和稀疏卸载](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/layerwise_and_sparse_kv_cache_offloading.md) · [卸载设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.md) · [Ascend稀疏缓存](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/hisparse.md) · [SGLang稀疏缓存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx) · [KVPP组合限制](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kvpp.md) · [按层分布](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/kvpp.md)

### 稀疏解码按行回填

#### 解决什么问题

65536 行历史中仅 2048 行参与本轮计算，主缓存全部驻留设备会挤压并发。

#### 原理与机制

Sparse Decode 将主 KV 留在 D 侧主机，索引器选行后再搬到设备。以每行 1152 B 为例，原始 72 MiB 缩到 2.25 MiB 有效行，尚未计算索引、对齐和传输等待。

#### 适用场景与边界

仅适用于指南列出的 A3 分离部署与 BF16 主缓存。P 的 TP 是 D 的整数倍，D 的 PP、PCP、DCP 均为 1。禁止叠加抢占卸载连接器。

#### 框架中的使用方式

P 使用 `--kv-transfer-config '{"kv_connector":"SfaRemoteD2HConnector","kv_role":"kv_producer"}'`。D 在上表的稀疏卸载配置外附加 `--kv-transfer-config '{"kv_connector":"SfaRemoteD2HConnector","kv_role":"kv_consumer","kv_port":20050}'`，按 D 端 DP 与 TP 的乘积预留连续端口。

> **官方参考文档**：[逐层和稀疏卸载](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/layerwise_and_sparse_kv_cache_offloading.md) · [卸载设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.md)

### HiSparse 稀疏注意力

#### 解决什么问题

长历史只命中少数候选行时，回填整个 128 行页会浪费带宽。

#### 原理与机制

按层合并候选索引，先查常驻区再查热点区，只为缺行发起拷贝。上述例子需补 256 行，索引去重必须早于驱逐。

#### 适用场景与边界

SGLang 当前稀疏路径要求关闭 RadixCache。下例采用 vLLM-Ascend A3 路径，不能据此推定 A2 支持。

#### 框架中的使用方式

以下取官方 A3 共置示例中的参数，展示索引器与主 KV 如何一起配置。`host_pool_gib` 是每个对应池要规划的主机空间，不能拿 56 GiB 从 910B2 的 HBM 预算里直接扣除。

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$MODEL_PATH" \
  --max-model-len 1048576 --block-size 128 --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}' \
  --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":56,"transfer_backend":"memfabric"}}'
```

> **官方参考文档**：[Ascend稀疏缓存](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/hisparse.md) · [SGLang稀疏缓存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx) · [稀疏配置校验](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/hisparse_hook.py)

### KVPP 按层分摊

#### 解决什么问题

MLA 的历史在两个 TP rank 重复驻留时，每卡可能多占 540 MiB。

#### 原理与机制

层属主保存持久页，非属主在消费前接收广播。双缓冲用一块服务当前层，另一块预取下一层。

#### 适用场景与边界

仅在非混合 MLA/SFA 受支持的路径测试。禁用 DCP 和整图，分离部署只在 P 侧开启。

#### 框架中的使用方式

vLLM 参数片段为 `--tensor-parallel-size 2 --additional-config '{"enable_kvpp":true}' --compilation-config '{"cudagraph_mode":"PIECEWISE"}'`。记录广播等待和每卡净节省。

> **官方参考文档**：[KVPP组合限制](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kvpp.md) · [按层分布](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/kvpp.md)

## PD 与 EPD 分离

### PD 分离与交接成本

#### 解决什么问题

一条 16K 提示占住同卡执行流 80 ms 时，原本每 12 ms 出一个 token 的存量请求，恰好在其后排队就可能等 92 ms。给 P 和 D 独立的计算卡与队列，长提示不再插进 D 的计算流。网络、HBM 带宽、接收缓冲和 D 侧准入仍可能竞争。应分别观察存量请求 P99 ITL、新请求 TTFT 和首个到第二个 token 的间隔。

#### 原理与机制

P 卡处理提示，D 卡维持固定节奏的增量推理。首个输出可以先到客户端，第二个输出必须等待目标 D 卡拿到可读的完整历史。

```mermaid
flowchart TB
    R["混合流量"] --> C["同卡串行上例 92 ms"]
    R --> S["独立计算卡"]
    S --> P["P 处理长提示"]
    S --> D["D 存量步时基线 12 ms"]
    P -->|"KV 交接仍需预算"| D
```

#### 适用场景与边界

**单卡与双机的临界点。** 对同一新请求，以第二个 token 为比较终点。把移走排队和缩短计算带来的节省合为 $\Delta$，把 D 额外排队、握手与打包合为 $h$。设需搬 $S$ 个位置，有效带宽 $B_w$，可隐藏的传输时间为 $o$。双机胜出的条件为

$$
\Delta > h+\max(0,Sk/B_w-o).
$$

14B、2048 个位置要搬 320 MiB。假定 $\Delta=12$ ms、$h=2$ ms、$o=0$，带宽须超过 33.55 GB/s。40 GB/s 时净省 1.61 ms，25 GB/s 时反多 3.42 ms。换到 16384 位置，40 GB/s 仅传输就要 67.11 ms。若存量 ITL 目标是 25 ms，上例 12 ms 步时还允许 13 ms 的附加干扰，链路接收占用必须另测。两台各一张 910B2 还要复制权重，以相同到达轨迹对比双副本的每卡达标吞吐，才能做成本决策。

#### 框架中的使用方式

对 SGLang 的 Disaggregated Prefill 分别设置 `--disaggregation-mode prefill --disable-overlap-schedule` 和 `--disaggregation-mode decode`，按下一节指定 A2 通道。

> **官方参考文档**：[阶段分离](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md) · [SGLang分离部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)

### Mooncake P2P 传输

#### 解决什么问题

2048 位置要传 320 MiB。只返回首个输出无法证明 D 端已经具备下一步的历史。

#### 原理与机制

```mermaid
sequenceDiagram
    participant R as 代理
    participant P as Prefill
    participant D as Decode
    participant U as 存量请求
    R->>P: 新请求和首项预算
    par 完成长提示
        P->>P: 写 KV 并采样首项
    and 旧批继续前进
        D-->>U: 第 t 项
        D-->>U: 第 t 加一项
    end
    P-->>R: 首项和远端块描述符，保留页
    R->>D: 交接请求与下一锚点
    D->>D: 预留本地页并标记等待
    D->>P: 按映射拉取 KV
    P-->>D: 传输完成
    D-->>P: 确认源页可释放
    D->>D: 新请求加入下一批
```

图中是拉取。vLLM 的 D 调度器可将请求标为 `WAITING_FOR_REMOTE_KVS`，不让缺数据的行进入图。推送则先选 D、预留目标地址，再由 P 逐层写入，最后一层到达前要保护所有在途页。两端核对模型版本、TP 分片、KV dtype、页长和块映射。超时按请求代次取消，确认旧传输结束后再回收。跨实例前缀池可以跨请求命中，P2P 这里交接的是同一请求。

#### 适用场景与边界

按层推送可提前覆盖传输，最后一层仍须等完成事件。超时重试时先隔离旧请求代次。

#### 框架中的使用方式

以下为 vLLM 两端的 `--kv-transfer-config` 参数片段。逐层推送需要匹配的代理和元数据服务，切回整块拉取时两端一起关闭 `use_layerwise`。若 P 还复用层缓冲，按上一节把 PD 与 Store 两个子连接器放进 `MultiConnector`，开启图时按指南选择 `PIECEWISE`。

```bash
# P
--kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":27300,"kv_connector_extra_config":{"use_layerwise":true}}'
# D
--kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":27400,"kv_connector_extra_config":{"use_layerwise":true}}'
```

SGLang 在 A2 上按官方 ASCEND 节安装 MemFabric Hybrid，设置可达的 `ASCEND_MF_STORE_URL` 和容器内对应的 `ASCEND_NPU_PHY_ID`，通过路由器匹配两端。以下是两台机器各自的角色参数，需另配模型、监听地址、bootstrap 与网络。A2 的 PD 后端选 `ascend`。按照 NPU FAQ，在 P 端关闭调度重叠，避免 D 端乱序接收。在支持相应策略的版本上，`prefill_start` 较早预留 D 页，`prefill_complete` 缩短占页时间但可能在交接处等待。

```bash
# 分别附加到两端的 python -m sglang.launch_server 命令
--device npu --attention-backend ascend --disaggregation-mode prefill --disaggregation-transfer-backend ascend --disable-overlap-schedule
--device npu --attention-backend ascend --disaggregation-mode decode --disaggregation-transfer-backend ascend
```

> **官方参考文档**：[推拉时序](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md) · [双机部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md) · [单机部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/features/pd_disaggregation_mooncake_single_node.md) · [SGLang与A2传输](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) · [SGLang NPU 分离排错](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/faq.mdx)

### EPD 视觉编码分离

#### 解决什么问题

视觉编码耗时波动时，纯文本请求会一起排队。

#### 原理与机制

编码器 E 只传视觉嵌入和位置关联。P 按占位符插入嵌入后才生成语言层 KV，D 继续按普通请求逐项解码。

```mermaid
flowchart LR
    R["代理收到图文"] --> E["E 查找图像特征"]
    E -->|"未命中"| V["视觉编码"]
    V --> H["嵌入和位置元数据"]
    E -->|"命中"| H
    H --> P["P 按占位符注入嵌入"]
    P -->|"语言层 KV"| D["D 逐步生成"]
```

#### 适用场景与边界

官方 A2/RoCE 示例先部署 1E + 1PD，图中 P 和 D 可以同机。E 交付图像嵌入，P 和 D 之间才传语言层 KV。假设一张图产生 576 行、宽 4096、BF16，传输 4.5 MiB。在 25 GB/s 上至少 0.189 ms。若直接按 8B 的 576 个语言位置预估，会得到 81 MiB，混淆了两条链路。跨 E 共享时应让键涵盖图像内容、裁剪、分辨率和编码器版本，按原提示的图像顺序恢复。

#### 框架中的使用方式

vLLM 在 `--ec-transfer-config` 中配 `ECMooncakeConnector`，角色分别为 `ec_producer` 与 `ec_consumer`，配对缓冲和端口。SGLang 用 `--encoder-only` 启动 E，语言端用 `--language-only --encoder-urls http://127.0.0.1:30000`。跨机时替换回环地址。`--encoder-transfer-backend` 只选择特征通道，须独立核实目标机支持的 PD 后端。

> **官方参考文档**：[昇腾EPD](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/epd_disaggregation.md) · [编码器缓存](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/encoder_cache_manager.md) · [SGLang多模态分离](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/epd_disaggregation.mdx)

## 调度策略与服务验收

### 连续批处理与延迟

#### 解决什么问题

固定批中有 1 条长回复，其他 31 条结束后，空槽可能一直闲到排空。

#### 原理与机制

Continuous Batching 以一次迭代为准入边界。

每轮先回收完成请求，给活跃解码留 token 和 KV 额度，其余额度再给提示。长提示整段执行会推迟同批下一轮解码，切得太细又会增加发射次数。可从 1024 或 2048 行试起，记录不同活跃数下的块耗时与尾部 ITL。低负载时等候攒批的时间直接进入首 token 延迟。

```mermaid
flowchart LR
    A["回收完成请求"] --> B["预留解码与页增长"]
    B --> C["检查长请求等待时间"]
    C --> D["分配剩余提示额度"]
    D --> E["执行并提交本轮"]
    E --> A
```

记到达为 $a$，客户端收到第 $k$ 个 token 的时间为 $t_k$，流结束为 $e$。必须说明时间戳取自服务端还是客户端，首个空 SSE 包不算首 token。

| 指标 | 定义 | 边界 |
|---|---|---|
| TTFT | $t_1-a$ | 包含排队、预填充和传输 |
| ITL | $t_k-t_{k-1}$ | $k\ge2$，批量推送要注明粒度 |
| TPOT | $(t_N-t_1)/(N-1)$ | 仅 $N>1$ 时定义 |
| E2E | $e-a$ | 含尾部传输与结束事件 |
| 达标吞吐 | 有效且按时完成的请求数除以计分秒数 | 记录预热与排空边界 |

#### 适用场景与边界

当 $N>1$ 时，$\mathrm{E2E}=\mathrm{TTFT}+(N-1)\mathrm{TPOT}+(e-t_N)$。最后一项若非零就不能省略。线性插值分位数对升序样本 $x_0,\ldots,x_{n-1}$ 取 $p=q(n-1)$，在 $\lfloor p\rfloor$ 与 $\lceil p\rceil$ 两项间按小数部分插值。跨波次先合并请求再取分位，平均各波 P90 会改变统计量。

#### 框架中的使用方式

固定 vLLM `--max-num-seqs 32`，分别用整波和滚动到达压测。记录每轮活跃数和客户端逐项时间戳。

> **官方参考文档**：[调度参数](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/server_arguments.mdx) · [分块调优](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx) · [压测口径](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/performance_benchmark.md)

### Chunked Prefill

#### 解决什么问题

16K 提示一次占满执行流时，即使有空槽也会延迟下一次 Decode。

#### 原理与机制

从总行数预算先扣活跃解码和验证行，余量分给可跨轮续算的提示。分块边界保存进度和已分配页。

#### 适用场景与边界

块太小会增加调度次数，块太大又拉长 ITL。比较相同总输入下的排队和步时分位数。

#### 框架中的使用方式

以 `--enable-chunked-prefill --max-num-batched-tokens 2048 --max-num-seqs 64` 为例，64 路单步占 64 行，最多剩 1984 行，16K 新提示至少分 9 轮。Continuous Batching 每轮可以补空槽，Chunked Prefill 决定长提示何时交还执行权。若每块 15 ms，而 ITL 预算只剩 10 ms，就要缩块、限制同轮 Prefill 或分离阶段。SGLang 的 `--chunked-prefill-size 2048` 控制预填充分块，不能直接等同于混合批总额度。

> **官方参考文档**：[调度参数](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/server_arguments.mdx) · [分块调优](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx) · [压测口径](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/performance_benchmark.md)

### 解码端追加预填充

#### 解决什么问题

多轮对话只追加 128 行，重传 4096 行旧前缀会占用 P 与 D 的交接链路。

#### 原理与机制

Decoder Append-Prefill 以会话路由寻找旧页，再由 D 验证前缀。只有新提示可从同一状态继续，才把追加计算留在 D。

```mermaid
flowchart LR
    S["会话和完整历史"] --> A["亲和表命中原 D 与 DP rank"]
    A --> H["检查本地可用前缀"]
    H -->|"仍在"| D["本地补算后缀"]
    H -->|"已驱逐"| P["零输出退回标准 PD"]
    S -->|"新会话"| P
```

#### 适用场景与边界

仅对会话命中且余量充足的 D 使用。回退到 P 前不得已有可见输出。

#### 框架中的使用方式

前轮 4096 个位置还在，下一轮只追加 128，8B 可避免重新交接约 576 MiB 前缀。代价是 D 多算 128 行，须复查存量 ITL。D 设 `--enable-prefix-caching --additional-config '{"scheduler_config":{"decoder_append_prefill_enable":true}}'`，要求 `kv_consumer`。代理开 `--enable-decoder-append-prefill`，客户端每轮提供稳定的 `X-Session-ID` 和完整历史，单提示、`n=1`。会话绑定只预测位置，未命中以整数 `stop_reason=-1` 且尚无输出为回退条件，防止重复输出。不要在该 D 节点同时开短请求优先、DynTra 或均衡调度。

> **官方参考文档**：[多轮会话准入](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/decoder_append_prefill.md) · [SGLang会话缓存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/session_radix_cache.mdx)

### 短请求优先与 S05

#### 解决什么问题

每波有一条 16384 输入、64 输出的长请求，以及 64 条 512 输入、128 输出的短请求，共八波。[实测到达方式](../06-benchmarks/04-serving-s01-s13.md)为每波先发 1 长、7 短，并发上限 8，随后逐槽补短请求。短请求 P90 TTFT 在 512 个样本上计算。短请求尽量整条提示准入，在线上还应限制长请求连续被跳过的轮数。若每轮还剩 2048 行，保留 1024 行给长提示后可装两条短提示。若长请求已经等到上限，应确保本轮有进展。

#### 原理与机制

分队改变谁先获得额度，边界让出改变何时可以重新选择。把两个决策交叉成四组，才能分辨改善来自队列还是切块。

```mermaid
flowchart TB
    Q["每波 1 长和 64 短"] --> S["按提示长度分队"]
    S --> A["优先准入短提示"]
    S --> B["长提示达到等待上限"]
    A --> C["8K 边界可让出"]
    B --> C
    C --> D["同时记录短 P90 和长最大 E2E"]
```

#### 适用场景与边界

长请求等待越界时恢复服务。必须固定底层分块，才能分离队列顺序与插队的贡献。

#### 框架中的使用方式

vLLM 的对应调参入口是 `--scheduling-policy fcfs --additional-config '{"scheduler_config":{"short_request_first_config":{"enabled":true,"threshold":512,"long_max_wait_ms":2000}}}'`。长度不超过阈值的进入短队，短队内还可选 `short_queue_policy="sjf"`。等待阈值触发公平性调节，不能保证两秒完成。下面是本地引擎的[独立四格消融](../06-benchmarks/04-serving-s01-s13.md)，每格 8 波，四格 token 相同。底层始终以 8K 分块，第二个开关只改变调度器能否在边界插队。

| 短优先 | 8K 让出 | 短 P90 TTFT ms | 短 req/s | 短 P95 E2E s | 长最大 E2E s |
|---|---|---:|---:|---:|---:|
| 关 | 关 | 308.53 | 9.3371 | 1.4167 | 1.0822 |
| 关 | 开 | 123.20 | 9.3004 | 1.4193 | 1.0615 |
| 开 | 关 | 36.53 | 9.2832 | 1.4206 | 1.0656 |
| 开 | 开 | 35.69 | 9.4120 | 1.4124 | 1.0697 |

短优先单独减少 272.00 ms。再允许让出只少 0.84 ms，另一次 lane3 单轮消融开启收益反为 0.9393×。主试验 ABBA 的 A1/A2 为 308.4/307.5 ms，B1/B2 为 31.5/34.0 ms，按原始精度合并得 **S05 9.4098×**。两套实验要分开读。

> **官方参考文档**：[短请求优先](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/short_request_first.md) · [离线批作业](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/batch_job_aware_scheduler.md)

### 离线作业感知调度

#### 解决什么问题

批作业输出长度未知，按输入长度装箱容易留下长尾。

#### 原理与机制

Batch-Job-Aware 按作业名聚合输出样本，再用平滑预测估页。

```mermaid
flowchart LR
    J["按 job 名分桶"] --> L["估计输出并预留 KV"]
    L --> B["长作业先入，短作业补空"]
    B --> N["计算与通信并行"]
    N --> Q["支持的平台按流量映射虚通道"]
```

#### 适用场景与边界

同名作业分布突变时重看预测残差，在线交互另设最长等待门槛。

#### 框架中的使用方式

离线 `python -m vllm.entrypoints.openai.run_batch` 可附加 `--additional-config '{"scheduler_config":{"batch_job_sched_config":{"enabled":true}}}'`。请求 ID 如 `#job_name[summary]#req_001`。同类输出用 EWMA 估长，例如旧估计 256、实际 512、假设新样本权重 0.25，更新到 320。页长 128 时需为这段输出按独立边界估 3 页。资源充足时 LPT 先放长作业，资源吃紧时用短作业填空。该策略没有防饥饿保证。

> **官方参考文档**：[作业分组](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/batch_job_aware_scheduler.md)

### AI QoS 链路优先级

#### 解决什么问题

大块 KV 传输可以让短控制消息多等十余毫秒。

#### 原理与机制

一次 256 MiB 的不可抢占传输已经开始后，更高优先级也不能追回这段时间。要分开测尚在排队的字节与实际占用链路的字节。

按流量类别分配虚通道，控制消息可越过尚未执行的大块搬运。

#### 适用场景与边界

提高优先级后仍要约束低优先级队列积压。下列工具只用于指南支持的系统。

#### 框架中的使用方式

AI QoS 处理链路争用。假设 25 GB/s 的通道前面排了 256 MiB KV，同队小消息可能额外等 10.74 ms。支持的平台可把 SDMA、PCIEDMA 等映射到不同虚通道，严格优先会让低优先级流量排队，需同时测 KV 完成时间。官方 `python -m tools.ai_qos` 自动模式及 `python -m tools.ai_qos unset` 适用于指南列出的 A3 系统，驱动对 AIV 优先级尚有限制。910B2 应先用错峰传输或限流做同负载对照。

> **官方参考文档**：[作业分组](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/batch_job_aware_scheduler.md) · [AI_QoS](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/Ai_QoS_introduction_en.md)

### S09 的 15 维帕累托护栏

#### 解决什么问题

单看总吞吐会掩盖首字或尾请求退化。S09 对同一方案同时审查 15 个维度。

#### 原理与机制

[报告 A](../06-benchmarks/04-serving-s01-s13.md) 的最终 `lane3` 在同一进程完整复跑六场景。A、B 都有预拼权重、静态 KV 和分桶解码图。B 增加单请求预填充图、短优先、可让出的预填充、按物理批槽分区的前缀树，以及下发期间的到达检查。每项先分别对 A1/A2、B1/B2 的原始量取算术均值。吞吐取 B/A，延迟取 A/B。

| 场景 | 正权重项，按列举顺序 | 各项倍率 | 每项权重 | 零权重控制项与倍率 |
|---|---|---|---:|---|
| S01 | i384、i768 | 1.0002、1.0007 | 1/12 | 无 |
| S02 | Prefill、Balanced、Decode | 1.0010、1.0117、1.0041 | 1/18 | 无 |
| S03 | 短、长中位 TTFT | 3.5418、2.0408 | 1/12 | 无 |
| S04 | 3.2 秒内达标 req/s | 1.0008 | 1/6 | 无 |
| S05 | 短 P90 TTFT | 9.4098 | 1/6 | 短 req/s 1.0231、短 P95 E2E 1.0215、长最大 E2E 1.0125 |
| S06 | shared、tree | 2.4344、2.3794 | 1/12 | independent 0.9931 |

```mermaid
flowchart LR
    A["同进程 ABBA"] --> C["两对全程 token 和抽检"]
    C --> F["15 维逐项检查 0.95"]
    F --> G["11 项加权几何平均"]
    F -->|"任一越线"| X["拒绝候选"]
    C -->|"不一致"| X
```

#### 适用场景与边界

11 项按 $R=\exp(\sum_j w_j\log r_j)$ 合成。带容差的帕累托护栏允许单项至多回退 5%，四项只参与拒绝。**S09 1.9857×，15/15 PASS**，最小项是 0.9931×，两对逐 token 一致。S04 的 10 req/s 到达率限制达标吞吐，应另看延迟分布。S01、S02 专项相对 eager 的 1.4939×、3.5929× 不能混入。见[计分口径与最终复核](../06-benchmarks/04-serving-s01-s13.md)。

#### 框架中的使用方式

先固定服务端 `--max-num-seqs 64` 和到达轨迹，从 `curl -fsS http://127.0.0.1:8000/metrics` 采累计量的窗口差，另用客户端逐请求记录还原分位数。

> **官方参考文档**：[在线指标](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/ms_service_metric.md) · [生产指标](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/production_metrics.mdx) · [昇腾压测](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/evaluation/performance_testing.mdx)

[下一章](02-graph-prefix-speculative.md)追踪图、前缀与投机候选各自的有效边界。
