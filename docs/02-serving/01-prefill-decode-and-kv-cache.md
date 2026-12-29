# 2.1 Prefill/Decode 物理与整页 KV 池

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

```mermaid
flowchart LR
    W["同一份 GateUp 权重"] --> A["32 行共用"]
    W --> B["64 行共用"]
    subgraph G["线性层强度，单位 FLOP/B"]
        A --> C["31.77"]
        B --> D["63.1"]
        C & D --> E["均低于标称交点 200"]
    end
    subgraph H["各请求历史等长"]
        A --> K["读 32 份 KV"]
        B --> L["读 64 份 KV"]
    end
```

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

```mermaid
flowchart LR
    S["页长 128，已写 127 项"] --> A["追加 1 项"]
    S --> B["验证 4 项"]
    subgraph P["原页只剩槽 127"]
        A --> C["写第 128 项，页满"]
        B --> D["第 128 项填满尾槽"]
    end
    C --> F["新增 0 页"]
    D --> E["第 129 至 131 项"] --> G["新页槽 0 至 2"]
```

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
