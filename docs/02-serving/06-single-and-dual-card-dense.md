# 2.6 单卡 8B 与双卡 14B Dense 实战

承接 [2.5 vLLM-Ascend 与 SGLang 架构对照](05-vllm-ascend-and-sglang-arch.md)，本章结合真实 SGLang 0.5.12（S07）与 vLLM-Ascend 0.30.0（S08）单卡 8B 饱和实测、S10 双卡 14B DP2 vs TP2 分析及多卡 Dense 切分轴展开。

## 单卡 8B 饱和对照

### S07 SGLang 饱和对照

#### 解决什么问题

S07、S08 的三档分别是并发 32 的 2048 输入 / 64 输出，共 448 条，并发 64 的 512 / 256，共 640 条，以及并发 64 的 128 / 512，共 512 条。8B 权重约 15.26 GiB，按 144 KiB/位置，第一档即使 32 条都占足 2112 个位置，逻辑 KV 也只有 9.28 GiB。若设备报告占用远高于这个数，先查看预分配池、页对齐和图工作区。

#### 原理与机制

[报告 B](../06-benchmarks/04-serving-s01-s13.md) 使用真实框架和全深度、完整词表的合成权重。四轮按 A1、B1、B2、A2 排列，每档取两对 B/A 的几何均值，三档等权。下表速率为输出 tok/s。四轮逐请求全序列一致，S07 预热 logprob 与 S08 每请求平均生成 logprob 的最大绝差均为 0，门槛为 0.02。两者没有比较全词表。

| 框架和负载 | A1 | B1 | B2 | A2 | 档位倍率 |
|---|---:|---:|---:|---:|---:|
| S07 Prefill | 272.9403 | 344.9649 | 344.4859 | 267.9688 | 1.2747× |
| S07 Balanced | 1066.7355 | 1977.4809 | 1969.5339 | 1091.3704 | 1.8290× |
| S07 Decode | 1207.6920 | 2731.5642 | 2716.6612 | 1238.2885 | 2.2276× |
| S08 Prefill | 223.1724 | 368.4557 | 368.2219 | 222.4122 | 1.6533× |
| S08 Balanced | 703.9233 | 1989.3579 | 1978.1297 | 701.9332 | 2.8221× |
| S08 Decode | 749.4879 | 2599.5987 | 2601.6620 | 756.5455 | 3.4537× |

```mermaid
flowchart TB
    Q["固定长度与波次"] --> S["S07 两边 FIA 和 8192"]
    Q --> V["S08 两边关闭前缀缓存"]
    S --> SA["A 关闭图与重叠"]
    S --> SB["B 图与重叠"]
    V --> VA["A eager 与 4096"]
    V --> VB["B 仅解码全图与 8192"]
```

#### 适用场景与边界

**S07，SGLang 0.5.12，1.7317× PASS。** 原始滚动提交 1.7977× 未过，Decode 两次 A 仅 9/512 条完整一致。第二轮统一 FIA、8192 和整批提交，正式输出通过，异步预热最大 logprob 差约 0.0314，仍失败。最后让预热与正式波次对齐，核对前三个输出的 logprob。A 设 `disable_cuda_graph=True, disable_overlap_schedule=True`，B 同时改为 False，桶为 1/2/4/8/16/32/64，页长 128。每波全部结束再发下一波，不能据此推算滚动在线收益。

#### 框架中的使用方式

当前快照将图开关分为两阶段，历史实验的 Python 字段不直接当作命令行选项。SGLang 对照轮向 `python -m sglang.launch_server` 附加 `--disable-prefill-cuda-graph --disable-decode-cuda-graph --disable-overlap-schedule`，再逐个撤销。原报告的联合收益不可拆成两个单项收益。

> **官方参考文档**：[Qwen3-8B昇腾部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8b.mdx) · [Qwen3_Dense](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen3-Dense.md) · [解码图](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md) · [基准工具](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx) · [分阶段图参数](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/fields/exec_.py)

### S08 vLLM 解码整图

#### 解决什么问题

vLLM-Ascend 的 8B 饱和流量下，要区分一次能送多少行与每步发射耗时。

#### 原理与机制

```mermaid
flowchart LR
    Q["同一 8B 饱和请求流"] --> A["A 预算 4096"]
    Q --> B["B 预算 8192"]
    subgraph E["逐算子下发"]
        A --> H["主机逐次提交"]
    end
    subgraph G["仅均匀 Decode 整图"]
        B --> S{"命中七个桶之一？"}
        S -->|是| R["重放并查日志"]
        S -->|否| F["回退路径"]
    end
    H & R & F --> C["合计 2.5258 倍，含预算变化"]
```

**S08，vLLM-Ascend 0.30.0，2.5258× PASS。** 使用 `LLM.generate`、dummy loader、seed 9102、`logprobs=1`。A 设 `enforce_eager=True, max_num_batched_tokens=4096`。B 用 8192 及 `FULL_DECODE_ONLY`，同七个桶，日志确认回放。A1 之后因设备冲突停止，在同卡续跑 B1/B2/A2，父进程新增 BF16 自检上下文，配对连续性减弱。没有启用 Breakable。

#### 适用场景与边界

B1 的 Decode 分别为 2731.56 与 2599.60 tok/s，两个相对倍率的大小次序恰好相反。S08 基线更慢且改了预算，S07 同时改重叠。要做框架横比需固定权重、采样输出、引擎边界、图桶、预热和调度流，再比较同口径绝对值。

#### 框架中的使用方式

vLLM-Ascend 先保留 `--max-num-batched-tokens 4096 --enforce-eager`，再单测 8192 预算，最后用 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` 替换 eager 并核对捕获桶。

> **官方参考文档**：[Qwen3-8B昇腾部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8b.mdx) · [Qwen3_Dense](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen3-Dense.md) · [解码图](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md) · [基准工具](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx) · [分阶段图参数](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/fields/exec_.py)

## S10 双卡容量与通信

### 14B 双副本准入

#### 解决什么问题

两卡 DP2 仍要在每张 64 GiB 卡上容纳完整 14B 权重。

#### 原理与机制

DP2 的两张卡各装完整权重，空闲页不能互借。TP2 切分同一份模型，代价是每层需要组内交换。先用最长请求验证单卡能否独立服务，再比较两种布局。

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

14B 是 40 层、隐藏宽度 5120、40 个 Q 头、8 个 KV 头、头维 128，BF16 权重约 27.508 GiB。总并发 32 分给两个副本，每卡 16 条。长输入档每条按 2048 加 64 预留，逻辑 KV 为 $16\times2112\times160$ KiB，即 5.15625 GiB。按 128 个位置一页，则每条 17 页，每卡 272 页，共 5.3125 GiB。加 3.9 GiB 示例工作区仍低于 60 GiB。单卡容纳使 DP2 成为候选，实际仍要测预填充峰值。

```mermaid
flowchart LR
    Q["全局并发 32"] --> A["副本 0 的 16 条"]
    Q --> B["副本 1 的 16 条"]
    A --> X["272 页和完整权重"]
    B --> Y["另一个独立页池和权重"]
```

#### 适用场景与边界

按最忙副本的历史长度预算。若一份模型加单条最长请求已经装不下，独立复制无法缓解。

#### 框架中的使用方式

按实测语义分别启动两个 `--tp-size 1 --max-running-requests 16` 实例，隔离可见设备、端口与缓存。TP 对照为单实例 `--tp-size 2 --max-running-requests 32`。S10 的两个独立引擎由脚本路由，和框架内 DP Attention 的同步方式不同。

> **官方参考文档**：[副本路由](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dp_dpa_router_guide.mdx) · [设备映射](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/device_selection.md) · [DP与注意力DP](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dp_dpa_router_guide.mdx) · [实例参数](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/server_arguments.mdx)

### TP2 归约通信税

#### 解决什么问题

TP2 将部分读权重成本减半，同时引入每轮约 80 次归约。

#### 原理与机制

在常见列切、行切配对下，注意力输出和 MLP 输出每层各一次 AllReduce。全批每步 $2L=80$ 次，**不能再乘 32 条请求**。每次 BF16 消息大小为

$$
A=32\times5120\times2=327680\ {\rm B}=320\ {\rm KiB}.
$$

双卡 ring 每卡发送量等于完整消息大小，每轮发 25 MiB，接收另计。若小包固定项假设为 25–45 μs，仅启动就需 2.0–3.6 ms。再假设有效注入带宽为 40 GB/s，传输项为 $80A/(40\times10^9)=0.65536$ ms。全部串行约 2.66–4.26 ms。这里的启动与带宽都是示例，v4.5 微基准最小档是 4 MiB，无法直接验证 320 KiB 的延迟。若已有同尺寸 AR 的实测耗时，就不能再加传输项。

双卡 TP 也减少每卡权重读取。若忽略复制和缓存，一轮完整读 14B 权重约 29.54 GB，按 1.2 TB/s 需 24.61 ms，理想均分后只需 12.31 ms。上面的通信估算不足以单独抵消这项差距。应实测分片矩阵效率、排队、图回放和实际可见通信。

```mermaid
flowchart LR
    Q["QKV 按列切"] --> A["各卡本地头"]
    A --> O["输出投影按行切"]
    O --> R["归约 320 KiB"]
    R --> G["GateUp 按列切"]
    G --> D["Down 按行切"]
    D --> T["再归约 320 KiB"]
```

#### 适用场景与边界

归约暴露时间取决于真实消息大小和与计算的重叠，小包优先看启动延迟。

#### 框架中的使用方式

以 `--tensor-parallel-size 2` 建基线，检查每卡 20 个 Q 头与 4 个 KV 头。若改用 ReduceScatter 加 AllGather、通信融合或序列并行，必须按实际轨迹重算同步次数。

> **官方参考文档**：[通信边界](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [集合通信剖析](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx)

### DP2 与 TP2 吞吐

#### 解决什么问题

同样是两张卡，若两边各给相同的单卡并发，就改变了总流量。

#### 原理与机制

令 $t_1(b)$ 为单副本处理 $b$ 条请求的步时，$t_2(B)$ 为 TP2 处理全批的步时，单位秒。稳定且均衡的纯解码中

$$
R_{\rm DP2}=2\frac{B/2}{t_1(B/2)},\quad
R_{\rm TP2}=\frac B{t_2(B)},\quad
\frac{R_{\rm DP2}}{R_{\rm TP2}}=\frac{t_2(B)}{t_1(B/2)}.
$$

两副本合计仍只产生 $B$ 个 token。若两边不均衡，用 $\sum_i b_i/t_i$ 估计独立稳态速率。对有限请求集则用总完成数除以完整墙钟时间。交替到达的长输入和长输出若按奇偶轮询，会被分到两个不同副本。可以成对路由，或按剩余提示、解码负载和前缀位置估计最早完成的副本。

1P1D 分离还需转交 KV。一个 2048 位置提示要传 320 MiB，假设 40 GB/s 有效带宽，单次约 8.39 ms，未计打包、同步和排队。双卡下要看两阶段能否稳定重叠，不能只比较各自的峰值。

```mermaid
flowchart LR
    Q["长短交错输入"] --> A["第 0 和 1 条给副本 0"]
    Q --> B["第 2 和 3 条给副本 1"]
    A --> T["取最早开始到最晚结束"]
    B --> T
```

#### 适用场景与边界

Mixed 的零基请求号用 `rank = (j // 2) % 2`。如果两副本各完成 128 条，同时起跑，分别在 90 和 110 秒结束，整批只有 $256/110=2.327$ req/s。

#### 框架中的使用方式

固定 32 路，用两个 SGLang `--tp-size 1 --max-running-requests 16` 实例和一个 `--tp-size 2 --max-running-requests 32` 实例对照。

> **官方参考文档**：[路由与负载](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dp_dpa_router_guide.mdx) · [分离部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)

### S10 双卡首差复盘

#### 解决什么问题

S10 的每档有 256 条请求，mixed 交替 2048/64 和 128/512，balanced 为 512/256。下面按原始回执列出 req/s。

#### 原理与机制

| 档位 | A1 | B1 | B2 | A2 | B/A | 最低 token 一致率 |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 0.9162 | 2.4209 | 2.7208 | 1.1156 | 2.5386× | 14.39480% |
| balanced | 1.5235 | 3.5822 | 3.7889 | 1.5521 | 2.3958× | 13.99841% |

原始几何倍率为 $\sqrt{2.5386\times2.3958}\approx2.4662$。两档数值最大绝差分别为 0.466780 与 0.062773，**均未通过，审计没有给出有效倍率**。A 使用 TP2，B 使用双 TP1 副本。`sgbench.py` 同时改变图回放、调度重叠和预填充预算，mixed 按相邻请求对分派。把 2.4662× 全部解释为省掉 80 次 AR 没有实验依据。要隔离拓扑影响，固定分块、图模式、输入顺序和总并发，先让输出通过，再测同尺寸 AR 与每轮暴露时间。

```mermaid
flowchart TB
    A["同请求回放"] --> T["A 为 TP2、4096、eager"]
    A --> D["B 为独立副本、8192、图和重叠"]
    T --> C["逐条查首个分歧位置"]
    D --> C
    C --> F["冻结同前缀，逐层对照"]
```

#### 适用场景与边界

A1/B1 首 token 匹配为 93.36% 与 92.97%，首个分歧位置中位数为第 13 与第 11 项，整条仅 2/256、0/256。B1/B2 两档都完整一致，Balanced 的 A1/A2 自身也只有 254/256。**S10 一致性 FAIL**。优先固定相同前缀和采样，比较 TP 切片拼接、归约前后残差与词表候选，再单独切图和分块。BF16 次序差是待验证假设。见[双副本脚本](../06-benchmarks/04-serving-s01-s13.md)。

#### 框架中的使用方式

在 SGLang 两种拓扑上同时启用 `--enable-deterministic-inference` 做新诊断轮，固定输入 ID。保留原实验失败结论。

> **官方参考文档**：[确定性推理](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/deterministic_inference.mdx) · [分层比较](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/msprobe_debugging_guide.mdx)

## 多卡并行切分轴

### 序列并行与通信融合

#### 解决什么问题

S10 的 80 次归约来自常规 TP 的计算图。调优时先写清当前复制的是激活、历史还是权重。三者占用的生命周期分别是一层、一条请求和整个服务实例。

#### 原理与机制

Sequence Parallel 沿 token 行切分。让归约结果直接留在本地行分片上，等到下一处确实需要全量输入时再聚合，可减少中间激活驻留。

```mermaid
flowchart LR
    R["检查每卡重复内容"] --> S["当层 2048 行激活用 SP"]
    R --> C["16K 请求历史看 CP"]
    R --> P["40 层权重看 PP"]
    R --> T["MoE 复制组件看细粒度 TP"]
```

```mermaid
flowchart TB
    X["TP 行切局部结果"] --> R["ReduceScatter 按行分发"]
    R --> S["本地归一化或送入专家"]
    S --> G["需要完整输入时 AllGather"]
    D["同一 DP 组的复制词表"] --> T["沿 DP 轴再分权重"]
    T --> E["跨组交换输入或候选"]
```

#### 适用场景与边界

投影前若必须先恢复完整行数，要把重聚合计回成本。

#### 框架中的使用方式

SP 把整批行数分摊到 TP rank，减少通信边界附近的重复状态。以 2048 行、宽 5120、BF16 计算，一份激活 20 MiB，TP2 行均分后每卡 10 MiB。重新聚合的通信和填充仍要计入。MoE 的 SP 避免将各 TP rank 上的相同 token 重复送入专家。vLLM 对相应路径用 `--tensor-parallel-size 2 --additional-config '{"enable_flashcomm1":true}'`，MoE 再配所需 EP。Dense SP 有特定模型族和平台限制，不能据此假定 S10 的 Qwen3-14B 使用过该路径。

> **官方参考文档**：[序列并行](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [上下文并行](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md) · [流水线并行](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/pipeline_parallel.md) · [FlashComm与SP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [Ring_SP评估](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/ring_sp_performance.mdx)

### 细粒度张量并行

#### 解决什么问题

MoE 词表层在 DP 副本重复，单份 BF16 表就有数百 MiB。

#### 原理与机制

```mermaid
flowchart LR
    W["词表 593.5 MiB"] --> T["TP2 每卡 296.75 MiB"]
    subgraph D["沿 DP 轴再分同一 TP 分片"]
        T --> A["甲持有 148.375 MiB"]
        T --> B["乙持有 148.375 MiB"]
    end
    A -->|有效行| C["定容交换"]
    B -->|空批也参加| C
    C --> O["归还结果"]
```

Fine-grained TP 针对 **MoE 模型** 内部的稠密组件。Embedding 和 LM head 可跨 DP 轴进一步切分。按 30B-A3B 词表 151936、宽 2048 估算，一份 BF16 表是 593.5 MiB，标准 TP2 以后每卡 296.75 MiB，再沿 DP2 对半得 148.375 MiB。固定容量交换需要所有 rank 到场，包括没有有效行的 rank。

#### 适用场景与边界

`oproj_tensor_parallel_size` 与 `mlp_tensor_parallel_size` 要求标准 TP 与 PCP 均为 1，在分离 D 端开启重算调度，连接器链包含 `PreemptOffloadConnector`，并使用图分派。若有 32 路、每请求 3 个草稿且预算足够，最大解码步为 128 行，最大捕获桶只有 64 时，这两项可能在启动时被自动禁用。MLP 需要各 rank 实际行数对齐，o_proj 用容量填充。不能把这两个字段追加到上面的 TP2 命令。另有 `qkv_iproj_tensor_parallel_size` 用于指定 KDA 模型，需同时整除 DP 大小和 KDA 头数。独立 Dense 副本也没有该特性需要的跨 DP 组。

#### 框架中的使用方式

```bash
--tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel \
  --additional-config '{"finegrained_tp_config":{"embedding_tensor_parallel_size":2,"lmhead_tensor_parallel_size":2}}'
```

> **官方参考文档**：[分组件切分](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/Fine_grained_TP.md) · [FlashComm与SP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [Ring_SP评估](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/ring_sp_performance.mdx)

### 上下文并行预填充

#### 解决什么问题

16K 因果提示按行对半切，后一半工作量接近前一半三倍。

#### 原理与机制

PCP 需要平衡每个查询能看到的键数。按首尾配对分配查询段，让可见历史短的段补偿可见历史长的段。

```mermaid
flowchart LR
    P["提示切成 4 段"] --> A["rank 0 取首尾段"]
    P --> B["rank 1 取中间两段"]
    A --> Q["汇集所需 KV 并还原顺序"]
    B --> Q
    Q --> H["解码时按历史位置分片"]
    H --> M["按分片最大值合并分母和输出"]
```

#### 适用场景与边界

重新排列必须保留请求内原位置，跨请求不能共享可见范围。

#### 框架中的使用方式

16K 因果提示连续均分，前半段平均只能看约 4096 个键，后半段约 12288，查询等长仍有近 3 倍工作差。按 SGLang 的 Zigzag 思路，分为 4 个 4096 块，首尾配对和中间配对各有 8192 行，两组可见键总数相同。跨请求重置分段，记录原位置，最后恢复顺序。vLLM 可在支持的组合上从 `--tensor-parallel-size 1 --prefill-context-parallel-size 2 --enforce-eager` 起测，额外 PCP rank 计入设备预算。

> **官方参考文档**：[兼容矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md) · [上下文切分设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/context_parallel.md) · [Zigzag](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/prefill_cp.mdx) · [历史分片](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dcp.mdx)

### 解码历史分片

#### 解决什么问题

每个 rank 重读 18 MiB 历史时，单纯增加 TP 可能没有减小这部分流量。

#### 原理与机制

```mermaid
flowchart LR
    Q["同一查询"] --> A["卡甲 9 MiB"]
    Q --> B["卡乙 9 MiB"]
    subgraph L["18 MiB 历史分片计算"]
        A --> X["m=0，l=1，u=2"]
        B --> Y["m=ln 3，l=1，u=6"]
    end
    X & Y --> M["全局最大值 ln 3"]
    M --> S["权重 1 比 3"]
    S --> O["(2 + 3 × 6) / 4 = 5"]
```

DCP 对每个查询分别算历史分片。若局部最大值、指数和与未归一化输出为 $m_i,l_i,u_i$，令 $m=\max_i m_i$，全局输出为

$$
o=\frac{\sum_i e^{m_i-m}u_i}{\sum_i e^{m_i-m}l_i}.
$$

#### 适用场景与边界

合并前需要局部最大值与归一化分母，空分片要避免产生无效数。

#### 框架中的使用方式

两个等长分片若 $m_1=0,m_2=\ln 3$、$l_1=l_2=1$，局部输出 2 与 6 合并为 5，直接平均会得到 4。空分片贡献零。MLA 的 18 MiB/层若按历史二分，各卡约 9 MiB，须加查询交换和归并。vLLM `--decode-context-parallel-size 2` 按拓扑复用已有组，当前指南保留 MLA/SFA，已移除 GQA DCP。SGLang 的 `--dcp-size` 另查模型和后端，通用 GPU 示例不足以证明 A2 可用。

> **官方参考文档**：[兼容矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md) · [上下文切分设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/context_parallel.md) · [Zigzag](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/prefill_cp.mdx) · [历史分片](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dcp.mdx)

### 流水线阶段边界

#### 解决什么问题

权重单卡放不下，又不希望每层都跨卡做 TP 归约。

#### 原理与机制

PP 按层分级。微批一离开第一级，微批二即可进入。末级返回采样结果之前，同一条请求的下一项仍不能进入首级。

```mermaid
sequenceDiagram
    participant A as 前 20 层
    participant B as 后 20 层
    A->>B: 微批一的残差和隐藏态
    par 处理下一批
        A->>A: 微批二前半
    and 完成上一批
        B->>B: 微批一后半与采样
    end
    B-->>A: 微批一下一项
    A->>B: 微批二交接
```

#### 适用场景与边界

Pipeline Parallel 适合能填满各段的多微批流量。单流要承担完整的跨段往返。

#### 框架中的使用方式

40 层教学切分取两段各 20 层，`--tensor-parallel-size 1 --pipeline-parallel-size 2`，SGLang 对照入口为 `--tp 1 --pp-size 2`。32 行、宽 5120 的 BF16 隐藏态一份为 320 KiB，另传同形残差则为 640 KiB。两段等时且有 8 个独立微批，忽略传输时理想利用率 $8/(8+2-1)=88.9\%$。单条请求必须等末段采样后才能生成下一项，无法用未来位置填空。按实测层时和边缘词表负载重新分段。vLLM 指南另列 PP 与 KVPP 联用的间歇性输出差异，联合配置必须重过一致性门禁。

> **官方参考文档**：[vLLM流水线](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/pipeline_parallel.md) · [SGLang流水线](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pipeline_parallelism.mdx) · [阶段内缓存分布](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kvpp.md)
