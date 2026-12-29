# 1.4 数据并行、FSDP2、TP 与 MC2

[上一章](01-fundamentals-and-memory.md)算出 Qwen3-8B 的混合精度状态约占 122.05 GiB。两卡平分已经逼近每卡预算，四卡则有多种切法。按层切要等流水，按矩阵切要在层内通信，按样本切可以推迟同步，但要容纳整份权重。以下始终区分三个量，即逻辑张量大小、每卡单向发送量和真正延长步时的通信时间。

## 1. 技术点全景关系与组合决策

先写出每个进程组的 rank，再为每段数据指定发起通信的模块。图中的互斥边标明作用域。稠密 TP 的融合选项、专家交换和流水调度各有自己的校验条件。

```mermaid
flowchart TB
    W["设备网格 · DP / TP / CP / PP"] --> D["显存 · ZeRO 与 FSDP2"]
    W --> T["计算 · TP 与 SP"]
    W --> C["长序列 · Ring / Ulysses / KV 聚合"]
    W --> P["流水 · 1F1B 与虚拟级"]
    W --> E["专家 · EP 分组和路由"]
    D -->|synergy| B["梯度桶与计算流复用"]
    M["TP MC2 通算融合"] -->|requires| T
    E --> MM["MoE MC2 专家交换"]
    MM ---|excludes| O["moe_overlap 独立交换重叠"]
    P --> V["DualPipeV"]
    V -->|requires| PP["PP 大于 1"]
    V ---|excludes| CP["CP 大于 1 或 VPP"]
    E --> A["DeepEP 或 MoonEP"]
    E --> F["HMC MegaMoE"]
    F ---|excludes| X["同一分支独立 AllToAll"]
    B --> H["通信 · HCCL 算法、展开模式与缓冲"]
    A --> N["网络 · 共享上行与拥塞"]
    H --> N
    C --> H
    T --> H
```

**依赖、协同与互斥矩阵**

| 技术点 | 依赖条件 | 协同项 | 互斥或冲突边界 |
|---|---|---|---|
| 分片与异步桶 | 同组梯度次序一致 | AG 预取、RS 重叠 | 在途输入不能提前复用 |
| TP MC2 | MindSpeed TP 大于 1 且 SP 开启 | AG 与 GEMM、GEMM 与 RS | 基础仓排除 MoE、CoC，本地候选另排除 DualPipeV |
| MoE MC2 | alltoall 要求 ETP1 且不丢 token | 共享专家重叠 | TP MC2、moe_overlap、TP 扩展 EP |
| 上下文并行 | 头数与长度约束 | Hybrid 在组内转置、组间环传 | 单个注意力层只选一套 CP 调度 |
| DualPipeV | PP 大于 1、解绑定、足够微批 | 冷却期分离 dW | CP 大于 1、VPP、异步梯度归约 |
| 专家分发 | 每层一个交换持有者 | 负载统计、独立 EP 组 | HMC 不叠加独立分发，DeepEP 与 MoonEP 择一 |
| HCCL | 核对机型、拓扑与原语 | 分桶、网络分层与日志异步 | 同一调用不能同时指定 AIV 和 CCU_SCHED |

**按瓶颈选择组合**

| 瓶颈症状 | 先做什么 | 再叠加什么 | 验收依据 |
|---|---|---|---|
| 第二步才 OOM | 核对 Adam 常驻量和完整桶 | 懒分配、限制在途 RS，再评估分片 | 最大 rank 的分配与预留 |
| TP 通信裸露 | 先量 SP 的 AG 和 RS | 在支持的稠密模型上试 MC2 | 联合时长与单跑之差 |
| 32K 注意力放不下 | GQA8 先比较 CP4 转置与环传 | 层仍过多再加普通 PP，MoE 复算 EP 组 | KV 峰值、最慢级和总卡数 |
| 流水级空闲 | 区分负载偏斜和填排气泡 | 前者重切层，后者试 VPP 或 DualPipeV | 固定全局批量后的气泡占比 |
| 专家交换拖尾 | 统计最忙目的卡行数 | 热点稳定再比较迁移、复制或融合 | 计入搬权重与归还梯度 |
| 多机同步变慢 | 先排除迟到 rank | 测分层算法和并发通道 | 共享上行及最后完成时间 |

## 2. 设备网格与数据并行

### 设备网格与样本归属

#### 解决什么问题

把 EP 和 SP 当成新增物理维度会高估卡数，也会算错全局批量。

#### 原理与机制

```mermaid
flowchart LR
    S["8 卡中的 Rank 0 · 同时属于多个通信组"] --> T["稠密层 TP · Rank 0、1"]
    S --> D["稠密层 DP · Rank 0、2、4、6"]
    S --> E["专家层 EP · Rank 0、1、2、3"]
    S --> G["专家层 EDP · Rank 0、4"]
    T --> A["同一样本，协作计算不同通道"]
    D --> B["不同样本，同步同一权重片的梯度"]
    E --> C["按路由结果交换 token"]
    G --> H["同步同名专家的梯度"]
```

设数据并行度 $D=D_{\rm rep}D_{\rm shard}$，张量、上下文和流水并行度分别为 $T,C,P$。稠密主干使用 $W=DTCP$ 张卡。专家层可以重排同一批 rank。若上下文维已经并入专家数据并行域，则 $W=P D_{\rm exp} E T_{\rm exp}$，其中 $E$ 是专家并行度，$T_{\rm exp}$ 是专家内部张量并行度。若保留独立的上下文维，需另乘 $C$ 并相应缩小 $D_{\rm exp}$。

```mermaid
flowchart TB
    A["8 张卡"] --> B["稠密层 DP4 TP2"]
    A --> C["专家层 EDP2 EP4 ETP1"]
    B --> D["同一样本由两卡协作"]
    C --> E["四卡交换路由结果"]
```

例如 rank 0 到 7 按相邻两卡组成 TP 组，偶数卡与奇数卡各组成一个 DP 组。专家层可改为前四卡和后四卡各自分发 token，对应位置的两张卡同步相同专家的梯度。这里 EP 没有把卡数再乘四。SP 复用 TP 组，也不增加设备数。

#### 适用场景与边界

| 切分 | 同步对象 | 主要通信 | 放置时先看什么 |
|---|---|---|---|
| DP | 梯度与更新后参数 | AR 或 RS、AG | 梯度就绪时刻 |
| TP / SP | 层内部分和与激活 | AR 或 AG、RS | 小消息延迟和机内 HCCS |
| CP | 上下文块 | 邻居交换或 AllToAll | KV 头数与序列长度 |
| PP | 相邻阶段 | 激活和输入梯度 P2P | 每级时间和边界字节 |
| EP / ETP | 专家输入、输出与局部矩阵 | AllToAllV 和层内归约 | 最大接收量和跨域比例 |

#### 框架中的使用方式

```python
tp = [[i, i+1] for i in range(0, 8, 2)]
dp = [list(group) for group in zip(*tp)]
ep = [list(range(4)), list(range(4, 8))]
edp = [list(group) for group in zip(*ep)]
assert dp[0] == [0, 2, 4, 6] and edp[0] == [0, 4]
```

例如 MindSpeed-LLM 八卡稠密主干设置 `--tensor-model-parallel-size 2 --pipeline-model-parallel-size 1`，保持 CP1。这里的专家重排仅在组成员与示例一致时成立。

> **官方参考文档**：[数据并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/data-parallel.md) · [TP 扩展 EP](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-tp-extend-ep.md) · [稀疏网格](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/ep_process_group.md) · [张量并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/tensor-parallel.md) · [流水并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-parallel.md)

### ZeRO 状态分片

#### 解决什么问题

DDP 复制全部训练状态，8B 的 122.05 GiB 无法直接放入单张 910B2。

#### 原理与机制

```mermaid
flowchart TB
    S["DP4 · 以每个逻辑参数折算单卡常驻量"] --> A["DDP · 权重 2 B、梯度 2 B、优化器 12 B"]
    A -->|仅优化器除以 4| B["ZeRO-1 · 2 + 2 + 3 = 7 B"]
    B -->|梯度也除以 4| C["ZeRO-2 · 2 + 0.5 + 3 = 5.5 B"]
    C -->|权重也除以 4| D["ZeRO-3 · 0.5 + 0.5 + 3 = 4 B"]
    D -.->|按需 AG| E["计算时临时还原的权重另计"]
```

令 $\Psi$ 为进入 DP 切分前本 rank 对应的逻辑参数数目，沿用每参数 BF16 权重 2 B、梯度 2 B 和 FP32 状态 12 B 的假设。下表忽略临时完整参数、对齐和预取。令 $q=(D-1)/D$，用 ring 每卡发送量比较一次更新，假定梯度只同步一次。

| 方案 | 每卡状态字节除以 $\Psi$ | 示例通信路径 | 发送字节除以 $\Psi$ |
|---|---:|---|---:|
| DDP | 16 | 一次梯度 AllReduce | $4q$ |
| ZeRO-1 | $4+12/D$ | 分片归约后更新，再聚合参数 | $4q$ |
| ZeRO-2 | $2+14/D$ | 梯度 ReduceScatter，参数 AllGather | $4q$ |
| ZeRO-3 / 全分片 | $16/D$ | 前反向各聚合一次，梯度分散归约 | $6q$ |

ZeRO-1 若先做完整 AR 再聚合更新后的参数，发送量变为 $6q\Psi$。全分片若前向后保留完整参数，可省一次 AG，但要延长该层存活期。多微批累积时，按每个微批实际执行的 AG、RS 次数重新相加。禁用同步可能暂存完整梯度。

```mermaid
flowchart TB
    X["DP4 每卡处理不同样本"] --> A["DDP 梯度全归约，四卡都更新"]
    X --> B["ZeRO-1 分摊主权重和两个矩"]
    B --> C["ZeRO-2 反向只留下本卡梯度片"]
    C --> D["ZeRO-3 连 BF16 权重也按需聚合"]
    D --> E["前向解分片，计算，重分片"]
    E --> F["反向再聚合，梯度 RS 后更新本片"]
```

#### 适用场景与边界

同一个 8B 模型按前章的 122.05 GiB 总状态计算，DP4 的四个静态预算依次约为 122.05、53.40、41.96、30.51 GiB。ZeRO-1 可把优化器工作分到四卡，但在完整梯度释放前仍可能触顶。检查梯度钩子是否及时丢弃远端片，才能判断该套用哪一行预算。

#### 框架中的使用方式

MindSpeed 先用 `--use-distributed-optimizer` 分片更新，再按实际梯度生存期选表中对应行。加 `--overlap-grad-reduce --overlap-param-gather` 时检查跨步是否同时保留完整梯度与权重。

> **官方参考文档**：[分片更新](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md) · [异步归约](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp.md) · [参数聚合](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp-param-gather.md)

### LayerZeRO 分层分片

#### 解决什么问题

跨节点大组能分摊更多优化器状态，但每个微批都在大组重建权重会占用跨机带宽。

#### 原理与机制

```mermaid
flowchart TB
    A["Rank 0–3 各存四分之一"] --> B["机内 AG 还原本层"]
    C["Rank 4–7 各存四分之一"] --> D["机内 AG 还原本层"]
    B --> E["微批 A 算完释放完整参数"]
    D --> F["微批 B 算完释放完整参数"]
    E --> G["更新前在八卡 DP 域同步梯度"]
    F --> G
    G --> H["Rank 0–7 各更新八分之一"]
    H --> I["跨组同步新权重，恢复两组四分片"]
```

MindSpeed 的 LayerZeRO 还允许全 DP 域按 ZeRO-1 分配优化器，同时在更小的子组按 ZeRO-3 重建当前微批参数。例如 8 卡可把更新分给 8 卡，每 4 卡一组重建。先检查微批结束时是否销毁完整参数，再确认更新前的梯度同步和更新后的参数同步都跨越了正确的域。这种两层切分与 HSDP 的副本同步边界不同。

#### 适用场景与边界

适合机内互连快、更新域跨机的布局。未纳入包装的可训练参数仍须单独同步。

#### 框架中的使用方式

启动时传 `--layerzero --layerzero-config config.yml`。上述八卡例在 YAML 设 `zero3_size: 4`，并按实际模型填写 `transformer_layers`。

> **官方参考文档**：[异步 DDP](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp.md) · [参数聚合](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp-param-gather.md) · [优化器分片](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md) · [FSDP2](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/fsdp2.md) · [分层 ZeRO](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/LayerZeRO.md)

### FSDP2 参数分片

#### 解决什么问题

按整个模型聚合时，分片存储仍可能在一次前向中还原所有权重。

#### 原理与机制

```mermaid
sequenceDiagram
    participant R as Rank 0 计算流
    participant G as 四卡通信组
    participant P as Rank 1–3
    R->>G: 提供本层 W0 共 64 MiB
    P->>G: 分别提供 W1、W2、W3
    G-->>R: AG 后本层 256 MiB
    G-->>P: 每卡也取得完整本层
    par 前向
        R->>R: 用本卡样本计算，随后重分片
    and 预取
        G->>G: 下一层 AG 可再占 256 MiB
    end
    Note over R,P: 反向前四卡重新聚合本层并计算梯度
    R->>G: 提交本卡完整梯度贡献
    P->>G: 提交其余三卡的贡献
    G-->>R: FP32 ReduceScatter 留下 dW0
    G-->>P: 分别留下 dW1、dW2、dW3
```

FSDP1 常将参数平铺为 FlatParameter。FSDP2 用逐参数 DTensor 表示分片，通信仍可按模块分组。把整个模型包成一组容易在前向临时还原全量权重，按层包裹则便于预取和释放。

#### 适用场景与边界

一组完整权重为 256 MiB 时，每卡持有 64 MiB 分片，前向 AG 还需容纳完整输出。预取下一组可以让两份 256 MiB 同时存活。下方配置中，FP32 归约输入的字节数是等元素 BF16 的两倍，应修正前表 RS 一项。包裹过细又会增加启动数。

#### 框架中的使用方式

MindSpeed 的集成路径按文档使用 `--use-torch-fsdp2 --fsdp2-config-path ./fsdp2_config.yaml --ckpt-format torch_dist`。示例要求 `--untie-embeddings-and-output-weights`，启动前执行 `export CUDA_DEVICE_MAX_CONNECTIONS=2`，关闭 `--use-distributed-optimizer` 及相关配置。绑定词表的模型须先检查支持性，直接解绑定会改变参数语义。下面只列 YAML 中的通信字段，实际按模块全名指定 `sub_modules_to_wrap`。若需重算，在此配置 `recompute_modules`，避免叠加 Megatron 重算参数。

```yaml
sharding_size: 4
reshard_after_forward: true
param_dtype: bf16
reduce_dtype: fp32
num_to_forward_prefetch: 1
```

> **官方参考文档**：[FSDP2](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/fsdp2.md) · [FSDP2 调优](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tuning/fsdp2_backend_performance_optimization.md)

### HSDP 混合分片

#### 解决什么问题

全局分片会让每层的参数聚合都跨机。若机内带宽远高于跨机带宽，每次聚合的最后一个远端分片就可能阻塞整层。

#### 原理与机制

```mermaid
flowchart TB
    A["机器 A · Rank 0–3 机内 AG 和梯度 RS"]
    B["机器 B · Rank 4–7 机内 AG 和梯度 RS"]
    A --> A0["R0 · 片 0"] & A1["R1 · 片 1"] & A2["R2 · 片 2"] & A3["R3 · 片 3"]
    B --> B0["R4 · 片 0"] & B1["R5 · 片 1"] & B2["R6 · 片 2"] & B3["R7 · 片 3"]
    A0 <--> |跨机 AR| B0
    A1 <--> |跨机 AR| B1
    A2 <--> |跨机 AR| B2
    A3 <--> |跨机 AR| B3
```

HSDP 将分片限制在局部域，再沿副本维同步同名分片。例如两机各四卡时，分片度 4、副本度 2，静态状态按 4 分，跨机只需同步对应分片。检查点恢复时核对全局形状、分片放置和共享参数别名。

#### 适用场景与边界

仍以 8B 的 122.05 GiB 状态估算。八卡全分片每卡约 15.26 GiB，四分片两副本约 30.51 GiB。后者多占的空间要和减少跨机聚合所省的步时一起评估。

#### 框架中的使用方式

在 TorchTitan-NPU 的八卡配方中使用以下稠密网格。部署时核实四卡分片组确实落在同一台机器上。

```python
from torchtitan_npu.config import ParallelismConfig

parallelism = ParallelismConfig(
    data_parallel_shard_degree=4,
    data_parallel_replicate_degree=2,
    fsdp_reshard_after_forward="always",
)
```

> **官方参考文档**：[常驻专家分片](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/expert_replication.md) · [Python 配方](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/python_recipes.md)

### FSDP 计算流分配

#### 解决什么问题

TorchTitan-NPU 的 `fsdp_compute_stream_allocation` 针对流间空闲块难以复用导致的 reserved 增长。在首次导入前设置，修改后重启 worker。

#### 原理与机制

```mermaid
sequenceDiagram
    participant C as 计算流及其缓存
    participant A as AG 通信
    participant R as RS 归约流
    C->>A: 分配并准备解分片输入
    C->>C: 计算当前层
    A-->>C: 下一层参数可读
    C->>R: 分配归约输出并建立流依赖
    R->>R: 在原归约流执行 RS
    R-->>C: 最后使用事件完成后才可复用
```

若 `MULTI_STREAM_MEMORY_REUSE` 为空，插件默认设为 2。AG 使用异步解分片，RS 将输出申请移至计算流，用 `wait_stream` 和 `record_stream` 维护依赖。异精度归约后的转换区仍可能留在归约流。

#### 适用场景与边界

CPU 目标与 HSDP 未同步累积步会跳过相应包装。开关不会自动创建前向预取链。比较开关前后相同步数的 allocated、reserved 及 AG 等待，区分缓存复用和延后分配。章末 T04 验证的是后一种手段。

#### 框架中的使用方式

```bash
export TORCHTITAN_NPU_FSDP_ALLOC_ON_COMPUTE_STREAM=1
```

> **官方参考文档**：[MindSpeed 包裹配置](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/fsdp2.md) · [计算流缓冲复用](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/fsdp_compute_stream_allocation.md) · [FSDP2 调优](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tuning/fsdp2_backend_performance_optimization.md)

## 3. 张量并行与层内通信

### TP 张量并行

#### 解决什么问题

单个投影矩阵过宽时，按样本分片仍要求每张卡完成整次矩阵乘。

#### 原理与机制

```mermaid
flowchart TB
    X["两卡都读完整 X"] --> A["Rank 0 · W1 左半列"]
    X --> B["Rank 1 · W1 右半列"]
    A -->|Y0| C["乘 W2 上半行，得到 Z0"]
    B -->|Y1| D["乘 W2 下半行，得到 Z1"]
    C --> S["AllReduce 逐元素求 Z0 + Z1"]
    D --> S
    S --> E["Rank 0 加残差"]
    S --> F["Rank 1 加残差"]
```

对右乘矩阵，第一层按输出列切开，$Y_r=XW^{(1)}_r$。第二层按输入行切开，局部结果相加得到

$$
\mathbf{Z} = \mathbf{Y}\mathbf{W}^{(2)} = \sum_{r=1}^{T} \mathbf{Y}_r \mathbf{W}_r^{(2)}
$$

注意力的 QKV 与输出投影、MLP 的 GateUp 与 Down 都可以这样配对。纯 TP 前向每对子层做一次 AR，反向还要对第一层的输入梯度求和。

#### 适用场景与边界

两路门控投影按对应通道切分，行并行输出只在部分和归约后才能加残差。

#### 框架中的使用方式

MindSpeed-LLM 设置 `--tensor-model-parallel-size 2`。检查 Q、KV 的本地头数以及输出投影前的分片宽度。

> **官方参考文档**：[张量并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/tensor-parallel.md) · [二维张量切分](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/tensor_parallel_2d.md)

### SP 序列并行

#### 解决什么问题

TP 组内的残差和归一化会在每卡保留相同的整段激活。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as Rank 0
    participant B as Rank 1
    Note over A,B: TP2 加 SP，每卡先归一化自己的 1024 行
    A->>B: AG 发送前半序列 5 MiB
    B->>A: AG 发送后半序列 5 MiB
    par 列切再行切
        A->>A: 左半通道产生全序列部分和 P0
    and 另一半通道
        B->>B: 右半通道产生全序列部分和 P1
    end
    A->>B: RS 发送 P0 后半行
    B->>A: RS 发送 P1 前半行
    Note over A,B: 各自求和后只留原来的 1024 行
```

SP 让残差、归一化等区间只持有本地 token，在列并行前 AG，在行并行后 RS。反向按伴随关系交换 AG 和 RS。

```mermaid
flowchart LR
    A["局部残差"] --> B["AllGather"]
    B --> C["列切与局部计算"]
    C --> D["行切部分和"]
    D --> E["ReduceScatter"]
    E --> F["局部输出"]
```

设完整激活 $X$ 占 $A=bSHd$ B，$d$ 为元素字节数，$q_T=(T-1)/T$。一次 AG 或 RS 每卡发送 $q_T A$，一次 AR 发送 $2q_T A$。每层有两对子层。

| 单层单微批 | 纯 TP | TP 加 SP | 每卡发送量 |
|---|---|---|---:|
| 前向 | 2 AR | 2 AG、2 RS | $4q_T A$ |
| 前向加反向 | 4 AR | 4 AG、4 RS | $8q_T A$ |

#### 适用场景与边界

T02 取 $b=1,S=2048,H=2560,d=2,T=2$。一份激活 10 MiB，一次 AG 发 5 MiB，每层前反向发 40 MiB。36 层、16 个微批，合计 23040 MiB，即 22.5 GiB/卡。纯 TP 为 2304 次 AR，SP 为 4608 次 AG 或 RS。未计词表、重算和复制参数同步。SP 节省常驻激活，理想发送量相同，更多启动可能拖慢小微批。

#### 框架中的使用方式

在 TP2 脚本追加 `--sequence-parallel`，检查归一化区间的行数及前后 AG、RS 的位置。

> **官方参考文档**：[张量并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/tensor-parallel.md) · [序列并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/sequence-parallel.md) · [二维张量切分](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/tensor_parallel_2d.md)

### Ascend MC2 通算融合

#### 解决什么问题

整张激活收齐才启动 GEMM 会把通信延迟完整暴露在前向。

#### 原理与机制

```mermaid
sequenceDiagram
    participant P as Rank 1
    participant G as Rank 0 通信
    participant C as Rank 0 计算
    Note over G,C: 整块等待时，末块到达才开始乘
    G->>C: 本地行块 X0 可读
    par AllGatherMatmul
        C->>C: X0 乘本地列权重
    and 取远端块
        P->>G: 传入 X1
    end
    G-->>C: 用相同权重计算 X1
    Note over G,C: 行并行出口用 MatmulReduceScatter
    C->>G: 第一个输出块的部分和
    par 归约已完成的块
        G->>P: 发送归 Rank 1 的部分和
    and 继续乘
        C->>C: 计算下一个输出块
    end
```

列并行反向先计算输入梯度，发出异步 RS，再用仍在本地的输入计算权重梯度。若 RS 需要 0.6 ms，独立矩阵乘耗时 0.4 ms，理想情况下仍有 0.2 ms 等待。MC2 的 AllGatherMatmul、MatmulReduceScatter 进一步在矩阵块间交错通信与计算。查看首块到达、首块开算和末块归约时间，才能区分融合收益与调度开销。

```mermaid
flowchart TB
    I["列并行入口"] --> A["AG 收到第 0 块"] --> X["第 0 块 GEMM"]
    A --> B["AG 接收第 1 块"] --> Y["第 1 块 GEMM"]
    X --> Z["拼成列分片输出"]
    Y --> Z
    R["行并行部分积就绪"] --> P["按输出块归约"]
    P --> AR["AR 让每卡拿完整结果"]
    P --> RS["RS 只保留本卡行"]
```

| 融合路径 | 两卡、2048 行的张量契约 | 可流水的边界 |
|---|---|---|
| AllGatherMatmul | 每卡输入 1024 行，聚合后每卡算 2048 行的本地输出通道 | 第一个输入块可读就启动局部乘法 |
| MatmulReduceScatter | 每卡先产生 2048 行部分和，归约后各留 1024 行 | 一个输出块完成 K 维累加后交付 RS |
| MatmulAllReduce | 每卡保留 2048 行完整和 | 部分积按块进入 AR，常见于无 SP 的数学路径 |

检索时也会遇到 `ReduceScatterMatmul` 这一写法。对这里的行并行返回路径，应以 **Matmul 后接 ReduceScatter** 的依赖为准。若先 RS 输入就改变了算式。假设分四块，每块计算 0.3 ms、通信 0.2 ms，独立资源下串行 2 ms，流水约 $0.3+0.2+3\times0.3=1.4$ ms。实际还要付首块调度、同步和尾块不足的成本。

#### 适用场景与边界

仓内 MindSpeed 候选检查把 `tp_mc2` 限定在 TP 大于 1 且启用 SP 的组合，排除与 `moe_mc2`、DualPipeV 同开。MoE 路径还检查 `moe_overlap`、`tp_extend_ep` 和 dispatcher 的兼容性。`alltoall_seq` 与 `alltoall` 分别要检查 TP 和 ETP 的限制。这些是适配器的候选边界，其他版本应按实际支持矩阵复核。

此开关对应 MindSpeed 训练路径，不能据算子名推断无 SP 也能打开。基础仓文档排除 CoC、MoE 和 Atlas 900 A3，特性校验还排除 pipe experts 和 nanopipe。MindSpeed-LLM 的说明对 MCore MoE 指出 MLP 不启用，另排除 950PR/950DT。部署时取所用两层版本都支持的组合，分别查 attention、MLP 的实际算子名。独立的 MoE 交换融合不能用这个开关代替。

#### 框架中的使用方式

在符合限制的稠密 TP 训练中使用以下参数。

```bash
tp_args=(--tensor-model-parallel-size 2 --sequence-parallel --use-ascend-mc2)
```

> **官方参考文档**：[MC2 约束](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/mc2.md) · [开关校验](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/tensor_parallel/mc2.py) · [LLM 适配边界](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/mc2.md) · [CoC](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/communication-over-computation.md) · [矩阵乘与全归约](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_mm_all_reduce_add_rms_norm.md)
