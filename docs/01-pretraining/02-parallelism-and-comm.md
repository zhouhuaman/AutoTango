# 1.2 并行切分与 HCCL 通信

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

## 4. 上下文并行与长序列

### Ring Attention

#### 解决什么问题

上下文长度增加时，单卡保存整段 KV 或全部注意力分数会挤占反向空间。

#### 原理与机制

SP 只在部分算子间保持序列分片。CP 则把注意力本身分布到多卡。Ring Attention 让第 $r$ 卡保留 $S/C$ 行 Q，逐轮接收其他卡的 K、V。每个块按行计算最大值 $m$、以该值为基准的指数和 $\ell$ 及已归一化输出 $O$。把两份统计量换到同一指数基准再合并。

$$
m_{\text{new}} = \max\!\left(m_{\text{old}},\, m_{\text{blk}}\right), \qquad
\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}}\ell_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}}\ell_{\text{blk}}
$$

$$
\mathbf{O}_{\text{new}} = \frac{e^{m_{\text{old}} - m_{\text{new}}}\ell_{\text{old}}\,\mathbf{O}_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}}\ell_{\text{blk}}\,\mathbf{O}_{\text{blk}}}{\ell_{\text{new}}}
$$

```mermaid
flowchart LR
    A["卡 0 固定 Q0，读 KV0"] --> B["接收 KV3"]
    B --> C["接收 KV2"]
    C --> D["接收 KV1"]
    A --> S["逐行更新最大值与分母"]
    B --> S
    C --> S
    D --> S
    S --> O["卡 0 的输出"]
```

图示完整环，实际因果遮罩可跳过全不可见的块。若两块的 $m$ 为 0 和 $\log 2$、$\ell$ 都为 1、输出分别为 2 和 5，合并后为 $(2/2+5)/(1/2+1)=4$。直接平均会得到 3.5。

#### 适用场景与边界

全掩码块直接跳过，首个非空块直接初始化，避免 $-\infty-(-\infty)$。因果注意力中连续切片使尾部 rank 看见更多键。把序列切为 $2C$ 块，将第 $r$ 与第 $2C-1-r$ 块配对，可减小有效面积差。

以 8B、$S=32768,C=4,b=1$ 为例，一份全长 BF16 KV 占 $2\times32768\times8\times128\times2=128$ MiB。每卡持有 32 MiB，朴素前向交换三轮发 96 MiB。若将其误按 32 个 Q 头计算，会高估四倍。

#### 框架中的使用方式

MindSpeed 以 `--context-parallel-size 4 --context-parallel-algo megatron_cp_algo --use-cp-send-recv-overlap` 测试环传。

> **官方参考文档**：[Ring Attention](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/ring-attention-context-parallel.md) · [双环](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/double-ring.md) · [分块输出合并](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_ring_attention_update.md) · [非对齐环传](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-ring-context-parallel.md)

### 双环窗口调度

#### 解决什么问题

多机环传中，机内链路可能在跨机 KV 到达前长时间空闲。

#### 原理与机制

把通信域划成窗口，先在内环轮转局部块，再用外环引入其他窗口的数据。每个 Q 块仍须覆盖全部可见键。

#### 适用场景与边界

内环窗口应大于 1、小于 CP 度并能整除 CP 度，且分组应与物理互连对应。四卡窗口为 2 时有两个内环。

#### 框架中的使用方式

在 Ring Attention 的 CP4 脚本中追加 `--cp-window-size 2`，比较跨窗口接收等待。

> **官方参考文档**：[双环](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/double-ring.md)

### Ulysses 头序列转置

#### 解决什么问题

环传需多轮启动，头数充足时可用两次 AllToAll 完成布局转换。

#### 原理与机制

Ulysses 用 AllToAll 把序列分片换成头分片。

$$
\left[b,\; \frac{S}{C},\; N_h,\; d_h\right] \xrightarrow{\text{All-to-All (Seq } \to \text{ Head)}} \left[b,\; S,\; \frac{N_h}{C},\; d_h\right]
$$

#### 适用场景与边界

计算后再做逆变换。若 Q、K、V 都按头均分，需同时满足 $C$ 整除 Q 和 KV 头数。上例每卡从 8192 行、32 个 Q 头和 8 个 KV 头变为 32768 行、8 个 Q 头和 2 个 KV 头。扩大到 16 卡时，8 个 KV 头无法照此均分，要复制 KV、采用混合方案或改用环传。

#### 框架中的使用方式

MindSpeed 选 `--context-parallel-size 4 --context-parallel-algo ulysses_cp_algo`。有 TP 时先用本地头数做整除检查。

> **官方参考文档**：[Ulysses](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/ulysses-context-parallel.md)

### 非对齐 Ulysses CP

#### 解决什么问题

11 行分给四卡，等长收发会补行或截断最后一段。

#### 原理与机制

```mermaid
flowchart TB
    A["卡 0 至 2 各 3 行，卡 3 有 2 行"] --> B["按头切为四份"]
    B --> C["AllToAll，每卡收 3 加 3 加 3 加 2 行"]
    C --> D["本地 11 行，8 个 Q 头和 2 个 KV 头"]
    D --> E["按原行数逆 AllToAll"]
    E --> F["恢复各自 3 或 2 行和全部 Q 头"]
```

以 $S=11,C=4$ 为例，商为 2、余 3，前三卡各多一行。每个目的端收 11 行，在 Q 上共有 $11\times8=88$ 个头向量，四卡总数仍是 352。注意逆交换也要携带分段大小。

#### 适用场景与边界

动态计算器读取张量掩码最后一维，传 list 会返回空值。该映射不允许收集维与拆分维同时不整除。legacy 路径不支持，KV cache policy 为 full 或 half 时回到对齐模式。

#### 框架中的使用方式

下面配合 `--context-parallel-size 4 --context-parallel-algo ulysses_cp_algo` 使用。

```python
from mindspeed.core.context_parallel.ulysses_context_parallel.ulysses_context_parallel import (
    DynamicGatherSizeCalculator, UlyssesContextAttention,
)
q, r = divmod(11, 4)
assert [q + (i < r) for i in range(4)] == [3, 3, 3, 2]
attn = UlyssesContextAttention(core_attention, cp_group,
                               gather_size_calculator=DynamicGatherSizeCalculator())
```

> **官方参考文档**：[Ulysses](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/ulysses-context-parallel.md) · [动态长度计算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-ulysses-context-parallel.md) · [非均匀分割源码](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/context_parallel/ulysses_context_parallel/unaligned_cp/mapping.py) · [混合 CP](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md)

### Hybrid 混合上下文并行

#### 解决什么问题

CP 度超过可均分的 KV 头数时，全域头切分难以实现。

#### 原理与机制

若希望兼顾头数上限和远端带宽，可在机内做 Ulysses，组间用 Ring。例如 CP8 分为 4 路头切分和 2 路环传，每路只须分出 4 组 KV。

#### 适用场景与边界

先检查 Ulysses 度能整除 CP 度，再检查 TP 后的头数和跨窗口因果负载。

#### 框架中的使用方式

MindSpeed 设置 `--context-parallel-size 8 --context-parallel-algo hybrid_cp_algo --ulysses-degree-in-cp 4`。

> **官方参考文档**：[上下文并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md)

### KVAllGather CP

#### 解决什么问题

逐轮注意力合并增加调度开销，GQA 的 KV 较窄时可考虑一次收齐。

#### 原理与机制

```mermaid
flowchart LR
    K["四卡各有局部 K 和 V"] --> A["AllGather，四卡各得全长 KV"]
    Q["Q 留在原卡"] --> F["本地行按全局位置做因果 FA"]
    A --> F
    F --> G["反向产生对完整 KV 的局部贡献"]
    G --> R["累加各卡贡献并还给源片"]
```

仍取 32K、GQA8。每卡以 32 MiB 分片换取 128 MiB 完整 KV，ring AG 每卡也发送 96 MiB，但 FA 启动前要等完整键值。全量 K、V 可简化计算，反向需归约各查询片对同一键的贡献。对很宽的 KV，先比较完整副本与环传工作区的峰值。

#### 适用场景与边界

下方的 16 行示例用于说明整除规则。固定 padding 下要被 $2C$ 整除，11 行补到 16，屏蔽多出的 5 行监督。EOD Reset 要被 $C$ 整除，可补到 12。当前路径限 TE 和 causal，不能把非对齐 Ulysses 的 11 行直接送入。实际长度还要遵守融合核的形状限制。

#### 框架中的使用方式

```bash
kv_args=(--context-parallel-size 4 --context-parallel-algo kvallgather_cp_algo
         --transformer-impl transformer_engine --use-flash-attn
         --attention-mask-type causal --seq-length 16)
```

> **官方参考文档**：[KVAllGather](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/kvallgather-context-parallel.md) · [LLM 长序列配置](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/kvallgather-context-parallel.md) · [KV 缓存策略](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/context_parallelism_kv_cache.md)

## 5. 流水切分与气泡

### 1F1B 流水调度

#### 解决什么问题

先跑完全部前向会在首级压住多份微批激活。

#### 原理与机制

设 $P$ 为物理流水 rank 数，$M=G/(Db)$ 为微批数，单级前向、完整反向耗时为 $F,B$。各级均衡且忽略 P2P 时，GPipe 和非交错 1F1B 都有 $M(F+B)$ 的有效工作及 $(P-1)(F+B)$ 的填充排空时间。因此

$$
f_{\rm bubble}=\frac{P-1}{M+P-1}.
$$

```mermaid
sequenceDiagram
    participant A as PP0
    participant B as PP1
    A->>B: 微批 0 前向激活
    A->>A: 微批 1 前向
    B->>B: 微批 0 前向及反向
    B-->>A: 微批 0 输入梯度
    A->>B: 微批 1 激活
    A->>A: 微批 0 反向
    B-->>A: 微批 1 输入梯度
    A->>A: 排空微批 1 反向
```

#### 适用场景与边界

$P=4,M=8$ 时，空闲占总时间 $3/11=27.27\%$，相对有效工作的额外耗时为 $3/8=37.5\%$。GPipe 要先保留全部 $M$ 份激活，常见 1F1B 第 $s$ 级峰值约 $\min(M,P-s)$ 份，从 0 编号。

两级两微批时首级峰值有两份未回传的入口，末级只有一份。以每份 64 MiB 计，光入口就差 64 MiB。1F1B 首先缩短了激活驻留时间，还要对照最慢级的实际占用时间。

#### 框架中的使用方式

MindSpeed 用 `--pipeline-model-parallel-size 4` 建四级基线，保持非交错调度。记录每级首个反向开始前保留的入口数。

> **官方参考文档**：[流水并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-parallel.md) · [成批收发](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclBatchSendRecv.md)

### VPP 虚拟流水并行

#### 解决什么问题

微批数受全局批量限制，四级八微批仍有 27.27% 的理想空闲。

#### 原理与机制

把每级切成 $V$ 个等时虚拟块，理想交错调度可近似为 $(P-1)/(VM+P-1)$，代价是更频繁的边界传输。

```mermaid
flowchart TB
    A["卡 0 层 0 至 2"] --> B["卡 1 层 3 至 5"]
    B --> C["卡 2 层 6 至 8"] --> D["卡 3 层 9 至 11"]
    D --> E["卡 0 层 12 至 14"] --> F["卡 1 层 15 至 17"]
    F --> G["卡 2 层 18 至 20"] --> H["卡 3 层 21 至 23"]
```

#### 适用场景与边界

适用于每级可再均分的模型。短层且 P2P 延迟高时，多出的边界会抵消收益。

#### 框架中的使用方式

图中 24 层、PP4，`--num-layers-per-virtual-pipeline-stage 3` 表示每块三层，每卡两块。调度器用不同微批填充两轮之间的空档。$M=8$ 时理想气泡率从 $3/11$ 降到 $3/19=15.79\%$，前向跨卡边界从 3 个增加到 7 个。加载检查点时核对虚拟级和层号。

> **官方参考文档**：[虚拟流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-pipeline-parallel.md) · [LLM 交错流水](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/virtual_pipeline_parallel.md)

### 自动流水切分与搜索

#### 解决什么问题

相同层数的流水级，因持有的入口数量不同，峰值显存仍会失衡。

#### 原理与机制

MindSpeed 的 Automated Pipeline 先采样每级耗时和显存，再对候选排布建模。假定每层常驻 1 GiB，每份待反传激活每层 0.25 GiB，四级各 6 层对应 $[12,10.5,9,7.5]$ GiB。改成 $[5,6,6,7]$ 后为 $[10,10.5,9,8.75]$ GiB，峰值下降但尾级多算一层。这说明搜索为何同时约束时间与容量。

#### 适用场景与边界

内存优化和性能优化两个模块互斥。前者联合搜索层分布和细粒度重算，后者在固定全局批量下搜索动态微批大小和前反向顺序。若微批从等长改成 1、3、3、1，仍处理 8 条样本，损失应按有效 token 总数归一化。

#### 框架中的使用方式

```bash
# PP 至少为 2，两个搜索模块互斥
mem_args=(--pipeline-model-parallel-size 4 --automated-pipeline)
perf_args=(--pipeline-model-parallel-size 4 --automated-pipeline-perf)
```

> **官方参考文档**：[自动流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/automated-pipeline.md)

### 流水动态形状协商

#### 解决什么问题

微批长度变化时，按最长形状收发会浪费带宽。

#### 原理与机制

动态长度还要约定收发形状。`--variable-seq-lengths` 在传激活前先同步形状。BF16、微批 1、隐藏维 4096，2048 行与 4096 行分别发送 16 和 32 MiB，若两批都补到 4096 行共需 64 MiB，动态发送为 48 MiB 加形状消息。

#### 适用场景与边界

固定长度无需多一次协商。快照排除 alltoall_seq 和 allgather 两种 MoE dispatcher。

#### 框架中的使用方式

对收发两端统一启用 `--variable-seq-lengths`，核对每次形状消息和后续载荷长度。

> **官方参考文档**：[动态形状](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/variable_seq_lengths.md)

### 非等层流水布局

#### 解决什么问题

词表头集中在末级时，等层数切分仍可能让末级最慢。

#### 原理与机制

用二维表显式指定各物理 rank 上每个虚拟块的层数。各元素之和必须等于全网层数。

#### 适用场景与边界

还须满足框架对默认等切配置的检查。零层块要确认嵌入或输出头归属。

#### 框架中的使用方式

文档给出的六级两块布局写作 `--pipeline-num-transformer-layers '[[0,1],[1,1]*4,[1,0]]'`，按展开后总计 10 层核对。

> **官方参考文档**：[虚拟流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-pipeline-parallel.md) · [LLM 交错流水](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/virtual_pipeline_parallel.md) · [自动流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/automated-pipeline.md) · [流水布局](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-model-parallel-layout.md) · [动态形状](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/variable_seq_lengths.md) · [非等层切分](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-pipeline.md)

### ZeroBubble 反向拆分

#### 解决什么问题

上游已能接收输入梯度时，仍在等本级完成权重梯度。

#### 原理与机制

线性层 $Y=XW$ 有 $dX=dYW^\top$ 和 $dW=X^\top dY$。上游只等 $dX$，所以 ZeroBubble 可以推迟 $dW$。排队期间仍要留住 $X,dY$，队列上限由显存决定。仅把权重梯度操作拆开并不能保证气泡为零。

```mermaid
flowchart TB
    G["收到输出梯度"] --> X["计算输入梯度"]
    X --> P["发给上游"]
    G --> W["权重梯度任务入队"]
    W --> S["利用空隙执行"]
    S --> U["归约后更新"]
```

#### 适用场景与边界

拆分后 B 专指输入梯度任务，W 专指权重梯度任务。若 B 用 1 ms，W 用 0.7 ms，后续空档有 0.5 ms，先发 dX 可让上游提前 0.7 ms 启动，仍有 0.2 ms 的 W 需调度。若每项暂留 64 MiB，排队 4 项就会多占 256 MiB。保证 `run_B → send_dX` 以及 `run_W → reduce_dW → step` 两组依赖。

#### 框架中的使用方式

在下节符合条件的 DualPipeV 配置上追加 `--dualpipev-dw-detach`，观察冷却阶段。这个选项只验证拆分机制，完整排程仍由 DualPipeV 决定。

> **官方参考文档**：[权重梯度分离](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/dualpipev.md) · [前反向重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-fb-overlap.md)

### DualPipeV 双向 V 形流水

#### 解决什么问题

单向流水的首尾级会在填充和排空时等待，增加微批数又受批量上限约束。

#### 原理与机制

本书沿用的 DualPipe 理想调度表按逻辑级数 $L_p$ 比较。V 形折叠把两个不同的逻辑级放在同一卡上，所以 $L_p=2P$。令 $W_g$ 为单块权重梯度耗时，$J$ 为前后向重叠执行一对块的实测时间。该表给出的理想气泡**时长**为

$$
T_{\rm bubble}=(L_p/2-1)(J+B-3W_g).
$$

不能直接读成百分比。若 4 张卡承载 8 级，假设 $J=2.5,B=2,W_g=1$ ms，则气泡为 4.5 ms。若同一调度表的总时长为 54.5 ms，气泡率为 $4.5/54.5=8.26\%$。这是代入示例。实际统计可把各 rank 空闲区间求和再除以 $P T_{\rm step}$，重叠区间只算一次。比较相同卡数时还要重算每块层数和参数驻留。

```mermaid
flowchart TB
    A["卡 0 块 0 输入"] --> B["卡 1 块 1"] --> C["卡 2 块 2"] --> D["卡 3 块 3"]
    D --> E["卡 3 块 4"]
    E --> F["卡 2 块 5"] --> G["卡 1 块 6"] --> H["卡 0 块 7 输出"]
    H -.-> G
    G -.-> F
    F -.-> E
```

实线表示单个微批的 V-Cut 前向，虚线标出反向起始方向。稳态在同一卡交错不同微批的前反向。32 层切 8 块，每块 4 层，每卡共 8 个不同层，全网仍是 **1× 权重**。首尾同卡还要加 embedding 和输出头。

**MindSpeed 的表采用另一种排程。** 记单块前向耗时为 $F$，完整反向为 $B$，其表中重叠段记为 $J$，则 $T_{\rm MS}=(P-1)(J+B-W_g)-F$。仍用上例数值并取 $F=1$ ms，得到 9.5 ms。两张表的冷却安排和计时项须成套使用，不能把该结果代入上一张表的总时间。MindSpeed 默认在冷却期关闭 dW 分离以降低峰值。

#### 适用场景与边界

实现前检查层数能否分成两段一组，微批能否填满预热，以及是否支持分离权重梯度。仓内 MindSpeed 方案要求 $P>1,L\ge2P,M\ge2P-1$，示例开启 `dw_detach`，并检查 CP、虚拟流水、custom FSDP 和 TP MC2 的互斥关系。通过配置检查后仍需以实际调度图确认各 rank 收发顺序。

上游要求层数被 $2P$ 整除且每组微批至少 $2P$，比前述本地筛选更严。PP4、7 个微批可通过本地下限，仍不符合文档。使用 8 个微批起测，排除 VPP、CP、异步 DDP、swap-attention、二维 TP 和 custom FSDP。MoE 另测 `--moe-fb-overlap`，在不均衡输入下检查最慢级。

`DualpipeVFeature.validate_args` 的代码下限同样为 $2P-1$，还检查 `--untie-embeddings-and-output-weights` 并拒绝 `--overlap-grad-reduce`。后续启动示例选择原本就不绑定词表的模型。用绑定词表的检查点做基准时，不能为了通过检查悄悄改变模型。

#### 框架中的使用方式

```bash
pipe_args=(--pipeline-model-parallel-size 4 --schedules-method dualpipev
           --untie-embeddings-and-output-weights)
# 对照组再开启冷却段分离
pipe_args+=(--dualpipev-dw-detach)
```

> **官方参考文档**：[DualPipeV 调度与气泡表](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/dualpipev.md) · [参数校验](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/pipeline_parallel/dualpipev_feature.py) · [跨微批掩盖](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-fb-overlap.md)

## 6. MoE 专家并行与通信加速

### EP 专家分派与回收

#### 解决什么问题

平均发送量掩盖了路由热点。即使所有源卡处理相同的 token 数，接收端仍可能不均衡。

#### 原理与机制

设 $n_{sr}$ 是源卡 $s$ 发往卡 $r$ 的专家输入行数。若按专家逐份发送、无目的卡去重，TopK 为 $k$ 时每个源端共有 $kN_s$ 份分派，其中 $N_s$ 是本地 token 数。去掉本地项，令每行 $Hd$ 字节，则接收端带宽下界为

$$
T_{\rm dispatch}\ge\max_r\frac{Hd\sum_{s\ne r}n_{sr}}{B_{{\rm in},r}}.
$$

还要检查最忙发送端、共享上行和元数据同步。以 $H=2048,d=2$ 为例，最忙卡收 8192 行即 32 MiB，若有效带宽 40 GB/s，单向至少 0.839 ms。GroupedGEMM 按本地专家行数执行，Combine 用逆置换还原 token 并按路由权重求和。空专家、重复目的卡和极端偏斜都应有测试。

分层 dispatcher 可以先合并同目的节点的数据，在节点内再分发。`tp_extend_ep`、`alltoall_seq` 会改变重排位置。使用 HMC MegaMoE 等融合路径时，列出每一次 Dispatch、Combine、归约由谁发起。若融合核已经执行了交换，外层再执行一次可能导致重复归约或通信序列不匹配。

```mermaid
flowchart LR
    R["TopK 给出专家编号"] --> P["按目的 rank 排列"]
    P --> D["Dispatch 跨 EP 组交换"]
    D --> G["本地专家分组"]
    G --> T["ETP 分片乘与归约"]
    T --> C["Combine 回到来源卡"]
    C --> U["逆置换与加权"]
```

#### 适用场景与边界

8 个专家，EP4、ETP2，每个 EP 位置负责两个专家，每个专家的矩阵再分给两卡。连续编号时，`owner = expert_id // 2`。一次 Top2 选 2、3 时，两次命中同一目的位置，按专家分发仍有两行。若发送端做目的去重，要在接收端展开两次计算，再按原有分数合并。

#### 框架中的使用方式

MindSpeed 的 MCore MoE 选择 `--moe-token-dispatcher-type alltoall`，按源和目的核对每对 rank 的收发计数。

> **官方参考文档**：[AllToAll 分发](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-alltoall-dispatcher.md) · [AllGather 分发](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-allgather-dispatcher.md) · [分组乘](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-gmm.md) · [变长交换](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAlltoAllV.md)

### MoE MC2 专家交换

#### 解决什么问题

稠密层 MC2 处理张量并行投影。MoE 分发的目的卡和行数由本批路由决定，沿用稠密投影开关无法融合这段交换。

#### 原理与机制

MindSpeed 把 `MoELayer` 替换成 `MindSpeedAlltoAllMC2MoeLayerAdaptor`。由适配层接管专家分发和回收，避免再给同一交换安装独立的重叠调度。用共享专家时还要检查共享分支的实际重叠设置。

#### 适用场景与边界

`alltoall` 要求 ETP1 且不设专家容量因子，`alltoall_seq` 要求 TP1。该特性与 TP MC2、AllToAll 或 AllGather 通信重叠、MoE 前反向重叠、TP 扩展 EP 互斥。

#### 框架中的使用方式

在已支持专家融合核的 MindSpeed MoE 配方上，移除 `--moe-alltoall-overlap-comm`，使用 `--moe-token-dispatcher-type alltoall --expert-tensor-parallel-size 1 --moe-alltoall-mc2`。比较同一路由输入的收发行数和逆置换结果。

> **官方参考文档**：[MoE MC2 校验与补丁](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/moe/moe_alltoall_mc2.py)

### MoE 交换重叠

#### 解决什么问题

路由专家等输入时，共享专家的计算可能已经具备启动条件。

#### 原理与机制

```mermaid
flowchart TB
    X["常规路由"] --> D["路由专家 AllToAll"]
    X --> S["共享专家本地计算"]
    D --> G["分组乘与激活"] --> C["交换返回"]
    S --> Y["合并共享和路由输出"]
    C --> Y
    D --> H["按专家记录行数"]
    H --> P["估计下个窗口负载，更新专家放置"]
```

`--moe-alltoall-overlap-comm` 按 dispatcher 选择调度。若一次交换需要 1.5 ms，独立的共享专家计算需要 1 ms，理论上最多隐藏 1 ms。若重叠后同时驻留的激活触顶，可在支持的 AllToAll 组合下另测 `--moe-zero-memory level0`。它在专家内部重算，level1 扩大重算范围。对照时统计额外通信、重算和换出的字节，避免只看专家 GEMM 时间。

#### 适用场景与边界

在 alltoall 路径不用 TP 扩展 EP，保留 Grouped MLP。独立重叠调度不能再次接管已融合的同一交换。

#### 框架中的使用方式

MindSpeed 使用 `--moe-token-dispatcher-type alltoall --moe-grouped-gemm --moe-alltoall-overlap-comm`，核对并发后共享专家耗时。

> **官方参考文档**：[AllToAll 重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-alltoall-overlap-comm.md) · [AllGather 重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-allgather-overlap-comm.md) · [专家激活优化](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-zero-memory.md)

### 专家迁移与负载均衡

#### 解决什么问题

长期拥塞集中在同一个 EP rank 时，继续调大通信缓冲区无法减少行数。

#### 原理与机制

长期偏斜时还可迁移专家。若两张卡分别持有行数为 $[900,800]$ 和 $[200,100]$ 的专家，把 800 与 100 对调，各卡负载从 1700、300 变为 1000、1000。规划器使用滑动平均，例如先前预测 700、本轮 900、历史系数 0.9，下一轮预测 720。迁移时逻辑专家 ID 不变，权重、梯度归属、优化器状态和检查点映射须一致。短时尖峰需比较搬迁成本与剩余窗口内能省下的慢卡时间。

#### 适用场景与边界

要求 EP 大于 1，启用分布式优化器且不扩展 TP。只有热点持续时间超过统计和迁移窗口，历史计数才有预测价值。

#### 框架中的使用方式

在 MindSpeed 的专家放置 YAML 中设 `enable_expert_placement: True`、`expert_placement_freq: 50` 和 `print_expert_load: True`，逐窗比较最忙卡。

> **官方参考文档**：[AllToAll 重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-alltoall-overlap-comm.md) · [AllGather 重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-allgather-overlap-comm.md) · [专家激活优化](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-zero-memory.md) · [专家迁移](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/moe_expert_load_balance_placeemnt.md)

## 7. TorchTitan-NPU 专家通信后端

先沿一层路由结果确认谁创建缓冲、谁持有逆置换、谁在反向归还梯度。下图三条路径在同一个专家分支上择一。

```mermaid
flowchart TB
    R["路由结果"] --> A["DeepEP 的 ElasticBuffer"]
    A --> B["Dispatch 带分数"] --> C["分组专家"] --> D["Combine 返回结果"]
    R --> E["MoonEP 规划副本并预取权重"]
    E --> F["MoonEP 自己的交换与本地专家"]
    F --> G["副本梯度归回原持有者"]
    R --> H["HMC 接收输入、分数、ID 和权重"]
    H --> I["融合执行器负责专家通信与计算"]
```

### DeepEP 分层专家调度

#### 解决什么问题

跨机逐对交换计数和载荷会放大短消息与主机调度开销。

#### 原理与机制

**DeepEP。** 普通 AllToAll 先交换计数，构造分割表，再交换输入。选 `DeepEPTokenDispatcher.Config` 并用 `torchtitan_npu.override.common.token_dispatcher.asc_deepep` 转换后，CANN ElasticBuffer 管理交换，反向复用 handle 内的路由。Combine 的反向把输出梯度送往专家，Dispatch 的反向把输入及所需分数梯度送回。各分支须保留各自的 handle。

```python
def required_capacity(tokens, cp, tp):
    rows, rest = divmod(tokens, cp * tp)
    assert rows > 0 and rest == 0
    return rows

assert required_capacity(8192, 2, 2) == 2048
```

#### 适用场景与边界

例中 `num_max_tokens_per_rank` 至少 2048，Top8 的 16384 次指派另计。它约束输入行数。`HCCL_BUFFSIZE` 不控制此容量。进程级单例要求后续层的设备、组、隐藏维、容量和 TopK 一致。

#### 框架中的使用方式

先移除同一节点原有的 dispatcher override。配方为路由专家选 `DeepEPTokenDispatcher.Config`，再执行 `config.override.imports.append("torchtitan_npu.override.common.token_dispatcher.asc_deepep")`。核对实际进程组与跨节点路径。

> **官方参考文档**：[DeepEP 容量与反向](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepep.md)

### MoonEP 跨机热专家复制

#### 解决什么问题

少数远端专家反复接收同一节点的大量 token，跨机链路成为瓶颈。

#### 原理与机制

**MoonEP 热专家复制。** `MoonEPExpertsTransform` 配合 `asc_moonep` 和融合 SwiGLU，在 $E_x$ 个逻辑专家外再给副本留出虚拟编号，共 $2E_x$，不改变 router 的选择空间。按路由计数规划、预取 W13/W2，用自己的 Buffer 做 Dispatch 和 Combine，反向把副本 dW 归回原卡。该路径用普通 BF16 专家，关闭量化。以 2048 宽、768 中间维为例，一份专家权重 9 MiB。若本地计算省掉 2048 行输入与输出各 4 KiB 的远传，前向节约 16 MiB，扣除一次权重预取仅余 7 MiB。还要计入反向、规划和副本显存。MindSpeed 的 `balanced_moe` 也可按热点广播参数，需另测广播范围。

#### 适用场景与边界

仅在权重预取与副本梯度回传的成本低于节省的通信时采用。保留融合 SwiGLU，关闭专家量化。

#### 框架中的使用方式

对 DeepEP dispatcher 配置应用 `MoonEPExpertsTransform()`，以 `torchtitan_npu.override.common.token_dispatcher.asc_moonep` 替换 `asc_deepep`。在 TorchTitan-NPU 仓根可先检查八卡 BF16 配方。

```bash
MODULE=torchtitan_npu_recipes.tests.models.deepseek_v4_1 \
CONFIG=deepseek_v4_1_flash_40layers_24experts_multimodal_bf16_moonep \
NGPU=8 bash scripts/run_train.sh --print-config
```

> **官方参考文档**：[MoonEP 副本](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/moonep.md) · [动态负载均衡](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/balanced_moe.md)

### HMC MegaMoE 融合核

#### 解决什么问题

分发、专家计算和回收分别启动时，中间缓冲和跨核依赖很难一起安排。

#### 原理与机制

**HMC MegaMoE。** `hmc_megamoe.bf16` 的输入包括激活、分数、专家 ID 和两个权重张量。图模式 `bf16_graph` 还要求 HyperMulticore 构建提供 `MegaMoeExperts.forward_fx()`。单持有者指同一分支的交换职责由融合执行器独占，底层仍可能发射多个核。若一个逻辑前向在 HMC 外还出现 DeepEP Dispatch 和 Combine 各一次，就沿调用栈查是否额外包装了 dispatcher。按专家输出、输入梯度和权重梯度三项与未融合版对齐。

#### 适用场景与边界

HyperMulticore 必须匹配机型。移除同节点的 `token_dispatcher.*` 和 `swiglu_group.*`。图路径还要关闭独立 EP 重叠。

#### 框架中的使用方式

eager 配方追加 `config.override.imports.append("torchtitan_npu.override.common.hmc_megamoe.bf16")`。GraphTrainer 改用 `bf16_graph`，设置 `config.compile.ep_overlap.enabled = False` 和 `config.compile.pass_pipeline = "mutation-functionalization"`。

> **官方参考文档**：[DeepEP 容量与反向](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepep.md) · [MoonEP 副本](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/moonep.md) · [动态负载均衡](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/balanced_moe.md) · [HMC 安装条件](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/hmc_megamoe.md) · [HMC 执行器](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/common/hmc_megamoe.py) · [组件替换](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/README.md)

### 独立 EP 进程组

#### 解决什么问题

EP 与 FSDP 碰巧使用相同成员时，复用同一通信域可能把交换排在参数聚合之后。

#### 原理与机制

```mermaid
flowchart LR
    A["八卡物理集群"] --> D["Dense 分片 4 副本 2"]
    A --> E["专家 EP4 乘 EFSDP2"]
    D --> G["原 FSDP 组执行 AG 和 RS"]
    E --> H["同成员独立 EP 组执行交换"]
    H --> I["路由决定各专家行数"]
```

`ep_process_group` 对 EP 大于 1 的真实后端自动分离 EP 组，成员及其顺序不变。FSDP 和 EP 不必在同一组排队，链路仍共享。DeepEP 自己创建并缓存独立组。

#### 适用场景与边界

分离域只解除队列依赖，不增加物理带宽。模拟后端不能用于估算并发收益。

#### 框架中的使用方式

TorchTitan-NPU 的 `ParallelismConfig` 中设置 `expert_parallel_degree=4`。真实后端自动建组，核对组标识和 rank 顺序。

> **官方参考文档**：[稀疏网格](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/ep_process_group.md)

### 专家常驻副本策略

#### 解决什么问题

稠密参数需要跨机副本时，专家也跟着复制会消耗额外 HBM。

#### 原理与机制

`expert_replication` 指 HSDP 中路由专家的**常驻副本策略**。例如下面保留两份稠密副本，把原来重复持有的专家改为跨两个 EFSDP rank 分片。检查每个专家的本地元素数及新增 AG 时间。

#### 适用场景与边界

这是 Expert Replication 的常驻策略。MoonEP 的临时热专家副本按路由窗口建立，用途不同。

#### 框架中的使用方式

```python
from torchtitan_npu.config import ParallelismConfig
parallelism = ParallelismConfig(
    data_parallel_shard_degree=4, data_parallel_replicate_degree=2,
    expert_parallel_degree=4, fsdp_reshard_after_forward="always",
    disable_expert_replication=True,
)
```

> **官方参考文档**：[常驻专家分片](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/expert_replication.md)

### 前瞻路由与异常重放

#### 解决什么问题

损失突增后，即使回滚权重，重新选择专家仍可能改变后续训练轨迹。

#### 原理与机制

**Anticipatory Routing** 用于 loss spike 回滚后的专家 ID 重放。0.3.0 的 TrainerEx 实现先恢复异常前检查点，随后仅前向录制，延迟消费录制队列。它固定 ID，每次仍用当前参数重新计算 gate 分数与梯度。0.4.0 文档标明旧配置待迁移。

```mermaid
flowchart LR
    A["恢复到步 50"] --> B["WARMUP 录制 51 和 52"]
    B --> C["ACTIVE 录制 53，训练 51"]
    C --> D["继续录制 54 和 55，训练 52 和 53"]
    D --> E["DRAIN 训练 54 和 55"]
    E --> F["恢复实时路由"]
```

#### 适用场景与边界

取 `delay_steps=2`、`active_steps=3`，预热不更新，共执行 5 次更新。队列要保存批次和逐层 ID。若一层有 8192 行、Top8、每个 ID 占 4 B，两个批次每层就要 512 KiB，尚未计入数据与多微批。恢复时核对样本游标、路由层次和步号。

#### 框架中的使用方式

仅在文档对应的 0.3.0 TrainerEx 上用 `--anticipatory.enable --anticipatory.delay-steps 2 --anticipatory.active-steps 3`，验证恢复点及数据游标。不要把旧参数传给 0.4.0 工厂。

> **官方参考文档**：[EP 通信域分离](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/ep_process_group.md) · [常驻专家分片](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/expert_replication.md) · [检测与路由重放](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/anticipatory_routing.md)

## 8. HCCL 拓扑与通信核

四卡各有 64 MiB 待求和。AR 输出每卡 64 MiB，RS 输出每卡 16 MiB，随后的 AG 再还原 64 MiB。以 BF16 计，`HcclReduceScatter` 的 `recvCount` 为 $16\times2^{20}/2=8388608$ 个元素，`HcclAllGather` 的 `sendCount` 同为此值。若传入完整张量元素数，会把接收长度放大四倍。

```mermaid
flowchart TB
    A["四卡各 64 MiB"] --> R["Ring 按 16 MiB 分四片"]
    R --> RS["相邻转发 3 轮，边收边加"] --> AG["随后聚合 3 轮"]
    A --> H["HD 先交换 32 MiB 再交换 16 MiB"]
    H --> D["逆序倍增 16 再 32 MiB"]
    A --> M["FullMesh 直发各目的分片"]
    M --> G["本地归约再分发"]
```

| 算法 | 本例每卡发送 | 影响步时的因素 |
|---|---:|---|
| Ring | $6\times16=96$ MiB | 邻居连接少，长环增加启动轮数 |
| HD，即递归折半倍增 RHD | $32+16+16+32=96$ MiB | 4 轮，非二次幂可能先归并多余 rank 再回送 |
| Mesh 上直接 RS 与 AG | $2\times3\times16=96$ MiB | 同时直连三个对端，需要足够并发与注入带宽 |

### Ring 环形归约

#### 解决什么问题

大桶若集中到单一根节点，根节点容易成为带宽瓶颈。

#### 原理与机制

先逐轮归约不同分片，再沿环聚合。四卡 64 MiB 时每卡两个阶段各发 3 片，共 96 MiB。

#### 适用场景与边界

消息较大时可摊薄多轮启动。以下 A2 语法指定跨 Server 层，单机测量不能据此认定选中了环。

#### 框架中的使用方式

在支持的多机作业启动前设置 `export HCCL_ALGO="allreduce=level0:NA;level1:ring"`。

> **官方参考文档**：[Ring](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/Ring.md) · [算法配置](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_ALGO.md)

### HD 折半倍增

#### 解决什么问题

小桶更容易受轮次和启动延迟限制。

#### 原理与机制

四卡先交换 32、16 MiB，再按逆序交换 16、32 MiB。每卡仍发 96 MiB，轮数从六轮降到四轮。

#### 适用场景与边界

等字节量不保证等时间。五卡 RHD 可先把 rank 1 并到 0，四个有效 rank 做主体交换后再回送给 1。MoE 的变长交换应另查 `sendCounts[src][dst] == recvCounts[dst][src]`，逐对核对偏移和数据类型。

#### 框架中的使用方式

在 A2 跨机对照组设 `export HCCL_ALGO="level0:NA;level1:H-D_R"`。检查算法记录和尾节点额外传输。

> **官方参考文档**：[折半倍增](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/RHD.md) · [算法配置](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_ALGO.md)

### FullMesh 直连交换

#### 解决什么问题

域内全互连时，逐跳转发可能闲置其他直连链路。

#### 原理与机制

每个 rank 同时向各目的端发送相应分片，目的端完成本地归约，再分发结果。

#### 适用场景与边界

端口注入带宽、并发链路与消息大小决定收益。950 的执行器语法与 A2 分开。

#### 框架中的使用方式

950 支持相应分层拓扑时，按官方示例设置 `export HCCL_ALGO="allreduce:sequence{mesh,nhr}"`，分别确认域内 Mesh 和跨域 NHR。

> **官方参考文档**：[AllReduce](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAllReduce.md) · [ReduceScatter](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclReduceScatter.md) · [AllGather](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAllGather.md) · [Ring](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/Ring.md) · [折半倍增](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/RHD.md) · [Mesh](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/Mesh.md) · [算法配置](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_ALGO.md)

### 多层 Clos 上行争用

#### 解决什么问题

跨域多个分片共用一条上行时，用单流峰值推算总耗时会偏低。

#### 原理与机制

```mermaid
flowchart TB
    A["节点 A 四卡，域内 RS"] --> L["叶交换机 A"]
    L --> S1["脊交换机 1"] --> R["叶交换机 B"]
    L --> S2["脊交换机 2"] --> R
    R --> B["节点 B 四卡，对应分片跨域归约"]
    B --> G["域内 AG"]
```

图只画 Multi-NetLayer Clos 的一个方向。NetLayer 标记可用拓扑层，Clos 描述多级互连，算法还须选择各层的通信组和并发流数。两节点各四卡，64 MiB 经域内 RS 后，每节点有四路各 16 MiB 的跨域交换。假定四路同向共享 50 GB/s 上行，单向下界为 $64\times2^{20}/(50\times10^9)=1.34$ ms。若只看单路 16 MiB 会低估四倍。检查叶交换机上行、慢卡与拥塞计数，再决定分层是否有效。

#### 适用场景与边界

仅在选定层仍能连通所有成员时改变拓扑选择。NetLayer 编号应取自实际建域结果。

#### 框架中的使用方式

在支持选层的 950 系列环境，先按默认配置建域，用 `HcclRankGraphGetLayers` 查询每个 rank。假设均有 0 和 2 且层 2 足以连通，另一次作业可用 `export HCCL_USE_NET_LAYER='not(0)'` 对照默认值。显式 `hcclUseNetLayer` 配置优先，适用建域接口下的逻辑超节点 ID 还可能使选层失效。层号不等于物理交换机跳数。

> **官方参考文档**：[HCCL 架构](https://gitcode.com/cann/hccl/blob/master/docs/zh/architecture/architecture-brief.md) · [分层通信](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/hierarchical_comm_principle.md) · [拓扑选层](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_USE_NET_LAYER.md) · [算法配置](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_ALGO.md) · [拥塞诊断](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/switch_congestion_loss.md)

### AIV 通信核展开

#### 解决什么问题

集合操作单跑更快，和向量核并发时却可能拖慢整步。

#### 原理与机制

```mermaid
flowchart LR
    C["同一集合调用"] --> A["AIV 展开和执行"]
    A --> V["与向量算子竞争 Vector Core"]
    C --> S["CCU_SCHED 调度卸载"]
    S --> T["检查 CCU 资源和实际下发模式"]
    V --> N["共享 HBM 与链路"]
    T --> N
```

用相同输入分别量单独计算、单独通信和联合时间。例如向量段单跑 2 ms，AIV 通信单跑 1 ms，并发却需 2.7 ms，净省 0.3 ms。若另一模式通信需 1.3 ms，但并发只需 2.2 ms，整段反而快 0.5 ms。对照时还要固定确定性设置与分桶大小。

#### 适用场景与边界

AIV 与向量计算共享资源，多个通信域并发要核对实际占用。

#### 框架中的使用方式

支持的原语单独设 `export HCCL_OP_EXPANSION_MODE=AIV`，同时记录向量核与集合操作的起止时间。

> **官方参考文档**：[展开模式](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_OP_EXPANSION_MODE.md) · [A2 支持矩阵](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/comm_ops_support_list/comm_ops_support_a2.md) · [任务分析](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/profiling_op_behavior.md)

### CCU_SCHED 调度卸载

#### 解决什么问题

950DT 的向量资源紧张时，希望把部分通信调度工作交给专用单元。

#### 原理与机制

CCU_SCHED 改变通信任务的控制路径，数据仍经过原有链路和内存系统。

#### 适用场景与边界

950DT 可在匹配支持矩阵的独立测试中分别设置 `HCCL_OP_EXPANSION_MODE=AIV` 与 `HCCL_OP_EXPANSION_MODE=CCU_SCHED`。AIV 不宜给多个并发通信域同时全局启用。CCU_MS 资源不足可能退到 CCU_SCHED，再退到 AI CPU。应以实际任务记录为准。910B2 的测量不套用 950DT 的 CCU 配置。

#### 框架中的使用方式

在独立的 950DT 作业设 `export HCCL_OP_EXPANSION_MODE=CCU_SCHED`。检查实际下发模式，再比较并发耗时。

> **官方参考文档**：[展开模式](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_OP_EXPANSION_MODE.md) · [950 支持矩阵](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/comm_ops_support_list/comm_ops_support_950.md) · [A2 支持矩阵](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/comm_ops_support_list/comm_ops_support_a2.md) · [任务分析](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/profiling_op_behavior.md)

## 9. 通信域管理与故障定位

```mermaid
flowchart TB
    A["启动和恢复"] --> G["优化器状态按片走 HCCL"]
    B["训练损失和有效数"] --> R["异步日志归约"]
    R --> W["打印前等待句柄"]
    C["并发 TP、DP 和主机预取"] --> V["映射虚拟通道 VL"]
    V --> Q["按优先级仲裁，检查低优先级积压"]
```

### HCCL 替换 Gloo

#### 解决什么问题

大规模恢复时，主机通信域建链和优化器状态传输可能阻塞启动。

#### 原理与机制

**hccl-replace-gloo。** 大规模 Gloo 建链失败时先核对成员和网卡，再评估 `--disable-gloo-group`。分布式优化器存取可用 `--hccl-slice-size` 限制单片，上限为 bucket_size 除以 DP。以桶含 800 万个计数单位、DP4 为例，上限 200 万，选 50 万需分 4 片。分片越细，临时缓冲越小，启动次数越多。还要验证其余使用 CPU 集合操作的调用点。

#### 适用场景与边界

先排查网卡和成员配置。还有依赖 CPU 集合操作的调用时，需验证替换后的可用路径。

#### 框架中的使用方式

上述 DP4 桶可在 MindSpeed 使用 `--disable-gloo-group --hccl-slice-size 500000`，分别测试保存和恢复。

> **官方参考文档**：[替换 Gloo](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hccl-replace-gloo.md)

### 异步日志归约

#### 解决什么问题

若每个微批都同步等待报表，训练流会被少量统计值阻塞。

#### 原理与机制

**async-log-allreduce。** 开启 `--async-log-allreduce` 后，独立保存报表张量，所有 rank 按相同顺序发起。两卡的损失和及有效数分别为 $(6,3)$、$(4,1)$，报表均值应为 2.5。不要在发起后立刻 `item()`。

#### 适用场景与边界

只推迟日志消费。用于缩放、裁剪或决定是否更新的值必须在对应分支前就绪。

#### 框架中的使用方式

MindSpeed 打开 `--async-log-allreduce`。以下示例在所有参与者上用同一 DP 组。

```python
import torch
import torch.distributed as dist
stats = torch.stack((loss_sum.detach().float(), valid_count.detach().float()))
work = dist.all_reduce(stats, group=dp_group, async_op=True)
run_independent_work()
work.wait()
mean_for_log = stats[0] / stats[1].clamp_min(1)
```

> **官方参考文档**：[异步日志](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-log-allreduce.md)

### AI-QoS 通信隔离

#### 解决什么问题

短 TP 同步遇到大流量 DP 归约，队列等待可能主导层间延迟。

#### 原理与机制

把不同流量映射到虚拟通道，由网络仲裁优先级。

#### 适用场景与边界

**aiqos。** MindSpeed 文档的适用范围是指定 A3 超节点及配套 UB Switch，版本表仍有预期项。D2D 可按组标记，H2D 只支持通道级。VL 隔离网络队列，无法预留 Cube 或 Vector 算力。若 TP 缩短 0.4 ms 却令步尾 DP 多等 0.6 ms，需重新分配优先级。

#### 框架中的使用方式

`--aiqos --aiqos-mode auto` 按流量选择映射。手动示例 `--aiqos --aiqos-mode manual --aiqos-schedule '{tp:high,pp:middle,dp:low}'` 让难隐藏的 TP 优先。

> **官方参考文档**：[替换 Gloo](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hccl-replace-gloo.md) · [异步日志](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-log-allreduce.md) · [AI QoS](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/aiqos.md) · [通信域缓冲](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hccl-group-buffer-set.md)

### HCCL 通信域缓冲

#### 解决什么问题

同时创建多个通信域时，运行时占用可能超过框架张量账本。

#### 原理与机制

按 `HCCL_BUFFSIZE` 文档的共享缓冲模型，单域发送、接收各一份。若四个域各设 200 MB，名义预算为 $4\times2\times200=1600$ MB。只将其中两个域的两侧各减到 64 MB，会少占 $2\times2\times136=544$ MB。不同域可按框架能力单独配置，不能靠改一次全局变量表达两套值。大消息切片增加后要重新计时。DeepEP 的 ElasticBuffer 另算。

#### 适用场景与边界

压缩域缓冲可能增加分段和启动次数。全局修改应在所有 rank 建域前一致完成。

#### 框架中的使用方式

单独测试 `export HCCL_BUFFSIZE=128`，与默认作业比较建域前后空闲容量及大消息带宽。

> **官方参考文档**：[域缓冲](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_BUFFSIZE.md) · [通信域缓冲](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hccl-group-buffer-set.md)

### 建链与执行超时定位

#### 解决什么问题

第一个报错的进程可能只是在等待另一张迟到的卡。

#### 原理与机制

```mermaid
flowchart TB
    A["首个失败时间点"] --> I["建域未完成"]
    I --> R["核对 rank 映射、地址族、网卡与建链"]
    A --> X["已下发集合调用"]
    X --> P["对比各 rank 的组、序号、原语与元素数"]
    P --> D["不同则先查分支、空批和异常退出"]
    P --> S["相同则查迟到卡、前同步、传输与尾同步"]
```

| 时间点 | 证据 | 如何缩小范围 |
|---|---|---|
| 首次建域 | rank table 与实际可见设备、最早失败进程 | 先还原逻辑 rank 到物理卡的映射 |
| 运行中某桶超时 | 同一组的最后一个共同序号 | 对比后一个调用的类型、count、dtype 和提交时间 |
| 调用一致但某卡等待过长 | 对端上一个计算任务、主机日志和链路事件 | 检查是否在发 Ack 前就已发生 OOM 或主机停顿 |

#### 适用场景与边界

按组和序号对齐入口日志。成员、原语或计数不一致时先修执行顺序。

#### 框架中的使用方式

短窗口诊断可用 `export HCCL_ENTRY_LOG_ENABLE=1` 观察调用入口。例如 rank 0 在序号 17 做 RS、rank 1 已跳到 AG，延长执行超时不能恢复这条序列。先找缺少梯度的条件分支，令所有参与者按约定提供对应输入。建链和执行超时分别查看 `HCCL_CONNECT_TIMEOUT`、`HCCL_EXEC_TIMEOUT`。

> **官方参考文档**：[域缓冲](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_BUFFSIZE.md) · [入口日志](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_ENTRY_LOG_ENABLE.md) · [建域过程](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/fault_diagnosis/comm_domain_init_flow.md) · [参数一致性](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/fault_diagnosis/param_consistency_check_EI0005.md) · [执行超时](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/fault_diagnosis/notify_wait_timeout_EI0002.md) · [建链超时](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_CONNECT_TIMEOUT.md) · [执行超时](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_EXEC_TIMEOUT.md)

## 10. 步尾归约与四卡实测

### 异步梯度归约

#### 解决什么问题

若最后一层梯度产生后才统一下发 RS，全部梯度同步时间都暴露在步尾。

#### 原理与机制

按反向就绪顺序组桶。某桶的最后一个贡献写入后，下发该桶的归约，计算流继续生成下一桶。若同组其他卡迟到，先发起的卡仍会在通信流上等待。

#### 适用场景与边界

适合多卡数据并行且有独立反向计算可覆盖通信的情况。累积时先确认哪些微批真正同步。归约完成前保留输入，范数裁剪和更新必须读取最终梯度。DualPipeV 排除此开关。

#### 框架中的使用方式

MindSpeed 在 `--use-distributed-optimizer` 基线上追加 `--overlap-grad-reduce`。对照第一桶 RS 的发起时刻和最后一桶完成时刻，防止只看到提前发起就认定步时缩短。

> **官方参考文档**：[异步归约](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp.md) · [分片更新](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md)

### 参数聚合预取

#### 解决什么问题

优化器只更新本地参数分片。如果下一步等所有层重新聚合后才开始计算，最后一层的等待也会推迟第一层。

#### 原理与机制

按消费顺序还原参数，首层就绪便开始前向，后续桶的 AG 与当前层计算并行。若相邻两桶各 256 MiB，同时驻留的完整输出就需要 512 MiB。

#### 适用场景与边界

分桶次序应与前向消费次序相符。非首流水级也要检查第一层究竟等待哪个桶。不要在 MindSpeed legacy 的主权重复用路径同时开启。

#### 框架中的使用方式

在前节的分布式优化器和梯度归约重叠基础上添加 `--overlap-param-gather`。按参数全名对齐更新完成、AG 发起、AG 完成和第一次读四个事件。

> **官方参考文档**：[参数聚合](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp-param-gather.md) · [参数副本复用](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/reuse-fp32-param.md)

### 梯度分桶与暴露时间

#### 解决什么问题

所有集合操作的耗时之和可能远大于实际拖慢训练的部分。

#### 原理与机制

[910B2 微基准](../06-benchmarks/01-operator-rsi-and-910b2-calibration.md)按完整逻辑消息除以各次最慢 rank 耗时的中位数计算带宽。下面只取三档。

| 参与卡数 | 逻辑张量大小 | `AllReduce` (中位 ms / 有效 GB/s) | `ReduceScatter` (中位 ms / 有效 GB/s) | `AllGather` (中位 ms / 有效 GB/s) |
| :---: | :---: | :---: | :---: | :---: |
| 2 卡 | `4 MiB` | `0.440 ms` / `9.54 GB/s` | `0.323 ms` / `12.98 GB/s` | `0.272 ms` / `15.45 GB/s` |
| 2 卡 | `64 MiB` | `3.443 ms` / `19.49 GB/s` | `2.100 ms` / `31.96 GB/s` | `1.555 ms` / `43.16 GB/s` |
| 2 卡 | `256 MiB` | `13.052 ms` / `20.57 GB/s` | `7.775 ms` / `34.52 GB/s` | `5.645 ms` / `47.55 GB/s` |
| 4 卡 | `4 MiB` | `0.445 ms` / `9.42 GB/s` | `0.332 ms` / `12.65 GB/s` | `0.291 ms` / `14.43 GB/s` |
| 4 卡 | `64 MiB` | `1.976 ms` / `33.96 GB/s` | `1.223 ms` / `54.88 GB/s` | `0.934 ms` / **`71.87 GB/s`** |
| 4 卡 | `256 MiB` | `8.122 ms` / `33.05 GB/s` | `4.912 ms` / `54.65 GB/s` | `3.209 ms` / **`83.64 GB/s`** |

双卡 64 MiB，RS 加 AG 约 3.655 ms，略慢于单次 AR 的 3.443 ms。若拆分后能多隐藏 0.212 ms 以上，且计算不变慢，才有净收益。小消息可比较折半倍增和全连接直发，大消息可比较 ring 和分层路径。不要用大桶带宽外推几 KiB 的 TP 延迟。

```mermaid
sequenceDiagram
    participant C as 反向计算
    participant R as HCCL
    participant U as 优化器
    C->>R: 桶 0 就绪
    C->>C: 计算桶 1 梯度
    R-->>C: 桶 0 输入可释放
    C->>R: 桶 1 就绪
    R-->>U: 分片归约完成
    U->>U: 全局范数可用后更新
    U->>R: 聚合新权重
    R-->>C: 下一步可读
```

若通信使用 AIV，先比较相同矩阵与向量核在单独和并发执行时的耗时。950DT 的 32C64V 配置中，CCU 路径可改变控制工作占用，HBM 与网络竞争仍可能存在。跨节点若每机 $g$ 卡、共 $n$ 机，先在机内 RS，再对对应的 $M/g$ 字节分片跨机 AR，最后机内 AG。令 $R(p,x)=(p-1)\alpha+(p-1)x/(pB)$，未流水时约为

$$
2R_{\rm local}(g,M)+2R_{\rm inter}(n,M/g).
$$

其中跨机带宽按同时发流的实际份额分配。若桶要求各 rank 等长且每片按 512 B 对齐，可填充至 $512g\lceil M/(512g)\rceil$ 字节，填充位不参与范数。调大通信缓冲区前要计入所有同时存在的通信域。

#### 适用场景与边界

v4.4 的 T06 短档**模拟轨迹**中，逐参数、强对照和六桶方案分别有 12736、796 和 12 次集合通信。最后一项为 6 RS 加 6 AG。暴露时间由 4698.99 降至 11.91 ms，模型估计隐藏 131.81 ms，重叠率 $131.81/(131.81+11.91)=91.71\%$。真机端到端吞吐不能证明同样的重叠率，需要单独采集时间线。

#### 框架中的使用方式

MindSpeed 在 `--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather` 基线上试 `--reset-bucket-group-order`，对齐最后一次 RS 和首次参数读取。

> **官方参考文档**：[分析流程](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/analysis_flow.md) · [快慢卡分析](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/slow_fast_card_analysis.md) · [缓冲预算](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_BUFFSIZE.md) · [桶顺序](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/reset-bucket-group-order.md)

### T04 四卡切分选择

#### 解决什么问题

同样是四张 910B2，切分轴会改变矩阵形状、通信次数和流水空闲。

#### 原理与机制

Qwen3-8B 共 36 层，$G=16,S=2048$。三组都启用全层重算、八块 CE 和融合核。下表摘自[本地训练报告](../06-benchmarks/02-pretraining-t01-t06.md)。

| 拓扑 | 微批大小 / 累积次数 | 每卡分配 / 预留 GiB | 两轮中位 ms | 输入 tok/s |
|---|---:|---:|---:|---:|
| PP2-DP2 | 1 / 8 | 42.61 / 45.56 | 6304.0 / 6305.7 | 5197.3 |
| TP2-DP2 | 1 / 8 | 46.76 / 52.63 | 5595.3 / 5595.3 | 5856.4 |
| DP4 | 4 / 1 | 46.44 / 51.34 | 2853.0 / 2848.5 | 11494.5 |

#### 适用场景与边界

PP2 每级 18 层，理想 1F1B 气泡为 $1/9$，实测还包含阻塞收发和词表投影失衡。TP2 每层交换激活。DP4 把每卡四条样本合成一个微批，少了层内集合通信，也改变了矩阵形状。DP 对 PP 的配对倍率为 2.213×，对 TP 的 1.963× 来自不同批次，只作描述。

#### 框架中的使用方式

在四卡 MindSpeed-LLM 配方中独立测试 `--pipeline-model-parallel-size 2` 和 `--tensor-model-parallel-size 2`，另一轴设 1，双轴均为 1 时为 DP4。保持全局批量 16，按表重新计算累积次数。这是拓扑对照，表中数字来自本地实现。

> **官方参考文档**：[流水并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-parallel.md) · [张量并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/tensor-parallel.md)

### T04 懒梯度桶与第二步溢出

#### 解决什么问题

DP4 原实现首步成功，第二步在 CE 完成后从隐状态反传，申请 386 MiB 失败。当时框架可见容量约 60.96 GiB，rank 0 分配与预留峰值为 58.75 和 59.80 GiB。仅凭两项峰值无法反推出失败瞬间的可用连续块。修复保留原微批和 12 桶，在反向第一次收到梯度时才申请桶，启动下一桶归约前等待上一桶完成，释放完整输入，只留分片。第二步仍能按原尺寸运行，是这次修改最直接的证据。

#### 原理与机制

```mermaid
flowchart TB
    A["第 1 步更新创建常驻状态"] --> B["第 2 步 CE 后开始反向"]
    B --> C["提前持有完整桶，申请 386 MiB 失败"]
    B --> D["首个梯度到达才申请对应桶"]
    D --> E["等待上一桶 RS 完成"]
    E --> F["释放旧完整输入，只留下分片"]
    F --> G["提交当前桶 RS，末桶也须等待"]
```

#### 适用场景与边界

这里限制的是在途归约数，正在填充的桶仍可能与上一个输入并存。若一个 256 MiB 桶均分四卡，完成后只留 64 MiB，单桶逻辑驻留减少 192 MiB，不能直接乘 12 当作实测峰值降幅。复现实验应覆盖创建状态后的第二步和稳态，记录各 rank 首次分配、RS 完成与最后引用释放三个时刻。

#### 框架中的使用方式

```python
# 生存期伪代码，假定一个桶的全部贡献按计划到齐
pending = None
for bucket in backward_order:
    full = allocate_on_first_grad(bucket)
    fill_until_ready(full, bucket)
    if pending is not None:
        pending.wait_and_release_input()
    pending = launch_rs_keep_input_alive(full, bucket.shard)
    del full
if pending is not None:
    pending.wait_and_release_input()
```

本例是本地 Step-2 OOM 修复。框架侧可用 `--use-distributed-optimizer --overlap-grad-reduce` 采集对照。要实现懒分配，仍需在梯度钩子中按上面的顺序申请和释放。

> **官方参考文档**：[分片更新](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md) · [异步归约](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp.md) · [跨流缓冲复用](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/fsdp_compute_stream_allocation.md)

## 11. 从并行方案定位框架调用

T04 的四卡对照要分两次复现。先固定全局批量，比较切分轴改变后的矩阵形状和通信量。再固定 DP4、微批 4 和 12 个桶，检查第二步从 CE 返回后哪个桶先申请、哪个事件允许释放。只有第二次对照能隔离懒分配的贡献。

[下一章](03-frameworks-mindspeed-torchtitan.md)把分片、通信和内存生存期对应到 MindSpeed 与 TorchTitan 的实现。
