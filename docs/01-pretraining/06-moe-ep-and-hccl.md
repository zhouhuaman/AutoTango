# 1.6 MoE 专家并行与 HCCL 通信

承接 [1.5 上下文并行与流水线调度](05-context-and-pipeline-parallel.md)，本章深入大规模 MoE 专家并行（DeepEP / MoonEP / HMC MegaMoE / 热专家复制 / 前瞻路由）、HCCL 拓扑与 CCU 卸载及步尾归约四卡实测。

## 6. MoE 专家并行与通信加速

### EP 专家分派与回收

#### 解决什么问题

平均发送量掩盖了路由热点。即使所有源卡处理相同的 token 数，接收端仍可能不均衡。

#### 原理与机制

```mermaid
flowchart TB
    A["Rank 0 · 源令牌 x"] -->|路由权重 0.7| B["Rank 1 · 专家 E1"]
    A -->|路由权重 0.3| C["Rank 2 · 专家 E2"]
    D["Rank 3 · 源令牌 y"] -->|发往同一个 E1| B
    B -->|只取 x 对应行| F["Rank 0 收回 E1 的结果 u"]
    B -->|按映射送回 y 的结果| G["Rank 3"]
    C --> H["Rank 0 收回 E2 的结果 v"]
    F --> Z["x 的输出 = 0.7 × u + 0.3 × v"]
    H --> Z
```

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

```mermaid
flowchart TB
    A["Rank 0 · 令牌 x 命中 E0 和 E1"] --> M["MoE MC2 适配层接管本次交换"]
    M -->|Dispatch 本地行| B["Rank 0 上的 E0 计算 x"]
    M -->|Dispatch 跨卡行| C["Rank 1 上的 E1 计算 x"]
    B -->|本地结果| D["Combine 回到 Rank 0"]
    C -->|远端结果| D
    D --> F["恢复 x 的行号并按路由分数合并"]
    X["若另开独立 AllToAll 重叠"] -.-> Y["同一次交换被重复调度，配置冲突"]
    Y -.->|关闭冲突开关| M
```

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

```mermaid
flowchart TB
    A["Rank 0 · 1700 行"] --> X["E0 处理 900 行"]
    A --> Y["E1 处理 800 行"]
    B["Rank 1 · 300 行"] --> Z["E2 处理 200 行"]
    B --> W["E3 处理 100 行"]
    X --> C["Rank 0 · 900 + 100 = 1000"]
    W -->|迁到卡 0| C
    Y -->|迁到卡 1| D["Rank 1 · 200 + 800 = 1000"]
    Z --> D
    C --> S["专家 ID 不变，更新权重、梯度、优化器与存档的归属"]
    D --> S
```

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

```mermaid
sequenceDiagram
    participant A as Rank 0 来源卡
    participant E as ElasticBuffer
    participant B as Rank 4 远端专家
    Note over A,E: 2048 输入行按 Top8 产生 16384 次指派
    A->>E: 激活、专家编号与分数
    E->>E: 保存该分支的路由 handle
    E->>B: Dispatch 发往此专家的行与分数
    B->>B: 对收到的行做分组计算
    B-->>E: 专家输出
    E-->>A: Combine 按映射送回
    A->>E: 输出梯度
    E->>B: Combine 反向复用原路由
    B-->>E: 专家反向结果
    E-->>A: Dispatch 反向返回输入及所需分数梯度
```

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

```mermaid
sequenceDiagram
    participant A as 节点 A 的 Rank 0
    participant B as 节点 B 的 Rank 4
    Note over A,B: 原始路径，热专家 E 在 Rank 4
    A->>B: 2048 行输入共 8 MiB
    B-->>A: 结果 8 MiB
    Note over A,B: MoonEP 路径，逻辑专家仍为 E
    A->>A: 路由计数命中热点，分配虚拟副本
    B-->>A: 预取 W13 与 W2 共 9 MiB
    A->>A: 本地分发、计算、回收
    Note over A,B: 此例前向少传 7 MiB
    A-->>B: 反向另将副本 dW 归回原卡
```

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

```mermaid
flowchart TB
    A["Rank 0 · 激活 X、路由分数、专家 ID"] --> D
    B["各卡本地 W13 与 W2"] --> E
    subgraph H["HMC MegaMoE 融合执行器"]
        D["按 ID 分发到目标卡"] --> E["Rank 0 和 Rank 1 分别算本地专家"]
        E --> F["按原行回收并合并"]
    end
    F --> G["Rank 0 · 对齐输出、dX 和 dW"]
    G --> Q{"同一分支图外还有 Dispatch 和 Combine 吗"}
    Q -->|有| X["追查重复包装的 dispatcher"]
    Q -->|无| Y["核对融合执行器内部耗时"]
```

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

```mermaid
flowchart TB
    A["八卡 HSDP · 稠密层始终两份副本"] --> B["追踪同一逻辑专家 E0"]
    B -->|保留常驻副本| C["对应两卡各存完整 E0"]
    B -->|关闭常驻副本| D["EFSDP Rank 0 · E0 上半"]
    B -->|关闭常驻副本| E["EFSDP Rank 1 · E0 下半"]
    D --> G["计算前 AG 还原 E0"]
    E --> G
    G --> H["计算后再分片，核对节省的常驻量和 AG 耗时"]
```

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

```mermaid
sequenceDiagram
    participant F as 仅前向录制
    participant Q as 专家编号队列
    participant T as 训练重放
    F->>Q: 依次保存步 51 和 52 的专家 ID
    par 向前录制
        F->>Q: 追加步 53 的 ID
    and 消费队首
        Q-->>T: 取出步 51 的 ID
        T->>T: 用当前参数重算分数并反向
    end
    Note over Q,T: 只固定专家选择，分数和梯度随更新变化
```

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

```mermaid
flowchart TB
    subgraph RS["ReduceScatter · 跟踪 16 MiB 的片 A"]
        A["Rank 0 · A0"] -->|第 1 轮| B["Rank 1 · 加 A1"]
        B -->|第 2 轮| C["Rank 2 · 加 A2"]
        C -->|第 3 轮| D["Rank 3 · 加 A3 得到总和"]
    end
    subgraph AG["AllGather · 已归约的 A 沿同一方向传递"]
        E["Rank 0 收齐 A"] -->|第 5 轮| F["Rank 1 收齐 A"]
        F -->|第 6 轮| G["Rank 2 收齐 A"]
    end
    D -->|第 4 轮| E
    G --> H["另外三片错位并行，每卡共发 6 × 16 MiB"]
```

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

```mermaid
flowchart TB
    S["四卡各有 A、B、C、D 四片"] --> A["第 1 轮 · 0 与 2、1 与 3 各交换 32 MiB"]
    A --> B["Rank 0、1 留 AB 部分和"]
    A --> C["Rank 2、3 留 CD 部分和"]
    B -->|第 2 轮互换 16 MiB| D["Rank 0 得 A 总和，Rank 1 得 B 总和"]
    C -->|第 2 轮互换 16 MiB| E["Rank 2 得 C 总和，Rank 3 得 D 总和"]
    D -->|第 3 轮互换 16 MiB| F["Rank 0、1 各有 AB"]
    E -->|第 3 轮互换 16 MiB| G["Rank 2、3 各有 CD"]
    F --> H["第 4 轮恢复首轮配对，互换 32 MiB"]
    G --> H
    H --> I["所有卡都持有归约后的 ABCD"]
```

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

```mermaid
flowchart TB
    A["Rank 0 留 A0"] --> S["Rank 0 对片 A 求和"]
    B["Rank 1"] -->|直送 A1| S
    C["Rank 2"] -->|直送 A2| S
    D["Rank 3"] -->|直送 A3| S
    S -->|直发总和 A| E["Rank 1 · 已归约 B"]
    S -->|直发总和 A| F["Rank 2 · 已归约 C"]
    S -->|直发总和 A| G["Rank 3 · 已归约 D"]
    E -->|返回 B| R["Rank 0 拼齐 ABCD"]
    F -->|返回 C| R
    G -->|返回 D| R
```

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
    A["Rank 0 · 16 MiB"] --> L["同一叶交换机"]
    B["Rank 1 · 16 MiB"] --> L
    C["Rank 2 · 16 MiB"] --> L
    D["Rank 3 · 16 MiB"] --> L
    L -->|"共享上行 50 GB/s"| S["脊交换机"]
    S --> T["对端接收共 64 MiB"]
    T --> M["单向至少 1.34 ms"]
```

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

```mermaid
flowchart TB
    S["950DT · 相同集合调用"] -->|AIV| A["Vector Core 展开通信任务"]
    V["并发向量算子"] -->|争用| A
    S -->|CCU_SCHED| C["CCU 负责通信调度"]
    C -->|资源不足时核查回退| F["AI CPU 调度"]
    A --> D["Rank 0 读取发送缓冲"]
    C --> D
    F --> D
    D -->|同一物理链路| R["Rank 1 写接收缓冲"]
    R --> T["核实实际模式，比较计算与通信共同结束的时间"]
```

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

```mermaid
flowchart TB
    A["恢复时 Gloo 建链阻塞"] --> B{"成员与网卡是否正确"}
    B -->|否| C["先修正地址或成员表"]
    B -->|是| D["检查 CPU 集合调用是否仍有可用路径"]
    D -->|可替换| E["DP4 分摊 800 万单位，每卡 200 万"]
    E --> F["HCCL 每片选 50 万，共 4 片"]
    F --> G["依次传输片 0、1、2、3"]
    G --> H["核对保存与恢复后的状态，比较峰值和启动次数"]
```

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

```mermaid
sequenceDiagram
    participant A as Rank 0
    participant G as DP 通信流
    participant B as Rank 1
    A->>G: 独立报表，损失和 6、有效数 3
    B->>G: 同序发起，损失和 4、有效数 1
    par 异步求和
        G->>G: 两列分别归约为 10 和 4
    and 训练继续
        A->>A: 独立计算，暂不读取标量
        B->>B: 保留报表张量
    end
    A->>G: 打印前等待句柄
    G-->>A: 用全局损失和除以有效数，均值 2.5
```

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

```mermaid
flowchart TB
    T["TP 短同步"] --> A["共用队列"]
    D["DP 大桶"] --> A
    A -->|DP 先入队| X["TP 等待，下一层无法启动"]
    T --> H["高优先级 VL"]
    P["PP 激活收发"] --> M["中优先级 VL"]
    D --> L["低优先级 VL"]
    H --> S["UB Switch 在共享链路上仲裁"]
    M --> S
    L --> S
    S --> Y["TP 少等 0.4 ms"]
    S --> Z["若步尾 DP 多等 0.6 ms，重新分配优先级"]
```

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

```mermaid
flowchart TB
    A["单卡四个通信域"] --> B["域 0、1 各有发送 200 MB 和接收 200 MB"]
    A --> C["域 2、3 各有发送 200 MB 和接收 200 MB"]
    B -->|800 MB| D["初始合计 1600 MB"]
    C -->|800 MB| D
    B -->|保持 800 MB| F["调整后合计 1056 MB"]
    C --> E["仅这两域改为每侧 64 MB"]
    E -->|256 MB| F
    D --> G["少占 544 MB，复测大消息分段次数"]
    F --> G
```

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

```mermaid
sequenceDiagram
    participant A as Rank 0 反向
    participant G as RS 通信流
    participant B as Rank 1 反向
    Note over A,B: 统一提交时，两个桶都要等反向结束
    A->>G: 桶 0 最后一次写入完成
    par 计算下一桶
        A->>A: 产生桶 1 梯度
    and 等齐参与者
        B->>G: 迟到的桶 0
        G->>G: 对桶 0 做 ReduceScatter
    end
    G-->>A: 桶 0 归约完成后可复用输入
    A->>G: 桶 1 就绪
    B->>G: 桶 1 就绪
    G-->>B: 返回本地分片
    G-->>A: 返回本地分片
    Note over A,B: 末桶完成后才可用最终梯度裁剪和更新
```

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

```mermaid
sequenceDiagram
    participant U as 各卡优化器
    participant G as AllGather 流
    participant C as 前向计算流
    Note over G,C: 若先聚合全部参数，首层也要等末桶
    U->>G: 首桶各分片已更新
    G-->>C: 首层权重 256 MiB 就绪
    par 首层消费
        C->>C: 读取首桶并执行前向
    and 预取次桶
        U->>G: 次桶各分片已更新
        G->>G: 再聚合 256 MiB
    end
    Note over G,C: 两桶同时完整驻留时共 512 MiB
    G-->>C: 次桶就绪事件
    C->>C: 第二层首次读取
```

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

```mermaid
flowchart TB
    S["双卡 64 MiB · 假定计算耗时不变"] --> A["AllReduce · 3.443 ms"]
    S --> B["ReduceScatter · 2.100 ms"]
    B --> C["AllGather · 1.555 ms"]
    C --> D["合计 3.655 ms"]
    A --> E["拆分多花 0.212 ms"]
    D --> E
    E -->|多隐藏 0.1 ms| F["仍慢 0.112 ms"]
    E -->|多隐藏 0.3 ms| G["若计算不变，可省 0.088 ms"]
```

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

```mermaid
flowchart TB
    G["四卡处理 16 条样本，每条 2048 行"] --> P["PP2 × DP2 · 每副本累积 8 次"]
    G --> T["TP2 × DP2 · 每副本累积 8 次"]
    G --> D["DP4 · 每卡一次处理 4 条"]
    P --> P1["每对卡先后算 18 层，级间传激活"]
    T --> T1["每对卡协作 36 层，层内交换激活"]
    D --> D1["四卡各自算 36 层，跨卡归约梯度"]
    P1 --> P2["5197.3 tok/s"]
    T1 --> T2["5856.4 tok/s"]
    D1 --> D2["11494.5 tok/s"]
```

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

[下一章](07-mindspeed-llm-deep-dive.md)把分片、通信和内存生存期对应到 MindSpeed 与 TorchTitan 的实现。
