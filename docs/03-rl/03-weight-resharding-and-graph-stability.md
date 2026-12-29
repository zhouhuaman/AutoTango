# 3.3 控制器、权重重切分与图地址稳定

[上一章](01-grpo-ppo-math-and-lifecycle.md)要求行为概率属于实际采样的策略。分布式系统还要回答一个问题。优化器已经完成更新时，采样图下一次读到的是哪一份权重？版本号、存储地址和数据写入事件给出三种不同的信息，少了任何一种都可能读到旧值。

## 技术点全景关系与组合决策

以一次严格同步更新为基线。控制器发出工作，轨迹沿经验通道流向训练，权重反向流到采样端。最后一个必需的完成事件决定下轮何时能开始。

```mermaid
flowchart TB
    A["角色摆位"] --> B["版本化 Rollout"] --> C["经验与奖励"] --> D["分片更新"] --> E["权重重切分"] --> F["安装与下一轮"]
    B -.->|"依赖 requires"| X00["全组确认同一版本"]
    B -.->|"协同 synergy"| X01["LPT 平衡长尾"]
    B -.->|"互斥 excludes"| X02["零滞后下用旧版抢跑"]
    D -.->|"依赖 requires"| X10["同题奖励已齐"]
    D -.->|"协同 synergy"| X11["分桶归约与卸载"]
    D -.->|"互斥 excludes"| X12["提前覆盖反向读者"]
    E -.->|"依赖 requires"| X20["源目标切片表"]
    E -.->|"协同 synergy"| X21["常驻 Worker 与 HCCL"]
    E -.->|"互斥 excludes"| X22["换址后复用旧图"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| 版本化 Rollout | 全组确认同一版本 | LPT 平衡长尾 | 零滞后下用旧版抢跑 |
| 分片更新 | 同题奖励已齐 | 分桶归约与卸载 | 提前覆盖反向读者 |
| 权重重切分 | 源目标切片表 | 常驻 Worker 与 HCCL | 换址后复用旧图 |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 刷新超过半轮 | 先拆主机往返，再比直传和固定地址 | 统计完整更新与重捕获，防止计时迁移 |
| 共卡切换 OOM | IntegratedWorker、分阶段 Offload | 在切换点查两套状态是否同时存活 |
| 采样慢卡拖尾 | 已知预算用 LPT，可暂停任务用 Partial Rollout | 核对轨迹集合、版本和随机流 |
| 工具多轮与异步经验 | 列式通道、完整组门槛、版本水位 | 失去动作掩码或行为概率就拒收 |

## 控制器与数据通道

### 八步时间线归因

#### 解决什么问题

同是 5888 个响应 token，R02 基线只看训练更新会漏掉一半以上时间。

#### 原理与机制

```mermaid
flowchart LR
    subgraph T["R02 A 每轮 8 步"]
        A["卡甲分段计时"] --> M["每步按慢卡计时"]
        B["卡乙分段计时"] --> M
    end
    M --> G["生成 13344.0 ms"]
    M --> S["打分与优势 2928.4 ms"]
    M --> U["训练 3783.9 ms"]
    M --> R["刷新 26164.9 ms"]
    G & S & U & R --> W["合计 46221.2 ms"]
    R -.-> X["刷新占 56.6%"]
```

下表取自[本地 910B2 报告](../06-benchmarks/03-rl-r01-r05.md)。每轮重启后更新 8 次，每轮计 5888 个有效响应 token。每步取较慢 rank 的四段，再按轮累计。A 为朴素版，S 为已优化的共置对照，B 为候选。B 列是四轮平均，配对倍率只使用各自的两轮 B。

| 任务与版本 | 生成 ms | 打分与优势 ms | 训练更新 ms | 刷新 ms | 合计 ms |
|---|---:|---:|---:|---:|---:|
| R02 A | 13344.0 | 2928.4 | 3783.9 | 26164.9 | 46221.2 |
| R02 S | 7484.5 | 2089.4 | 3316.8 | 841.4 | 13732.2 |
| R02 B | 7523.8 | 297.7 | 2950.0 | 791.7 | 11563.2 |
| R03 A | 18267.8 | 11834.6 | 5706.2 | 27840.3 | 63648.8 |
| R03 S | 7859.3 | 3105.6 | 5234.0 | 838.7 | 17037.5 |
| R03 B | 9389.0 | 997.9 | 4249.3 | 792.8 | 15429.0 |

#### 适用场景与边界

R02 A 的刷新占 $26164.9/46221.2=56.6\%$。即使训练更新完全免费，也只能得到 $46221.2/(46221.2-3783.9)\approx1.089$ 倍。到了 S，刷新已降到约 6.1%，此时再优化传输，收益受到不同上限约束。R03 B 的生成甚至慢于 S，合计时间仍下降，差别主要在打分和训练。

#### 框架中的使用方式

沿用 verl 的 `data.train_batch_size=8 actor_rollout_ref.rollout.n=4` 做规模对照。各阶段取较慢 rank，八步合计再求有效吞吐。

> **官方参考文档**：[阶段指标](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md) · [跨角色采集](https://github.com/volcengine/verl/blob/main/docs/perf/verl_profiler_system.md)

### 单控多执行器架构

#### 解决什么问题

双卡运行 32 条轨迹，按错误的并行轴分派会丢掉一半输入或重复收集。

#### 原理与机制

HybridFlow 将算法顺序交给控制器，将设备计算交给 Worker。

把同一段算法拆成两张图。控制流决定下一步哪些角色可以启动、输入来自哪一批、何时需要等返回值。计算流由角色内部的并行组执行，决定谁切输入、谁做集合通信、结果以什么次序回到调用者。单控制器只需发起一次逻辑调用，TP 组的所有成员仍必须按相同顺序进入集合通信。

```mermaid
flowchart TB
    subgraph Ctrl["Control Flow"]
        D["Driver 跨角色依赖"] --> W["WorkerGroup 绑定与派发"]
        W --> U["收集结果或句柄"]
    end
    subgraph Comp["Computation Flow"]
        A["DP 0 的 16 条轨迹"] --> P["本地模型并行前向"]
        B["DP 1 的 16 条轨迹"] --> Q["本地模型并行前向"]
        P <-->|"更新时归约梯度"| Q
    end
    W --> A
    W --> B
    P --> U
    Q --> U
    U --> D
```

#### 适用场景与边界

将这类方法挂到注册的 Worker 上，装饰器声明批的分发与收集方式。`ONE_TO_ALL` 适合相同初始化参数。上图假设两张 910B2 各为一个 TP1 副本，预先展开 8×4 条后按 DP 切分。若改成一个 TP2 组，应把同一批输入送给两个协作 rank，只收一份逻辑输出。把它误作 DP2 会同时破坏注意力归约和轨迹计数。排查时打印每个进程看到的轨迹 ID 集合，先检验副本间不重不漏，再检验组内一致。

#### 框架中的使用方式

```python
# verl 单控接口示例，engine 为已初始化的本地执行器
from verl.single_controller.base.decorator import Dispatch, register

class RolloutMethods:
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts):
        return self.engine.generate_sequences(prompts)
```

> **官方参考文档**：[HybridFlow](https://github.com/volcengine/verl/blob/main/docs/hybrid_flow.rst) · [单控制器](https://github.com/volcengine/verl/blob/main/docs/single_controller.rst) · [派发枚举](https://github.com/volcengine/verl/blob/main/verl/single_controller/base/decorator.py)

### Ray 对象存储序列化

#### 解决什么问题

Ray 可以编排角色、发送版本号和任务句柄。若把每个参数经主机序列化再传给另一个进程，还要为设备同步、拷贝和对象管理付费。本地 R02 A 用逐张量 CPU 字节序列化模拟这条路径，实验没有运行真实 Ray 调度器。因此测得的 26164.9 ms 不能称为 Ray 自身开销。

#### 原理与机制

```mermaid
flowchart TB
    A["训练分片"] --> U["还原采样所需权重"]
    U --> H["主机拷贝与序列化"]
    H --> T["写入独立副本"]
    U --> B["设备分桶传输"]
    B --> T
    U --> V["共享设备视图"]
    V --> P["发布版本"]
    T --> P
```

对串行传输，设每份权重 $M$ 字节，分为 $n$ 个对象，每个有固定代价 $\alpha$。估计一次刷新时间

$$
T_{\rm refit}\simeq T_{\rm gather}+n\alpha+
M/B_{\rm D2H}+T_{\rm serialize}+T_{\rm transport}
+M/B_{\rm H2D}+T_{\rm install}.
$$

1.7B 权重占 $1720574976\times2=3441149952$ B。假设两个方向各有 25 GB/s，纯拷贝往返约 275.3 ms。R02 A 平均每步刷新约 3270.6 ms。差值还含聚合、逐张量转换和等待。若使用异步分桶，不能把所有分段耗时照加，应追踪最后一个供下游消费的桶。

#### 适用场景与边界

Ray ObjectStore 可以保存批数据和对象引用，同机部分对象能零拷贝读取。设备参数先转 CPU 再序列化这条路径才承担上式的往返成本。常驻 Worker 可以让控制器只传桶号、版本和完成句柄，设备侧用 HCCL 收发，或在运行时支持的同机进程间导出和导入 IPC 句柄。不能跨进程直接传裸指针。

#### 框架中的使用方式

在 verl 的 `@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)` 边界抓取批量、对象大小和等待。用只带版本号的控制消息测固定成本。

> **官方参考文档**：[远程调用](https://github.com/volcengine/verl/blob/main/docs/single_controller.rst) · [经验数据通道](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md) · [派发枚举](https://github.com/volcengine/verl/blob/main/verl/single_controller/base/decorator.py)

### 常驻进程与 HCCL 直传

#### 解决什么问题

逐参数通过主机往返，1.7B 单步只算拷贝就可能超过 275 ms。

#### 原理与机制

```mermaid
sequenceDiagram
    participant T as 训练进程
    participant H as HCCL
    participant R as 采样进程
    T->>R: 发送版本、切分轴、类型和偏移
    R-->>T: 清单匹配，目标桶就绪
    loop 按清单逐桶直传
        T->>H: 提交连续源桶
        H->>R: 写入对应分片
        H-->>T: 本次源桶读取完成后才允许复用
    end
    R->>R: 等全部写完后发布新版本
```

独立进程可以用 HCCL 广播或点对点传输连续分桶。先交换参数清单、切分轴、类型、偏移和版本，再搬运数据。IPC 可以共享可访问的设备存储，但要维持所有者生命周期，处理访问权限和完成事件。发件方提前复用源桶，收件方可能拿到两个版本的混合数据。

#### 适用场景与边界

HCCL 需要通信组成员按序参与。IPC 需要运行时能导出存储及事件，不能把地址整数当作句柄。

#### 框架中的使用方式

在 verl 分离采样配方设 `actor_rollout_ref.rollout.checkpoint_engine.backend=nccl`。昇腾适配识别为 HCCL，检查广播时间。IPC 是另一种实现路径。

> **官方参考文档**：[分片直传](https://github.com/volcengine/verl/blob/main/docs/advance/sharded_p2p_weight_sync.md) · [昇腾通信后端](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md)

## 权重重切分与图捕获

### 三维混合引擎与直传

#### 解决什么问题

FSDP2 的扁平切片与推理 TP 的按头切片不一一对应，直接交换 rank 号会错位。

#### 原理与机制

混合并行引擎可以按训练与推理拓扑的交集直接重分片。FSDP2 若每次聚合后还原完整参数，采样器可暂时使用同一个模块。R02 B 在双卡上每 5 层分组并另设根组，异步提交多个聚合后等待，前向后保留到反向结束。省掉了独立采样副本，但下次聚合可能得到不同的基地址。

```mermaid
flowchart TB
    A["优化后的本地分片"] --> F["FSDP2 按层聚合"]
    F --> G["检查本轮完整参数地址"]
    A --> H["3D HybridEngine 计算源与目标交集"]
    H --> D["本地复用或跨卡发送缺片"]
    A --> Z["ZeRO-2 主权重回写 BF16 片"]
    Z --> B["AllGather 到六个固定桶"]
    G --> R["等待最后写入后采样"]
    D --> R
    B --> R
```

3D-HybridEngine 可以把训练 rank 写作 `(dp, pp, tp)`。先按 PP 选层，再按 TP 确定参数区间，最后在等价 DP 副本中选离目的地近的源。若张量的两个 TP 切片各 8 MiB，目标已持有前半且格式一致，补齐只缺 8 MiB。若训练是 FSDP2 平铺分片，必须先根据原形状还原各片的全局偏移，不能拿 DP 编号直接当作目标 TP 编号。

#### 适用场景与边界

分离部署还有另一条路径。verl 的 `sharded_p2p` 让发送者直接写目标所需分片，昇腾传输层用 HIXL。它与 HCCL 集合通信、同进程地址共享的前置条件不同。以下是独立 rollout 资源池的配置节选，不能直接套入双卡共置结果。

#### 框架中的使用方式

```yaml
actor_rollout_ref:
  rollout:
    checkpoint_engine:
      backend: sharded_p2p
      update_weights_bucket_megabytes: 512
      engine_kwargs:
        sharded_p2p: {device: npu, p2p_backend: hixl, ownership: adapter}
```

> **官方参考文档**：[混合引擎](https://github.com/volcengine/verl/blob/main/docs/hybrid_flow.rst) · [FSDP扩展](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_extension.rst) · [分片直传](https://github.com/volcengine/verl/blob/main/docs/advance/sharded_p2p_weight_sync.md)

### 静态权重重切分表

#### 解决什么问题

Megatron 训练每轮都向 vLLM 交付同样的层和切分轴，重复推导区间会拉长切换。

#### 原理与机制

Static Resharding 在初始化时确定映射。

MindSpeed-RL 的 `ActorHybridWorker` 交替调用训练引擎和推理引擎。启动时向 `ShardingManager` 注册两种布局，`WeightContainer` 负责切片组织，`WeightAdaptor` 负责模型格式。把全局层名、复制关系、源和目标区间、类型与偏移预先列成表，就能把反复推导的部分移出热循环。表是根据元数据构造的教学示例，具体执行还可能使用组内聚合与广播。

```mermaid
flowchart TB
    M["Megatron TP4 PP2 DP1"] --> S["按全局层号选择 PP 源"]
    V["vLLM TP2 PP1 DP4"] --> T["按推理元信息分桶"]
    S --> A["同一逻辑轴上求交集"]
    T --> A
    A --> W["格式转换并写入目标区间"]
    W --> C["确认完成再卸载训练桶"]
    C --> R["推理结束释放推理桶并恢复训练态"]
```

按 8 张 910B2 推演。训练 rank 为 `4×pp+tp`，推理副本依次占用相邻两卡。某层位于 PP1，列并行投影按输出行切，BF16 形状为 $[8192,4096]$。下表只列推理副本 2 的目标，每个半开区间含 2048 行，占 16 MiB。

| 训练源 | 全局行 | 推理目标 | 桶内字节偏移 | 同卡可用时的动作 |
|---|---|---|---:|---|
| rank 4 | [0,2048) | rank 4 / TP0 | 0 | 本地复制 |
| rank 5 | [2048,4096) | rank 4 / TP0 | 16777216 | 发送 16 MiB |
| rank 6 | [4096,6144) | rank 5 / TP1 | 0 | 发送 16 MiB |
| rank 7 | [6144,8192) | rank 5 / TP1 | 16777216 | 发送 16 MiB |

这个副本共写入设备桶 64 MiB，按直达映射需跨卡 48 MiB。若按 25 GB/s 串行传，载荷约 2.01 ms。四个副本各持 64 MiB，不能把 48 MiB 当作整机流量。按目标元信息精确分桶的“零冗余”指消除训练布局在推理态遗留的无用空间，切换瞬间仍有源、目的和工作区重叠。

#### 适用场景与边界

反向改变比例时，文档给出的 TP 扩大条件为 $DP_{\rm train}TP_{\rm train}\ge TP_{\rm infer}$。该转换路径推理 PP 取 1，EP 扩大需要从缩减 TP 或 PP 获得并行资源。对交错 QKV、门控投影要先解出逻辑子矩阵。验收时令每行值等于原行号，检查目的区间无洞、无重叠，再做一次目标布局反向还原。

#### 框架中的使用方式

```yaml
actor_config:
  tensor_model_parallel_size: 4
  pipeline_model_parallel_size: 2
  expert_model_parallel_size: 1
generate_config:
  infer_tensor_parallel_size: 2
  infer_pipeline_parallel_size: 1
  infer_expert_parallel_size: 1
  offload_train_optimizer: true
  offload_train_grad: true
  offload_train_param: true
```

> **官方参考文档**：[并行约束与参数桶](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [ActorHybridWorker](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md)

### 六桶 ZeRO-2 原位更新

#### 解决什么问题

R05 另存一套完整 BF16 Actor 就要多占约 3.2 GiB。

#### 原理与机制

固定存储方案则让 BF16 策略权重常驻。R05 B 把 28 层切成 6、6、6、6、4 层五个桶，再把绑定词表与末层归一化放入第六桶。更新时对完整梯度做 ReduceScatter，在各自的 FP32 分片上更新，再将 BF16 分片 AllGather 回原缓冲。训练和采样共用同一份 BF16 权重。这里仍有梯度拼接、通信和类型转换。

```mermaid
sequenceDiagram
    participant G as 完整梯度
    participant M as FP32 主分片
    participant B as 固定 BF16 桶
    participant R as 采样图
    G->>M: 六桶 ReduceScatter 并等待
    M->>M: 全局范数与 AdamW
    M->>B: 写回每桶的本地半片
    B->>B: 六桶 AllGather 并等待
    B-->>R: 原地址可读新版本
```

OpenBuild R05 的六个逻辑桶尺寸随层和词表而异。按 3441149952 B 的 Actor 计算，在双卡无额外填充的模型下，单次 BF16 AllGather 每卡接收 1720574976 B，ReduceScatter 也有对应流量。共享消除的是给独立推理副本再装一遍权重的需求。桶数、原位存储和下文数字属于本地实现，官方文档供比较权重生命周期。

#### 适用场景与边界

下方程序在反向结束后才启动归约，因此完整梯度会短暂驻留。`p.grad = None` 只解除原参数引用，通信的拼接输入仍需保留到完成。AG 的源切片和目的桶本来重叠，示例用副本隔开，并把副本与句柄一起保留。梯度用 SUM 归约后除以卡数，配合前章的 $D/N$ 缩放。全局范数检查引入一次有意的主机同步，性能分析应将其计入。

#### 框架中的使用方式

以下是 OpenBuild 的 ZeRO-2 实现。六桶是本地分组，没有对应的框架布尔开关。

下面按仓内 `rl_r01_r05/scripts/update.py` 整理。它假定双卡、各桶等分、所有参数均为 BF16 且本轮均有稠密梯度。`model.emb` 和 `model.last` 是直接注册的参数。先完成模型加载和跨卡一致性检查，在构建优化器、计算图及其他参数视图之前做一次存储映射。含条件专家或不同分片组的模型需要重新设计桶。

```python
# ZeRO-2 将参数展平为六个桶，AllGather 后原位更新
import torch
import torch.nn as nn
import torch.distributed as dist

class SixBucketResidentUpdater:
    def __init__(self, model: nn.Module, lr: float = 1e-6, weight_decay: float = 0.01):
        self.model = model
        world_size, rank = dist.get_world_size(), dist.get_rank()
        # 将 28 层 Transformer 划分为 5 个层桶 + 1 个共享词嵌入与终层归一化桶
        self.buckets = [
            [p for blk in list(model.blocks)[i : i + 6] for p in blk.parameters()]
            for i in range(0, 28, 6)
        ]
        self.buckets.append([model.emb, model.last])
        assert len(model.blocks) == 28 and world_size == 2
        ids = [id(p) for b in self.buckets for p in b]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
        self.flat_storage = []
        self.local_bf16_shards = []
        for params in self.buckets:
            assert all(p.dtype == torch.bfloat16 and p.is_contiguous() for p in params)
            flat_buf = torch.cat([p.detach().flatten() for p in params])
            assert flat_buf.numel() % world_size == 0
            offset = 0
            for p in params:
                with torch.no_grad():
                    p.set_(flat_buf.narrow(0, offset, p.numel()).view_as(p))
                offset += p.numel()
            self.flat_storage.append(flat_buf)
            self.local_bf16_shards.append(flat_buf.chunk(world_size)[rank])

        # 每张卡仅持有 1/W 分片的 FP32 Master Weights 与 foreach 融合 AdamW 状态
        self.master_fp32 = [nn.Parameter(s.float()) for s in self.local_bf16_shards]
        self.optimizer = torch.optim.AdamW(self.master_fp32, lr=lr, weight_decay=weight_decay, foreach=True)
        self.version = 0

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        world_size = dist.get_world_size()
        pending_rs = []
        # 1. 按桶展平梯度并发起异步 ReduceScatter 至归属卡
        for idx, params in enumerate(self.buckets):
            grad_flat = torch.cat([p.grad.flatten() for p in params])
            rs_out = torch.empty_like(self.local_bf16_shards[idx])
            handle = dist.reduce_scatter_tensor(rs_out, grad_flat, async_op=True)
            pending_rs.append((handle, rs_out, grad_flat))
            for p in params:
                p.grad = None

        for master_p, (handle, rs_out, source) in zip(self.master_fp32, pending_rs):
            handle.wait()
            master_p.grad = rs_out.float().mul_(1.0 / world_size)
        pending_rs.clear()
        del source, grad_flat

        # 2. 跨卡全局 FP32 梯度范数归约与 foreach 融合裁剪 (上限 1.0)
        sq_norm = torch.stack([n.square() for n in torch._foreach_norm([p.grad for p in self.master_fp32])]).sum()
        dist.all_reduce(sq_norm)
        global_norm = sq_norm.sqrt()
        clip_coef = (1.0 / (global_norm + 1e-6)).clamp(max=1.0)
        torch._foreach_mul_([p.grad for p in self.master_fp32], clip_coef)

        if not torch.isfinite(global_norm).item():
            raise FloatingPointError("nonfinite global gradient norm")
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for local_bf16, master_p in zip(self.local_bf16_shards, self.master_fp32):
            local_bf16.copy_(master_p)

        ag_jobs = []
        for flat_buf, local in zip(self.flat_storage, self.local_bf16_shards):
            src = local.clone()
            work = dist.all_gather_into_tensor(flat_buf, src, async_op=True)
            ag_jobs.append((work, src))
        for handle, _ in ag_jobs:
            handle.wait()

        self.version += 1
        return global_norm
```

> **官方参考文档**：[分片所有权](https://github.com/volcengine/verl/blob/main/docs/advance/sharded_p2p_weight_sync.md) · [分桶方案](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md)

### FSDP2 图重捕获

#### 解决什么问题

聚合后的参数即使数值完全相同，新地址也可能让图继续读取上轮存储。

#### 原理与机制

图持有权重地址。更新内容且保持地址不变时，图可在更新完成后读取新值。地址变化、形状或步长变化、KV 池重建、后端选择改变时需要重新确认图是否可用。相同地址也可能被分配给新对象，因此还需跟踪资源代次。

```mermaid
flowchart LR
    A["更新并完成聚合"] --> B["检查地址和资源代次"]
    B -->|"匹配"| C["等待写入事件"]
    B -->|"变化"| D["预热并重捕获"]
    D --> E["对比首次回放"]
    E --> C
    C --> F["采样新版本"]
```

#### 适用场景与边界

本地先导试验两次遇到 107025。后续把 FSDP2 聚合移到图外，在显式流上预热，再捕获单 token 分组矩阵乘路径。这个处理只对应当次调用栈。下面的 `forward_step` 由调用方提供，接收静态输入、位置、KV 和位置范围。只适用于重复写同一位置不会推进额外状态的路径，带原地短卷积的 R04 另走 eager。

#### 框架中的使用方式

```python
import torch

class GraphedSingleTokenDecoder:
    def __init__(self, model, batch_size, static_kv_cache, max_seq_cap, forward_step):
        self.cache = static_kv_cache
        self.forward_step = forward_step
        self.model = model
        self.graph = None
        self.captures = 0
        self.replays = 0
        # 预分配固定物理地址的输入 token 槽与解码位置标量张量
        self.static_ids = torch.zeros(batch_size, dtype=torch.long, device="npu")
        self.static_pos = torch.zeros(1, dtype=torch.long, device="npu")
        self.arange_cap = torch.arange(max_seq_cap, device="npu")
        self.captured_weight_ptrs = []

    def _forward_impl(self):
        return self.forward_step(self.model, self.static_ids, self.static_pos,
                                 self.cache, self.arange_cap)

    @torch.no_grad()
    def step_decode(self, next_token_ids: torch.Tensor, cur_pos: int) -> torch.Tensor:
        assert 0 <= cur_pos < self.arange_cap.numel()
        assert next_token_ids.shape == self.static_ids.shape
        self.static_ids.copy_(next_token_ids)
        self.static_pos.fill_(cur_pos)
        if self.graph is None:
            eager_ref = self._forward_impl().clone()
            torch.npu.synchronize()
            self.graph = torch.npu.NPUGraph()
            self.capture_stream = torch.npu.Stream()
            with torch.npu.stream(self.capture_stream):
                for _ in range(3):
                    self._forward_impl()
                self.capture_stream.synchronize()
                self.graph.capture_begin()
                self.static_out = self._forward_impl()
                self.graph.capture_end()
            torch.npu.synchronize()
            self.captures += 1
            self.captured_weight_ptrs = [p.data_ptr() for p in self.model.parameters()]
            self.graph.replay()
            assert (self.static_out - eager_ref).abs().max().item() < 0.01
        else:
            self.graph.replay()
        self.replays += 1
        return self.static_out.clone()

    def validate_storage_after_refit(self, resources_changed=False):
        current = [p.data_ptr() for p in self.model.parameters()]
        if resources_changed or current != self.captured_weight_ptrs:
            self.graph = None
```

调用者应在旧图结束后、下一轮生成前调用 `validate_storage_after_refit`，缓存换址时还要替换旧引用。示例复制输出以防下一拍覆写，若直接交给同一流上的消费者，可在证明读写顺序后省略。三次预热与首次最大误差 0.01 是本地测试选择。

> **官方参考文档**：[图模式配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/acl_graph.md) · [昇腾常见问题](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/faq/faq.rst)

### R02 与 R03 二轮复核

#### 解决什么问题

只统计刷新会漏掉移入优化器的归约，可能高估原位更新收益。

#### 原理与机制

```mermaid
flowchart LR
    Q["同一起点，B C C B"] --> B["B 分片更新"]
    Q --> C["C 六桶原位更新"]
    subgraph A["R02 每卡每轮"]
        B --> X["捕获 8 次，刷新 796.9 ms"]
        C --> Y["捕获 1 次，刷新 1.9 ms"]
    end
    X --> T["474.70 tok/s"]
    Y --> V["854.79 tok/s"]
    T & V --> J["含更新内归约"]
```

第二轮采用 B–C–C–B，每轮从相同检查点重启。C 将 Actor 换为六桶，R03 的 Critic 仍为 FSDP2。下表时间为每轮八步合计，捕获数为每卡每轮。

| 配置 | 捕获次数 | 生成 ms | 打分 ms | 更新 ms | 刷新 ms | 预留 GiB | 响应 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| R02 B | 8 | 7998.8 | 376.4 | 3231.6 | 796.9 | 33.04 | 474.70 |
| R02 C | 1 | 3564.0 | 316.6 | 3005.7 | 1.9 | 29.98 | 854.79 |
| R03 B | 8 | 9274.3 | 1020.4 | 4807.7 | 796.8 | 42.08 | 370.33 |
| R03 C | 1 | 3802.5 | 973.2 | 4336.4 | 1.5 | 38.76 | 646.07 |

#### 适用场景与边界

R02 C 的四段合计约 6888.2 ms，$5888/6.8882\approx854.8$ tok/s。R03 C 合计约 9113.6 ms。对应配对倍率为 1.801× 和 1.745×。同步已部分移入训练，刷新减少不能直接算成净收益。分片、优化器和捕获次数同时改变，单独的图收益需要额外消融。两次实验的 B 速率不同，不能连乘倍率。

#### 框架中的使用方式

用 verl `actor_rollout_ref.actor.strategy=fsdp2` 建立分片对照，另在本地六桶路径统计捕获次数。两个执行器都要计入分片安装完成的等待。

> **官方参考文档**：[性能采集](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_profiling.rst) · [分阶段分析](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/profiler.md)
