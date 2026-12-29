# 3.2 分布式在线 RL 的权重同步与负载均衡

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

## 角色摆位与发布门禁

### 四角色 PPO 摆位

#### 解决什么问题

四个角色共用两张卡，冻结打分模型也要占用权重与工作区。

#### 原理与机制

双卡共置时，两个 rank 一起训练，也可以各自采样一半请求。角色分离时，训练、采样各有一张卡，避开显存重叠却要传权重。若必须等更新完成再采样，分离还会带来空闲窗口。R03 常驻 Actor、Ref、Critic、RM，共用打包索引，依次打分，两个可训练模块各有自己的主权重和优化器。

```mermaid
sequenceDiagram
    participant R as 采样器
    participant S as 打分与优势
    participant T as 训练器
    participant V as 版本管理
    V->>R: 授予版本 t
    R->>S: 轨迹和行为概率
    S->>T: 完整组与目标
    T->>T: 更新与重分片
    T->>V: 提交就绪事件
    V->>V: 校验各卡安装完成
    V-->>R: 发布下一版本
```

#### 适用场景与边界

训练和采样分离后，严格同步仍要在每轮结束互等。不要把独立 RM 硬塞进下文的全共卡配置。

#### 框架中的使用方式

从 MindSpeed-RL PPO 配方的 `megatron_training: {stage: ray_ppo}` 和 `rl_config: {adv_estimator: gae}` 开始，逐项列出 Actor、Ref、Critic、RM 所属 rank。

> **官方参考文档**：[资源摆位](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst) · [共卡角色](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [一步滞后对照](https://github.com/volcengine/verl/blob/main/docs/advance/one_step_off.md)

### 零滞后版本与防作弊

#### 解决什么问题

一次发布只要少一个 rank 确认，下一轮就可能混用两个版本。

#### 原理与机制

在一次采样对应一次更新的严格协议下，记录 `(actor_before, sampled, actor_after, installed)`，每步应为 $(t,t,t+1,t+1)$。八次采样读取 v0 至 v7，最后安装 v8。可以在步内重叠独立工作，不能在新权重就绪前拿旧策略完成下一步采样。若允许策略滞后，应另定义数据选择和校正方法。

本地报告抽查共享嵌入前 16 行和各层 Down 投影每隔 4096 个元素，比较 Actor、Rollout、跨卡摘要和相邻版本。R01 至 R05 每步最少变化元素分别为 380、805、832、1620、776。它能发现漏写回和部分停更，不能证明全模型逐字节一致。有效更新为零也可能源于奖励饱和。先导实验曾出现 32 条全对，应检查组方差和梯度，不能只给版本号加一。

```mermaid
flowchart TB
    I["双卡共享打包索引"] --> A["Actor 采样和旧概率"]
    A --> F["Ref 冻结前向"]
    F --> M["RM 冻结前向"]
    M --> C["Critic 旧价值"]
    C --> G["GAE 和回报固定"]
    G --> U["Actor 独立优化器"]
    G --> V["Critic 独立优化器"]
    U --> P["各 rank 提交安装事件"]
    V --> P
```

#### 适用场景与边界

上图给出一种合法的 R03 式串行打分顺序，更新分支表示依赖关系，不要求并发执行。定义 `policy_lag = actor_before - sampled`。严格模式同时检查 `policy_lag == 0` 和安装链。若 rank 0 已到 v5 而 rank 1 仍为 v4，应等待或回滚未提交版本，不能先让 TP2 的一半使用 v5。

#### 框架中的使用方式

在所有 Worker 的安装回执到齐后执行下列门禁，另检查参与者集合与预期 rank 完全相同，防止重复回执替代缺失项。

```python
def check_versions(step, records):
    # 一条记录对应一个参与安装的 rank，调用前已等待设备完成事件
    assert records and all(tuple(row) == (step, step, step + 1, step + 1)
                           for row in records)
    return step + 1

assert check_versions(4, [(4, 4, 5, 5)] * 2) == 5
```

> **官方参考文档**：[资源摆位](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst) · [共卡角色](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [一步滞后对照](https://github.com/volcengine/verl/blob/main/docs/advance/one_step_off.md)

### 执行计划与审计

#### 解决什么问题

并行计划满足设备数约束，仍可能出现少采样、漏更新或过期权重。

#### 原理与机制

把角色、刷新、采样、更新与内存释放分开记录。每步按同一轨迹 ID 连接五类记录，发现版本不一致时先停止计分，再定位首次未完成的交接。

| 结构 | 描述 | 应检查的边界 |
|---|---|---|
| RolePlacementIR | 五类角色的 rank 列表 | R03 需要 Critic 与 RM，角色集合不能越界 |
| WeightRefitIR | ray、hybrid3d、hccl、ipc 和刷新间隔 | 仓内 IPC 要求 Actor 与采样 rank 集合一致 |
| RolloutEngineIR | 后端、TP、LPT 和并发槽 | TP 必须整除采样 rank 数 |
| TrainUpdateIR | FSDP2、去填充、优化器、卷积重置 | R04 单独验证跨段隔离 |
| MemoryLifecycleIR | KV 休眠与优化器卸载 | 逐阶段估算峰值，再复核实际分配 |

#### 适用场景与边界

`autotango/rl/contracts.py` 对 R01、R04 锁定基准放置和引擎字段，R05 指定独立解码器。结构能表达某个配置，不等于该配置通过数值或版本检查。筛选时先排除错版、漏算和 OOM，再比较吞吐、峰值显存、慢卡等待及刷新时间。用 IPC 近似同进程共享时，记录这种映射的误差。

#### 框架中的使用方式

读取 verl 的 `actor_rollout_ref.rollout.tensor_model_parallel_size=2` 对照实际通信组，再把版本和采样数与 RLFSIR 逐项比较。

> **官方参考文档**：[角色与资源池](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst) · [内存调度](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md)

## 共置执行与显存卸载

### 一体化进程角色切换

#### 解决什么问题

同卡部署多套独立 Worker 时，模型上下文和缓冲可能同时驻留。

#### 原理与机制

IntegratedWorker 在同一组设备上顺序切换角色。

全共卡部署把同一组设备按时间分给不同角色。`actor_resource` 表示总资源，按全共卡指南不重复配置 Reference、Reward 资源。当前校验器在该模式下拒绝单列的 `reward_resource`，不能直接把 R03 的独立 RM 部署搬入这一配方。即便复用模型配置，参考权重仍要冻结。断点恢复时尤其要确认 `integrated_mode_config.ref_model_load_path` 没有意外指向新 Actor。

```mermaid
stateDiagram-v2
    state "生成与 KV 驻留" as Gen
    state "卸下推理桶" as Drop
    state "按需加载冻结角色打分" as Score
    state "恢复训练分片与优化器" as Train
    state "重切分并等待权重写完" as Publish
    [*] --> Gen
    Gen --> Drop
    Drop --> Score
    Score --> Train
    Train --> Publish
    Publish --> Gen
```

#### 适用场景与边界

双卡 TP1、DP2，每卡 16 条时，Actor 打分走 2 个微批，Ref 走 4 个。若每卡训练状态要换出 10 GiB，25 GB/s 单向链路往返至少约 859 ms。即使训练峰值下降，短响应任务也可能因切换而变慢。用主机锁页量、H2D/D2H 时间和重叠区的峰值一起判断。

#### 框架中的使用方式

```yaml
rl_config:
  use_integrated_worker: true
  blocking: true
  actor_resource: {num_npus: 2}
  actor_forward_micro_batch_size: 8
  ref_forward_micro_batch_size: 4
```

> **官方参考文档**：[全共卡部署](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [梯度、优化器与参数卸载](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md)

### 多级显存卸载

#### 解决什么问题

生成峰值来自 KV，训练峰值可能来自梯度或激活。换出错误的对象无法解决当下 OOM。

#### 原理与机制

```mermaid
flowchart LR
    P["定位峰值事件"] --> O["更新阶段主权重与两矩"]
    O --> S["分片交换或复用存储二选一"]
    P --> A["反向前保存的激活"]
    A --> H["链路有空闲时换出并预取"]
    A --> R["算力有空闲时重算指定子层"]
    P --> K["生成阶段前缀块"]
    K --> Q["跨副本缓存池"]
```

| 峰值来源 | 对应开关与执行边界 | 容量和时延算例 |
|---|---|---|
| AdamW 状态 | `swap_optimizer: true`，分布式优化器配 `optimizer_selection: fused_adamw`。更新时分块搬入、计算、回写 | 12 GiB 以 `swap_optimizer_times: 16` 划分，平均每片 768 MiB。流水并发可能同时持有多片 |
| BF16 与主权重 | `reuse_fp32_param: true` 保留 BF16 值及舍入残差，在更新前复原 FP32 主权重，与上一行互斥，排除 fused EMA AdamW | 一亿参数单独的 BF16 副本约 191 MiB，这是可消除重复量的上界 |
| 注意力激活 | `swap_attention: true` 将保存的激活换出，在反向消费前预取，可配合指定层的全连接重算 | 64 MiB 在 25 GB/s 上单程约 2.68 ms。只有 2 ms 计算可遮盖时仍有等待 |
| 整层或注意力核心 | `recompute_activations` 选择性重算，或 `recompute_granularity: full`。`uniform` 指每组层数，`block` 指前若干层 | 12 层设 `recompute_num_layers: 3`，前者 4 组，后者仅前 3 层全重算 |
| Norm | MCore 配 `recompute_norm: true` 和 `recompute_norm_num_layers` | $4096\times2048$ 的 BF16 输出每份 16 MiB，8 份共 128 MiB |
| 激活函数 | `recompute_activation_function: true` 和 `recompute_activation_function_num_layers` 控制层数 | 同样 4096 行，FFN 宽 8192 时每份 64 MiB。输入仍需保留 |

#### 适用场景与边界

这些名称跨越上层配置与底层训练参数。当前 `MegatronConfig` 已注册 `swap_optimizer`、`reuse_fp32_param`、`swap_attention`、`recompute_activation_function` 等，但未直接注册 `swap_optimizer_times`、`optimizer_selection`、`recompute_norm` 和部分分层计数字段。表中这些项用于核对底层能力，不能全部直接传入顶层 YAML。下文的 YAML 只使用已注册字段。

#### 框架中的使用方式

先在 MindSpeed-RL 的 `generate_config` 分别核实 `offload_train_optimizer: true`、`offload_train_grad: true`、`offload_train_param: true`，再按峰值所在阶段逐项消融。

> **官方参考文档**：[梯度、优化器与参数卸载](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 优化器状态交换

#### 解决什么问题

12 GiB 优化器状态若整批搬入，会与当前更新分片竞争设备内存。

#### 原理与机制

Swap Optimizer 将主权重和矩按分片预取，完成更新后写回主机。16 份等分时平均每份 768 MiB，并行在途数决定真实峰值。

#### 适用场景与边界

需分布式优化器和底层 fused_adamw 路径。不能叠加主权重复用，先确认训练后端实际选择。

#### 框架中的使用方式

在已满足条件的 MindSpeed-RL 训练配方合入 `megatron_training: {use_distributed_optimizer: true, swap_optimizer: true}`，分别记录 H2D、更新和 D2H 暴露时间。

> **官方参考文档**：[优化器交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_optimizer.md) · [主权重复用](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/reuse_fp32_param.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 主权重存储复用

#### 解决什么问题

一亿个参数额外持有一份 BF16 副本约占 191 MiB，数据并行度越低，单卡压力越大。

#### 原理与机制

复用 FP32 主权重的存储，保存计算需要的 BF16 部分与还原所需的信息。更新前恢复主权重，更新后重新建立计算表示。按 DP2 均分，理论节约约 95.4 MiB 每卡。

#### 适用场景与边界

只在 BF16 训练中评估，排除 fused EMA AdamW 与优化器交换。旧版模型再检查参数聚合重叠限制。

#### 框架中的使用方式

在 MindSpeed-RL 的 `megatron_training: {reuse_fp32_param: true, swap_optimizer: false}` 对照轮，比较连续两个更新步的主权重误差与峰值。

> **官方参考文档**：[主权重复用](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/reuse_fp32_param.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 注意力激活交换

#### 解决什么问题

长上下文的反向激活挤占训练显存，整层重算又会延长更新。

#### 原理与机制

Swap Attention 将保存的激活移至主机，反向前取回。若单程需要 2.68 ms 而可遮盖 2 ms，就还需等待至少 0.68 ms。

#### 适用场景与边界

按当前指南排除 LoRA。把交换流与优化器搬运错开，避免两者争用同一通道。

#### 框架中的使用方式

在 MindSpeed-RL 的支持配方中设 `megatron_training: {use_flash_attn: true, swap_attention: true}`，按层比较反向前的等待和峰值。

> **官方参考文档**：[激活交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_attention.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 分层重计算策略

#### 解决什么问题

交换链路已经饱和时，额外换出 64 MiB 可能比重算更慢。

#### 原理与机制

保留层输入，在反向按需重建中间值。12 层按 block 重算 3 层与每 3 层分组全重算，前向保存量不同。

#### 适用场景与边界

Norm 或激活函数重算与全重算并用时按文档选 `block`，避免把同一层的释放量重复入账。先以未换出版本校验同批梯度，再逐项打开。OOM 若发生在生成阶段，减少反向保存量通常无效。

#### 框架中的使用方式

```yaml
megatron_training:
  use_mcore_models: true
  recompute_granularity: full
  recompute_method: block
  recompute_num_layers: 3
```

> **官方参考文档**：[优化器交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_optimizer.md) · [主权重复用](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/reuse_fp32_param.md) · [激活交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_attention.md) · [重算策略](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/recompute.md) · [Norm重算](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/norm_recompute.md) · [激活函数重算](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/activation_function_recompute.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 采样 KV 外部卸载

#### 解决什么问题

四个采样副本反复处理 4096 位置的相同提示，会重复生成三份历史。

#### 原理与机制

Rollout KV Offload 将可复用的前缀交给外部池。

```mermaid
flowchart LR
    A["副本 0 已算前缀"] --> S["Mooncake Store"]
    S -->|"同版本且块命中"| B["副本 1 读取完整块"]
    S -->|"未命中或换版"| C["重新 Prefill"]
    B --> D["按请求独立追加尾部"]
    C --> D
```

#### 适用场景与边界

同一 4096 token 前缀按每位置 112 KiB 算为 448 MiB。若四个副本原本都需重算，理想命中省去三份前向，但仍可能读回 1344 MiB。按 25 GB/s 串行取回约 56.4 ms，需与本地重算比较。缓存键要隔离策略、适配器、位置和布局。昇腾侧需 NPU 版 Mooncake 传输依赖。此池与手写 `engine_kwargs.vllm.kv_transfer_config` 互斥，当前指南排除 `separate_async`。此处的跨请求复用与训练前释放页池解决不同阶段的问题。

#### 框架中的使用方式

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    enable_prefix_caching: true
    kv_cache_pool: {enabled: true}
```

> **官方参考文档**：[Mooncake配置和模式限制](https://github.com/volcengine/verl/blob/main/docs/perf/rollout_kv_offload.md)

## 变长均衡与流式续跑

### LPT 等槽位分配

#### 解决什么问题

R02 的 32 条轨迹预算为 $(32,30,27,24,22,19,16,14)$，各重复四次。按连续次序划分，前 16 条共 452 个有效 token，后 16 条共 284 个，相差 168。最长预算分别为 32 与 22。固定槽位解码即使屏蔽完成行，也可能做无效计算，因此既要看总长度也要看最长行。

#### 原理与机制

```mermaid
flowchart TB
    O["原始轨迹编号"] --> L["按预算降序"]
    L --> A["分配到较轻的副本"]
    A --> B["按原始编号取随机流"]
    B --> C["汇总奖励"]
    C --> D["逆置换还原提示组"]
```

等槽位 LPT 依次把最长剩余任务放到尚有空槽且总负载最小的卡。这个例子两卡各得每档两条，总计各 368 个 token。本地实现按步生成整批均匀随机数后按原始编号选行。通用实现可用种子、训练步、策略版本、提示编号和响应编号标识随机流，不能按重排后的本地槽号生成。

#### 适用场景与边界

R02、R03、R05 主实验 S 到 B 的平均每步卡间采样时间差分别由 354.26、355.07、391.33 ms 降至 6.24、4.77、4.39 ms。B 同时改动了其他执行路径。更接近单因素对照的是 R04 双 TP1 副本附加实验，时间差从 179.32 降至 35.32 ms，吞吐从 731.73 升至 768.26 tok/s，即 1.050×。主实验是两张卡合成一个 TP2 采样器，不能把附加结果替换进主表。

#### 框架中的使用方式

将下列分配放在生成前，收集后按原 ID 还原，再交给组优势函数。

```python
def lpt_balanced_rank_partition(seq_budgets: list[int], world_size: int) -> tuple[list[list[int]], list[int]]:
    if world_size < 1 or any(n < 0 for n in seq_budgets):
        raise ValueError("invalid rank count or length")
    num_trajs = len(seq_budgets)
    assert num_trajs % world_size == 0
    cap_per_rank = num_trajs // world_size

    rank_bins: list[list[int]] = [[] for _ in range(world_size)]
    rank_loads = [0] * world_size

    # 按预算长度降序扫描，负载相同时按较小 rank 序号稳定决胜
    for traj_idx in sorted(range(num_trajs), key=lambda idx: (-seq_budgets[idx], idx)):
        target_rank = min(
            (r for r in range(world_size) if len(rank_bins[r]) < cap_per_rank),
            key=lambda r: (rank_loads[r], r),
        )
        rank_bins[target_rank].append(traj_idx)
        rank_loads[target_rank] += seq_budgets[traj_idx]

    # flattened[inv_perm[j]] == j
    flattened = [idx for r_list in rank_bins for idx in r_list]
    inv_perm = [0] * num_trajs
    for pos, orig_idx in enumerate(flattened):
        inv_perm[orig_idx] = pos

    return rank_bins, inv_perm
```

> **官方参考文档**：[长度分区](https://github.com/volcengine/verl/blob/main/verl/utils/tensor/seqlen_balancing.py) · [微批均衡](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/remove_padding.md)

### 差分法均衡微批

#### 解决什么问题

令 $s_i$ 为提示加响应的长度。近似代价 $c_i=a s_i+b s_i(s_i+1)/2$ 可用几档前向时间拟合。两组总长度相同也可能计算不均。如 100 与 20 的因果位置对共 5260，两个 60 只有 3660。训练前已经知道完整长度，可以用 Karmarkar–Karp 差分法近似平衡两组计算量。

#### 原理与机制

每次把两个最大负载放在相反侧，把两者的差作为新负载放回堆。一直合并到只剩一组，沿记录还原每条轨迹的去向。

```python
import heapq

def kk_two_way(costs):
    # 最大两个集合分置两侧，记录差值和两侧成员，最后还原。
    heap = [(-c, i, [i], []) for i, c in enumerate(costs)]
    heapq.heapify(heap)
    serial = len(heap)
    while len(heap) > 1:
        x, _, a, b = heapq.heappop(heap)
        y, _, c, d = heapq.heappop(heap)
        heapq.heappush(heap, (x - y, serial, a + d, b + c))
        serial += 1
    return heap[0][2:] if heap else ([], [])
```

```mermaid
flowchart LR
    A["代价 9、8、7、6"] --> B["9 与 8 分侧差 1"]
    A --> C["7 与 6 分侧差 1"]
    B --> D["差值反向合并"]
    C --> D
    D --> E["9 加 6 与 8 加 7 各 15"]
```

#### 适用场景与边界

差分法不保证两组条数相同。若 AllGather 要求等形状，需补齐元数据或选用带容量约束的划分。线上自由生成开始前并不知道结束长度，只能用预算、预测或在途负载动态补位。无论怎样重排，损失都应沿用[全局响应分母](01-grpo-ppo-math-and-lifecycle.md)。

#### 框架中的使用方式

用 verl 的分区函数对照 Karmarkar–Karp 的等容量结果。

```python
from verl.utils.tensor.seqlen_balancing import get_seqlen_balanced_partitions

parts = get_seqlen_balanced_partitions([100, 20, 60, 60], k_partitions=2, equal_size=True)
assert sorted(i for group in parts for i in group) == list(range(4))
```

这里传入原始长度，优化的是长度和。若已拟合计算代价，可将整数化的代价传给分区函数，并独立校验每箱物理 token 上限。100 与 20 分在一箱恰好平衡长度，仍可能让注意力耗时成为长尾。

> **官方参考文档**：[Karmarkar–Karp实现](https://github.com/volcengine/verl/blob/main/verl/utils/tensor/seqlen_balancing.py) · [动态批调优](https://github.com/volcengine/verl/blob/main/docs/perf/perf_tuning.rst)

### 部分生成与流式续跑

#### 解决什么问题

考虑 9 个提示、每组 4 条，目标批量为 8 组。前 8 组在第 256 拍全部完成，第 9 组有一条要生成到第 1024 拍。固定批屏障会让先完成的槽等 768 拍。若只有原始 8 组且不许更换样本，暂停最长轨迹也凑不出完整批。能否提前开始训练取决于**已经完成的整组数**和允许的版本规则。

#### 原理与机制

```mermaid
flowchart LR
    A["先完成的八组"] --> F["冻结角色提前打分"]
    B["第九组仍在生成"] --> P["暂停并保存进度"]
    F --> T["满足目标批量且通过版本检查"]
    P --> R["按续跑优先级补位"]
```

`Partial Rollout` 决定一次生成在哪里暂停，经验通道决定暂停后哪些数据可以交给谁。只有把完成条件从“所有在途请求返回”改为“足够多的指定类型样本就绪”，调度器才可能缩短等待。严格固定样本集合时仍需等最慢的必选样本。

```mermaid
stateDiagram-v2
    state "新提示与续跑队列" as Ready
    state "生成中" as Run
    state "保存未完成前缀" as Pause
    state "完成行进入打分" as Reward
    state "完整提示组达到 GBS" as Train
    Ready --> Run
    Run --> Pause: 到达切分点
    Pause --> Ready: 下轮优先
    Run --> Reward: 真实结束
    Reward --> Ready: 完整组不足
    Reward --> Train: 组数达标
    Train --> Ready: 核验版本并取新批
```

同步引擎在既定切分点成批交回，再从 TransferDock 取续跑项。异步引擎按行返回，达标后可以中断在途长尾。`partial_rollout_max_split` 限制切分轮数，不保证每段等长。下例允许最多四轮。当前特性页明确不与 VPP 同开，校验器也要求关闭 `guarantee_order`。

#### 适用场景与边界

续跑记录至少包含请求 ID、已生成 token、逐段行为概率和版本、随机流进度、剩余预算与终止原因。暂停不写 EOS，也不发终局分数。若下一段换权重，原 KV 需要重算，旧段行为概率仍要保留。允许跨版的实验应逐段统计滞后与拒绝率，按[采样校正](01-grpo-ppo-math-and-lifecycle.md)处理。严格的 R01–R05 协议只允许在同版内续跑并收齐指定轨迹，不能借新题替换慢题。

#### 框架中的使用方式

```yaml
megatron_training: {global_batch_size: 8}
rl_config:
  mini_batch_size: 8
  n_samples_per_prompt: 4
  guarantee_order: false
  partial_rollout_max_split: 4
  data_strategy: td
```

> **官方参考文档**：[部分生成](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/partial_rollout.md) · [数据就绪条件](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md) · [同步与异步续跑](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/partial_rollout.md) · [异步训练](https://github.com/volcengine/verl/blob/main/docs/advance/fully_async.md) · [跨版校正](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr.md)

### 异步水位与版本滞后

#### 解决什么问题

独立采样池快于训练时，128 条在途响应可能跨越多个版本。

#### 原理与机制

```mermaid
flowchart LR
    D["流式数据加载器"] --> R["保持在途提示水位"]
    R --> T["TransferQueue 暂存完整组"]
    T --> G["按版本检查"]
    G -->|"过期整组淘汰"| D
    G -->|"满足训练要求"| A["训练并发布新权重"]
    A --> D
```

`colocate_async` 复用设备池，`separate_async` 让独立采样池持续生成。前者需给切换留时间，后者要防止消费速度低于生产速度。下面是独立池模式的调度片段，资源池与模型另配。

#### 适用场景与边界

每批 8 组、每组 4 条时，两批水位约 16 组，四批未消费上限约 32 组、128 条。`drop` 淘汰过期完整组，`wait` 会等触及阈值的在途组且阈值至少为 2。阈值设为 `null` 会关闭版本管控。对一条使用 v6、v7、在 v9 训练的响应，`trajectory_spans` 为 2，按最新和最旧段计算的滞后分别为 2 和 3。只看最新段会遗漏过旧前缀。此例不满足本地严格同步协议。

#### 框架中的使用方式

```yaml
trainer:
  v1:
    trainer_mode: separate_async
    separate_async: {watermark_batches: 2, max_outstanding_batches: 4}
    sampler:
      max_off_policy_threshold: 8
      max_off_policy_strategy: drop
      poll_interval: 0.1
```

> **官方参考文档**：[V1异步水位](https://github.com/volcengine/verl/blob/main/docs/advance/v1_async_trainer.md) · [异步训练](https://github.com/volcengine/verl/blob/main/docs/advance/fully_async.md) · [TransferQueue](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md)

### 列式经验通道

#### 解决什么问题

32 条只缺一个奖励，若以整批为就绪条件，其余七组也要等待。

#### 原理与机制

```mermaid
sequenceDiagram
    participant R as 生成 Worker
    participant Q as 经验池
    participant F as 冻结角色
    participant T as 更新 Worker
    R->>Q: 写入轨迹 ID 与生成列
    F->>Q: 申请已完成且未领取的行
    Q-->>F: 索引与指定列
    F->>Q: 按原索引补写概率和分数
    Q->>Q: 检查版本和同组四条奖励
    Q-->>T: 发布完整组与优势
    T-->>Q: 确认最后读取后回收
```

MindSpeed-RL 的 `DataStrategy` 在初始化时选择单机内存队列 `rl_config.data_strategy: td` 或分片通道 `tq`。前者便于复查行状态，后者适合多生产者分布式读写。消费者通过 `dispatch_transfer_dock_data` 选行取列，再用 `collect_transfer_dock_data` 原位写回。相同角色的两个 DP 同时申请任意可用行时，索引分配要互斥，已分配的两组数据可以并发搬运。

32 条、每条 2048 个响应位置，行为与参考两列 FP32 共 512 KiB。一个冻结角色只需其中一列时，读取量可降至 256 KiB。若只收到 31 个分数且缺失项属于第八组，最多发布 7 个完整组。重试用版本、组号、样本号、片段序号去重，队列满时暂停领取新请求，优先消化在途组。观察最老未完成组的年龄，比只看队列深度更容易发现丢行。

#### 适用场景与边界

`TASK_QUEUE_ENABLE` 控制设备任务下发。MindSpeed-RL 指南对图模式建议设 1，eager 建议试 2，并提示并发可能抬高显存峰值。它不负责选择 TD 或 TQ。verl 的 TransferQueue 也需核对自身批数据接口，不能照抄另一仓的 `data_strategy`。

#### 框架中的使用方式

在 MindSpeed-RL 中分别用 `rl_config: {data_strategy: td}` 和 `rl_config: {data_strategy: tq}` 验证 TransferDock 与 TransferQueue，比较同组齐备时间和重复领取数。

> **官方参考文档**：[经验通道与批量](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md) · [设备任务队列](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/task_queue.md) · [verl数据通道](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md)

## 多轮智能体与环境隔离

### 多轮动作掩码

#### 解决什么问题

一次工具调用把响应分为模型动作和环境观察。模型生成的调用参数是动作，工具返回的文本只扩充下一轮上下文。若把观察也当作模型生成，就会让策略学习复述工具输出，并为根本没有采样概率的位置计算 IS。

#### 原理与机制

模型调用工具之后，返回文本可被下一轮注意力读取，但对应的策略损失权重为零。记录观察段起止位置，可以保留完整上下文并只抽取模型动作。

```mermaid
sequenceDiagram
    participant L as Agent Loop
    participant G as SGLang 或 vLLM
    participant T as 工具适配器
    participant S as 隔离沙箱
    L->>G: 提示和工具模式
    G-->>L: 动作与行为概率
    L->>T: 校验名称和参数
    T->>S: 在限额内执行
    alt 成功
        S-->>L: 观察结果和执行状态
    else 超时或异常
        S-->>L: 受控错误与终止原因
    end
    L->>G: 追加截断后的观察
    G-->>L: 最终回答
    L->>T: 释放本轨迹资源
```

#### 适用场景与边界

若模型先发 80 个 token，工具返回 400 个、截为 256 个，最后模型再生成 120 个，忽略模板分隔符时上下文追加 456 个，策略分母为 200。32 条相同轨迹的前向要多容纳 8192 个观察位置。多轮 GAE 还要区分注意力可见、模型动作与真实终止三个掩码。可先抽取动作序列再递推，若环境步也折扣则另存时间间隔。直接把观察设成前章单轮 GAE 的无效间隙会切断未来回报。

#### 框架中的使用方式

在 verl Agentic RL 配方指定多轮 Agent 与工具清单，记录每轮返回的动作区间。

```yaml
# verl，工具文件由部署环境提供
actor_rollout_ref:
  rollout:
    name: sglang
    agent: {default_agent_loop: tool_agent}
    multi_turn:
      enable: true
      format: hermes
      tool_config_path: ./tools.yaml
```

> **官方参考文档**：[Agentic-RL](https://github.com/volcengine/verl/blob/main/docs/start/agentic_rl.rst) · [Agent-Loop](https://github.com/volcengine/verl/blob/main/docs/advance/agent_loop.rst) · [多轮工具](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/multiturn.rst)

### 工具沙箱与超时

#### 解决什么问题

工具重试会产生重复观察，输出不截断还会挤掉下一轮的响应预算。

#### 原理与机制

将工具调用 ID 关联请求和版本。执行结果先去重、截断，再写入观察区，终止或取消都回收会话。

#### 适用场景与边界

verl 先核对数据的 `agent_name` 与注册表，再比对分轮追加和整段重分词得到的 token ID。Sandbox Fusion 指南已注明旧 `SandboxFusionTool` 从仓中移除。需要会话状态时按 `BaseTool` 实现创建、执行与释放，对无状态函数可用 `function_tool`。把执行放在隔离环境中，限制时间、输出、文件访问和网络，按调用 ID 去重。超时和取消也要释放资源，并分别记录工具失败率、模型答错率和等待时间。

#### 框架中的使用方式

以下 MindSpeed-RL 配方限制调用次数和返回长度。进程隔离和权限由工具服务落实。

```yaml
# MindSpeed-RL ReTool，数据预处理模板选 qwen_retool
rl_config:
  verifier_function: [retool_reward]
  async_engine: true
  multi_turn_enable: true
  tool_config_path: ./configs/tools/retool_config.yaml
  max_tool_calls: 1
  max_parallel_calls: 1
  max_total_response_length: 2048
  max_tool_response_length: 256
  tool_response_truncate_side: middle
  tool_parser_format: hermes
```

> **官方参考文档**：[Agentic-RL](https://github.com/volcengine/verl/blob/main/docs/start/agentic_rl.rst) · [Agent-Loop](https://github.com/volcengine/verl/blob/main/docs/advance/agent_loop.rst) · [多轮工具](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/multiturn.rst) · [沙箱接口](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/sandbox_fusion.rst) · [ReTool](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/multi_turn.md) · [A2多轮配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/dapo_qwen25_7b_A2_multi_turn.yaml)

[下一章](03-frameworks-verl-mindspeed-rl.md)把角色切换、重分片和轨迹分组落到 verl 与 MindSpeed-RL 的接口上。
