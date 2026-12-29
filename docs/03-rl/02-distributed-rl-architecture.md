# 3.2 分布式在线 RL 的权重同步与负载均衡

[上一章](01-grpo-ppo-math-and-lifecycle.md)要求行为概率属于实际采样的策略。分布式系统还要回答一个问题。优化器已经完成更新时，采样图下一次读到的是哪一份权重？版本号、存储地址和数据写入事件给出三种不同的信息，少了任何一种都可能读到旧值。

## 先看完整的八步时间线

下表取自[本地 910B2 报告](../06-benchmarks/03-rl-r01-r05.md)。每轮重启后更新 8 次，每轮计 5888 个有效响应 token。每步取较慢 rank 的四段，再按轮累计。A 为朴素版，S 为已优化的共置对照，B 为候选。B 列是四轮平均，配对倍率只使用各自的两轮 B。

| 任务与版本 | 生成 ms | 打分与优势 ms | 训练更新 ms | 刷新 ms | 合计 ms |
|---|---:|---:|---:|---:|---:|
| R02 A | 13344.0 | 2928.4 | 3783.9 | 26164.9 | 46221.2 |
| R02 S | 7484.5 | 2089.4 | 3316.8 | 841.4 | 13732.2 |
| R02 B | 7523.8 | 297.7 | 2950.0 | 791.7 | 11563.2 |
| R03 A | 18267.8 | 11834.6 | 5706.2 | 27840.3 | 63648.8 |
| R03 S | 7859.3 | 3105.6 | 5234.0 | 838.7 | 17037.5 |
| R03 B | 9389.0 | 997.9 | 4249.3 | 792.8 | 15429.0 |

R02 A 的刷新占 $26164.9/46221.2=56.6\%$。即使训练更新完全免费，也只能得到 $46221.2/(46221.2-3783.9)\approx1.089$ 倍。到了 S，刷新已降到约 6.1%，此时再优化传输，收益受到不同上限约束。R03 B 的生成甚至慢于 S，合计时间仍下降，差别主要在打分和训练。

### 分清控制消息和参数数据

Ray 可以编排角色、发送版本号和任务句柄。若把每个参数经主机序列化再传给另一个进程，还要为设备同步、拷贝和对象管理付费。本地 R02 A 用逐张量 CPU 字节序列化模拟这条路径，实验没有运行真实 Ray 调度器。因此测得的 26164.9 ms 不能称为 Ray 自身开销。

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

## 三种权重交接方式

独立进程可以用 HCCL 广播或点对点传输连续分桶。先交换参数清单、切分轴、类型、偏移和版本，再搬运数据。IPC 可以共享可访问的设备存储，但要维持所有者生命周期，处理访问权限和完成事件。发件方提前复用源桶，收件方可能拿到两个版本的混合数据。

混合并行引擎可以按训练与推理拓扑的交集直接重分片。FSDP2 若每次聚合后还原完整参数，采样器可暂时使用同一个模块。R02 B 在双卡上每 5 层分组并另设根组，异步提交多个聚合后等待，前向后保留到反向结束。省掉了独立采样副本，但下次聚合可能得到不同的基地址。

固定存储方案则让 BF16 策略权重常驻。R05 B 把 28 层切成 6、6、6、6、4 层五个桶，再把绑定词表与末层归一化放入第六桶。更新时对完整梯度做 ReduceScatter，在各自的 FP32 分片上更新，再将 BF16 分片 AllGather 回原缓冲。训练和采样共用同一份 BF16 权重。这里仍有梯度拼接、通信和类型转换。

### 六桶更新的实现边界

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

这段程序在反向结束后才启动归约，因此完整梯度会短暂驻留。`p.grad = None` 只解除原参数引用，通信的拼接输入仍需保留到完成。AG 的源切片和目的桶本来重叠，示例用副本隔开，并把副本与句柄一起保留。梯度用 SUM 归约后除以卡数，配合前章的 $D/N$ 缩放。全局范数检查引入一次有意的主机同步，性能分析应将其计入。

### 图为什么需要重新捕获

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

本地先导试验两次遇到 107025。后续把 FSDP2 聚合移到图外，在显式流上预热，再捕获单 token 分组矩阵乘路径。这个处理只对应当次调用栈。下面的 `forward_step` 由调用方提供，接收静态输入、位置、KV 和位置范围。只适用于重复写同一位置不会推进额外状态的路径，带原地短卷积的 R04 另走 eager。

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

### 独立配对验证

第二轮采用 B–C–C–B，每轮从相同检查点重启。C 将 Actor 换为六桶，R03 的 Critic 仍为 FSDP2。下表时间为每轮八步合计，捕获数为每卡每轮。

| 配置 | 捕获次数 | 生成 ms | 打分 ms | 更新 ms | 刷新 ms | 预留 GiB | 响应 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| R02 B | 8 | 7998.8 | 376.4 | 3231.6 | 796.9 | 33.04 | 474.70 |
| R02 C | 1 | 3564.0 | 316.6 | 3005.7 | 1.9 | 29.98 | 854.79 |
| R03 B | 8 | 9274.3 | 1020.4 | 4807.7 | 796.8 | 42.08 | 370.33 |
| R03 C | 1 | 3802.5 | 973.2 | 4336.4 | 1.5 | 38.76 | 646.07 |

R02 C 的四段合计约 6888.2 ms，$5888/6.8882\approx854.8$ tok/s。R03 C 合计约 9113.6 ms。对应配对倍率为 1.801× 和 1.745×。同步已部分移入训练，刷新减少不能直接算成净收益。分片、优化器和捕获次数同时改变，单独的图收益需要额外消融。两次实验的 B 速率不同，不能连乘倍率。

## 放置角色与发布版本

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

在一次采样对应一次更新的严格协议下，记录 `(actor_before, sampled, actor_after, installed)`，每步应为 $(t,t,t+1,t+1)$。八次采样读取 v0 至 v7，最后安装 v8。可以在步内重叠独立工作，不能在新权重就绪前拿旧策略完成下一步采样。若允许策略滞后，应另定义数据选择和校正方法。

本地报告抽查共享嵌入前 16 行和各层 Down 投影每隔 4096 个元素，比较 Actor、Rollout、跨卡摘要和相邻版本。R01 至 R05 每步最少变化元素分别为 380、805、832、1620、776。它能发现漏写回和部分停更，不能证明全模型逐字节一致。有效更新为零也可能源于奖励饱和。先导实验曾出现 32 条全对，应检查组方差和梯度，不能只给版本号加一。

### 将执行选择映射到 RLFSIR

| 结构 | 描述 | 应检查的边界 |
|---|---|---|
| RolePlacementIR | 五类角色的 rank 列表 | R03 需要 Critic 与 RM，角色集合不能越界 |
| WeightRefitIR | ray、hybrid3d、hccl、ipc 和刷新间隔 | 仓内 IPC 要求 Actor 与采样 rank 集合一致 |
| RolloutEngineIR | 后端、TP、LPT 和并发槽 | TP 必须整除采样 rank 数 |
| TrainUpdateIR | FSDP2、去填充、优化器、卷积重置 | R04 单独验证跨段隔离 |
| MemoryLifecycleIR | KV 休眠与优化器卸载 | 逐阶段估算峰值，再复核实际分配 |

`autotango/rl/contracts.py` 对 R01、R04 锁定基准放置和引擎字段，R05 指定独立解码器。结构能表达某个配置，不等于该配置通过数值或版本检查。筛选时先排除错版、漏算和 OOM，再比较吞吐、峰值显存、慢卡等待及刷新时间。用 IPC 近似同进程共享时，记录这种映射的误差。

## 长度均衡需要保留原始轨迹编号

R02 的 32 条轨迹预算为 $(32,30,27,24,22,19,16,14)$，各重复四次。按连续次序划分，前 16 条共 452 个有效 token，后 16 条共 284 个，相差 168。最长预算分别为 32 与 22。固定槽位解码即使屏蔽完成行，也可能做无效计算，因此既要看总长度也要看最长行。

```mermaid
flowchart TB
    O["原始轨迹编号"] --> L["按预算降序"]
    L --> A["分配到较轻的副本"]
    A --> B["按原始编号取随机流"]
    B --> C["汇总奖励"]
    C --> D["逆置换还原提示组"]
```

等槽位 LPT 依次把最长剩余任务放到尚有空槽且总负载最小的卡。这个例子两卡各得每档两条，总计各 368 个 token。本地实现按步生成整批均匀随机数后按原始编号选行。通用实现可用种子、训练步、策略版本、提示编号和响应编号标识随机流，不能按重排后的本地槽号生成。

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

R02、R03、R05 主实验 S 到 B 的平均每步卡间采样时间差分别由 354.26、355.07、391.33 ms 降至 6.24、4.77、4.39 ms。B 同时改动了其他执行路径。更接近单因素对照的是 R04 双 TP1 副本附加实验，时间差从 179.32 降至 35.32 ms，吞吐从 731.73 升至 768.26 tok/s，即 1.050×。主实验是两张卡合成一个 TP2 采样器，不能把附加结果替换进主表。

### 训练微批的代价还与长度平方有关

令 $s_i$ 为提示加响应的长度。近似代价 $c_i=a s_i+b s_i(s_i+1)/2$ 可用几档前向时间拟合。两组总长度相同也可能计算不均。如 100 与 20 的因果位置对共 5260，两个 60 只有 3660。训练前已经知道完整长度，可以用 Karmarkar–Karp 差分法近似平衡两组计算量。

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

差分法不保证两组条数相同。若 AllGather 要求等形状，需补齐元数据或选用带容量约束的划分。线上自由生成开始前并不知道结束长度，只能用预算、预测或在途负载动态补位。无论怎样重排，损失都应沿用[全局响应分母](01-grpo-ppo-math-and-lifecycle.md)。

[下一章](03-frameworks-verl-mindspeed-rl.md)把角色切换、重分片和轨迹分组落到 verl 与 MindSpeed-RL 的接口上。
