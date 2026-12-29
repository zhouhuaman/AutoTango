# 1.9 910B2 八大陷阱与官方文档总表

汇总 Ascend 910B2 预训练高频八大实战陷阱（RoPE 缓存、梯度裁剪、AdamW、分块 Loss、同步 GC、参数预取、快速退出与 Zstd 续训）、完整实测对照，以及预训练四仓官方文档直达总表。

## 9. 910B2 预训练八大实战陷阱

```mermaid
flowchart TB
    D["步时或显存异常"] --> H["设备队列空洞"]
    D --> M["峰值随步数改变"]
    D --> R["只有个别卡迟到"]
    H --> A["查同步与重复发射"]
    M --> B["查状态创建和临时副本"]
    R --> C["查回收和桶就绪时间"]
```

下列片段用于解释操作边界。涉及 NPU 的片段需要安装匹配的 torch_npu，并按目标版本核对算子签名。先用小张量对照未融合参考，再观察长序列下的分配和延迟。

下列编号与 `autotango/assets/training/seeds/ascend_infra_top_atoms.json` 一致。证据分为[算子微基准](../06-benchmarks/01-operator-rsi-and-910b2-calibration.md)和[完整任务复测](../06-benchmarks/02-pretraining-t01-t06.md)。前者只覆盖指定形状，后者包含多项改动。未隔离测量的改动只给验证办法。

> **官方参考文档**：[性能分析](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/profile.md) · [调试与快照](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/metrics_and_debugging.md)

### 1. RoPE 重复建表

#### 解决什么问题

`ATOM-ASCEND-INFRA-01-ROPE-CONST-CACHE-ZEROCOPY`

相同频率和长度在 36 层各建一次表，会重复发射正余弦计算。

#### 原理与机制

```mermaid
flowchart TB
    A["同一微批经过 36 层"] -->|每层独立建表| B["正余弦表计算 36 次"]
    A -->|层间共享| C["首层建表 1 次"]
    C --> D{"频率对象、版本、设备、精度、长度及缩放仍匹配"}
    D -->|是| E["其余 35 层可复用"]
    D -->|否| F["表已失效，重新计算"]
    G["频率原地修改但长度不变"] -->|只看长度| H["误用旧表，位置旋转出错"]
    G -->|核查版本| F
```

对照旧路径 `torch.cat((rotated, x[..., rot_dim:]), dim=-1)`。满头旋转时尾段长度为零，直接返回 `rotated` 可避免拼接。36 层共用同一频率对象且命中缓存时，每个微批的建表次数可从 36 次降到 1 次。原地修改频率后应重新建表，用同一长度再跑一次验证失效机制。

```mermaid
flowchart LR
    A["检查频率张量和缓存键"] --> B["命中则复用表"]
    A --> C["失效或不可缓存则重建"]
    B --> D["按真实位置旋转"]
    C --> D
    D --> E["满头直接返回，部分头拼回后缀"]
```

#### 适用场景与边界

这里 `scale` 为 Python 常数。变长拼包要按段内位置索引，增量解码要加真实偏移。部分头维旋转时保留未旋转后缀。缓存最好由模块显式管理，在设备迁移或重新加载后清空。v4.5 的 RoPE 微基准在 512、2048、4096 行的融合倍率分别为 3.68、3.45、3.50 左右，测的是算子替换，不能归为缓存单项收益。

#### 框架中的使用方式

固定频率时，位置表可以在层间共享。若缓存键只有序列长，切换设备、精度、缩放或修改频率后会读到旧表。推理 tensor 可能没有版本计数，必须在读取 `_version` **之前**判断。下例只处理同设备、相同精度、从零连续编号的 BSHD 满头旋转。

```python
import torch
import torch_npu

def apply_ascend_rope_safe(q, k, inv_freq, seq_len, scale=1.0):
    assert q.device == k.device == inv_freq.device and q.dtype == k.dtype
    assert q.size(1) == k.size(1) == seq_len
    assert q.size(-1) == k.size(-1) == 2 * inv_freq.numel()
    cacheable = (not inv_freq.requires_grad and not torch.is_inference(inv_freq)
                 and not torch.is_inference_mode_enabled())
    cached = None
    if cacheable:
        stream = torch.npu.current_stream(q.device)
        key = (inv_freq._version, seq_len, q.dtype, q.device, scale, stream.npu_stream)
        cached = getattr(inv_freq, "_rope_table", None)
    if cached is None or cached[0] != key:
        pos = torch.arange(seq_len, device=q.device, dtype=torch.float32)
        freq = torch.outer(pos, inv_freq.float())
        emb = torch.cat((freq, freq), -1)
        cos = (emb.cos() * scale).to(q.dtype)[None, :, None, :].contiguous()
        sin = (emb.sin() * scale).to(q.dtype)[None, :, None, :].contiguous()
        if cacheable:
            inv_freq._rope_table = (key, cos, sin)
    else:
        _, cos, sin = cached
    return torch_npu.npu_rotary_mul(q, cos, sin), torch_npu.npu_rotary_mul(k, cos, sin)
```

> **官方参考文档**：[旋转位置编码](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rotary-embedding.md) · [旋转算子](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_rotary_position_embedding.md)

### 2. 梯度裁剪瞬时副本

#### 解决什么问题

`ATOM-ASCEND-INFRA-02-INPLACE-FOREACH-GRAD-CLIP-SCALE`

旧写法 `dst.copy_(src * coef)` 在 1 亿个 FP32 元素上会生成约 381 MiB 临时结果。

#### 原理与机制

```mermaid
flowchart TB
    A["梯度为 3、4，阈值 1"] --> B["全局范数 5，缩放系数约 0.2"]
    B -->|先乘再复制| C["生成整份临时结果"]
    C --> D["一亿个 FP32 元素多占约 381 MiB"]
    B -->|唯一存储原地缩放| E["只乘一次，得到 0.6、0.8"]
    B -->|同时传平铺区和它的视图| F["同一地址被乘两次"]
    F --> G["错误结果 0.12、0.16"]
```

在分片域内求唯一梯度的平方和，复制参数只计一次。先完成必要的跨卡规约和非有限值检查，再算 $c=\min(1,\tau/(\lVert g\rVert_2+\epsilon))$。若梯度带 loss scale，先还原尺度。下面要求输入是无重叠的稠密梯度，系数是零维设备张量。

```mermaid
flowchart LR
    A["唯一梯度分片"] --> B["全局平方和与有限性检查"]
    B --> C["计算一个全局系数"]
    C --> D["同一存储按组原地缩放"]
    C --> E["独立目标写入 out"]
```

#### 适用场景与边界

不能同时传入平铺梯度和它的参数视图，否则同一片内存被乘两次。用裁剪前后范数之比验证系数，另外测一次零梯度。foreach 支持度和临时空间随版本变化。

验证用 $g=(3,4)$、阈值 1，缩放后近似 $(0.6,0.8)$。本地 T06 长档 57.45 GiB 是整步分配峰值，不能用它证明该分支节约了 381 MiB。固定梯度列表，在两次独立进程里只改变缩放路径，记录同步前后的峰值和范数。

#### 框架中的使用方式

```python
from collections import defaultdict

import torch

@torch.no_grad()
def inplace_grouped_grad_scale(grads, clip_coef_tensor):
    grouped = defaultdict(list)
    for g in grads:
        if g is not None and g.is_floating_point():
            grouped[(g.device, g.dtype)].append(g)
    for (dev, dt), tensor_list in grouped.items():
        coef = clip_coef_tensor.to(device=dev, dtype=dt)
        torch._foreach_mul_(tensor_list, coef)
```

只有源、目标是同一组待更新梯度时才允许上面的原地缩放。独立输出若不重叠且类型相同，可用下面的分支保留源值。

```python
@torch.no_grad()
def scale_distinct(src, dst, coef):
    assert src.shape == dst.shape and src.dtype == dst.dtype
    torch.mul(src, coef.to(device=src.device, dtype=src.dtype), out=dst)
```

> **官方参考文档**：[梯度分片](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md) · [内存快照](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/metrics_and_debugging.md)

### 3. AdamW 步号错位

#### 解决什么问题

`ATOM-ASCEND-INFRA-03-MULTI-TENSOR-BATCH-FUSED-ADAMW`

把单个参数装进列表再反复调用 foreach，依然要反复发射。按超参数分组，将本地 FP32 主权重一次交给优化器。以下代码假设主权重已装入同步、裁剪后的 FP32 梯度，优化器在训练循环外创建。

#### 原理与机制

```mermaid
flowchart TB
    A["某参数初始步号 0，β1 = 0.9"] --> B{"本步有梯度吗"}
    B -->|无| C["跳过该参数，步号仍为 0"]
    B -->|有| D["仅 AdamW 将步号推进到 1"]
    B -->|外层也加一| E["再经 AdamW 推进到 2"]
    D --> F["正确分母 1 − 0.9 = 0.1"]
    E --> G["错误分母 1 − 0.9² = 0.19"]
    F --> H["首步即能通过主权重差异发现错位"]
    G --> H
```

步数由 AdamW 内部更新。若外层提前给 `state_step` 加一，首步偏置修正就会用到第二步的分母。设备端常驻步数需要后端支持相应模式，不能从 `foreach=True` 推断没有主机同步。对照时检查首步、跳过无梯度参数的一步和恢复后的第一步。

```mermaid
flowchart LR
    A["过滤无梯度参数"] --> B["按设备、精度和超参数成组"]
    B --> C["各参数步号恰好推进一次"]
    C --> D["更新 FP32 主权重与矩"]
    D --> E["回写 BF16 参数视图"]
```

#### 适用场景与边界

910B2 上 16 个 $1024^2$ 元素的 FP32 张量，逐张量版中位 4.3260 ms，foreach 版 1.4114 ms，约 3.07×。分配峰值由 0.281 增至 0.332 GiB。大模型分组要同时控制中间空间和发射次数。

例如 $\beta_1=0.9$ 时首步校正分母应为 0.1，提前加一会变成 0.19。将 `for p in params: update([p])` 改为同组一次调用时，还须按设备、dtype 和 AMSGrad 分开。为无梯度参数过滤列表时，参数、梯度、两个矩、可选最大二阶矩和步号应同步过滤。本节的 foreach 实验不能代替单个融合 AdamW 核的独立测量。

#### 框架中的使用方式

```python
import torch

def make_adamw(master_params, lr, decay):
    return torch.optim.AdamW(master_params, lr=lr, weight_decay=decay,
                             betas=(0.9, 0.95), eps=1e-8, foreach=True)

@torch.no_grad()
def update_local_shard(optimizer, master_and_bf16):
    optimizer.step()
    for master, model_view in master_and_bf16:
        model_view.copy_(master)
    optimizer.zero_grad(set_to_none=True)
```

> **官方参考文档**：[AdamW 状态接口](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_apply_fused_adamw_v2.md) · [EMA 与 AdamW](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/fused_ema_adamw_optimizer.md)

### 4. 分片词表局部归一化

#### 解决什么问题

`ATOM-ASCEND-INFRA-04-NPU-VOCAB-CROSS-ENTROPY`

旧路径 `cross_entropy(local_logits, global_labels)` 在两卡各 4 个词、全局目标 6 时可能越界。即使目标 2 在卡 0 的范围内，局部归一化也少了另一半分母。若 8 个 logits 都为零，正确损失为 $\log 8$，局部只有 $\log 4$。本地候选对 `-100` 走支持忽略标签的实现。示例的 `bool(...all())` 会同步设备，实际可在数据校验阶段建立相同保证。原生包装器只接收完整词表的 FP32 logits，安全回退仍需保留标签平滑。

#### 原理与机制

```mermaid
flowchart TB
    A["Rank 0 · 词 0 至 3"] -->|四个零 logits| B["局部分母为 4"]
    C["Rank 1 · 词 4 至 7"] -->|四个零 logits| D["局部分母为 4"]
    B -->|只在卡 0 算 CE| F["目标 2 得 log 4，目标 6 越界"]
    B --> S["全局最大值为 0，归约指数和为 8"]
    D --> S
    C -->|全局目标 6 对应本地列 2| T["取目标 logit 并跨卡同步"]
    T --> Y["正确损失 log 8"]
    S --> Y
```

```mermaid
flowchart TB
    A["检查词表放置"] --> B["已分片，跨 TP 归约"]
    A --> C["完整词表"]
    C --> D["多块，按有效数累加"]
    C --> E["单块，检查标签与形状"]
    E --> F["满足契约用原生核"]
    E --> G["其余走参考实现"]
```

#### 适用场景与边界

回调包装器负责检查标签范围、空批和算子返回值。若输入形状恰好等于限制，再加一行测试回退分支。对比损失、隐状态梯度和输出头梯度，特别检查各块忽略标签数量不同的情形。

910B2 已有 logits 的 8 块实验为 3.178 → 1.147 GiB、4.4737 → 4.7873 ms。该实验只说明分块的时间与空间取舍，不能推出原生 CE 比分布式 CE 更快。

#### 框架中的使用方式

先确定词表是否完整，再选择核。下例把具体实现作为回调传入。20 万行是本地候选的保守限制。`parallel_ce` 必须做全词表归约，`chunked_ce` 必须按全局有效行数归一化，不能丢失标签平滑参数。

```python
import torch

def select_ce(hidden, weight, labels, *, vocab_sharded, chunks, smoothing, tp,
              parallel_ce, chunked_ce, native_ce, reference_ce):
    if labels.dtype != torch.int64 or labels.shape != (hidden.size(0),):
        raise ValueError("expected one int64 target per row")
    if chunks < 1 or not 0 <= smoothing <= 1:
        raise ValueError("invalid CE options")
    if vocab_sharded:
        fn = parallel_ce
    elif chunks > 1:
        fn = chunked_ce
    elif (tp == 1 and 0 < hidden.size(0) <= 200_000 and smoothing == 0
          and hidden.device.type == "npu"
          and labels.device == hidden.device == weight.device
          and bool(((labels >= 0) & (labels < weight.size(0))).all())):
        fn = native_ce  # 此包装器负责投影和将 logits 转为 FP32
    else:
        fn = reference_ce
    return fn(hidden, weight, labels, chunks=chunks,
              ignore_index=-100, label_smoothing=smoothing)
```

MindSpeed-LLM 完整词表的 FSDP2 路径可用 `--loss-compute-mode chunk --loss-chunk-size 1024` 作分块对照。

> **官方参考文档**：[词表分块](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/chunk_loss.md) · [张量切分](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/tensor-parallel.md) · [精度定位](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/develop/precision_issue.md)

### 5. 垃圾回收引发慢卡

#### 解决什么问题

`ATOM-ASCEND-INFRA-05-TP-SYNC-GC-COLLECT-ALIGNMENT`

对齐各 rank 在集合通信前后的时间戳。若其中一张卡晚进入而其余卡在同一操作上等待，先查看该进程的 GC 事件、取数和日志。周期性暂停并不一定是网络慢。下面只用于对照实验，所有 rank 要进入相同同步点。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as Rank 0
    participant B as Rank 1
    Note over A,B: 对照实验，双方采用相同的正步号条件
    A->>B: 第 100 步边界到达
    B-->>A: 双方进入回收窗口
    par 集中回收
        A->>A: 本地 GC
    and 同步回收
        B->>B: 本地 GC
    end
    Note over A,B: 两端都完成后才离开同步点
    A->>B: 下一次 TP 集合调用
    B-->>A: 核对到达时间差，端到端计入回收开销
```

```mermaid
sequenceDiagram
    participant A as rank 0
    participant B as rank 1
    A->>A: 进入集合调用并等待
    B->>B: 主机 GC 暂停
    B->>A: 迟到的同序号调用
    A-->>B: 通信完成
```

#### 适用场景与边界

T02 的优化版把包围 GC 的 barrier 放在稳态计时前。比较端到端时要计回这些开销。长任务监控主机常驻内存，在一致的步边界安排回收，避免循环引用长期累积。

把各 rank 独立的 `if gc.get_count()[0] > threshold: gc.collect()` 改为一致的正步号条件，如 `step > 0 and step % 100 == 0`，确保所有副本在同一逻辑边界进入。T02 主比较两轮中位从 6028.3 / 6023.4 ms 变为 4463.6 / 4458.3 ms，包含其他优化。要判断 GC 的贡献，应把每次回收区间和最晚进入 TP 集合通信的时间戳逐次对齐。

#### 框架中的使用方式

```python
import gc
from contextlib import contextmanager
import torch.distributed as dist

@contextmanager
def aligned_gc_window():
    was_enabled = gc.isenabled()
    dist.barrier()
    gc.collect()
    gc.disable()
    try:
        dist.barrier()
        yield
    finally:
        if was_enabled:
            gc.enable()
```

用 MindSpeed `--profile --profile-with-cpu` 同时观察迟到卡和等待卡。

> **官方参考文档**：[慢卡定位](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/slow_fast_card_analysis.md) · [运行时线程绑定](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/cpu_affinity.md) · [性能采集](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/profile.md)

### 6. 非首级丢失参数预取

#### 解决什么问题

`ATOM-ASCEND-INFRA-06-DDP-PP-RANK-BUCKET-PREFETCH-FIX`

只看 `pp_rank > 0` 就关闭分桶，可能让后续阶段必须等待完整 AG 才能读第一层。下例是一个适配策略，保留梯度归约或参数预取所需的桶。

#### 原理与机制

```mermaid
flowchart TB
    P["PP Rank 1 · 启用参数预取"] -->|仅按非首级判定| A["禁用分桶，等全部 18 层权重"]
    P -->|检查预取和梯度归约开关| B["保留分桶，首桶提前聚合"]
    X["Rank 0 传来微批激活"] --> F["首层两个输入都已就绪"]
    B -->|首桶权重| F
    A -->|整级聚合结束才满足| W["即使激活已到也可能等待"]
    F --> C["首层启动，记录首次读取时间"]
```

```mermaid
flowchart LR
    A["整级单桶"] --> B["等待全级 AG"] --> C["首层启动"]
    D["分层多桶"] --> E["首桶 AG 完成"]
    E --> F["首层计算"]
    E --> G["下一桶 AG"]
    F --> H["第二层消费"]
    G --> H
```

#### 适用场景与边界

在每级记录桶数、首个参数可用时间、最后一个梯度就绪时间和消费者等待。桶太小也会增加启动次数。先固定层划分扫桶大小，再动微批数。

T04 的 PP2-DP2 两轮为 6304.0 / 6305.7 ms，包含每级 18 层和阻塞收发。DP4 的 12 桶懒分配修复验证的是另一个问题。验证 PP 预取需固定 PP2-DP2 和微批，只换下方的判定，再看首层 AG 是否在上一段计算结束前发起。

#### 框架中的使用方式

```python
def should_disable_ddp_bucketing(
    pp_rank: int, dp_size: int,
    overlap_grad_reduce: bool, overlap_param_gather: bool,
) -> bool:
    if dp_size <= 1:
        return True
    if overlap_grad_reduce or overlap_param_gather:
        return False
    return pp_rank > 0
```

```python
# 非首级只开参数预取时仍要保留桶
assert not should_disable_ddp_bucketing(1, 2, False, True)
assert should_disable_ddp_bucketing(1, 2, False, False)
```

在支持异步 DDP 的基线上用 `--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather` 验证。上例单开预取的断言只测试本地分桶函数。

> **官方参考文档**：[参数预取](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp-param-gather.md) · [调整分桶顺序](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/reset-bucket-group-order.md) · [流水阶段](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-parallel.md)

### 7. 检查点未发布就退出

#### 解决什么问题

`ATOM-ASCEND-INFRA-07-E2E-FAST-EXIT-SAFE-FLUSH`

危险顺序是 `submit_save()` 后直接退出。正确的进程边界如下，所有异常都应传播为失败。只有各卡均健康且进入成功路径时才做最终同步，避免在故障处理中无限等待。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as 训练进程
    participant B as 分片写入端
    participant C as 发布协调者
    A->>B: 提交异步保存
    alt 提交后立即退出
        Note over A,B: 分片可能尚未落盘
        C->>C: 新版本没有完整清单
    else 等待写入并传播结果
        B->>B: 同步临时文件并替换本地分片
        B-->>C: 各卡上报持久化结果
        alt 全部分片核验通过
            C-->>A: 发布完成标志，允许正常收尾
        else 任一卡失败或超时
            C-->>A: 报错并保留上一完整版本
        end
    end
```

冷启动中按需加载可减少未使用算子的初始化，但首次编译仍会落在某个计时窗口。收尾阶段先等待异步更新和主机拷贝完成，再序列化一致快照。每个 rank 写自己的分片，同目录临时文件完成后再替换。

```mermaid
flowchart LR
    S["同步更新与拷贝"] --> A["等待后台写入和持久化"]
    A --> P["核对全体分片并发布清单"]
    P --> B["健康 rank 最终同步"]
    B --> F["刷新日志并销毁进程组"]
    F --> E["正常退出并复读检查点"]
```

#### 适用场景与边界

同文件系统的原子替换只覆盖单个分片。需要抗断电时还要按文件系统语义同步父目录。所有 rank 报告成功后，协调者校验清单再发布完成标志。失败时保留前一代完整版本，通过带超时的错误传播退出。最后等待后台写入，刷出日志，正常销毁通信组。不能用快速退出掩盖写入失败。

T01、T05 的稳态指标不含初始化、日志和检查点。若要评价按需加载与退出优化，另记进程启动至退出的总时长、首步编译和最后一个分片落盘时间。T06 的 `detL0` 有 39 条日志可核查，但缺容器退出码，不能据日志完整推断正常退出。

#### 框架中的使用方式

```python
import os
import tempfile
from pathlib import Path

def publish_shard(path, payload):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
```

MindSpeed-LLM 的 `--ckpt-format torch_dist --async-save` 路径在训练结束时调用 `maybe_finalize_async_save(blocking=True, terminate=True)`。确认请求完成并验证重载。

> **官方参考文档**：[异步保存](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/async_save_torch_dist.md) · [分布式检查点](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/dist_ckpt.md) · [检查点工具](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/checkpoint.md)

### 8. T06 第 31 步续训

#### 解决什么问题

`ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK`

第 30 步能落盘，仍可能在恢复后因步号、数据游标或舍入差异走向另一条轨迹。

#### 原理与机制

```mermaid
flowchart TB
    R["第 30 步存档，准备独立进程重放"] --> A{"第 31 步输入与连续运行一致吗"}
    A -->|否| B["查数据游标、随机数状态和分片范围"]
    A -->|是| C{"损失相同且梯度范数相同吗"}
    C -->|否| D["默认环境长档损失差为 0，范数差 2.968e-5"]
    C -->|是| E{"双卡完整状态哈希一致吗"}
    E -->|否| F["查 AdamW 步号、矩、学习率与 BF16 舍入"]
    E -->|是| G["本次环境与档位通过逐位核对"]
```

```mermaid
flowchart TB
    A["完成第 30 步"] --> B["写入所有分片"]
    A --> C["连续执行第 31 步"]
    B --> D["新进程恢复"]
    D --> E["重放同一批次"]
    C --> F["比较损失和状态"]
    E --> F
```

融合 AdamW 可在一次遍历中更新主权重与两个矩，回写 BF16 时要核对舍入到最近偶数和特殊值。按全局参数名、种子与全局偏移初始化分片，可使切分变化时仍取到同一序列。若使用整数映射如 FNV-1a 派生索引，仍要验证目标初始化分布、张量别名和跨框架一致性。

#### 适用场景与边界

保存形状、类型、字节序、分片范围和校验值。恢复时还要装入优化器步数、学习率调度、随机数状态与数据游标。只对 loss 设容差无法发现全部恢复错误。

| v4.5 独立进程恢复 | 长档损失差 / 范数差 | 短档损失差 / 范数差 | 双卡完整哈希 |
|---|---|---|---|
| 默认 2.10 环境 | 0 / 2.968e-5 | 9.537e-7 / 0 | 两档不一致 |
| 确定性 2.9 环境 | 0 / 0 | 0 / 0 | 两档一致 |

两组软件环境也有变化，不能把差异全部归给一个确定性开关。长档还分别验证了重算 8 层和无重算的恢复。字节重排、融合优化器和初始化是可单独评估的实现选项，表中结果只验证对应试验的恢复状态。

候选融合核可以在 UB 双缓冲间交替搬运与更新，将裁剪系数应用、FP32 AdamW、BF16 回写合并。全局范数先跨唯一分片求和，绑定词表只算一次。编译放在计时窗口外并另报冷启动。比较无压缩与字节重排加 Zstd 时，同步检查写出字节、压缩耗时、读取耗时与恢复后哈希。第 31 步逐位通过只覆盖对应环境和档位。

#### 框架中的使用方式

对 FP32 状态可以先把每个数的四个字节拆成四个平面，再尝试 Zstd。字节重排本身不压缩，能否节省墙钟时间取决于数据分布、CPU 和存储带宽。下例假定同一字节序，输入为非空 CPU FP32 张量。

```python
import torch

def fp32_byteplane_shuffle(fp32_cpu_tensor: torch.Tensor) -> bytes:
    assert fp32_cpu_tensor.dtype == torch.float32 and fp32_cpu_tensor.device.type == "cpu"
    u8 = fp32_cpu_tensor.detach().reshape(-1).contiguous().view(torch.uint8).reshape(-1, 4)
    shuffled = u8.t().contiguous()  # [4, N] 四个连续字节平面
    return shuffled.numpy().tobytes()

def fp32_byteplane_unshuffle(raw_bytes: bytes, shape: tuple) -> torch.Tensor:
    num_elems = 1
    for d in shape:
        num_elems *= d
    if len(raw_bytes) != 4 * num_elems:
        raise ValueError("byte count does not match shape")
    if num_elems == 0:
        return torch.empty(shape, dtype=torch.float32)
    u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).reshape(4, num_elems)
    restored = u8.t().reshape(-1).contiguous().view(torch.float32).reshape(shape)
    return restored
```

```python
# 以实际字节做往返检验，包含正负零
x = torch.tensor([0., -0., 1., -2.5], dtype=torch.float32)
blob = fp32_byteplane_shuffle(x)
y = fp32_byteplane_unshuffle(blob, x.shape)
assert torch.equal(x.view(torch.int32), y.view(torch.int32))
```

MindSpeed-LLM 续训对照保留 `--use-distributed-optimizer`，从同一代检查点加载。去掉 `--finetune`、`--no-load-optim` 与 `--no-load-rng`，逐项核对下一步状态。

> **官方参考文档**：[断点续训](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/checkpoint_resume.md) · [融合更新](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_apply_fused_adamw_v2.md) · [确定性计算](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/deterministic_computation.md)

## 10. 完整训练实测对照

下表列出[本地 910B2 训练报告](../06-benchmarks/02-pretraining-t01-t06.md)的稳态对照。使用固定种子随机初始化和合成 token，训练器是本地 NPU 移植。T03、T06 在各档内先求比，再取几何均值。

| 任务 | 候选 tok/s | 对朴素 | 对强对照 | 解读限制 |
|---|---:|---:|---:|---|
| T01 | 11354.1 | 1.395× | 1.104× | 两个对照均有分片优化器 |
| T02 | 7345.5 | 1.351× | 1.104× | 强对照另行配对 |
| T03 | 11933.6 / 12189.8 | 1.574× | 1.234× | 16 段 / 4 段 |
| T04 | 11494.5 | 2.213× | 1.963× | 对 TP 的比值跨批次 |
| T05 | 19925.1 | 1.945× | 1.096× | 与融合 MBS=1 另行配对 |
| T06 | 11875.9 / 12501.3 | 5.855× | 3.178× | 长 / 短档，朴素版逐微批同步 |

T06 的两个档位每步都处理 32768 个输入 token。长档微批 2，短档微批 8，双卡各累积 4 次。朴素版微批都为 1，要分别累积 8 与 32 次。只看 5.855× 很难知道收益来自哪里，先数同步次数就能解释为何短档对基线更敏感。

增量验证应一次改变一项，保留相同输入和正反序对照。接下来进入[推理服务](../02-serving/01-prefill-decode-and-kv-cache.md)，模型去掉反向和优化器之后，决定批量的主要变量变成每个请求不断增长的历史状态。

> **官方参考文档**：[预训练流程](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/pretrain/mcore/pretrain.md) · [性能诊断](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/megatron_performance_optimization.md) · [数值验收](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/numerical_alignment.md)

## 11. 预训练官方仓库文档索引

按仓库和主题列出常用入口，同一目标只列一次。源码入口用于核对文档没有展开的参数校验、内存布局与调度细节。链接指向各仓的 master 分支，复现实验时应记录实际使用的版本。

| 官方仓库 | 章节与主题 | 延伸阅读与官方仓文档 |
|---|---|---|
| MindSpeed | 1.1 · 一层模型怎样展开 | [MindSpeed 特性索引](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/feature_list.md) |
| MindSpeed | 1.1 · 归一化、位置编码和分组查询 | [RMSNorm](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rms_norm.md) · [RoPE](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rotary-embedding.md) · [Flash Attention](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/flash-attention.md) · [融合注意力接口](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/fusion_attention.md) |
| MindSpeed | 1.1 · MLA 的低秩键值与长上下文外推 | [MLA 维度](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/multi-head-latent-attention.md) |
| MindSpeed | 1.1 · SwiGLU 和稀疏专家 | [SwiGLU](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swiglu.md) · [共享专家](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/shared-experts.md) · [分组矩阵乘](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/gmm.md) |
| MindSpeed | 1.1 · LFM2.5 的门控短卷积 | [EOD 重置](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/eod-reset.md) |
| MindSpeed | 1.1 · 显存按生存期计算 | [显存调度](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/smart_swap.md) · [分布式优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md) |
| MindSpeed | 1.1 · 静态状态字节数 | [低精度优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/low-precision-optimizer.md) |
| MindSpeed | 1.1 · BF16 计算权重怎样复用 FP32 主权重 | [参数副本复用](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/reuse-fp32-param.md) · [半字转换源码](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/memory/reuse_param/reuse_optimizer.py) · [分片实现](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/memory/reuse_param/reuse_distrib_optimizer.py) |
| MindSpeed | 1.1 · 逐张量估算激活 | [激活函数重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/activation-function-recompute.md) |
| MindSpeed | 1.1 · 在重算和卸载之间选择 | [激活重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/recomputation.md) · [注意力卸载](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap_attention.md) |
| MindSpeed | 1.1 · Selective、Full 与图级重算各自保留什么 | [归一化重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/norm-recompute.md) |
| MindSpeed | 1.1 · Virtual Optimizer 与 Muon 的状态和计算 | [MindSpeed Muon](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/muon-optimizer.md) · [优化器分块卸载](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap-optimizer.md) · [逐级卸载预算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-optimizer.md) |
| MindSpeed | 1.1 · 910B2 与 950DT 的低精度训练边界 | [TE 与缩放策略](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/transformer_engine.md) · [MXFP8 权重管理](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/mxfp8/Zero_Redundancy_Weight.md) |
| MindSpeed | 1.1 · 怎样验证隔离 | [EOD 数据预处理](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/preprocess-eod-data.md) · [确定性计算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_deterministic.md) |
| MindSpeed | 1.2 · 从 rank 列表还原设备网格 | [数据并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/data-parallel.md) · [TP 扩展 EP](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-tp-extend-ep.md) |
| MindSpeed | 1.2 · 数据并行怎样省显存 | [异步 DDP](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp.md) · [参数聚合](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-ddp-param-gather.md) · [FSDP2](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/fsdp2.md) · [分层 ZeRO](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/LayerZeRO.md) |
| MindSpeed | 1.2 · TP 与 SP 每层发多少数据 | [张量并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/tensor-parallel.md) · [序列并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/sequence-parallel.md) |
| MindSpeed | 1.2 · 用时序判断能否融合 | [MC2 约束](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/mc2.md) · [开关校验](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/tensor_parallel/mc2.py) · [CoC](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/communication-over-computation.md) · [矩阵乘与全归约](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_mm_all_reduce_add_rms_norm.md) |
| MindSpeed | 1.2 · CP 如何保留全长注意力 | [Ring Attention](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/ring-attention-context-parallel.md) · [双环](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/double-ring.md) · [分块输出合并](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_ring_attention_update.md) · [非对齐环传](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-ring-context-parallel.md) |
| MindSpeed | 1.2 · Ulysses 的两次转置与非整除输入 | [Ulysses](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/ulysses-context-parallel.md) · [动态长度计算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-ulysses-context-parallel.md) · [非均匀分割源码](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/context_parallel/ulysses_context_parallel/unaligned_cp/mapping.py) · [混合 CP](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md) |
| MindSpeed | 1.2 · KVAllGather 的完整键值与填充代价 | [KVAllGather](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/kvallgather-context-parallel.md) · [KV 缓存策略](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/context_parallelism_kv_cache.md) |
| MindSpeed | 1.2 · 流水气泡必须有时间分母 | [流水并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-parallel.md) |
| MindSpeed | 1.2 · VPP 与自动流水切分 | [虚拟流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-pipeline-parallel.md) · [自动流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/automated-pipeline.md) · [流水布局](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-model-parallel-layout.md) · [动态形状](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/variable_seq_lengths.md) · [非等层切分](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-pipeline.md) |
| MindSpeed | 1.2 · ZeroBubble 把反向拆成 B 和 W | [权重梯度分离](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/dualpipev.md) · [前反向重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-fb-overlap.md) |
| MindSpeed | 1.2 · DualPipeV 的级数与卡数 | [参数校验](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/pipeline_parallel/dualpipev_feature.py) |
| MindSpeed | 1.2 · 专家交换看最忙的接收端 | [AllToAll 分发](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-alltoall-dispatcher.md) · [AllGather 分发](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-allgather-dispatcher.md) · [分组乘](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-gmm.md) |
| MindSpeed | 1.2 · MindSpeed 的交换重叠与专家迁移 | [AllToAll 重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-alltoall-overlap-comm.md) · [AllGather 重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-allgather-overlap-comm.md) · [专家激活优化](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-zero-memory.md) · [专家迁移](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/moe_expert_load_balance_placeemnt.md) |
| MindSpeed | 1.2 · DeepEP、MoonEP 与 HMC MegaMoE 的交换归属 | [动态负载均衡](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/balanced_moe.md) |
| MindSpeed | 1.2 · 建域、异步日志与 AI QoS | [替换 Gloo](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hccl-replace-gloo.md) · [异步日志](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-log-allreduce.md) · [AI QoS](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/aiqos.md) · [通信域缓冲](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hccl-group-buffer-set.md) |
| MindSpeed | 1.2 · 让通信时间落到真实的步尾 | [桶顺序](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/reset-bucket-group-order.md) |
| MindSpeed | 1.3 · 从配置追到执行路径 | [MindSpeed 调用链](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/core_call_flow.md) |
| MindSpeed | 1.3 · MindSpeed 的特性组合 | [特性开发](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/feature_development.md) · [导入入口](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/megatron_adaptor.py) · [特性管理](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/features_manager.py) · [补丁管理](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/patch_utils.py) · [SwiGLU 注册](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/fusions/fused_bias_swiglu.py) |
| MindSpeed | 1.3 · 融合算子从选择到验收 | [专家重排](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/moe-token-permute-and-unpermute.md) · [乘加融合](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_matmul_add.md) · [算子总表](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/ops_list.md) |
| MindSpeed | 1.3 · 确定性验证与性能剖析 | [性能采集](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/profile.md) · [Megatron 调优](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/megatron_performance_optimization.md) |
| MindSpeed | 1.3 · 从一次剖析收敛到可复测的并行配置 | [多维自动并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/Automatic_Parallelism.md) · [混合搜索](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/auto_settings.md) · [低精度在线比对](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/te-comparison-online.md) · [张量转储](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_datadump.md) |
| MindSpeed | 1.3 · 1. RoPE 每层都在建表 | [旋转算子](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_rotary_position_embedding.md) |
| MindSpeed | 1.3 · 3. AdamW 分组和步号 | [AdamW 状态接口](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_apply_fused_adamw_v2.md) · [EMA 与 AdamW](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/fused_ema_adamw_optimizer.md) |
| MindSpeed | 1.3 · 7. 退出前确认检查点已经发布 | [分布式检查点](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/dist_ckpt.md) |
| MindSpeed-LLM | 1.1 · 一层模型怎样展开 | [模型支持范围](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/models/supported_models.md) |
| MindSpeed-LLM | 1.1 · MLA 的低秩键值与长上下文外推 | [投影拆分与稀疏注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/multi-latent-attention.md) · [YaRN 外推](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/yarn.md) |
| MindSpeed-LLM | 1.1 · SwiGLU 和稀疏专家 | [Expert Bias 恢复](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/high_availability_expert_bias.md) |
| MindSpeed-LLM | 1.1 · LFM2.5 的门控短卷积 | [混合模型的上下文切分](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/mamba_context_parallel.md) |
| MindSpeed-LLM | 1.1 · 从分项还原检查点 | [HF 与 MCore 权重转换](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/checkpoint_convert_hf_mcore_large_params.md) · [DCP 转 HF](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/checkpoint_convert_hf_dcp.md) |
| MindSpeed-LLM | 1.1 · 词表投影为什么要和交叉熵一起切 | [ChunkLoss](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/chunk_loss.md) · [FSDP2 参数](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/fsdp2/arguments.md) |
| MindSpeed-LLM | 1.1 · Selective、Full 与图级重算各自保留什么 | [V4 细粒度重算](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/deepseek4_fine_grained_recompute.md) |
| MindSpeed-LLM | 1.1 · 注意力激活从卸载到预取 | [异步激活卸载](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/async_activation_offload.md) |
| MindSpeed-LLM | 1.1 · 910B2 与 950DT 的低精度训练边界 | [FSDP2 量化](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/fsdp2/quantization.md) |
| MindSpeed-LLM | 1.1 · 变长拼包需要同时隔离前向和监督 | [变长注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/variable_length_flash_attention.md) · [EOD 预训练](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/pretrain/mcore/pretrain_eod.md) |
| MindSpeed-LLM | 1.2 · FSDP2 的包裹边界与计算流分配 | [FSDP2 调优](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tuning/fsdp2_backend_performance_optimization.md) |
| MindSpeed-LLM | 1.2 · TP 与 SP 每层发多少数据 | [二维张量切分](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/tensor_parallel_2d.md) |
| MindSpeed-LLM | 1.2 · 用时序判断能否融合 | [LLM 适配边界](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/mc2.md) |
| MindSpeed-LLM | 1.2 · KVAllGather 的完整键值与填充代价 | [LLM 长序列配置](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/kvallgather-context-parallel.md) |
| MindSpeed-LLM | 1.2 · VPP 与自动流水切分 | [LLM 交错流水](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/virtual_pipeline_parallel.md) |
| MindSpeed-LLM | 1.3 · 从配置追到执行路径 | [LLM 训练指南](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/user_guide.md) |
| MindSpeed-LLM | 1.3 · Megatron 轨道与独立 FSDP2 轨道 | [MCore 预训练](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/pretrain/mcore/pretrain.md) · [FSDP2 快速入门](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/fsdp2_quick_start.md) · [独立后端](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/fsdp2/fsdp2_basic_features.md) · [模型适配](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/develop/fsdp2/model_adaptation.md) · [预训练数据](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/data_process_pretrain.md) |
| MindSpeed-LLM | 1.3 · 确定性验证与性能剖析 | [LLM 采集](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/profiling.md) · [精度诊断](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/msprobe.md) |
| MindSpeed-LLM | 1.3 · TorchFT 的计划抢占与遗言保存 | [MindSpeed-LLM 高可用](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/high_availability.md) |
| MindSpeed-LLM | 1.3 · 4. 词表分片不能走普通局部交叉熵 | [精度定位](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/develop/precision_issue.md) |
| MindSpeed-LLM | 1.3 · 7. 退出前确认检查点已经发布 | [异步保存](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/async_save_torch_dist.md) |
| MindSpeed-LLM | 1.3 · 8. T06 的第 31 步 | [断点续训](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/checkpoint_resume.md) · [确定性计算](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/deterministic_computation.md) |
| TorchTitan-NPU | 1.1 · MTP 如何对齐未来 token | [MTP 与分块损失](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/mtp.md) · [文档边界](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_tnd.md) |
| TorchTitan-NPU | 1.1 · Selective、Full 与图级重算各自保留什么 | [联合图保存策略](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_graph_trainer_recompute.md) |
| TorchTitan-NPU | 1.1 · 注意力激活从卸载到预取 | [Remat 预取](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/activation_offload.md) · [FSDP2 CPU Offload](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/cpu_offload.md) |
| TorchTitan-NPU | 1.1 · Virtual Optimizer 与 Muon 的状态和计算 | [映射矩状态](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/virtual_optimizer.md) · [DistMuon 与 NovaSwap](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/muon_optimizer.md) |
| TorchTitan-NPU | 1.1 · 910B2 与 950DT 的低精度训练边界 | [低精度训练](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/low_precision_training.md) |
| TorchTitan-NPU | 1.1 · 变长拼包需要同时隔离前向和监督 | [压缩键与 CP](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/context_parallel.md) |
| TorchTitan-NPU | 1.1 · 怎样验证隔离 | [数值对齐](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/numerical_alignment.md) |
| TorchTitan-NPU | 1.2 · 从 rank 列表还原设备网格 | [稀疏网格](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/ep_process_group.md) |
| TorchTitan-NPU | 1.2 · FSDP2 的包裹边界与计算流分配 | [计算流缓冲复用](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/fsdp_compute_stream_allocation.md) |
| TorchTitan-NPU | 1.2 · DeepEP、MoonEP 与 HMC MegaMoE 的交换归属 | [DeepEP 容量与反向](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepep.md) · [MoonEP 副本](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/moonep.md) · [HMC 安装条件](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/hmc_megamoe.md) · [HMC 执行器](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/common/hmc_megamoe.py) |
| TorchTitan-NPU | 1.2 · 独立 EP 通信域、常驻副本与前瞻路由 | [常驻专家分片](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/expert_replication.md) · [检测与路由重放](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/anticipatory_routing.md) |
| TorchTitan-NPU | 1.3 · 从配置追到执行路径 | [TorchTitan-NPU 架构](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md) |
| TorchTitan-NPU | 1.3 · 融合算子从选择到验收 | [融合算子接入](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/fused_ops.md) |
| TorchTitan-NPU | 1.3 · TorchTitan 的设备网格与编译区域 | [Python 配方](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/python_recipes.md) · [组件替换](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/README.md) · [RMSNorm 替换源码](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/common/rms_norm.py) · [启动入口](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/quickstart.md) |
| TorchTitan-NPU | 1.3 · 局部 torch.compile 与 GraphTrainer 联合图 | [局部编译与 AutoFuse](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torch_compile.md) · [V4 联合图](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_graph_trainer.md) · [V4.1 联合图](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_1_graph_trainer.md) |
| TorchTitan-NPU | 1.3 · 双块 EP overlap 的严格顺序 | [固定 EP 调度](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/graph_trainer_ep_overlap.md) · [自动重叠](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/graph_trainer_auto_overlap.md) · [调度替换源码](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/extensions/torchtitan/experiments/graph_trainer/auto_overlap.py) · [V4 图配置](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu_recipes/graph_trainer/deepseek_v4.py) |
| TorchTitan-NPU | 1.3 · SDC 如何定位静默数据损坏 | [SDC 配置与互斥](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/sdc.md) · [SDC 使用指南](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/sdc.md) |
| TorchTitan-NPU | 1.3 · TorchFT 的计划抢占与遗言保存 | [计划抢占](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torchft_preemption.md) · [遗言保存](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torchft_last_words.md) · [检查点](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/checkpoint.md) |
| TorchTitan-NPU | 1.3 · CPU 绑核与主机侧抖动 | [CPU 亲和性](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/cpu_affinity.md) · [性能与内存调试](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/metrics_and_debugging.md) |
| HCCL | 1.2 · 流水气泡必须有时间分母 | [成批收发](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclBatchSendRecv.md) |
| HCCL | 1.2 · 专家交换看最忙的接收端 | [变长交换](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAlltoAllV.md) |
| HCCL | 1.2 · Ring、HD 和 FullMesh 上的归约 | [AllReduce](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAllReduce.md) · [ReduceScatter](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclReduceScatter.md) · [AllGather](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAllGather.md) · [Ring](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/Ring.md) · [折半倍增](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/RHD.md) · [Mesh](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/Mesh.md) |
| HCCL | 1.2 · Multi-NetLayer Clos 的跨域瓶颈 | [HCCL 架构](https://gitcode.com/cann/hccl/blob/master/docs/zh/architecture/architecture-brief.md) · [分层通信](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/hierarchical_comm_principle.md) · [拓扑选层](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_USE_NET_LAYER.md) · [算法配置](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_ALGO.md) · [拥塞诊断](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/switch_congestion_loss.md) |
| HCCL | 1.2 · AIV 与 CCU_SCHED 如何影响计算 | [展开模式](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_OP_EXPANSION_MODE.md) · [950 支持矩阵](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/comm_ops_support_list/comm_ops_support_950.md) · [A2 支持矩阵](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/comm_ops_support_list/comm_ops_support_a2.md) · [任务分析](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/profiling_op_behavior.md) |
| HCCL | 1.2 · HCCL 通信域预算与超时排查 | [域缓冲](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_BUFFSIZE.md) · [入口日志](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_ENTRY_LOG_ENABLE.md) · [建域过程](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/fault_diagnosis/comm_domain_init_flow.md) · [参数一致性](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/fault_diagnosis/param_consistency_check_EI0005.md) · [执行超时](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/fault_diagnosis/notify_wait_timeout_EI0002.md) · [建链超时](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_CONNECT_TIMEOUT.md) · [执行超时](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_EXEC_TIMEOUT.md) |
| HCCL | 1.2 · 让通信时间落到真实的步尾 | [分析流程](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/analysis_flow.md) · [快慢卡分析](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/slow_fast_card_analysis.md) |
| HCCL | 1.3 · 确定性验证与性能剖析 | [确定性归约](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_DETERMINISTIC.md) |

> [!TIP] 延伸阅读：openPangu 超节点实践
> 面向 505B 混合注意力架构与昇腾 950 超节点的大规模 MXFP8 低精训练、分层专家并行、Hyper-DCP 与秒级容灾恢复实践，详见 [7.1 505B 预训练与 950 超节点低精训练](../07-openpangu/01-openpangu-training-system.md) 与 [7.4 openPangu-op 核心算子重写与 KIR 映射](../07-openpangu/04-openpangu-ascend-ops.md)。
