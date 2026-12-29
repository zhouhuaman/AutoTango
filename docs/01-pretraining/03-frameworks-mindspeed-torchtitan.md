# 1.3 在 MindSpeed 与 TorchTitan 中定位训练开销

[上一章](02-parallelism-and-comm.md)的 T04 案例改变了梯度桶的生存期。要在框架中复现这类改动，先沿一次更新追踪三处代码。谁决定分片，谁在反向钩子中发起通信，谁在更新后把新参数交给下一层。只看启动参数，无法确认优化是否实际运行。

## 从配置追到执行路径

| 入口 | 优先查阅 | 在 NPU 上验证 |
|---|---|---|
| Megatron-Core 与 MindSpeed-LLM | 并行组、模块替换、分布式优化器 | 补丁生效顺序、通信桶与参数视图 |
| DeepSpeed ZeRO | 分片阶段、参数预取和换出 | 完整参数出现时间、主机传输 |
| PyTorch FSDP2 | fully_shard 的模块边界 | DTensor 放置和前向后重分片 |
| TorchTitan-NPU | 并行计划、编译区域和图变换 | 重排后的依赖与实际通信次数 |

低精度训练还要检查矩阵输入格式、累加类型、尺度和检查点。910B2 的本地配方使用 BF16。迁往 950DT 时可评估 FP8 或 MXFP8，但尺度分组和更新方式会影响数值。仅把 GPU 配置里的 FP8 开关移过来无法验证内核选择。

```mermaid
flowchart TB
    A["模型与并行配置"] --> M["MindSpeed 特性校验"]
    A --> T["TorchTitan 设备网格"]
    M --> P["注册补丁和通信钩子"]
    T --> G["分片与图变换"]
    P --> X["检查算子和通信时间线"]
    G --> X
    X --> V["对齐损失与参数更新"]
```

### MindSpeed 的特性组合

从 `features_manager` 追踪参数注册、校验和补丁挂载，再检查构造出的实际模块。若补丁依赖导入顺序，在替换前就保存的函数引用可能仍指向旧实现。用一次小批采集 QKV 投影次数、归约类型、形状和调用栈，比只打印配置更可靠。

下面是仓内适配器使用的启动片段。模型、数据和优化器参数通过调用者的参数列表补入。假设 8 卡、TP2、PP2、CP1，则 DP2。若全局批量 16、微批 1，累积 8 次，满足前章所述微批下限。此例选择 DualPipeV，未启用 TP MC2。

```bash
torchrun --nproc_per_node=8 pretrain_gpt.py \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 2 \
    --sequence-parallel \
    --schedules-method dualpipev \
    --dualpipev-dw-detach \
    --recompute-granularity selective \
    --bf16 "$@"
```

若要单独测试 TP MC2，移除 DualPipeV 相关参数，保持 TP 与 SP，按当前适配器加入 `--use-ascend-mc2`。比较时记录调度也发生了变化。测试 MoE 的 grouped GEMM 或 AllToAll 重叠应另设对照。走独立 FSDP2 路径时，先检查模型类是否能加载绑定词表和自定义层，再确认优化器在分片完成后创建。

### TorchTitan 的设备网格与编译区域

`DeviceMesh` 描述逻辑轴，DTensor 记录每个张量在这些轴上复制还是分片。用一层检查实际 local shape 和通信组，再把并行计划铺到全模型。遇到长序列重编译，先统计每个区域的图数量、形状守卫和回退原因。逐层或按重复块编译可以缩小重新编译的范围，跨区的变换机会也会减少。

以下 TOML 展示仓内方案的字段关系，完整键名和后端以目标版本解析器为准。两个 degree 都取 8 时要核对专家网格与稠密网格的复用关系。

```toml
# TorchTitan-NPU 字段示意（FSDP2 + DeepEP + GraphTrainer Auto-Overlap）
[training]
dtype = "bf16"
num_tokens_per_microbatch_per_dp_rank = 8192
num_tokens_per_train_step = -1  # 示例按每步一个微批解释

[parallelism]
fsdp_mode = "fsdp2"
data_parallel_shard_degree = 8
expert_parallel_degree = 8
tensor_parallel_degree = 1
pipeline_parallel_degree = 1

[compile]
mode = "graph_trainer"
backend = "npugraph_ex"
enable_passes = true
ep_overlap = "auto"
passes = ["moe_metadata_pass", "npu_moe_auto_overlap_pass"]

[comm]
dispatcher = "deepep"
alloc_on_compute = true
```

图上做 EP 重叠时，`moe_metadata_pass` 先标记路由、交换和分组乘边界。随后由 `ep_schedule_pass` 插入固定调度，或由 `npu_moe_auto_overlap_pass` 选择重叠顺序。若第一步没找到对应节点，第二步可能根本没有改图。对比编译前后每个专家分支的 Dispatch 和 Combine 次数。

在 `autotango/training/framework_adapters.py` 中检查图模式、后端、EP 大于 1、PP 为 1、微批累积和本地 token 数能否均分成两块。若 $8192$ 行经 TP 和 CP 切分后只剩 $2048$ 行，两块各 $1024$ 行。先验整除再做整数除法，避免丢尾。使用 HMC 融合交换时检查另一个 pass 是否又插入相同通信。

## 从异常现象定位到代码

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

### 1. RoPE 每层都在建表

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

这里 `scale` 为 Python 常数。变长拼包要按段内位置索引，增量解码要加真实偏移。部分头维旋转时保留未旋转后缀。缓存最好由模块显式管理，在设备迁移或重新加载后清空。v4.5 的 RoPE 微基准在 512、2048、4096 行的融合倍率分别为 3.68、3.45、3.50 左右，测的是算子替换，不能归为缓存单项收益。

### 2. 梯度裁剪造成瞬时副本

在分片域内求唯一梯度的平方和，复制参数只计一次。先完成必要的跨卡规约和非有限值检查，再算 $c=\min(1,\tau/(\lVert g\rVert_2+\epsilon))$。若梯度带 loss scale，先还原尺度。下面要求输入是无重叠的稠密梯度，系数是零维设备张量。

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

不能同时传入平铺梯度和它的参数视图，否则同一片内存被乘两次。用裁剪前后范数之比验证系数，另外测一次零梯度。foreach 支持度和临时空间随版本变化。

### 3. AdamW 分组和步号

把单个参数装进列表再反复调用 foreach，依然要反复发射。按超参数分组，将本地 FP32 主权重一次交给优化器。以下代码假设主权重已装入同步、裁剪后的 FP32 梯度，优化器在训练循环外创建。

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

步数由 AdamW 内部更新。若外层提前给 `state_step` 加一，首步偏置修正就会用到第二步的分母。设备端常驻步数需要后端支持相应模式，不能从 `foreach=True` 推断没有主机同步。对照时检查首步、跳过无梯度参数的一步和恢复后的第一步。

910B2 上 16 个 $1024^2$ 元素的 FP32 张量，逐张量版中位 4.3260 ms，foreach 版 1.4114 ms，约 3.07×。分配峰值由 0.281 增至 0.332 GiB。大模型分组要同时控制中间空间和发射次数。

### 4. 词表分片不能走普通局部交叉熵

先确定词表是否完整，再选择核。下例把具体实现作为回调传入。20 万行是本地候选的保守限制。`parallel_ce` 必须做全词表归约，`chunked_ce` 必须按全局有效行数归一化，不能丢失标签平滑参数。

```python
import torch

def select_ce(hidden, weight, labels, *, vocab_sharded, chunks, smoothing,
              parallel_ce, chunked_ce, native_ce, reference_ce):
    if labels.dtype != torch.int64 or labels.shape != (hidden.size(0),):
        raise ValueError("expected one int64 target per row")
    if chunks < 1 or not 0 <= smoothing <= 1:
        raise ValueError("invalid CE options")
    if vocab_sharded:
        fn = parallel_ce
    elif chunks > 1:
        fn = chunked_ce
    elif hidden.size(0) <= 200_000 and smoothing == 0:
        fn = native_ce
    else:
        fn = reference_ce
    return fn(hidden, weight, labels, chunks=chunks,
              ignore_index=-100, label_smoothing=smoothing)
```

回调包装器负责检查标签范围、空批和算子返回值。若输入形状恰好等于限制，再加一行测试回退分支。对比损失、隐状态梯度和输出头梯度，特别检查各块忽略标签数量不同的情形。

### 5. 一张卡的 Python 回收让整组等待

对齐各 rank 在集合通信前后的时间戳。若其中一张卡晚进入而其余卡在同一操作上等待，先查看该进程的 GC 事件、取数和日志。周期性暂停并不一定是网络慢。下面只用于对照实验，所有 rank 要进入相同同步点。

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

T02 的优化版把包围 GC 的 barrier 放在稳态计时前。比较端到端时要计回这些开销。长任务监控主机常驻内存，在一致的步边界安排回收，避免循环引用长期累积。

### 6. 非首流水级失去参数预取

只看 `pp_rank > 0` 就关闭分桶，可能让后续阶段必须等待完整 AG 才能读第一层。下例是一个适配策略，保留梯度归约或参数预取所需的桶。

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

在每级记录桶数、首个参数可用时间、最后一个梯度就绪时间和消费者等待。桶太小也会增加启动次数。先固定层划分扫桶大小，再动微批数。

### 7. 退出前确认检查点已经发布

冷启动中按需加载可减少未使用算子的初始化，但首次编译仍会落在某个计时窗口。收尾阶段先等待异步更新和主机拷贝完成，再序列化一致快照。每个 rank 写自己的分片，同目录临时文件完成后再替换。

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

同文件系统的原子替换只覆盖单个分片。需要抗断电时还要按文件系统语义同步父目录。所有 rank 报告成功后，协调者校验清单再发布完成标志。失败时保留前一代完整版本，通过带超时的错误传播退出。最后等待后台写入，刷出日志，正常销毁通信组。不能用快速退出掩盖写入失败。

### 8. T06 的第 31 步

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

保存形状、类型、字节序、分片范围和校验值。恢复时还要装入优化器步数、学习率调度、随机数状态与数据游标。只对 loss 设容差无法发现全部恢复错误。

| v4.5 独立进程恢复 | 长档损失差 / 范数差 | 短档损失差 / 范数差 | 双卡完整哈希 |
|---|---|---|---|
| 默认 2.10 环境 | 0 / 2.968e-5 | 9.537e-7 / 0 | 两档不一致 |
| 确定性 2.9 环境 | 0 / 0 | 0 / 0 | 两档一致 |

两组软件环境也有变化，不能把差异全部归给一个确定性开关。长档还分别验证了重算 8 层和无重算的恢复。字节重排、融合优化器和初始化是可单独评估的实现选项，表中结果只验证对应试验的恢复状态。

## 回到完整训练比较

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

这些检查可按顺序在仓内检索 `ATOM-ASCEND-INFRA-01` 至 `08`。增量验证应一次改变一项，保留相同输入和正反序对照。接下来进入[推理服务](../02-serving/01-prefill-decode-and-kv-cache.md)，模型去掉反向和优化器之后，决定批量的主要变量变成每个请求不断增长的历史状态。
