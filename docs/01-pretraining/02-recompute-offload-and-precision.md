# 1.2 重算、卸载、优化器与低精度

承接 [1.1 单层计算、显存峰值与词表投影](01-fundamentals-and-memory.md)，本章系统拆解静态参数复用、激活重算与异步卸载、虚拟优化器与 Muon 正交更新，以及 BF16/FP8/MXFP8 低精度训练边界。

## 4. 重算与激活卸载

| 方法 | 反向前保留的设备激活 | 额外代价 | 检查项 |
|---|---|---|---|
| 保留激活 | 全部保存张量 | 无重算或搬运 | 计入第二步状态 |
| 选择性重算 | 除重算项外的中间值 | 重放部分子图 | 实际保存列表和融合边界 |
| 整层重算 | 仅保留层边界等必要量 | 重做层前向 | 随机状态和通信是否重复 |
| 异步卸载 | 未卸载或已预取的部分 | D2H、H2D 和锁页内存 | 预取是否赶上反向 |

先按每节省 1 GiB 增加多少步时排序。v4.5 的 T06 长档补充对照中，重算 8 层使峰值分配从 57.45 降至 53.57 GiB，步时从 2763.52 增至 2896.34 ms，约合 34.2 ms/GiB。预留量只降了 0.45 GiB。排查 OOM 时要分清回收的是活跃张量还是能交还给其他内存池的预留段。

> **官方参考文档**：[激活重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/recomputation.md) · [注意力卸载](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap_attention.md)

### Selective 选择性重算

#### 解决什么问题

T04 每层约 993 MiB 的示例中，若只差少量容量，重放整个前向的代价可能过高。

#### 原理与机制

保留子图入口，反向时重新生成选中的中间值。选择粒度决定丢掉多少张量，也决定哪些通信会被重放。

```mermaid
flowchart TB
    F["同一层前向"] --> A["Selective 保留投影和 FFN 结果"]
    A --> AR["重放选中的注意力子图"]
    F --> B["Full 只留分组入口和必要状态"]
    B --> BR["从入口重放组内前向"]
    F --> C["GraphTrainer 联合前反向图"]
    C --> CR["先保留强制节点，再按策略重放"]
```

#### 适用场景与边界

FA 已消去大方阵时，可回收的注意力中间值会减少。legacy 的 FA 与此选择性路径不兼容。

#### 框架中的使用方式

MindSpeed 用 `--recompute-activations`。在相同微批下比较注意力重放次数与分配峰值。

> **官方参考文档**：[激活重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/recomputation.md) · [归一化重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/norm-recompute.md)

### Full 整层分组重算

#### 解决什么问题

多层前馈和归一化输出占满 HBM 时，只重放注意力仍可能放不下。

#### 原理与机制

以单级 12 层为例。Full Recompute 的 `uniform` 每 3 层一组时有 4 个组入口，按上面的 64 MiB 入口估计共 256 MiB，反向要容纳组内重建值。换成 `block` 则只重算开头 3 层，另 9 层仍按常规保存。

```mermaid
flowchart TB
    A["同一流水级 12 层 · 参数取 3"] --> B["uniform 每 3 层一组"]
    A --> C["block 只重算最前 3 层"]
    B --> U["留第 1、4、7、10 层入口"]
    U --> D["4 × 64 MiB = 256 MiB"]
    D --> E["反向先从第 10 层重建到第 12 层"]
    C --> F["第 1 至 3 层反向重建"]
    C --> G["其余 9 层照常保存中间值"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class U keep
```

#### 适用场景与边界

增大组长可减少入口数量，却会放大反向重建的临时峰值。带随机算子的组必须重现相同随机状态。

#### 框架中的使用方式

```bash
# 两次独立试验，在同一训练脚本中择一追加
uniform_args=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 3)
block_args=(--recompute-granularity full --recompute-method block --recompute-num-layers 3)
```

> **官方参考文档**：[激活重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/recomputation.md)

### GraphTrainer 细粒度重算

#### 解决什么问题

固定按层切分可能重复运行代价高的专家投影。

#### 原理与机制

DeepSeek-V4 GraphTrainer 在联合 FX 图上保留随机状态、反向必需值和 FSDP 强制节点，裁剪和更新在图外。

```mermaid
flowchart TB
    A["联合 FX 图中的前向节点"] --> B{"属于强制保留项？"}
    B -->|"是"| C["留随机状态、反向必需值及 FSDP 指定值"]
    B -->|"否"| D{"额外留专家激活？"}
    D -->|"匹配 moe-save"| E["保留命中的激活，减少 W13 重放"]
    D -->|"丢弃可重建值"| F["反向重跑对应子图"]
    E --> T["核对 GEMM 次数、聚合次数与峰值"]
    F --> T
```

#### 适用场景与边界

只在对应的 V4 联合图上比较策略。模型结构改变后要重新检查匹配到的节点。

#### 框架中的使用方式

以 `config.compile.memory_policy = "full"` 为基线，再试 `"dsv4-mhc"` 和 `"dsv4-mhc-moe-save"`。后者多存专家激活，减少 W13 或 W1/W3 的重放。检查同一层的 GEMM 计数、参数聚合次数和峰值。如果三者均未变，先看图中是否匹配到了目标算子。

> **官方参考文档**：[重算粒度](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/recomputation.md) · [归一化重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/norm-recompute.md) · [V4 细粒度重算](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/deepseek4_fine_grained_recompute.md) · [联合图保存策略](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_graph_trainer_recompute.md)

### swap_attention 卸载

#### 解决什么问题

整层重算会重复执行大矩阵乘，注意力保存值又要一直占用设备内存。

#### 原理与机制

```mermaid
sequenceDiagram
    participant C as NPU 计算流
    participant D as D2H 流
    participant H as 锁页主存
    participant P as H2D 流
    C->>D: 第 i 层保存张量已写完
    D->>H: 异步拷出
    C->>C: 继续前向
    D-->>C: 源存储可回收
    C->>P: 反向到第 i 加一层时预取
    H->>P: 读回第 i 层
    C->>C: 计算第 i 加一层反向
    P-->>C: 事件完成后才能消费
```

#### 适用场景与边界

需要 FA 和足够的锁页内存。只有拷出后到预取前的间隔能回收显存，靠近反向的层要单独计时。

#### 框架中的使用方式

MindSpeed 在 FA 上追加 `--use-flash-attn --swap-attention`。MCore 默认预取 self_attention，叠加 `--recompute-num-layers 3` 时每个 PP 级前 3 层的全连接部分另做重算。D2H 完成前不能回收源，H2D 完成前不能回收主机槽。

> **官方参考文档**：[注意力卸载](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap_attention.md) · [异步激活卸载](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/async_activation_offload.md)

### 按层异步卸载激活

#### 解决什么问题

同一层里的激活大小和重建成本不同。把所有保存值都换出，可能使 910B2 在反向开始前等待整层回传。

#### 原理与机制

MindSpeed-LLM 的 `async_save_on_cpu` 在保存钩子中过滤张量，以层号和张量序号记录存储位置。只有通过基础检查和自定义筛选的值才进入换出流程。反向取回当前值时，可提前读取后续值。

```mermaid
sequenceDiagram
    participant C as NPU 计算流
    participant D as DMA 拷贝流
    participant H as 主机内存
    C->>C: 钩子按层筛选保存值
    alt 末层或未通过筛选
        C->>C: 原张量留在设备
    else 第 3 层的第 2 个值入选
        C->>D: 等待写完事件
        par 拷出
            D->>H: 按层号和序号存放
        and 继续前向
            C->>C: 运行第 4 层
        end
        D-->>C: 拷出完成后才能回收源
        H->>D: 按编号预取第 3 层激活
        D-->>C: 等待回传完成再交给反向
    end
```

#### 适用场景与边界

优先选择重建代价高、传输量小的保存值。末层紧邻反向，源码跳过它的前向 D2H。若重算已经丢弃某项激活，不能把该项再次计入卸载收益。

#### 框架中的使用方式

按 MindSpeed-LLM 的 Qwen3 MoE 例子，先创建一条拷贝流，按层传入编号。以下假设 `layers` 中每个块接收并返回一个隐藏状态张量，实际模型保留原有掩码和位置参数。

```python
import torch
import torch_npu
from mindspeed_llm.fsdp2.features.async_offload import async_save_on_cpu

offload_stream = torch.npu.Stream()
for index, layer in enumerate(layers):
    with async_save_on_cpu(h2d_stream=offload_stream, d2h_stream=offload_stream,
                           block_idx=index, depth=len(layers), prefetch=True):
        hidden = layer(hidden)
```

> **官方参考文档**：[异步激活卸载](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/async_activation_offload.md) · [保存钩子源码](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/mindspeed_llm/fsdp2/features/async_offload.py) · [Qwen3 MoE 调用](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/mindspeed_llm/fsdp2/models/qwen3/qwen3_moe.py)

### 激活卸载与反向预取

#### 解决什么问题

反向在取回激活时才发起 H2D，会把整段传输放在关键路径上。

#### 原理与机制

TorchTitan-NPU 的 `activation_offload` 用 saved tensor hooks 配合内置 Remat 策略，适用 PP1 的 eager 或 block_compile。末层留在设备，默认跳过小于 1 MiB 的张量以及参数、非基础格式等。假设每层换出 64 MiB，实测前应先按单向 32 GiB/s 的假定带宽估算，读回约 1.95 ms。若前一段反向只提供 1.2 ms，则仍暴露约 0.75 ms。预取提前一层会多占一个设备槽，还要检查跨 NUMA 访问。

```mermaid
sequenceDiagram
    participant C as NPU 计算流
    participant D as DMA 预取流
    participant H as 主机内存
    C->>D: 开始上一段反向时发起预取
    par 计算可遮住的区间
        C->>C: 完成 1.2 ms 反向
        Note over C: 还需等待约 0.75 ms
    and 读回下一段激活
        H->>D: 取出 64 MiB
        D->>D: 假设每秒 32 GiB 共需 1.95 ms
    end
    D-->>C: H2D 完成事件
    C->>C: 使用已到达的 64 MiB
```

#### 适用场景与边界

使用内置 `ActivationRematConfig` 策略。eager 配方要求 `compile=None` 且 `local_compile_regions` 为空。把跳过的小张量与末层驻留量计入预算。

#### 框架中的使用方式

TorchTitan-NPU 配方设置 `config.training.enable_activation_offload = True`，默认阈值可显式写为 `config.training.activation_offload_min_bytes = 1 << 20`。

> **官方参考文档**：[Remat 预取](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/activation_offload.md)

### FSDP2 CPU 卸载

#### 解决什么问题

长时间占用设备的是分片参数和梯度时，激活卸载无法降低这部分底线。

#### 原理与机制

`cpu_offload` 改变 FSDP2 权重和梯度的驻留位置。权重从锁页内存预取，RS 后梯度回主存，后续微批可在 NPU 分块累加。该方案默认矩状态仍驻 NPU，另选 `swap_optimizer` 才让矩回主机。对 1 亿本地参数，单份 BF16 权重每次读入 200 MB，若梯度同精度则每次写回也要 200 MB。按实际聚合、累积次数与激活拷贝合计总线需求。

```mermaid
sequenceDiagram
    participant C as NPU 计算流
    participant D as DMA 拷贝流
    participant H as 锁页主存
    par 计算当前层
        C->>C: 当前层前向
    and 预取下一层分片
        H->>D: 示例 BF16 权重 200 MB
        D-->>C: 到达后才能聚合使用
    end
    C->>C: 反向后对梯度做 ReduceScatter
    C->>D: 本地梯度分片就绪
    D->>H: 同精度梯度写回 200 MB
    Note over C,H: 本例单次读写共 400 MB
    Note over C: 默认两个优化器矩仍驻 NPU
```

#### 适用场景与边界

先测单次聚合和归约，再乘以每步的微批数。若链路已被激活预取占满，应分别测两条路径。

#### 框架中的使用方式

让 `act` 和 `host` 分别指向两份独立的 TorchTitan-NPU 基线配置，第二份启用 CPU Offload。

```python
# 激活卸载对照组
act.training.enable_activation_offload = True
# 参数和梯度卸载实验组
host.training.enable_cpu_offload = True
```

> **官方参考文档**：[swap-attention](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap_attention.md) · [异步激活卸载](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/async_activation_offload.md) · [Remat 预取](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/activation_offload.md) · [FSDP2 CPU Offload](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/cpu_offload.md)

## 5. 优化器状态与矩阵更新

先区分两个决策。把状态放在哪个设备决定传输量，选择更新算法决定需要哪些状态和计算布局。

```mermaid
flowchart TB
    P["有梯度的本地分片"] --> A["AdamW 方案"]
    A --> V["virtual 在首次 step 前分配主机映射的两个矩"]
    V --> U["NPU 通过映射地址读写"]
    P --> M["另一方案按参数名匹配矩阵"]
    M --> L["FlexShard 转为计算布局"]
    L --> NS["动量矩阵做 Newton-Schulz 迭代"]
    NS --> S["写回存储布局"]
    M --> D["未匹配参数走 AdamW"]
```

### Virtual Optimizer

#### 解决什么问题

AdamW 在首次更新时创建两个矩，可能用完正反向留下的余量。

#### 原理与机制

TorchTitan-NPU 的 Virtual Optimizer（`virtual_optimizer`） 在 pre-hook 里用 `torch_npu.empty_with_swapped_memory` 构造 `exp_avg` 和 `exp_avg_sq`，只接管未初始化且有梯度的状态。`step` 仍是设备标量。DTensor 只分配本地形状，空分片走普通空张量。1 亿 FP32 元素的两个矩约为 0.745 GiB。映射保留主机访问成本，不能按 HBM 带宽估算更新。

```mermaid
sequenceDiagram
    participant P as 首次更新前钩子
    participant C as NPU 计算流
    participant H as 主机映射内存
    P->>P: 筛选有梯度且状态为空的非空分片
    P->>H: 为一亿参数分配两个 FP32 矩
    H-->>C: 返回映射，矩共约 0.745 GiB
    P->>C: 在设备创建 step 标量
    C->>H: AdamW 通过映射读取旧矩
    H-->>C: 返回一阶矩与二阶矩
    C->>C: 更新参数并递增步数
    C->>H: 经映射写回新矩
    Note over C,H: 映射读写仍占用主机链路
```

#### 适用场景与边界

TorchTitan-NPU 的 `virtual` 与 `swap_optimizer` 替换同一配置，二选一。首次建立状态前安装，恢复时检查已有矩的位置。

#### 框架中的使用方式

将以下模块追加到配方，保留模型原有 override。

```python
config.override.imports = [
    *config.override.imports,
    "torchtitan_npu.override.common.optimizer.virtual",
]
```

MindSpeed 同名能力另有按 PP 级给定预算的接口。四级流水可用 `--virtual-optimizer 6 5 4 3` 分别指定 6、5、4、3 GB 的目标，合计 18 GB。核对实际卸载量时要看各级本来拥有多少矩状态。TorchTitan 的 virtual override 没有这组容量参数。

> **官方参考文档**：[映射矩状态](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/virtual_optimizer.md) · [逐级卸载预算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-optimizer.md)

### Swap 分块更新

#### 解决什么问题

全部矩同时回迁会重现更新峰值。

#### 原理与机制

按块预取矩、更新并换出，设备只保留在途块。减少批次数会增大并发驻留量。

```mermaid
sequenceDiagram
    participant C as NPU 更新流
    participant D as DMA 拷贝流
    participant H as 主机内存
    Note over C,H: 示例将一次更新分为 16 批
    loop 逐批复用设备空间
        H->>D: 读入本批主权重与矩
        D-->>C: H2D 完成
        C->>C: AdamW 更新并回填 BF16 权重
        C->>D: 本批更新完成
        D->>H: 换出更新后的 FP32 状态
        D->>D: 等 D2H 完成再复用槽位
    end
```

#### 适用场景与边界

MindSpeed 的分布式 fused_adamw 路径不与 `--reuse-fp32-param` 或矩量化同开。

#### 框架中的使用方式

在 MindSpeed 使用 `--use-distributed-optimizer --optimizer-selection fused_adamw --swap-optimizer --swap-optimizer-times 16`，按更新时间和峰值调次数。

> **官方参考文档**：[优化器分块卸载](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap-optimizer.md)

### Muon 动量正交化

#### 解决什么问题

矩阵更新的少数奇异方向可能远强于其他方向。希望调整整个矩阵的更新谱时，需要保留跨行关系。

#### 原理与机制

**Muon 的正交化对象是动量矩阵。** 它使用一阶梯度和动量，以矩阵迭代近似极分解的正交因子，不求 Hessian，也不依赖 Adam 的逐元素二阶矩。满秩方阵 $M=U\Sigma V^\top$ 的理想更新方向为 $UV^\top$。以 $\operatorname{diag}(3,1)$ 为例，理想方向为单位阵。下式用基础三次迭代说明小奇异值怎样放大，实际配方的系数、步数和学习率缩放另计。

```mermaid
flowchart TB
    A["动量矩阵 diag(3, 1)"] --> B["除以 √10 得到初始奇异值"]
    B --> C["大方向 0.949"]
    B --> D["小方向 0.316"]
    C -->|"三次迭代式执行 1 步"| E["约 0.996"]
    D -->|"同一公式执行 1 步"| F["约 0.459"]
    E --> Y["第 6 步两者都接近 1"]
    F --> Y
    Y --> Z["本例的更新方向接近单位阵"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
```

```python
import torch
x = torch.diag(torch.tensor([3., 1.]))
x = x / x.norm()
for _ in range(10):
    x = 1.5 * x - 0.5 * (x @ x.T) @ x
torch.testing.assert_close(x, torch.eye(2))
```

#### 适用场景与边界

按行拆开后各自正交化会漏掉跨行内积。NPU 的 DistMuon 用 FlexShard 按矩阵所有权、块或专家维转换布局。参考配方设 `ns_steps=10`、`adjust_lr_fn="match_rms_adamw"`，计算布局为 BF16，持久动量精度另定。其余参数由兜底 AdamW 接收。V4.1 的 Host Engram 表由 CPU SparseAdam 更新。先单独核对矩阵分组，再评估 NovaSwap 的更新流水。

#### 框架中的使用方式

MindSpeed 设置 `--optimizer muon --bf16`。先记录矩阵与标量参数分组，再比较相同 token 数下的损失。更换算法后需重新校准学习率。

> **官方参考文档**：[映射矩状态](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/virtual_optimizer.md) · [DistMuon 与 NovaSwap](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/muon_optimizer.md) · [MindSpeed Muon](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/muon-optimizer.md) · [优化器分块卸载](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap-optimizer.md) · [逐级卸载预算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-optimizer.md)

## 6. 低精度训练边界

```mermaid
flowchart LR
    W["主权重与激活"] --> B["BF16 基线"]
    B --> A["按张量或组统计幅度"]
    A --> Q["量化值与 scale"]
    Q --> G["选定 GEMM 的前向和两路反向"]
    G --> R["恢复输出尺度并检查数值"]
    B --> H["保留高精度的归一化和路由等路径"]
```

### BF16 混合精度基线

#### 解决什么问题

全 FP32 的计算权重和激活加倍占用 HBM。

#### 原理与机制

矩阵乘输入使用 BF16，按实现保留 FP32 累加、归一化统计量和优化器状态。

```mermaid
flowchart TB
    subgraph fast["前向与反向计算"]
        A["BF16 激活"] --> M["BF16 矩阵乘输入"]
        W["BF16 计算权重"] --> M
        M --> S["FP32 累加示例"]
    end
    subgraph state["高精度更新路径"]
        S -->|"反向得到梯度"| U["FP32 主权重更新"]
        V["FP32 优化器状态"] --> U
    end
    U -->|"转换供下一步使用"| W
    A --> N["FP32 归一化统计"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class U keep
```

#### 适用场景与边界

本地 910B2 的 T01–T06 使用 BF16。切换格式前保存一份固定输入的梯度和更新结果。

#### 框架中的使用方式

MindSpeed-LLM 先用 `--bf16` 跑通完整更新，再检查每个参数组的状态类型。

> **官方参考文档**：[Qwen3-8B 预训练脚本](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh) · [分片更新](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md)

### FP8 张量尺度

#### 解决什么问题

低位宽压缩矩阵乘输入时，少量离群值会挤占有效表示范围。

#### 原理与机制

本地 910B2 的 T01–T06 以 BF16 训练，不能据此推算 FP8 吞吐。950DT 属于需要另配 A5 算子环境的评估路径。MindSpeed Transformer Engine 管理缩放状态。Delayed 使用历史最大绝对值，tensorwise 每次看整个张量，局部分块可隔离离群值。例如同一张量两组最大值分别为 1 和 256，共用尺度时小组只利用大组的 $1/256$ 幅度。验证要同时比较前向、输入梯度和权重梯度。

```mermaid
flowchart TB
    A["同一张量 · 两组最大绝对值为 1 和 256"] --> B["当前张量取最大值 256"]
    A --> C["Delayed 参考历史最大值"]
    B --> D["两组共用同一 FP8 尺度"]
    D --> X["小组只占大组幅度的 1/256"]
    D --> E["大组决定所需动态范围"]
    C --> F["若当前峰值跳变，检查是否饱和"]
    X --> T["检查舍入为零的比例"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class X warn
```

#### 适用场景与边界

仅在已适配的 TE 环境试验，先排除溢出或大量舍入为零。

#### 框架中的使用方式

在 MCore 配方中使用 `--use-mcore-models --transformer-impl transformer_engine --use-flash-attn --bf16 --fp8-format e4m3 --fp8-recipe tensorwise`。历史尺度对照改用 `--fp8-recipe delayed`。

> **官方参考文档**：[TE 与缩放策略](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/transformer_engine.md)

### MXFP8 分组尺度

#### 解决什么问题

同张量内不同通道的数值范围相差数百倍时，共用尺度会牺牲小值精度。

#### 原理与机制

TorchAO-NPU 的 `all_mxfp8` 路径以 32 个 E4M3 元素共享一个 E8M0 尺度。4096 个元素的单向有效载荷为 $4096+128=4224$ B，BF16 为 8192 B。Block FP8 按 $32\times32$ 分块，二维路径还保留两个方向的尺度。对齐、转置缓存、主权重与优化器另计。V4 的 mHC、compressor APE、attention sink 和训练路由器需检查 FP32 保护。低精度 GMM 的 blockwise 限制和低精度通算融合限制按 TE 文档分别检查。记录饱和比例、零值占比、梯度范数和恢复后第一步的 scale，最后比较端到端吞吐。

```mermaid
flowchart LR
    X["4096 个值"] --> B["BF16 共 8192 B"]
    X --> G["沿分组轴分 128 组"]
    subgraph block["MXFP8 单向载荷"]
        G --> V["每组 32 个 E4M3 · 共 4096 B"]
        G --> S["每组 1 个 E8M0 · 共 128 B"]
        V --> Y["合计 4224 B"]
        S --> Y
    end
    Y --> A["另计对齐与转置缓存"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
```

#### 适用场景与边界

按 A5 配方检查数据布局、格式和转置支持。主权重、路由和矩的精度分别核算。

#### 框架中的使用方式

```bash
# MindSpeed MCore 的 TE 片段，需匹配硬件与软件版本
te_args=(--use-mcore-models --transformer-impl transformer_engine --use-flash-attn
         --bf16 --fp8-format e4m3 --fp8-recipe mxfp8)
```

> **官方参考文档**：[TE 与缩放策略](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/transformer_engine.md) · [MXFP8 权重管理](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/mxfp8/Zero_Redundancy_Weight.md) · [低精度训练](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/low_precision_training.md) · [FSDP2 量化](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/fsdp2/quantization.md)

### 优化器矩量化

#### 解决什么问题

在模型计算精度不变时，Adam 的两份矩仍可能是最大常驻项。

#### 原理与机制

**优化器量化另算。** 1 亿参数的两份 FP32 矩共 800 MB。若用 `--quant-states mxfp8`，仅按 8 位有效载荷计为 200 MB，实际还要加尺度、对齐和临时反量化区。

```mermaid
flowchart TB
    A["一亿参数的 Adam 矩"] --> M["一阶矩 FP32 占 400 MB"]
    A --> V["二阶矩 FP32 占 400 MB"]
    M --> Q["8 位值占 100 MB"]
    V --> R["8 位值占 100 MB"]
    Q --> Y["两份有效载荷共 200 MB"]
    R --> Y
    Y --> T["实际峰值还要加尺度与对齐"]
    U["更新时的反量化临时区"] --> T
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class Y keep
```

#### 适用场景与边界

状态量化和梯度量化均排除 `--swap-optimizer`。逐步核对矩误差和恢复后的主权重差。

#### 框架中的使用方式

MindSpeed 单独试 `--quant-states mxfp8`，记录尺度和临时反量化区。

> **官方参考文档**：[TE 与缩放策略](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/transformer_engine.md) · [MXFP8 权重管理](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/mxfp8/Zero_Redundancy_Weight.md) · [低精度训练](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/low_precision_training.md) · [FSDP2 量化](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/fsdp2/quantization.md) · [矩与梯度量化](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/low-precision-optimizer.md)

### 梯度压缩精度

#### 解决什么问题

FP32 梯度比 BF16 计算权重每参数多 2 B。

#### 原理与机制

MindSpeed 的梯度量化路径把 FP32 梯度压成 FP16，指数范围也随之缩小。

```mermaid
flowchart TB
    G["同一份 FP32 梯度 · 每项 4 B"] --> R["保留原值作为更新对照"]
    G --> C["压成 FP16 · 每项 2 B"]
    C --> D{"幅度是否超过 FP16 有限范围？"}
    D -->|"是"| E["有溢出风险，统计非有限值"]
    D -->|"否"| S["仍有舍入误差，记录裁剪频率"]
    S --> T["相同输入比较一次更新后的权重"]
    R --> T
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class E warn
```

#### 适用场景与边界

观察非有限值、裁剪频率和更新差异。关闭 GEMM 梯度累加融合与优化器交换。

#### 框架中的使用方式

在基线上追加 `--quant-grads --no-gradient-accumulation-fusion`。

> **官方参考文档**：[低精度优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/low-precision-optimizer.md)
