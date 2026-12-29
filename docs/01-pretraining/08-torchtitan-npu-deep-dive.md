# 1.8 TorchTitan-NPU 深度剖析

承接 [1.7 MindSpeed-LLM 深度剖析](07-mindspeed-llm-deep-dive.md)，本章剖析 PyTorch 原生 DTensor 路线上的 TorchTitan-NPU：分层组件、区域编译、GraphTrainer 联合重叠以及 SDC/TorchFT 容错机制。

## 5. TorchTitan-NPU 技术点全景关系与组合决策

从 Python 配方出发，先确认实际替换的组件和张量布局，再选择捕获范围。图中 pass 名的简写来自本地适配器，下文列出 0.4.0 对应源码名。

```mermaid
flowchart TB
    R["配方与 override.common"] --> D["显存 · DeviceMesh 与 DTensor"]
    D --> L["计算 · TrainerEx 局部编译"]
    D --> G["图编译 · GraphTrainer 联合图"]
    G -->|synergy| M["显存 · 重算策略"]
    G --> EP["通信 · EP overlap"]
    EP -->|requires| A["moe_metadata_pass"]
    A --> B["ep_schedule_pass"]
    A --> C["auto_overlap 替换固定调度"]
    EP ---|excludes| P["本地适配器加载 precompiled"]
    R --> H["HMC MegaMoE"]
    H ---|excludes| X["同分支独立 AllToAll 或 EP overlap"]
    G --> S["检测 · SDC 梯度与通信校验"]
    S ---|excludes| SR["sdc_replayer"]
    R --> F["容错 · TorchFT 完整副本"]
    F --> T["计划抢占或 Last Words"]
    U["主机 · CPU 绑核"] -->|synergy| L
```

**依赖、协同与互斥矩阵**

| 技术点 | 依赖条件 | 协同项 | 互斥或冲突边界 |
|---|---|---|---|
| override.common | 初始化与配置转换完成 | 选算子后检查 DTensor | 同节点父子级重复替换会冲突 |
| 局部编译 | 可捕获的张量区域 | 重复块与形状复用 | 单个区域的 fullgraph 不容许图中断 |
| GraphTrainer | 前向、损失、反向联合捕获 | 重算、通信调度 | 不能把 eager 的钩子顺序当作图序 |
| 固定 EP overlap | EP 大于 1、两块等分、单微批 | 元数据先于调度 | 与自动调度不能同时重排，本地适配器排除 precompiled |
| auto_overlap | 保留元数据并替换调度 pass | 实测代价校准 | 加载 precompiled 时跳过改写 |
| HMC 图执行 | 支持 FX 的 HyperMulticore | 融合专家计算与交换 | 关闭独立 EP overlap 和内层 dispatcher |
| SDC | 校验模式与执行路径匹配 | 首个异常层和 rank 定位 | 原生或图检测与 replayer 互斥 |
| TorchFT | 完整副本与共同提交点 | 检查点、数据游标 | Last Words 要求关闭 elastic |

**按瓶颈选择组合**

| 瓶颈症状 | 先做什么 | 再叠加什么 | 验收依据 |
|---|---|---|---|
| 启动成功却没命中融合核 | 打印最终配方 | 查 override 和 local shape | 调用栈和设备核名称 |
| 形状变化时长停顿 | 统计编译次数 | 缩小捕获区域、复用形状 | 冷启动与稳态各计时 |
| 专家通信暴露 | 核对真实 EP 和两块元数据 | 固定排程后再试自动排程 | 同组顺序与反向梯度 |
| 图训练 HBM 触顶 | 核对分片与保存节点 | 改 memory_policy | AG 与 GEMM 重放次数 |
| 无报错但梯度异常 | 冻结可疑批次 | 选一条 SDC 路径，再隔离重放 | 首个异常步与可重复性 |
| 副本要释放或失效 | 计划释放先验 quorum | 故障退出另设遗言保存 | 重加入或新进程恢复后的步号 |

## 6. TorchTitan-NPU 组件与布局

### 分层架构与配方入口

#### 解决什么问题

从模型类推断实际算子时，容易漏掉导入期注册和后续配置转换。

#### 原理与机制

```mermaid
flowchart TB
    A["导入 torchtitan_npu"] --> B["patches"] --> C["config 转换"] --> D["extensions 注册"] --> E["ops 注册"]
    R["Python recipe"] --> F["加载完整 Trainer 配置"]
    E --> F
    F --> O["按 override.imports 替换组件"]
    O --> M["模型构造与并行化"]
    M --> T["TrainerEx 或 GraphTrainerEx"]
```

#### 适用场景与边界

软件快照决定可用字段。这里使用 0.4.0 的 Python 配方，先只打印配置。

#### 框架中的使用方式

包导入阶段安装通用补丁与配置转换，运行时再按显式 override 选择组件。模型实现放在 `models`，完整配方放在 `torchtitan_npu_recipes`。例如先打印单卡调试工厂的最终配置，核对数值精度和算子入口。

```bash
MODULE=torchtitan_npu_recipes.tests.models.deepseek_v4 \
CONFIG=deepseek_v4_flash_1p_2k NGPU=1 \
bash scripts/run_train.sh --print-config
```

> **官方参考文档**：[架构](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md) · [Python 配方](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/python_recipes.md) · [快速开始](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/quickstart.md)

### override.common 替换

#### 解决什么问题

包已导入时仍可能沿用上游默认组件。

#### 原理与机制

```mermaid
flowchart TB
    A["配方工厂读取 override.imports"] --> B{"已有 RMSNorm 替换项吗"}
    B -->|没有| C["追加一次 rms_norm.asc"]
    B -->|已有相同项| D["保留原条目"]
    B -->|已有另一实现| E["先解决同一组件的替换冲突"]
    C --> F["模型构造前匹配目标配置"]
    D --> F
    E --> F
    F -->|命中| G["构造 NPU 组件，检查实际调用栈"]
    F -->|未命中| H["仍可能使用上游 RMSNorm"]
```

按配方列出的模块查找目标配置，在构造模型前将目标换成 NPU 实现。

#### 适用场景与边界

同一节点只保留一条替换路径。追加前检查已有条目，尤其是整个专家层与内部 dispatcher。

#### 框架中的使用方式

```python
# 在 recipe 工厂中替换或追加一次，先排除同组件的另一实现
name = "torchtitan_npu.override.common.rms_norm.asc"
if name not in config.override.imports:
    config.override.imports = [*config.override.imports, name]
```

> **官方参考文档**：[组件替换](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/README.md) · [RMSNorm 替换源码](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/common/rms_norm.py)

### DTensor 分片核对

#### 解决什么问题

全局权重形状相同，各卡常驻字节仍可能相差数倍。

#### 原理与机制

```mermaid
flowchart TB
    W["全局 BF16 权重 [8192, 4096]"] --> M["DeviceMesh · 四卡沿 Shard(0) 切行"]
    M --> A["Rank 0 · 行 0–2047"]
    M --> B["Rank 1 · 行 2048–4095"]
    M --> C["Rank 2 · 行 4096–6143"]
    M --> D["Rank 3 · 行 6144–8191"]
    A --> V["每卡 to_local() 形状 [2048, 4096]"]
    B --> V
    C --> V
    D --> V
    V --> Z["每片 16 MiB，四片共 64 MiB"]
```

`DeviceMesh` 描述逻辑轴，DTensor 记录每个张量在这些轴上复制还是分片。用一层检查实际 local shape 和通信组，再把并行计划铺到全模型。

#### 适用场景与边界

例如一个 $[8192,4096]$ 的权重沿 0 维均分 4 片，本地应为 $[2048,4096]$，BF16 占 16 MiB。引入副本轴后要同时看 `Replicate()` 与 `Shard(0)` 的顺序。打印的全局形状相同，并不意味着所有 rank 都持有整张权重。

#### 框架中的使用方式

```python
# FSDP2 包裹完成、尚未解分片时检查
from torch.distributed.tensor import DTensor
for fqn, p in model.named_parameters():
    if isinstance(p, DTensor):
        print(fqn, tuple(p.shape), p.placements, tuple(p.to_local().shape))
```

> **官方参考文档**：[架构与加载阶段](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md) · [Python 配方](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/python_recipes.md) · [组件替换](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/README.md) · [RMSNorm 替换源码](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/common/rms_norm.py) · [启动入口](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/quickstart.md)

## 7. 区域编译与联合图调度

```mermaid
flowchart TB
    X["Python 训练配置"] --> L["局部 local_compile_regions"]
    L --> I["TorchInductor 与 AscendC Codegen"]
    I --> A["AutoFuse，训练循环仍为 eager"]
    X --> G["GraphTrainer 使用 minimal_fx_tracer"]
    G --> J["联合捕获前向、loss 与反向"]
    J --> P["函数化、重算策略与通信调度"]
    P --> N["编译执行后回到图外裁剪和更新"]
```

### 局部 torch.compile

#### 解决什么问题

每个小算子交给主机逐个发射时，重复块间容易出现空隙。

#### 原理与机制

```mermaid
sequenceDiagram
    participant T as Eager 训练循环
    participant G as RoPE 区域守卫
    participant C as 编译后端
    T->>G: 首次输入 2048 行
    G->>C: 缓存未命中，编译本区域
    C-->>T: 执行并返回结果
    T->>G: 改为 4096 行
    alt 守卫覆盖新长度
        G-->>T: 复用已有图
    else 守卫失配
        G->>C: 仅重编译失配区域
        C-->>T: 记录本次冷开销
    end
    T->>G: 再次输入 2048 行
    G-->>T: 核查复用，若未命中再查步幅和常量
```

遇到长序列重编译，先统计每个区域的图数量、形状守卫和回退原因。逐层或按重复块编译可以缩小重新编译的范围，跨区的变换机会也会减少。

#### 适用场景与边界

A5 的局部编译示例只选择 loss、fp32_to_bf16_split、rope 三个区域。用 2048、4096、2048 三个长度重复喂入，检查末次是否复用已编译图。若未复用，查看形状、步幅与 Python 常量守卫。冷编译耗时与稳态分开统计。

#### 框架中的使用方式

从 TorchTitan-NPU 仓根运行 A5 的 AscendC 后端示例。

```bash
NGPU=8 MODULE=torchtitan_npu_recipes.tests.models.deepseek_v4 \
CONFIG=deepseek_v4_flash_43layers_16experts_local_compile_bf16_a5 \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCHINDUCTOR_NPU_BACKEND=ascendc \
bash scripts/run_train.sh
```

> **官方参考文档**：[局部编译与 AutoFuse](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torch_compile.md)

### TorchAir 区域编译

#### 解决什么问题

需要单独确认 FFN 子模块能否捕获时，整步编译会把数据加载和通信问题混进测试。

#### 原理与机制

```mermaid
flowchart TB
    S["固定 FFN 权重和输入 X"] --> A["原始 FFNModel 在 NPU 上执行"]
    S --> B["只捕获 FFNModel"]
    C["CompilerConfig"] --> D["TorchAir 提供 NPU backend"]
    D --> E["torch.compile 动态编译 FFN"]
    B --> E
    A -->|参考输出| V["相同形状逐元素比对"]
    E -->|编译输出| V
    V -->|通过| R["换一组序列长度复测"]
    V -->|偏离| F["定位 FFN 图内首个不同算子"]
```

将 FFN 模块作为编译边界，TorchAir 向 `torch.compile` 提供 NPU 后端。比较同一组权重和输入的 eager 与编译输出。

#### 适用场景与边界

此处采用 MindSpeed FFN 官方示例。上节 TorchTitan-NPU A5 配方走 Inductor 与 AscendC，快照中未找到 TorchAir 配方开关。

#### 框架中的使用方式

在 MindSpeed 文档定义的 `FFNModel` 和算子导入完成后执行下列片段。

```python
import os
import torch
import torchair as tng
from torchair.configs.compiler_config import CompilerConfig

os.environ["ENABLE_ACLNN"] = "true"
backend = tng.get_npu_backend(compiler_config=CompilerConfig())
compiled_ffn = torch.compile(FFNModel().npu(), backend=backend, dynamic=True)
```

> **官方参考文档**：[MindSpeed FFN 图模式示例](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/ffn.md)

### GraphTrainer 静态联合图

#### 解决什么问题

局部图只能看到区域内部，缺少改变跨层激活保存与反向通信的完整依赖。

#### 原理与机制

```mermaid
flowchart TB
    A["minimal_fx_tracer 捕获前向、loss 与反向"] --> B["联合 FX 图 · 函数化并核对重算依赖"]
    B --> C{"是否启用独立 EP overlap"}
    C -->|是| M["populate_eager_chunk_metadata_pass"]
    M -->|固定| F["ep_overlap_schedule_pass"]
    M -->|自动| U["npu_moe_auto_overlap_pass"]
    C -->|否| P["跳过这对 Pass，如 HMC 专用路径"]
    F --> D["编译执行，按参数名核对 AG 与消费者"]
    U --> D
    P --> D
    D --> E["回到图外，裁剪梯度并更新参数"]
```

GraphTrainer 需要同时看到前后向才能改变保存集合、移动通信并检查依赖。V4 图路径涉及 SimpleFSDP，不应把 eager FSDP2 的逐层钩子当作图中必有的调度点。若怀疑某项重算引入通信，在图中对齐参数全名和 AG 的消费者，再用实际时间线计数。

#### 适用场景与边界

裁剪和更新留在图外。图配置和设备环境必须匹配，先检查目标模型的重算策略。

#### 框架中的使用方式

在仓根打印 A3 八卡图配置。

```bash
MODULE=torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4 \
CONFIG=graph_trainer_deepseek_v4_flash_8p_cpt_4k_a3 NGPU=8 \
bash scripts/run_train.sh --print-config
```

> **官方参考文档**：[局部编译与 AutoFuse](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torch_compile.md) · [V4 联合图](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_graph_trainer.md) · [V4.1 联合图](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_1_graph_trainer.md) · [图重算](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_graph_trainer_recompute.md)

### ep_overlap 固定调度

#### 解决什么问题

专家交换与计算串行时，两块各耗 5 ms，前向共需 10 ms。

#### 原理与机制

```mermaid
flowchart TB
    M["捕获前沿序列切成两个 chunk"] --> G["联合 FX 图"]
    G --> A["生成 chunk 元数据"]
    A --> V["检查交换结构和跨 rank 顺序"]
    V --> F["固定调度"]
    V --> C["测量代价后自动调度"]
    F --> B["后续编译与数值验证"]
    C --> B
```

`moe_metadata_pass -> ep_schedule_pass` 是本地适配器的固定调度顺序。两者各出现一次，元数据必须在前。自动方案把后者换为 `npu_moe_auto_overlap_pass`。0.4.0 源码中生成元数据的实际名称为 `populate_eager_chunk_metadata_pass`，固定调度为 `ep_overlap_schedule_pass`。这些名字供读图和排错，训练入口由 `pass_pipeline` 选路。

```mermaid
flowchart LR
    D0["Dispatch 0"] --> G0["专家计算 0"] --> C0["Combine 0"]
    D0 --> D1["Dispatch 1"] --> G1["专家计算 1"] --> C1["Combine 1"]
    D1 --> C0
    C0 --> C1
```

图示一种合法的前向次序。若每块 Dispatch、计算、Combine 各耗 1、3、1 ms，同一计算流串行两次计算，通信流用第二次 Dispatch 覆盖第一块计算的一部分，再用第一次 Combine 覆盖第二块计算的一部分，理想总时长从 10 降到 8 ms。反向须另查依赖。自动调度用实测开销选择顺序，所有 rank 的同组集合调用仍须一致。V4 的 HMC MegaMoE 专用配方关闭 EP overlap，保留 `mutation-functionalization`。

#### 适用场景与边界

本地适配器对固定和自动重叠都要求 `enable_passes` 开启、`precompiled` 关闭。在 `autotango/training/framework_adapters.py` 中检查图模式、后端、EP 大于 1、PP 为 1、微批累积和本地 token 数能否均分成两块。若 $8192$ 行经 TP 和 CP 切分后只剩 $2048$ 行，两块各 $1024$ 行。先验整除再做整数除法，避免丢尾。使用 HMC 融合交换时检查另一个 pass 是否又插入相同通信。

#### 框架中的使用方式

以下函数在 V4 图配方返回前调用。固定调度用 `configure_overlap(config, auto=False)`，保证 EP 大于 1，且使用单微批。

```python
from torchtitan.experiments.graph_trainer.configs import EpOverlapConfig

def configure_overlap(config, auto):
    config.training.num_tokens_per_train_step = -1
    config.compile.ep_overlap = EpOverlapConfig(
        enabled=True, chunk_dim="seq", module_fqn="layers.*.feed_forward")
    config.compile.pass_pipeline = (
        "mutation-functionalization+npu_auto_overlap" if auto
        else "mutation-functionalization")
    return config
```

> **官方参考文档**：[固定 EP 调度](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/graph_trainer_ep_overlap.md) · [V4 图配置](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu_recipes/graph_trainer/deepseek_v4.py)

### auto_overlap 自动调度

#### 解决什么问题

当两块行数或网络代价变化时，固定排程的空档可能不再容纳一次交换。

#### 原理与机制

```mermaid
flowchart TB
    A["两块各 1024 行，保留相同的 EP 交换"] --> B{"加载 precompiled 或 Pass 缺失、重复"}
    B -->|是| X["跳过改写，查看已有产物的实际时间线"]
    B -->|否| M["moe_metadata_pass 标出两块依赖"]
    M --> T["测量 Dispatch、专家计算、Combine 的耗时"]
    T --> U["npu_moe_auto_overlap_pass 选择合法次序"]
    U --> D["通信流 · 下一块 Dispatch 可提前"]
    U --> F["计算流 · 先算已到达的块"]
    D --> V["核对跨卡集合顺序，分开报告校准与稳态耗时"]
    F --> V
```

沿用切块元数据，以实测代价替换固定调度。调度 pass 缺失、重复或正在加载 `precompiled` 产物时跳过改写，不能据此断言已有产物内部没有重叠。

#### 适用场景与边界

先固定设备组和序列长度，比较冷校准与稳态收益。HMC 融合路径保持独立 EP overlap 关闭。

#### 框架中的使用方式

使用上节 `configure_overlap(config, auto=True)`。自动路径在进程启动前还需设置以下变量。两个配置都要求真实 EP 交换、EP 大于 1，0.4.0 SPMD 的 EP overlap 或自定义 pass pipeline 使用单微批。

```bash
export TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER=1
export TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER=0
```

> **官方参考文档**：[固定 EP 调度](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/graph_trainer_ep_overlap.md) · [自动重叠](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/graph_trainer_auto_overlap.md) · [调度替换源码](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/extensions/torchtitan/experiments/graph_trainer/auto_overlap.py) · [V4 图配置](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu_recipes/graph_trainer/deepseek_v4.py)

## 8. TorchTitan-NPU 检测与容错

### SDC 静默损坏检测

#### 解决什么问题

训练没有报错，但梯度异常时，应先定位最早偏离的设备与算子。

#### 原理与机制

```mermaid
flowchart TB
    A["第 k 步梯度抽样告警"] --> B{"数据、损失缩放或非有限值异常吗"}
    B -->|是| C["固定异常输入，先定位数值问题"]
    B -->|未发现| D["对齐同一步、同一 rank 的 HCCL 与矩阵乘校验"]
    D --> F["保留异常前最后一个可信检查点"]
    F --> G["独立进程关闭原检测路径，启用 sdc_replayer"]
    G --> H{"相同数据能复现首个偏离层吗"}
    H -->|能| I["对照该层输入、梯度及算子"]
    H -->|不能| J["保留告警与设备记录，继续排查间歇异常"]
```

```mermaid
flowchart TB
    X["同一输入与权重"] --> E["Eager 原生梯度检测"]
    X --> G["GraphTrainer 的 SDC.Config"]
    G --> A["梯度抽样"]
    G --> H["HCCL 检测"]
    G --> C["矩阵乘校验"]
    A --> L["记录首个异常步、rank、算子和张量"]
    H --> L
    C --> L
    E --> L
```

梯度突变也可能来自数据或数值溢出。先查异常前的输入、非有限值和损失缩放，再看同一 rank 的 HCCL 或矩阵乘校验是否同时告警。抽样间隔为 3 时只覆盖候选参数的一个子集，漏检风险与开销要一起评估。

#### 适用场景与边界

checksum 依赖梯度检测，示例切回基础 pass pipeline。`sdc_replayer` 用重放一致性复核，和上述两类 NPU SDC 互斥。保留异常前最后一份可信检查点，在独立进程重放相同数据，比较首个偏离层及重复性，避免把一次 loss spike 直接判为硬件损坏。

#### 框架中的使用方式

Eager 可在导入前设置 `NPU_ASD_CONFIG='enable:true,with_checksum:false'`。下例用于另一次 0.4.0 图训练，清除冲突的原生检测设置，通过 `torchtitan_npu.train` 启动。

```python
from torchtitan_npu.extensions.components.sdc import SDC
config.compile.pass_pipeline = "mutation-functionalization"
config.sdc = SDC.Config(gradient_enabled=True, with_checksum=True, hccl_mode=2)
```

> **官方参考文档**：[SDC 配置与互斥](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/sdc.md) · [SDC 使用指南](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/sdc.md) · [数值对齐](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/numerical_alignment.md)

### TorchFT 计划抢占

#### 解决什么问题

计划收回一台机器时，直接停止个别 rank 会破坏副本内部的集合通信。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as 副本 0 四卡
    participant L as Lighthouse
    participant B as 副本 1 四卡
    Note over A,B: 单独停一张卡会破坏副本内集合通信
    Note over L,B: 控制端请求抢占副本 1 所在的四卡
    L->>A: 通知成员变更
    L->>B: 成员决策移出副本 1
    Note over L,B: launcher 释放目标四卡
    alt 剩余成员满足 quorum
        A->>A: 继续训练并推进数据游标
    else 成员不足
        A->>A: 等待满足提交条件
    end
    B->>L: 资源归还后由 launcher 重拉并申请加入
    L-->>A: 核对新成员状态
    Note over A,B: 恢复后检查全局步和数据游标连续
```

```mermaid
flowchart TB
    A["两个完整副本各四卡"] --> P["计划抢占"]
    P --> Q["Lighthouse 在成员决策中移出目标副本"]
    Q --> S["幸存副本继续，launcher 释放目标资源"]
    S --> R["资源归还后重拉副本并重新加入"]
    A --> F["故障或提交拒绝"]
    F --> B["健康副本停在完整更新边界"]
    B --> W["选一个完整副本写检查点和游标"]
    W --> T["确认发布后结束本次训练"]
```

#### 适用场景与边界

计划抢占面向整个副本。两机各四卡时，申请第二台的四卡可移出副本 1，剩余副本在满足 quorum 的前提下推进。控制端、Lighthouse 和训练端须使用支持抢占的匹配构建。先比对 layout、设备列表和成员状态，再验证归还后全局步和数据游标连续。

#### 框架中的使用方式

在已配置 TorchFT 的配方中设 `config.fault_tolerance.enable_preemption = True`。由支持抢占的 launcher 注册副本，先演练移出和重新加入。

> **官方参考文档**：[计划抢占](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torchft_preemption.md)

### Last Words 遗言保存

#### 解决什么问题

故障或提交被拒后，若各副本分别保存本地进度，恢复点可能由不同步号拼成。

#### 原理与机制

```mermaid
flowchart TB
    A["第 101 步提交被拒"] --> B["健康副本停在完整更新边界"]
    B --> C{"最后共同提交步号是否为 100"}
    C -->|否| D["先核对一致步号，禁止混用分片"]
    C -->|是| E["选举一个完整副本作为 writer"]
    E --> W["写入第 100 步全部状态和各副本游标"]
    W -->|持久化成功| P["原子发布，恢复时只读取完整版本"]
    W -->|失败或超时| F["报告失败，保留上次完整版本"]
    F --> G["没有备用 writer，也不自动重启"]
```

健康副本停在完整更新边界，选举一个完整 writer 发布分片与游标。

#### 适用场景与边界

遗言机制要求至少两个完整副本、同步 FSDP 与 EP、`min_replica_size == group_size`，不支持 TP、CP、PP。开启 checkpoint 及各副本数据游标保存，使用支持原子替换和 fsync 的共享目录。例如第 101 步提交被拒绝时，检查最后共同提交的步号是否为 100，再对齐 writer 产生的所有分片与游标。写入失败或超时直接报错，没有备用 writer，也不会自动重启。恢复只选择已发布的完整版本。

#### 框架中的使用方式

以下字段写入独立的应急配方，`run_id` 是各副本约定的本次运行标识。

```python
ft = emergency.fault_tolerance
ft.enable_elastic = False
ft.last_words.enable = True
ft.last_words.run_id = run_id
```

> **官方参考文档**：[计划抢占](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torchft_preemption.md) · [遗言保存](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torchft_last_words.md) · [检查点](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/checkpoint.md) · [MindSpeed-LLM 高可用](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/high_availability.md)

### CPU Affinity 绑核

#### 解决什么问题

个别进程与取数线程抢占同一 CPU，可能推迟整组进入集合操作。

#### 原理与机制

```mermaid
flowchart LR
    A["Linux 进程可用 CPU"] --> B["按 rank 选择允许域"]
    B --> C["模式 1 宽域绑定"]
    B --> D["模式 2 细分线程"]
    D --> E["main、ACL、release、watchdog"]
    D --> W["其余核分配给 worker"]
```

#### 适用场景与边界

适用于 Linux。先看容器或作业实际允许的 CPU 集合，避免按整机核数分配线程。

#### 框架中的使用方式

启动前用 `export CPU_AFFINITY_CONF=2,turbo:auto` 试验，和 `1,turbo:auto` 比较。若分到 12 个核，四类线程各保留一个后有 8 个核可给 worker。少于四核时会共享。`turbo` 只在允许域内排列优先级。抽查初始化前后主线程与后台线程的允许列表，比较取数间隔、H2D 等待和最慢 rank 的 P95。CPU 亲和性不保证主机内存分配在相邻 NUMA 节点。

```python
import os
from pathlib import Path
for task in Path("/proc/self/task").iterdir():
    try:
        print(task.name, sorted(os.sched_getaffinity(int(task.name))))
    except ProcessLookupError:
        continue
```

> **官方参考文档**：[CPU 亲和性](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/cpu_affinity.md) · [性能与内存调试](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/metrics_and_debugging.md) · [快慢卡定位](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/slow_fast_card_analysis.md)
