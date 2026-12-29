# 1.7 MindSpeed-LLM 深度剖析

[上一章](04-dp-fsdp2-and-tp-mc2.md)的 T04 案例改变了梯度桶的生存期。要在框架中复现这类改动，先沿一次更新追踪三处代码。谁决定分片，谁在反向钩子中发起通信，谁在更新后把新参数交给下一层。只看启动参数，无法确认优化是否实际运行。

## 1. MindSpeed-LLM 技术点全景关系与组合决策

先确认训练入口。Megatron 通过 MindSpeed 安装特性，独立 FSDP2 由模型路径选择包装边界。两条路径都要在第一次更新后核对真实梯度、参数形状和状态归属。

```mermaid
flowchart TB
    D["模型、数据、初始状态"] --> M["Megatron · 补丁安装与校验"]
    D --> FS["独立 FSDP2 · YAML 选择分片"]
    M --> F["计算 · RMSNorm、RoPE、FA、SwiGLU"]
    F --> T["通信 · TP 与 SP"]
    MC["TP MC2"] -->|requires| T
    F --> MM["MoE MC2 专家交换"]
    MM ---|excludes| MO["moe_overlap 独立交换重叠"]
    M --> P["DualPipeV"]
    P -->|requires| N["PP 大于 1 且词表解绑定"]
    P ---|excludes| C["CP 大于 1"]
    FS -->|synergy| L["显存 · 重算与分块 CE"]
    T --> U["分布式更新与检查点"]
    L --> U
    MM --> U
    U --> V["确定性复现与性能剖析"]
    V -->|synergy| A["并行搜索与稳态复测"]
```

**依赖、协同与互斥矩阵**

| 技术点 | 依赖条件 | 协同项 | 互斥或冲突边界 |
|---|---|---|---|
| 插件补丁 | 导入适配器并命中特性 | 参数校验与调用栈检查 | 同目标重复直接替换会冲突 |
| Megatron | 模型 spec 和并行组 | 融合核、重算、分片优化器 | 独立 FSDP2 的 YAML 不传给该入口 |
| 独立 FSDP2 | 模型路径命中 | 按层重算、分块词表 | 与集成式 FSDP2 的字段不能混用 |
| MC2 | TP 大于 1、SP、支持的机型 | 层内投影 | 本地候选排除 DualPipeV，基础仓排除 MoE |
| [MoE MC2](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/moe/moe_alltoall_mc2.py) | 匹配的专家 dispatcher | 共享专家重叠 | TP MC2、moe_overlap 与 TP 扩展 EP |
| DualPipeV | 层数、微批及 PP 约束 | 冷却段分离权重梯度 | CP 大于 1、VPP、梯度归约重叠 |
| 数值验证 | 固定游标与随机状态 | 确定性与逐层比对 | 采集窗口不计入稳态吞吐 |

**按瓶颈选择组合**

| 瓶颈症状 | 先做什么 | 再叠加什么 | 验收依据 |
|---|---|---|---|
| 开关生效但时间线未变 | 查入口与对象绑定 | 核对实际算子名 | 每层调用次数 |
| 首步通过、次步 OOM | 查矩状态和词表临时值 | 分片、重算后再调桶 | 稳态最大 rank 峰值 |
| 稠密层通信长 | 建 TP 与 SP 基线 | 合规机型试 MC2 | 反向末桶与步时 |
| MoE 有慢卡 | 统计专家行数 | 分别试重排、GMM 和交换重叠 | 最忙 rank 的交换与计算 |
| 损失偏离 | 固定批次和拓扑 | 确定性复现后定位首个异常层 | 更新后主权重差 |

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

> **官方参考文档**：[MindSpeed 调用链](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/core_call_flow.md) · [LLM 训练指南](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/user_guide.md) · [TorchTitan-NPU 架构](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md)

## 2. MindSpeed 补丁与训练入口

```mermaid
flowchart TB
    X["模型结构、数据与初始权重"] --> M["pretrain_gpt.py"]
    M --> C["Megatron Core 和 MindSpeed 特性"]
    C --> G["并行组、流水调度和分布式优化器"]
    X --> F["train_fsdp2.py 与独立 YAML"]
    F --> P["匹配模型路径并逐层分片"]
    P --> D["FSDP2 Trainer 与检查点"]
    G --> V["对齐有效标签、首步损失与更新"]
    D --> V
```

### MindSpeed 插件化补丁

#### 解决什么问题

从 `features_manager` 追踪参数注册、校验和补丁挂载，再检查构造出的实际模块。若补丁依赖导入顺序，在替换前就保存的函数引用可能仍指向旧实现。用一次小批采集 QKV 投影次数、归约类型、形状和调用栈，比只打印配置更可靠。

#### 原理与机制

```mermaid
flowchart TB
    P["MindSpeedPatchesManager 按目标路径登记"] --> R["替换函数 replacement"]
    R --> A["先登记 wrapper A"]
    A --> B["后登记 wrapper B"]
    B --> I["apply_patches 安装 B(A(replacement))"]
    I -->|原模块同名绑定已更新| F["前向调用 B，再进 A，最后命中融合核"]
    I -->|闭包仍持有旧引用| O["前向绕过补丁，调用旧实现"]
    F --> T["对照调用栈和实际算子"]
    O --> T
```

```mermaid
flowchart TB
    A["导入 megatron_adaptor"] --> B["patch_features 读取早期参数"]
    B --> C["features_manager 遍历启用的 Feature"]
    C --> D["pre_register_patches 后第一次 apply_patches"]
    D --> E["register_patches 后第二次 apply_patches"]
    E --> F["初始化时执行已挂接的参数校验"]
    F --> G["构造模型，前向命中替换后的绑定"]
```

**区分登记、安装与执行。** `MindSpeedFeaturesManager` 管理特性清单、参数注册及前后校验，`MindSpeedPatchesManager` 按目标路径管理替代函数和包装器。正常启动时两轮安装都在导入期完成。初始化触发校验，真正的设备算子要等训练调用。显式 `repatch(args)` 另走一轮重装流程。

#### 适用场景与边界

同一路径若已有直接替换，再次注册通常报冲突。名字以 `wrapper` 或 `decorator` 结尾的包装器按登记顺序套用，先 A 后 B 得到 `B(A(replacement))`。安装时还会扫描已载入模块，更新同名且仍指向旧对象的绑定。局部闭包或改名别名仍可能持有旧对象。若另有包装器，身份断言需改为追踪调用栈。某条 fused bias 路径已注册，不保证模型选用这条分支。

#### 框架中的使用方式

以 `FusedSwigluFeature.register_patches` 为例，下面第一段是特性内部登记动作，后半段是安装后的检查。不要在业务脚本重复登记。

```python
from mindspeed.core.fusions.fused_bias_swiglu import SwiGLUFunction

def register_example(pm):
    pm.register_patch("megatron.core.fusions.fused_bias_swiglu.SwiGLUFunction",
                      SwiGLUFunction)

def verify_after_install():
    from megatron.core.fusions import fused_bias_swiglu as target
    assert target.SwiGLUFunction is SwiGLUFunction
```

> **官方参考文档**：[特性开发](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/feature_development.md) · [导入入口](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/megatron_adaptor.py) · [特性管理](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/features_manager.py) · [补丁管理](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/patch_utils.py) · [SwiGLU 注册](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/fusions/fused_bias_swiglu.py)

### Megatron 训练轨道

#### 解决什么问题

把流水参数传给不负责调度的入口，可能造成配置校验失败或实际调度与预期不同。

#### 原理与机制

```mermaid
flowchart TB
    A["pretrain_gpt.py · 8 卡，TP2、PP2、CP1"] --> B["DP 副本 0 · 8 条样本"]
    A --> C["DP 副本 1 · 另 8 条样本"]
    B --> D["微批 1 条，重复 8 次"]
    C --> E["微批 1 条，重复 8 次"]
    D --> F["每个副本内，两张卡协作一个物理级"]
    E --> F
    F --> G["DualPipeV 前向从级 0 到级 1 再折回级 0"]
    G --> H["反向回传梯度，跨 DP 同步对应参数并更新"]
```

`pretrain_gpt.py` 通过 Megatron Core 构建并行组，再让流水调度器按照微批数安排前反向。假设 8 卡、TP2、PP2、CP1，则 DP2。若全局批量 16、微批 1，累积 8 次，满足前章所述微批下限。此例选择 DualPipeV，未启用 TP MC2。

#### 适用场景与边界

若要单独测试 TP MC2，先移除 DualPipeV 的调度与分离参数，保持 TP 与 SP，用普通流水重新建立基线，再只加入 `--use-ascend-mc2`。测试 MoE 的 grouped GEMM 或 AllToAll 重叠应另设对照。

#### 框架中的使用方式

下面是仓内适配器使用的启动片段。模型、数据和优化器参数通过调用者的参数列表补入。

```bash
torchrun --nproc_per_node=8 pretrain_gpt.py \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 2 \
    --sequence-parallel \
    --untie-embeddings-and-output-weights \
    --schedules-method dualpipev \
    --dualpipev-dw-detach \
    --recompute-granularity selective \
    --bf16 "$@"
```

> **官方参考文档**：[预训练流程](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/pretrain/mcore/pretrain.md) · [权重梯度分离](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/dualpipev.md) · [参数校验](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/pipeline_parallel/dualpipev_feature.py)

### 独立 FSDP2 训练轨道

#### 解决什么问题

模型模块名和分片规则未匹配时，聚合边界可能退化到整个模型。

#### 原理与机制

```mermaid
flowchart TB
    A["train_fsdp2.py 读取 fsdp_modules"] --> M{"层路径是否命中 36 次"}
    M -->|否| E["核对实际模块名，防止整网一次聚合"]
    M -->|是| S{"嵌入和输出头是否共享权重"}
    S -->|共享| T["核对别名与分片归属"]
    S -->|独立| D["分别匹配两个模块"]
    T --> P["应用分片计划，按层聚合和释放"]
    D --> P
    P --> O["核对 AdamW 持有的是分片后的参数"]
```

`train_fsdp2.py` 按 YAML 中的 `fsdp_modules` 找到子模块，先应用对应的分片计划，再让优化器接管本地分片。检查模型类是否能加载绑定词表和自定义层。

#### 适用场景与边界

迁移 36 层模型时，先确认层模式命中 36 次，再核对 embedding、lm_head 是否共享，以及优化器是否持有分片后的参数。上一章 MindSpeed 集成路径的 `sharding_size` 等字段有自己的 schema。独立入口按模型路径配置。两条路径对齐时先冻结 token 序列、文档边界和标签移位，再查权重映射及梯度归约。

#### 框架中的使用方式

独立入口位于 MindSpeed-LLM。准备好本地模型和数据后，上游 A2 八卡示例使用 `bash examples/fsdp2/qwen3/pretrain_qwen3_8b_4k_fsdp2_A2.sh`。脚本把 YAML 传给 `train_fsdp2.py`，下列为同一配置的节选。`stage: pt` 确定任务，`train_from_scratch: false` 表示从已有权重继续训练。它与本地 T04 的四卡随机初始化条件不同。

```yaml
model:
  train_from_scratch: false
data:
  cutoff_len: 4096
parallel:
  fsdp_modules: ["model.layers.{*}", "model.embed_tokens", "lm_head"]
  recompute: true
  recompute_modules: ["model.layers.{*}"]
training:
  stage: pt
  optimizer: adamw
  lr: 1.0e-5
  max_grad_norm: 1.0
```

> **官方参考文档**：[MCore 预训练](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/pretrain/mcore/pretrain.md) · [FSDP2 快速入门](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/fsdp2_quick_start.md) · [独立后端](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/fsdp2/fsdp2_basic_features.md) · [模型适配](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/develop/fsdp2/model_adaptation.md) · [预训练数据](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/data_process_pretrain.md) · [A2 八卡 YAML](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/examples/fsdp2/qwen3/pretrain_qwen3_8b_4k_fsdp2_A2.yaml)

## 3. NPU 融合算子逐项验收

```mermaid
flowchart LR
    A["残差输入"] --> B["RMSNorm"] --> Q["QKV 投影"]
    Q --> R["Q 和 K 旋转"] --> F["融合注意力"]
    F --> O["输出投影与残差"] --> N["RMSNorm"]
    N --> G["GateUp 投影"] --> S["融合 SwiGLU"] --> D["Down 投影"]
```

下列数组汇总稠密模型的候选项。第一次对照只改变一个融合开关，保留相同结构和输入。

```bash
fusion_args=(--normalization RMSNorm --use-fused-rmsnorm
             --swiglu --use-fused-swiglu
             --position-embedding-type rope --use-fused-rotary-pos-emb
             --use-flash-attn)
```

| 路径 | 被合并的工作 | 最小对照 |
|---|---|---|
| RMSNorm | 平方归约、倒数平方根、逐通道缩放 | 核对 epsilon、FP32 累加、输出与尺度梯度 |
| RoPE 与 FA | 旋转对读写、分块 softmax 与值聚合 | 非零位置、不同 KV 头数、变长段末、反向 |
| SwiGLU 与 GMM | SiLU、逐元素乘、按专家批量发射 | 对调两半做负例，加一个零行专家 |
| Token permute 与 unpermute | 聚集专家输入、按原索引还原 | 重复 ID、TopK 分数与路由梯度 |
| Matmul Add 与 AdamW | 乘积累加或参数和状态的联合更新 | 预填非零累加区，核对首步及恢复步 |

### RMSNorm 融合归一化

#### 解决什么问题

平方、求均值、倒数平方根和缩放逐项发射会反复读取同一行。

#### 原理与机制

```mermaid
flowchart TB
    X["读入一行 x，隐藏宽度 H"] --> A["片上累加平方和"]
    A --> B["r = 1 / sqrt(sum(x²) / H + eps)"]
    X -->|复用原行| C["逐列计算 y = x × r × weight"]
    B --> C
    W["每列尺度 weight"] --> C
    C --> Y["返回值第 0 项 y 交给下一层"]
    B -.-> R["辅助统计 r 与激活分开"]
```

融合核按行计算统计量，复用片上输入完成缩放。TorchTitan-NPU 的 `fused_ops` 通过 `override.common` 替换组件，`ops` 提供后端实现。进入编译图的自定义算子还要验证形状推断、别名和反向注册。以 RMSNorm 为例，包装层取 `torch_npu.npu_rms_norm(x, weight, eps)[0]`，不能把完整返回元组传给下一层。

#### 适用场景与边界

epsilon、累加精度和尺度梯度需一起验证。处理元组返回值时应区分归一化输出与辅助统计。

#### 框架中的使用方式

MindSpeed 对照 `--normalization RMSNorm`，实验组加 `--use-fused-rmsnorm`。

> **官方参考文档**：[RMSNorm](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rms_norm.md) · [融合算子接入](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/fused_ops.md) · [RMSNorm 替换源码](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu/override/common/rms_norm.py)

### RoPE 融合旋转

#### 解决什么问题

按通道切片、取负、拼接和乘加会产生短向量核与中间写回。

#### 原理与机制

```mermaid
flowchart TB
    X["Q 或 K 的配对通道 a、b"] --> A["同一位置 p 读出 a 和 b"]
    P["按 p 查表"] --> B["c = cos θ，s = sin θ"]
    A --> C["第一通道 a × c − b × s"]
    A --> D["第二通道 a × s + b × c"]
    B --> C
    B --> D
    C --> Y["按原配对顺序写回头向量"]
    D --> Y
    Y --> T["位置 0 的 s 为 0，改用位置 1 和段末查符号"]
```

旋转核在同一位置读取成对通道及正余弦表，直接写出旋转后的头向量。

#### 适用场景与边界

配对顺序与检查点一致才可替换。零位置无法暴露符号错位，改测位置 1 和段末。

#### 框架中的使用方式

在 `--position-embedding-type rope` 上加 `--use-fused-rotary-pos-emb`。表缓存的独立验收见陷阱 1。

> **官方参考文档**：[RoPE](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rotary-embedding.md) · [旋转算子](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_rotary_position_embedding.md)

### FA 融合注意力

#### 解决什么问题

T05 若显式生成六层概率方阵，可仅为这些 FP32 激活花掉 48 GiB。

#### 原理与机制

```mermaid
flowchart TB
    Q["一行 Q 驻留片上"] --> A["读下一块 K、V，算可见分数 s"]
    A --> B["m 取新旧最大值，块内权重为 exp(s − m)"]
    B --> C["旧分母和加权和同乘 exp(旧 m − m)"]
    C --> D["累加本块权重和及加权 V"]
    D -->|仍有可见块| A
    D -->|最后一块| E["加权和除以分母，写出这一行"]
    E -.-> F["反向用行统计重建所需块，省去整张概率矩阵"]
```

按键块维护行最大值、归一化分母和加权输出，反向从统计量重建必要分块。

#### 适用场景与边界

先用单段因果掩码核对输出，再验证 TND 两段、不同 KV 头数、末行及输入梯度。

#### 框架中的使用方式

MindSpeed 使用 `--use-flash-attn`。变长路径再按预处理方式检查 `--reset-attention-mask` 与累计段末。

> **官方参考文档**：[融合注意力](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/flash-attention.md) · [融合注意力接口](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/fusion_attention.md) · [变长注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/variable_length_flash_attention.md)

### SwiGLU 门控融合

#### 解决什么问题

Gate 与 Up 投影已经拼合时，独立激活和相乘仍可能多写一份全宽中间值。

#### 原理与机制

```mermaid
flowchart TB
    P["GateUp 输出 · 2048 行，两半各 9728 列"] --> G["Gate 半区"]
    P --> U["Up 半区"]
    G -->|分步执行| A["SiLU 后写出 38 MiB"]
    A --> B["再读 38 MiB 与 Up 相乘"]
    U --> B
    G -->|融合执行| F["片上计算 SiLU(Gate) × Up"]
    U -->|相同通道| F
    B --> Y["相同输出，逐行对照"]
    F --> Y
```

例如 2048 行、$I=9728$，若单独物化 BF16 的 SiLU 输出，要多写再读一份 38 MiB 张量。融合有机会少搬 76 MiB，仍需核对反向保存和实际内存带宽。

#### 适用场景与边界

确认每卡两半对应相同通道。固定一个非对称输入，交换两半后参考结果应变化。

#### 框架中的使用方式

在 `--swiglu` 基线上添加 `--use-fused-swiglu`，分别查前向和梯度调用。

> **官方参考文档**：[RMSNorm](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rms_norm.md) · [SwiGLU](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swiglu.md) · [专家重排](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/moe-token-permute-and-unpermute.md) · [乘加融合](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_matmul_add.md) · [算子总表](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/ops_list.md) · [融合算子接入](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/fused_ops.md)

### MoE 令牌重排融合

#### 解决什么问题

TopK 每行产生多个目的专家，索引和逆置换会多次读写激活。

#### 原理与机制

```mermaid
flowchart TB
    A["源行 x0 · 选 E0 和 E2"] --> B["E0 行段 · x0"]
    A --> D["E2 行段 · x0、x1"]
    C["源行 x1 · 选 E1 和 E2"] --> E["E1 行段 · x1"]
    C --> D
    B -->|E0 结果| F["按源行 0 的权重求和"]
    D -->|第 0 行| F
    D -->|第 1 行| G["按源行 1 的权重求和"]
    E -->|E1 结果| G
    F --> H["按 x0、x1 原顺序写回"]
    G --> H
```

按目的专家聚集行，回收时通过保存的映射还原源行并汇总路由贡献。

#### 适用场景与边界

该路径不支持 allgather。设置容量因子时还要按容量补齐，测试重复目的和空专家。

#### 框架中的使用方式

MindSpeed 的 alltoall 路径用 `--moe-token-dispatcher-type alltoall --expert-tensor-parallel-size 1 --moe-permute-fusion`。

> **官方参考文档**：[专家重排](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/moe-token-permute-and-unpermute.md)

### GMM 专家分组矩阵乘

#### 解决什么问题

专家行数不等，逐专家启动小矩阵乘会留下大量发射间隙。

#### 原理与机制

```mermaid
flowchart TB
    I["按专家排列的 6 行输入 X"] --> G["一次 GMM，累计行尾为 2、2、6"]
    G --> A["E0 取第 0、1 行乘 W0"]
    G --> B["E1 起点和终点相同，零行"]
    G --> C["E2 取第 2 至 5 行乘 W2"]
    A --> D["输出第 0、1 行"]
    B -.->|不占输出行| Y["按原分组顺序得到 6 行"]
    C --> E["输出第 2 至 5 行"]
    D --> Y
    E --> Y
```

把同类矩阵乘的输入按专家排好，分组边界指定每个专家处理的行段。

#### 适用场景与边界

构造零行和超热专家，核对边界、输出排列和权重梯度。确认后端支持目标精度。

#### 框架中的使用方式

MindSpeed 的 MoE 脚本启用 `--moe-grouped-gemm`，检查时间线是否命中 `npu_gmm`。

> **官方参考文档**：[分组乘](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-gmm.md) · [分组矩阵乘](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/gmm.md)

### Matmul Add 梯度累加

#### 解决什么问题

多个微批累积同一权重梯度时，单独写出乘积再相加会产生临时矩阵。

#### 原理与机制

```mermaid
flowchart TB
    A["单个梯度元素 · 累加区初值为 5"] --> B["微批 0 贡献 2"]
    B -->|直接累加| C["原梯度区变为 7"]
    C --> D["微批 1 贡献 3"]
    D -->|Matmul Add| E["原梯度区变为 10"]
    D -->|若覆盖旧值| F["只剩 3，丢失初值与第一批贡献"]
    X["每批贡献 ΔW = Xᵀ × dY"] -.-> B
    X -.-> D
```

让矩阵乘直接累加到已有梯度区。用非零初值可以区分累加与覆盖。

#### 适用场景与边界

要求输入类型与累加区满足核约束。MindSpeed 的 `--quant-grads` 要关闭此融合。

#### 框架中的使用方式

按 MindSpeed 说明，在兼容的基线中移除 `--no-gradient-accumulation-fusion`。检查第二个微批后的梯度增量。

> **官方参考文档**：[乘加融合](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_matmul_add.md) · [低精度优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/low-precision-optimizer.md)

## 4. MindSpeed 数值与性能诊断

```mermaid
flowchart TB
    A["固定数据游标、种子和并行组"] --> B["两次独立进程复现"]
    B --> C["定位首个分歧的层与 rank"]
    B --> D["稳定后另开性能采集"]
    D --> E["最慢 rank 的算子、通信、主机空档"]
    E --> F["单项变更后关闭采集复测"]
```

### NPU 确定性训练

#### 解决什么问题

同一批数据两次反向有舍入差时，难以判断差异来自实现还是执行次序。

#### 原理与机制

```mermaid
flowchart TB
    S["冻结权重、样本、随机状态与拓扑"] --> A["进程 A 记录逐层输出和梯度"]
    S --> B["进程 B 重放并记录同一组张量"]
    A --> F{"前向逐位相同吗"}
    B --> F
    F -->|否| X["查首个不同层的输入和随机状态"]
    F -->|是| G{"输入梯度逐位相同吗"}
    G -->|否| Y["对齐首个偏离 rank 与归约算法"]
    G -->|是| U["再核对更新后的 FP32 主权重"]
```

MindSpeed 的 `npu_deterministic` 特性用于建立复现组。固定软件、拓扑、初始化、数据与 dropout 状态，检查 HCCL 确定性配置是否改变算法，再分层比较前向、输入梯度和更新后的主权重。T03 的跨文档梯度为零与两次输入梯度逐位相同是不同判据。发现偏差时按首个异常算子采样，避免先收集全模型的大量转储。

#### 适用场景与边界

仅在固定软件、设备和并行拓扑下比较逐位结果。将性能数据单独采集。

#### 框架中的使用方式

MindSpeed 增加 `--npu-deterministic`，记录 `HCCL_DETERMINISTIC` 的实际取值和选中的集合算法。

> **官方参考文档**：[MindSpeed 确定性计算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_deterministic.md) · [确定性归约](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_DETERMINISTIC.md) · [MindSpeed-LLM 确定性计算](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/deterministic_computation.md)

### MindSpeed 性能剖析

#### 解决什么问题

只看平均步时会遗漏迟到的 rank，也难以区分 Python 空隙和设备等待。

#### 原理与机制

```mermaid
sequenceDiagram
    participant H as Rank 1 主机
    participant B as Rank 1 设备
    participant A as Rank 0 设备
    A->>A: 进入第 k 次集合调用
    Note over B,A: Rank 0 开始等待
    H->>H: 核查取数、GC 和标量同步
    H->>B: 延迟发射计算核
    B->>B: 完成该桶的梯度
    B->>A: 同组第 k 次调用到齐
    Note over B,A: 分开计时，晚到前的等待与到齐后的传输
    A-->>B: 集合操作完成
    Note over H,A: 关闭采集复测，按最慢卡步时算吞吐
```

| 观察 | 如何拆解 | 下一轮只改一项 |
|---|---|---|
| 设备队列长时间为空 | 对齐 dataloader、GC、标量同步和 kernel launch | 暂用固定批次复跑 |
| 向量核密集 | 看每层发射数、格式转换、是否反复建表 | 替换一个融合算子 |
| 通信提前进入却很晚结束 | 比较同组最后到达者及报文大小 | 调一档桶大小或关闭一次预取 |
| PP 首尾失衡 | 比较分层计算、词表投影与 P2P 等待 | 移一层并复核显存 |
| 第二步预留突增 | 标记首次 Adam 状态、桶与跨流存储 | 先延迟桶申请，再单独测流复用 |

例如每步 32768 个输入 token，最慢卡 2.85 s，则吞吐约 11498 tok/s。若另一张卡仅用 2.5 s，取平均时间会高估吞吐。带 profiler 的窗口只用于解释时间线，最终报告用关闭采集的配对运行。

#### 适用场景与边界

采集步号应落在训练长度内，rank 是全局编号。内存采集依赖 CPU 采集。只在定位调用者时追加 `--profile-with-stack`。上表按 Megatron 调优指南的诊断顺序安排对照。

#### 框架中的使用方式

```bash
profile_args=(--profile --profile-step-start 10 --profile-step-end 12
              --profile-level level1 --profile-ranks 0 1 --profile-with-cpu
              --profile-with-memory --profile-record-shapes
              --profile-save-path ./profile_dir)
```

> **官方参考文档**：[确定性计算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_deterministic.md) · [确定性归约](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_DETERMINISTIC.md) · [性能采集](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/profile.md) · [Megatron 调优](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/megatron_performance_optimization.md) · [LLM 采集](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/profiling.md) · [精度诊断](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/msprobe.md)

### 多维自动并行搜索

#### 解决什么问题

手工改变 CP 后若未同步调整 DP 与累积，候选吞吐没有相同的批量分母。

#### 原理与机制

```mermaid
flowchart LR
    A["固定总卡数、模型和每步 token"] --> B["剔除维度与特性冲突"]
    B --> C["估计各级静态状态和激活峰值"]
    C --> D["实测代表层和集合通信"]
    D --> E["候选整步复跑并核对损失"]
```

以 16 卡、36 层、全局批量 32 为例，先用下列算术筛选稠密候选。TP2、PP2、CP1 对应 DP4，微批 2 时累积 4 次。改成 CP2 后 DP 降到 2，累积必须升到 8 次，若仍按 4 次更新就改变了优化问题。

#### 适用场景与边界

算术通过后仍需检查层放置、微批限制和峰值。搜索阶段保留相同的模型与 token 预算。

#### 框架中的使用方式

```python
def accumulation(tp, pp, cp, mbs):
    dp, rem = divmod(16, tp * pp * cp)
    assert dp and not rem and 36 % pp == 0
    steps, rem = divmod(32, dp * mbs)
    assert steps and not rem
    return dp, steps

assert accumulation(2, 2, 1, 2) == (4, 4)
assert accumulation(2, 2, 2, 2) == (2, 8)
```

在 MindSpeed 多维搜索脚本中启用 `--auto-parallel`，按集群补齐节点数和每节点进程数。

> **官方参考文档**：[多维自动并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/Automatic_Parallelism.md)

### Auto Settings 混合搜索

#### 解决什么问题

大规模并行组合难以逐一实机复跑。

#### 原理与机制

```mermaid
flowchart TB
    S["固定每步样本和至少 16 卡的资源"] --> W["白盒估计各切分的显存与步时"]
    W --> C{"候选是否满足容量限制"}
    C -->|超限| X["排除这一组维度"]
    C -->|可行| B["黑盒试跑代表配置"]
    B --> E{"实测与估计的排序一致吗"}
    E -->|不一致| U["用实测值校正候选排序"]
    U --> V["同一批样本复跑入选配置"]
    E -->|一致| V
    V --> T["对齐损失，再比较整步吞吐与峰值"]
```

白盒估算缩小候选范围，黑盒试跑校正估计，最后用固定样本做整步比较。

#### 适用场景与边界

该入口至少使用 16 卡。四卡 T04 保留手工配对。

#### 框架中的使用方式

Auto Settings 提供白盒建模、黑盒试跑与混合搜索，文档中的混合片段为 `--auto-settings --auto-settings-type mixed --auto-settings-ranks 16 --auto-settings-work-dir ./auto_settings_dir`，还需按基线补齐集群启动参数。

> **官方参考文档**：[混合搜索](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/auto_settings.md)

### TE 低精度在线比对

#### 解决什么问题

最终损失只能反映累积误差，难以定位首次异常量化。

#### 原理与机制

```mermaid
flowchart TB
    S["同一层输入 X 和权重 W"] --> B["保留 BF16 参考值"]
    S --> Q["低精度 cast 或量化"]
    B --> C{"还原尺度后误差是否越界"}
    Q --> C
    C -->|是| F["定位到转换，检查尺度与溢出"]
    C -->|否| D["比较 BF16 与低精度矩阵乘输出"]
    D -->|首次越界| G["记录层号、输入范围与矩阵乘形状"]
    D -->|仍在容差内| H["继续检查下一算子"]
```

对同一输入保留 BF16 计算作为对照，按算子顺序找出首个偏离的转换或矩阵乘。

#### 适用场景与边界

只对支持 TE 的配置采样。在线重复计算与转储都应退出吞吐测试窗口。

#### 框架中的使用方式

低精度候选可独立打开 `--te-comparison-with-bf16` 查找首个异常 cast 或量化矩阵乘，不把在线比对的额外计算计入候选吞吐。

> **官方参考文档**：[多维自动并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/Automatic_Parallelism.md) · [混合搜索](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/auto_settings.md) · [低精度在线比对](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/te-comparison-online.md) · [张量转储](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_datadump.md)
