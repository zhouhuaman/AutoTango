# 1.3 在 MindSpeed 与 TorchTitan 中定位训练开销

[上一章](02-parallelism-and-comm.md)的 T04 案例改变了梯度桶的生存期。要在框架中复现这类改动，先沿一次更新追踪三处代码。谁决定分片，谁在反向钩子中发起通信，谁在更新后把新参数交给下一层。只看启动参数，无法确认优化是否实际运行。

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

对同一输入保留 BF16 计算作为对照，按算子顺序找出首个偏离的转换或矩阵乘。

#### 适用场景与边界

只对支持 TE 的配置采样。在线重复计算与转储都应退出吞吐测试窗口。

#### 框架中的使用方式

低精度候选可独立打开 `--te-comparison-with-bf16` 查找首个异常 cast 或量化矩阵乘，不把在线比对的额外计算计入候选吞吐。

> **官方参考文档**：[多维自动并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/Automatic_Parallelism.md) · [混合搜索](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/auto_settings.md) · [低精度在线比对](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/te-comparison-online.md) · [张量转储](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_datadump.md)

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
