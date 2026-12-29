# 1.1 单层计算、显存峰值与词表投影

一张 64 GiB 的 910B2 能否全量训练 Qwen3-4B？只数 BF16 权重会得到 7.49 GiB。再放入梯度、主权重和 Adam 的两个矩，就已经用去 59.94 GiB。[硬件章](../00-foundations/01-ascend-hardware-architecture.md)给出的起始预算只有约 60–61 GiB。即使能加载模型，第一次更新也很可能失败。

要找到能省的空间，需要知道每个张量的形状、精度和最后一次被读取的时刻。本章按 PyTorch 的权重存储约定记线性层权重为 $[N,K]$，公式中也会使用转置后的右乘矩阵。微批大小为 $b$，序列长为 $s$，总行数 $T=bs$。

## 1. 技术点全景关系与组合决策

先按检查点确定每层的计算，再沿前向、反向、更新依次记录峰值。改变头数、路由或卷积会改变模型语义。压低峰值时先保留这些结构，调整张量何时释放、在哪里保存。图中 requires 指向必要条件，synergy 标出可配合的技术，excludes 标出同一路径的冲突。

```mermaid
flowchart TB
    D["数据 · THD / TND 分段"] --> F["计算 · RMSNorm 与位置混合"]
    F --> Q["GQA、QK-Norm 与 RoPE"]
    F --> L["MLA 或短卷积"]
    Q --> G["通道混合 · SwiGLU 或 MoE"]
    L --> G
    G --> T["监督 · 主头与 MTP"]
    T -->|synergy| CE["显存 · 分块投影与 CE"]
    G -->|synergy| R["重算或激活预取"]
    CE --> B["反向 · 梯度归约"]
    R --> B
    B --> O["更新 · AdamW 或 Muon"]
    O --> A["显存 · 主权重复用"]
    A -->|requires| H["BF16 计算权重"]
    A ---|excludes| Z["MindSpeed swap-optimizer"]
    R --> P["图编译 · 细粒度重算"]
    P -->|requires| X["GraphTrainer 联合图"]
    O --> S["容错 · 一并保存矩、路由偏置与步号"]
```

**依赖、协同与互斥矩阵**

| 技术点 | 依赖条件 | 协同项 | 互斥或冲突边界 |
|---|---|---|---|
| GQA、QK-Norm、RoPE | 头维和旋转布局匹配权重 | 融合注意力与分段掩码 | MLA 投影不能直接套用 GQA 权重 |
| 短卷积、MTP | 文档边界一致 | 清空历史、屏蔽越界目标 | 跨篇滚动移位会泄漏 |
| MoE 均衡 | 汇总同一路由域的计数 | 偏置随检查点恢复 | 同一步只提交一次偏置 |
| 重算、卸载 | 反向能重建或预取 | 重算前馈、卸载注意力 | 同一保存值若已丢弃就无须再搬 |
| 矩状态卸载 | 主机容量和链路预算 | 可与分片配合核算 | TorchTitan virtual 与 swap 只能选一个 |
| 低精度 GEMM | 支持该格式的设备和内核 | 保留归一化与路由精度 | 梯度量化与累加融合冲突 |

**按瓶颈选择组合**

| 瓶颈症状 | 先做什么 | 再叠加什么 | 验收依据 |
|---|---|---|---|
| 首步更新后常驻量过大 | 算 $16\Psi$ 并查梯度精度 | 分片后再选复用或矩卸载 | 第二步开始时的已分配量 |
| 随序列增长在层内溢出 | 查显式方阵并试 FA | 逐层试重算或激活卸载 | 峰值与每 GiB 额外步时 |
| 词表头突然溢出 | 定位投影和 FP32 副本 | 分块 CE，再核对 MTP 分母 | 末块、全忽略块梯度 |
| 拼包后曲线漂移 | 恢复段末和标签 | 检查卷积历史与 MTP | 跨段梯度必须为零 |
| 更新最慢 | 区分矩传输和矩阵迭代 | 分别回退卸载和低精度 | 同步比较步时与恢复误差 |

## 2. 单层计算与参数归属

词表大小 $V$，隐藏宽度 $H$。词嵌入把整数序列映射到 $[b,s,H]$。以预归一化残差层为例，令 $F$ 混合不同位置的信息，$G$ 混合同一位置的通道。

$$
U=X+F(\operatorname{Norm}_1(X)),\qquad
Y=U+G(\operatorname{Norm}_2(U)).
$$

```mermaid
flowchart LR
    X["层输入"] --> F["归一化与位置混合"]
    F --> U["第一次残差相加"]
    X --> U
    U --> G["归一化与通道混合"]
    G --> Y["第二次残差相加"]
    U --> Y
```

Qwen3 稠密模型用 GQA 和 SwiGLU。MoE 替换其中的前馈网络，LFM2.5 则在部分层替换位置混合算子。残差宽度相同，三种实现需要保存的中间结果却不同。

> **官方参考文档**：[MindSpeed 特性索引](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/feature_list.md) · [模型支持范围](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/models/supported_models.md)

### RMSNorm 残差归一化

#### 解决什么问题

深层残差的幅值随层变化。直接用低精度累加平方和会把误差传给后续投影。

#### 原理与机制

设输入向量长度为 $d$。RMSNorm 为每个通道学习一个缩放因子。

$$
\text{RMSNorm}(\mathbf{x}; \boldsymbol{\gamma}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \qquad \text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}
$$

BF16 输入通常先在 FP32 中求平方和及倒数平方根，再按需要转回。

```mermaid
flowchart TB
    X["一行 x = (3, 4)，示例 ε = 0"] --> S["FP32 平方得到 (9, 16)"]
    S --> M["均方 (9 + 16) / 2 = 12.5"]
    M --> R["行内共享 1 / √12.5"]
    X --> U["两个通道乘同一个倒数"]
    R --> U
    G["逐通道 γ = (1, 1)"] --> Y["输出约 (0.849, 1.131)"]
    U --> Y
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
```

#### 适用场景与边界

核对检查点中的 epsilon 和缩放长度。RMSNorm 保留非零均值，不能直接替换要求去均值的 LayerNorm。

#### 框架中的使用方式

在 Qwen3 脚本中使用 `--normalization RMSNorm --norm-epsilon 1e-6`，再加 `--use-fused-rmsnorm` 对比输出和梯度。

> **官方参考文档**：[RMSNorm](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rms_norm.md) · [Qwen3-8B 预训练脚本](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh)

### QK-Norm 头内归一化

#### 解决什么问题

残差归一化不能控制线性投影后每个头的幅值，部分头的点积可能主导 softmax。

#### 原理与机制

Qwen3 还在各头内部对 Q 和 K 归一化。同一类头共享一组长度为 $d_h$ 的尺度，所以每层 QK-Norm 共 $2d_h$ 个参数。V 不经过这组旋转与归一化。

```mermaid
flowchart LR
    subgraph query["Q · 每头单独求 RMS"]
        A["Q 头 0 的 128 维"] --> X["除以头 0 的 RMS"]
        B["Q 头 1 的 128 维"] --> Y["除以头 1 的 RMS"]
        X --> G["共用 γQ 的 128 个尺度"]
        Y --> G
    end
    subgraph keys["K · 另一套尺度"]
        C["每个 K 头的 128 维"] --> Z["各除以本头 RMS"]
        Z --> H["共用 γK 的 128 个尺度"]
    end
    G --> P["归一化后做 RoPE"]
    H --> P
    V["V 头"] --> T["保留原值参与加权求和"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class G,H keep
```

#### 适用场景与边界

这里按最后一维归一化。头维 128 时共 256 个尺度，按隐藏宽度建权重会导致转换失败。

#### 框架中的使用方式

MindSpeed-LLM 的 Qwen3 脚本在 `--normalization RMSNorm` 基础上设置 `--qk-layernorm`。对照旋转前的 Q、K 验证归一化轴。

> **官方参考文档**：[Qwen3-8B 预训练脚本](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh)

### RoPE 位置编码

#### 解决什么问题

只计算内容内积时，注意力缺少显式的相对位置信号。

#### 原理与机制

设单个注意力头维度 $d_h$ 为偶数，位置下标为 $m \in \{0, 1, \dots, s-1\}$，频率基数为 $\Theta$（如 $10^6$），子空间角频率定义为 $\theta_j = \Theta^{-2j / d_h}$（$j = 0, 1, \dots, d_h/2 - 1$）。在半维切分（Rotate-Half）布局下，向量 $\mathbf{q} = [\mathbf{q}_1; \mathbf{q}_2] \in \mathbb{R}^{d_h}$（其中 $\mathbf{q}_1, \mathbf{q}_2 \in \mathbb{R}^{d_h/2}$）经正交块对角旋转矩阵 $\mathbf{R}_{\Theta, m}^{d_h}$ 作用后得到

$$
\mathbf{R}_{\Theta, m}^{d_h} \mathbf{q} =
\begin{bmatrix}
\mathbf{q}_1 \\
\mathbf{q}_2
\end{bmatrix} \odot
\begin{bmatrix}
\cos(m\boldsymbol{\theta}) \\
\cos(m\boldsymbol{\theta})
\end{bmatrix} +
\begin{bmatrix}
-\mathbf{q}_2 \\
\mathbf{q}_1
\end{bmatrix} \odot
\begin{bmatrix}
\sin(m\boldsymbol{\theta}) \\
\sin(m\boldsymbol{\theta})
\end{bmatrix}
$$

```mermaid
flowchart TB
    A["头维 128 · 半维配对"] --> P["选通道 j 与 j + 64，记作 (a, b)"]
    P --> C["原向量 (a, b) × cos φ"]
    P --> S["转四分之一圈 (−b, a) × sin φ"]
    C --> Z["两项相加，φ = mθ_j"]
    S --> Z
    Z --> E["自测 φ = π/2 时 (1, 0) 变 (0, 1)"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class Z keep
```

#### 适用场景与边界

由 $R_m^\top R_n=R_{n-m}$ 得知，同时平移 Q 和 K 的位置不改变理想内积。迁移时要核对半维配对与奇偶配对。两种布局形状一致，但若只换旋转实现却不置换投影通道，结果会不同。可用一个非零位置和一对单位基向量检查正弦项符号。

#### 框架中的使用方式

设置 `--position-embedding-type rope`。确认配对顺序后再加 `--use-fused-rotary-pos-emb`。

> **官方参考文档**：[RoPE](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rotary-embedding.md)

### GQA 分组查询注意力

#### 解决什么问题

32 个查询头若各有独立的 K 和 V，键值投影和保存量是 8 个 KV 头的四倍。

#### 原理与机制

设 Query 头数为 $N_q$，Key/Value 头数为 $N_{kv}$，分组比 $g = N_q / N_{kv} \in \mathbb{Z}^+$（在 Qwen3-4B 与 Qwen3-8B 中均为 $N_q=32, N_{kv}=8, d_h=128$，即 $g=4$）。输入 $\mathbf{U} \in \mathbb{R}^{b \times s \times H}$ 经融合线性投影 $\mathbf{W}_{qkv} \in \mathbb{R}^{H \times (N_q + 2N_{kv})d_h}$ 后分成三路。仅对 Q 和 K 做头归一化和 RoPE，得到 $\tilde{\mathbf{Q}} \in \mathbb{R}^{b \times N_q \times s \times d_h}$ 与 $\tilde{\mathbf{K}}, \mathbf{V} \in \mathbb{R}^{b \times N_{kv} \times s \times d_h}$。第 $i \in \{0, \dots, N_q-1\}$ 个 Query 头共享第 $\lfloor i/g \rfloor$ 组 KV 头，因果注意力输出为

$$
\mathbf{O}_i = \text{Softmax}\!\left(\frac{\tilde{\mathbf{Q}}_i \tilde{\mathbf{K}}_{\lfloor i/g \rfloor}^\top}{\sqrt{d_h}} + \mathbf{M}_{\text{causal}}\right)\mathbf{V}_{\lfloor i/g \rfloor}, \qquad
(\mathbf{M}_{\text{causal}})_{t, \tau} = \begin{cases} 0, & \tau \le t \\ -\infty, & \tau > t \end{cases}
$$

令 $h_q=N_qd_h$、$h_k=N_{kv}d_h$。拼接后的注意力输出宽度是 $h_q$，再经输出投影回到 $H$。Qwen3-4B 的 $h_q=4096$，$H=2560$。若用 $H/N_q=80$ 推断头维，会同时低估参数量、激活和 KV 缓存。

```mermaid
flowchart TB
    X["每行 2560 维"] --> QKV["投影到 6144 维"]
    QKV --> Q["Q 32 头 × 128"]
    QKV --> K["K 8 头 × 128"]
    QKV --> V["V 8 头 × 128"]
    Q --> R["Q 头 4 至 7 分别归一化并旋转"]
    K --> S["K 头 1 归一化并旋转"]
    R --> A["四组独立的注意力权重"]
    S --> A
    V --> B["同一 V 头 1"]
    A --> O["四个不同的输出头"]
    B --> O
```

#### 适用场景与边界

令 $\epsilon=0$、尺度为 1，向量 $(3,4)$ 的 RMS 是 $\sqrt{12.5}$，输出约 $(0.849,1.131)$，均值仍非零。再取一对旋转通道 $(1,0)$，转 $\pi/2$ 后应为 $(0,1)$。若第 5 个 Q 头对两个可见位置的缩放分数是 $(0,\log 3)$，对应 V 头 1 的某通道值是 $(2,6)$，输出应为 $0.25\times2+0.75\times6=5$。检查融合实现时只展开小样本。

#### 框架中的使用方式

在 Qwen3-8B 配方中使用 `--num-attention-heads 32 --group-query-attention --num-query-groups 8`。以下用一组头验证共享关系。

```python
# q/k/v 已转成 BNSD，Q/K 已完成头归一化与旋转
import torch.nn.functional as F
ref = F.scaled_dot_product_attention(
    q[:, 4:8], k[:, 1:2].expand(-1, 4, -1, -1),
    v[:, 1:2].expand(-1, 4, -1, -1), is_causal=True)
```

> **官方参考文档**：[RMSNorm](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rms_norm.md) · [RoPE](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rotary-embedding.md) · [Flash Attention](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/flash-attention.md) · [融合注意力接口](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/fusion_attention.md) · [Qwen3-8B 预训练脚本](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh)

### MLA 低秩键值投影

#### 解决什么问题

长序列逐头保存键值时，容量随头数和长度同时增加。

#### 原理与机制

GQA 共享一部分头，MLA 在通道维把键值压成联合隐变量 $c_t=x_tW_{\rm down}$，再由不同的上投影产生各头的内容键和值。位置键单独旋转，并与查询的位置分量做内积。若把位置项也随意吸收到固定矩阵里，位置相关的旋转就丢失了。

```mermaid
flowchart TB
    X["每个 token 的隐藏状态"] --> C["联合低秩向量 512 维"]
    X --> R["共享位置键 64 维，做 RoPE"]
    C --> K["内容键每头 128 维"]
    C --> V["值每头 128 维"]
    K --> A["内容得分加位置得分"]
    R --> A
    A --> O["按注意力权重汇总值"]
    V --> O
```

#### 适用场景与边界

以 32 头为例，单 token 若只留 BF16 压缩向量和共享位置键，载荷为 $2(512+64)=1152$ B。若显式保留每头的内容键和值，再保留一份位置键，则是 $2(32\times256+64)=16512$ B。训练若为了反向保存上投影结果，显存仍包含展开项。应在时间线上检查是否同时物化两种表示。MindSpeed-LLM 的 `--mla-mm-split` 还会改变投影的拆分和检查点键。

#### 框架中的使用方式

在支持 MLA 的模型 spec 中设置各子空间宽度。

```bash
mla_args=(--multi-latent-attention --kv-lora-rank 512 --q-lora-rank 1536
          --qk-head-dim 128 --qk-pos-emb-head-dim 64 --v-head-dim 128)
```

> **官方参考文档**：[MLA 维度](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/multi-head-latent-attention.md) · [投影拆分与稀疏注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/multi-latent-attention.md)

### YaRN 长上下文外推

#### 解决什么问题

直接把训练窗口从 4K 延至 32K，部分旋转频率会落在训练时很少覆盖的区间。

#### 原理与机制

YaRN 按波长分区，在插值与外推之间平滑过渡，并校正注意力缩放。长度倍数由目标窗口除以原窗口得到。

```mermaid
flowchart TB
    A["窗口从 4096 延至 32768 · 倍数 8"] --> L["长波长 · 低频"]
    A --> M["过渡带"]
    A --> H["短波长 · 高频"]
    L --> B["插值 · 角频率缩为 θ/8"]
    M --> C["平滑混合 θ/8 与 θ"]
    H --> D["外推 · 保留 θ"]
    B --> R["按频段旋转 Q 和 K，再校正注意力缩放"]
    C --> R
    D --> R
```

#### 适用场景与边界

先对照原窗口内的损失，再测试跨越 4096 边界的长程任务。只改长度上限无法验证外推精度。

#### 框架中的使用方式

以 DeepSeek-V2 路径为例，4096 延至 32768 的倍数为 8，可核对 `--rope-scaling-type yarn --rope-scaling-factor 8 --rope-scaling-original-max-position-embeddings 4096`。

> **官方参考文档**：[MLA 维度](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/multi-head-latent-attention.md) · [投影拆分与稀疏注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/multi-latent-attention.md) · [YaRN 外推](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/yarn.md)

### SwiGLU 门控前馈

#### 解决什么问题

Qwen3-4B 的两路上投影都要读相同的 2560 维输入。

#### 原理与机制

设中间宽度为 $I$，Gate 和 Up 各用一个 $H\times I$ 的矩阵，Down 用一个 $I\times H$ 的矩阵。

$$
\text{SwiGLU}(\mathbf{x}) = \left(\text{SiLU}\!\left(\mathbf{x}\mathbf{W}_{\text{gate}}\right) \odot \left(\mathbf{x}\mathbf{W}_{\text{up}}\right)\right)\mathbf{W}_{\text{down}}, \qquad \text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}
$$

预拼 Gate 与 Up 后只要读一次输入就能产出 $[T,2I]$。这可以少一次调用，参数仍有 $3HI$ 个。TP 切分时应让每个 rank 拿到同一组通道的两路值。

```mermaid
flowchart LR
    X["输入 T × 2560"] --> W["拼接投影 T × 19456"]
    subgraph pair["同一组 9728 个通道"]
        G["Gate 半区"] --> S["逐元素 SiLU"]
        U["Up 半区"] --> M["同列相乘"]
        S --> M
    end
    W --> G
    W --> U
    M --> D["Down 投影回 T × 2560"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class M good
```

#### 适用场景与边界

取某专家的一对通道，Gate 为 $[0,\log 3]$，Up 为 $[5,4]$，门控结果为 $[0,3\log 3]$。若 Down 的某列为 $[2,1]^\top$，输出为 $3\log 3$。交换 Gate 和 Up 会改变结果，可用来检查权重拼接顺序。

#### 框架中的使用方式

MindSpeed 先用 `--swiglu` 确定前馈结构，再加 `--use-fused-swiglu` 测量门控核。投影是否已拼接要另查权重布局。

> **官方参考文档**：[SwiGLU](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swiglu.md)

### MoE 稀疏专家路由

#### 解决什么问题

扩大前馈容量时，稠密层会让每行都经过所有权重。

#### 原理与机制

MoE 按 token 选择专家。设 $u$ 为归一化后的输入，$N_s$ 个共享专家每次都计算，路由集合 $\mathcal T$ 只含选中的专家，通道混合分支为

$$
G(u)=\sum_{j=1}^{N_s}E^{(s)}_j(u)+\sum_{i\in\mathcal T}g_i E^{(r)}_i(u).
$$

```mermaid
flowchart TB
    T["一个 token 的隐藏向量 u"] --> R["路由器给 128 个专家打分"]
    R --> A["Top 8 · 只执行选中专家"]
    R --> B["其余 120 个本行不计算，权重仍驻留"]
    A --> F["按路由权重加权求和"]
    T -->|"若另配共享专家"| H["共享分支每行执行"]
    F --> Y["合并为该 token 的输出"]
    H --> Y
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class A keep
```

#### 适用场景与边界

以 Qwen3-30B-A3B 的 128 个路由专家、每 token 选 8 个为例。每专家 $3\times2048\times768=4718592$ 个权重，每层专家合计 603979776 个，单个 token 只走 37748736 个。后者决定单 token 专家乘加量，前者决定权重驻留量。再加上注意力、路由器和词表，才得到模型总量。

#### 框架中的使用方式

Qwen3-30B-A3B 的 MindSpeed-LLM 配方使用 `--num-experts 128 --moe-router-topk 8`。共享专家另计，不能从 TopK 推断。

> **官方参考文档**：[Qwen3 MoE 配方](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/examples/mcore/qwen3_moe/pretrain_qwen3_30b_a3b_4K_ptd.sh) · [共享专家](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/shared-experts.md) · [分组矩阵乘](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/gmm.md)

### Aux-Loss-Free 负载均衡

#### 解决什么问题

相同的 TopK 不保证每张卡接收相同行数，最忙的专家会拉长整个交换周期。

#### 原理与机制

另一种可选设计是 DeepSeek 系列使用的动态负载校正。以下写出简化形式，略去分组筛选与额外倍率。令 $s_{t,i}$ 为非负亲和度，选中项总和大于零。

$$
\mathcal{T}_t = \operatorname{TopK}_{i \in \{1, \dots, N_r\}}\!\left(s_{t,i} + b_i,\; K\right), \qquad
g_{t,i} = \frac{s_{t,i}}{\sum_{k \in \mathcal{T}_t} s_{t,k}} \quad (\forall i \in \mathcal{T}_t)
$$

对共享同一路由器的副本汇总实际接收计数 $c_i$，每个路由事件计一次，求均值 $\bar c$。训练步 $u$ 结束时更新

$$
b_i^{(u+1)}=b_i^{(u)}+\eta\,\operatorname{sign}(\bar c-c_i).
$$

偏置只改变入选次序，加权仍用原分数。偏置作为非梯度状态保存，恢复训练时也要恢复它。若副本各自更新，本来相同的输入会被派到不同专家。不要把这种策略套用到所有 TopK 模型。

```mermaid
flowchart LR
    X["归一化输入"] --> R["原分数 s"]
    R --> T["加偏置后取 TopK"]
    R --> W["用原分数归一化"]
    T --> W
    T --> E["按专家分组做 Gate 和 Up"]
    E --> G["SiLU 乘 Up 后做 Down"]
    W --> C["按原 token 加权求和"]
    G --> C
    T --> B["步末汇总计数并更新偏置"]
```

#### 适用场景与边界

适用于已有专家偏置状态的路由器。序列级辅助损失承担不同的约束，需单独检查。

#### 框架中的使用方式

**Aux-Loss-Free 路由。** 四个专家本步收到 $[6,4,4,2]$ 行，$\eta=0.02$，初始偏置为零。下步偏置为 $[-0.02,0,0,0.02]$。亲和度 $[0.41,0.40,0.10,0.39]$ 的 token 从选 0、1 改为选 3、1，实际权重是 $39/79,40/79$。这项均衡信号随计数更新，不向主损失添加梯度。序列级辅助损失应单独核查。启用 `--moe-router-enable-expert-bias` 后，若在偏置更新与优化器提交之间中断，要恢复同一步的两份状态。

> **官方参考文档**：[SwiGLU](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swiglu.md) · [共享专家](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/shared-experts.md) · [分组矩阵乘](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/gmm.md) · [Expert Bias 恢复](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/high_availability_expert_bias.md)

### MTP 多 Token 预测

#### 解决什么问题

主头每个位置只有一个下一词目标。增加预测深度后，短文档可用目标减少，按相同长度平均会改变支路权重。

#### 原理与机制

```mermaid
flowchart LR
    H["主干状态 h0"] --> N["主头预测 B"]
    H --> M["深度 1"]
    B["输入 B 的嵌入"] --> M
    M --> O["预测 C"]
    M --> K["深度 2"]
    C["输入 C 的嵌入"] --> K
    K --> P["预测 D"]
```

以文档 `A B C D` 和 `E F G` 为例，图从 A 开始。训练时未来嵌入取自样本。深度 $k$ 读取 $x_{t+k}$，监督目标为 $x_{t+k+1}$，二者都须在本段。DeepSeek-V4 把上一深度的多流隐藏状态传到下一块，嵌入投影广播到各流。各自的 HcHead 仅在读出时合流，再共用词表投影。若提前把状态压成三维，下一深度就失去了独立的残差流。

```python
def valid_pairs(lengths, depth):
    return sum(max(0, length - depth - 1) for length in lengths)

assert [valid_pairs([4, 3], k) for k in range(3)] == [5, 3, 1]
```

#### 适用场景与边界

每个分支用全步有效目标数归一化，再算 $L=L_0+\lambda(L_1+L_2)/2$。若三个损失和为 10、9、4，$\lambda=0.2$，结果是 2.7。直接循环移位会把 E 当成 D 的目标。先在全序列生成各深度掩码，再讨论分片。该快照的 V4 eager 路径要求 TP、CP、PP 都为 1。

#### 框架中的使用方式

在 TorchTitan-NPU 的 V4 `_flash_config` 调用中传入 `num_mtp_layers=2`，由工厂同时配置模型与损失。上述算例取 0.2，工厂的 `mtp_scale` 默认取 0.3。设为 `0` 做主头对照。

> **官方参考文档**：[MTP 与分块损失](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/mtp.md) · [文档边界](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_tnd.md) · [V4 训练工厂](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu_recipes/models/deepseek_v4.py)

### LFM2.5 短卷积混合层

#### 解决什么问题

局部依赖只需要少量历史。短卷积层的跨段污染无法用注意力掩码消除。

#### 原理与机制

T05 使用的 LFM2.5-1.2B 配置共 16 层，其中 10 层使用短卷积。一次输入投影输出三组 $H$ 维通道 $B_t,C_t,\tilde x_t$，令 $z_t=B_t\odot\tilde x_t$，对各通道独立做核宽为 3 的卷积。

$$
\mathbf{h}_t = \sum_{\tau=0}^{2} \mathbf{w}_{:, \tau} \odot \mathbf{z}_{t - \tau} \qquad (\text{当 } t - \tau < 0 \text{ 时取零填充})
$$

输出为 $(C_t\odot h_t)W_{\rm out}$。这里按延迟编号，$w_0$ 对应当前项。PyTorch 的 `conv1d` 按互相关顺序读权重，左侧补两个零时当前项对应存储的最后一列。用单点脉冲验证方向。输入、输出投影和卷积核合计 $4H^2+3H$ 个无偏置参数。TP 不能直接对 $[3H,H]$ 均分，须先分出三路，再切各路相同的通道区间。

```mermaid
flowchart LR
    X["通道输入"] --> I["投影并分成三路"]
    I --> Z["B 乘输入分支"]
    Z --> H["当前值与两项历史逐通道卷积"]
    I --> C["C 门"]
    H --> O["门控后投影回 2048 维"]
    C --> O
```

#### 适用场景与边界

设延迟权重为 $[1,2,3]$，上篇末两项 $z=[7,8]$，新篇开头为 $[2,5]$，令 C 为 1。若沿用历史，新篇前两项错误地成为 39 和 33。清空 $K-1=2$ 个槽后，结果是 2 和 9。切片若恰好落在同一篇中间，须传递左侧历史，反向也要把历史梯度送回原片。

#### 框架中的使用方式

```python
def short_conv(z, starts, weights=(1, 2, 3)):
    history = [0] * (len(weights) - 1)
    for i, x in enumerate(z):
        if i in starts:
            history = [0] * len(history)
        window = [x] + history
        yield sum(a*b for a, b in zip(weights, window))
        history = window[:-1]

assert list(short_conv([7, 8, 2, 5], {0, 2})) == [7, 22, 2, 9]
```

结构取自[本地 T05 任务](../06-benchmarks/02-pretraining-t01-t06.md)。下列资料用于对照分段和切片机制，四仓文档中未找到 LFM2.5 专用配方。

MindSpeed 的 `--reset-attention-mask --reset-position-ids` 只处理相应的注意力和位置语义。自定义层把每篇起点传给上例 `starts`，逐段对照输出。

> **官方参考文档**：[EOD 重置](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/eod-reset.md) · [混合模型的上下文切分](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/mamba_context_parallel.md)

### 检查点参数计数

#### 解决什么问题

相同的模型简称可能对应不同的词表绑定方式。多算一份 4B 词表就会多计约 3.89 亿参数。

#### 原理与机制

下表按本地任务的 Qwen3-4B、Qwen3-8B 与 LFM2.5 配置逐项核算。先读头维和词表绑定标志，两者都会影响结果。

| 架构维度 / 参数分项 | `Qwen3-4B` (`T01/T02/T03/T06`) | `Qwen3-8B` (`T04`) | `LFM2.5-1.2B` (`T05`) | 参数量通用计算公式 |
| :--- | :---: | :---: | :---: | :--- |
| 主干拓扑 | 36 层稠密 GQA | 36 层稠密 GQA | 10 层短卷积 + 6 层 GQA | $L = L_{\text{attn}} + L_{\text{conv}}$ |
| 隐藏维 $H$ / 中间维 $I$ | `2,560` / `9,728` | `4,096` / `12,288` | `2,048` / `8,192` | SwiGLU 含 3 个 $H \times I$ 矩阵 |
| 注意力头 $N_q : N_{kv}$ / $d_h$ | `32 : 8` (4:1) / `128` | `32 : 8` (4:1) / `128` | `32 : 8` (4:1) / `64` | 跨头共享 `q_norm / k_norm` ($2 d_h$) |
| 词表大小 $V$ / 词表绑定 | `151,936` / Tied (`True`) | `151,936` / Untied (`False`) | `65,536` / Tied (`True`) | Tied 占 $VH$，Untied 占 $2VH$ |
| 词嵌入 + LM-Head 参数 | `388,956,160` | `1,244,659,712` | `134,217,728` | $(1 + \mathbb{I}[\neg\text{tied}]) \cdot V \cdot H$ |
| 单层 Token-Mix 参数 | `26,214,656` (GQA) | `41,943,296` (GQA) | GQA `10,485,888` / Conv `16,783,360` | GQA: $H(N_q+2N_{kv})d_h + N_q d_h H + 2d_h$ |
| 单层 SwiGLU FFN 参数 | `74,711,040` | `150,994,944` | `50,331,648` | $3 \cdot H \cdot I$ |
| 全网精确总参数量 $\Psi$ | `4,022,468,096` (4.02B) | `8,190,735,360` (8.19B) | `1,170,340,608` (1.17B) | 各层另加 $2H$，末层 RMSNorm ($H$) |

表中每层 Token-Mix 已含注意力层的 QK-Norm，另有两个残差支路的 RMSNorm。令 $a,c$ 分别为注意力与卷积层数，词表绑定取 $e=1$，独立取 $e=2$。以上三款无偏置模型满足

$$
\Psi=eVH+H+(a+c)(3HI+2H)
+a[2H(h_q+h_k)+2d_h]+c(4H^2+3H).
$$

```mermaid
flowchart TB
    E["输入嵌入 · 151936 × H"] --> Q{"输出头共享同一参数吗？"}
    L["输出投影 · 151936 × H"] --> Q
    Q -->|"4B 共享"| T["H = 2560，只计 388956160 个"]
    Q -->|"8B 独立"| U["H = 4096，共计 1244659712 个"]
    T --> S["再加 36 层参数与末层 RMSNorm"]
    U --> S
    S --> N["对照检查点总数与底层存储地址"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class T keep
```

#### 适用场景与边界

以 8B 为例，$1244659712+4096+36(41943296+150994944+8192)=8190735360$。检查权重转换时，除了总数还要检查词嵌入和输出头是否共享存储。数值相等的两份独立参数会被更新两次，随后可能分离。

#### 框架中的使用方式

转换后在未分片的 PyTorch 模型上检查 `sum(p.numel() for p in model.parameters())`，再对照输入嵌入与输出权重的 `data_ptr()`。分片后需先还原全局形状。

> **官方参考文档**：[HF 与 MCore 权重转换](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/checkpoint_convert_hf_mcore_large_params.md) · [DCP 转 HF](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/checkpoint_convert_hf_dcp.md)

## 3. 显存峰值与词表投影

```mermaid
flowchart TB
    W["常驻参数与优化器"] --> F["前向保存激活"]
    F --> C["词表投影和损失"]
    C --> B["反向释放激活"]
    B --> R["归约梯度桶"]
    R --> U["更新和参数聚合"]
    U --> F
```

在时刻 $t$ 对所有存活且不共享底层存储的张量求和，再对时间取最大值。参数视图只计一次，异步流仍在读取的缓冲区要保留到事件完成。分配器预留和运行时私有内存另查。把每一类各自的峰值相加，往往会高估需求。

> **官方参考文档**：[显存调度](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/smart_swap.md) · [分布式优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md)

### 910B2 静态显存 16Ψ

#### 解决什么问题

910B2 的 60–61 GiB 规划预算内，4B 能加载 BF16 权重，却很难同时保留完整训练状态。

#### 原理与机制

| 项目 | 每参数字节 | 何时出现 |
|---|---:|---|
| BF16 权重 | 2 | 加载后 |
| BF16 梯度 | 2 | 反向产生，可能随归约释放 |
| FP32 主权重 | 4 | 初始化或首次更新 |
| Adam 一阶和二阶矩 | 8 | 常在首次更新时创建 |

以上各项同时完整驻留才得到 $(2+2+4+8)\Psi=16\Psi$ B。若只把梯度换成 FP32 就变成 $18\Psi$。无主权重、低精度状态、梯度分片或主权重存储复用都需要另算。`reuse_fp32_param` 之类的实现还要确认回写顺序和检查点格式。把优化器状态换出到锁页主存时，应把每步来回传输的字节和等待时间记在同一张表上。

| 模型 | 权重 GiB | 16 B 状态 GiB | 18 B 状态 GiB |
|---|---:|---:|---:|
| Qwen3-4B | 7.49 | 59.94 | 67.43 |
| Qwen3-8B | 15.26 | 122.05 | 137.31 |
| LFM2.5-1.2B | 2.18 | 17.44 | 19.62 |

```mermaid
flowchart TB
    subgraph full["每参数完整驻留"]
        W["BF16 权重 2 B"] --> S["共 16 B"]
        G["BF16 梯度 2 B"] --> S
        M["FP32 主权重 4 B"] --> S
        V["Adam 两个矩 8 B"] --> S
    end
    S --> X["4B 全模型占 59.94 GiB"]
    X --> P["按 60 GiB 规划仅剩约 0.06 GiB"]
    G -.->|"若改为 FP32 多 2 B"| Y["18 B 方案占 67.43 GiB"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class P warn
```

#### 适用场景与边界

例如 8B 在四卡上复制权重，均分梯度与 FP32 状态，理想占用为 $(2+14/4)\Psi=41.96$ GiB/卡。按 60 GiB 规划只剩约 18 GiB。此时再看激活和词表，就能判断需要多大微批。

#### 框架中的使用方式

在 MindSpeed 的 BF16 基线上加入 `--use-distributed-optimizer`，分别在加载、首步更新后和第二步反向取样，查明实际分片的项目。

> **官方参考文档**：[分布式优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md) · [低精度优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/low-precision-optimizer.md)

### FP32 高 16 位复用

#### 解决什么问题

独立 BF16 权重占用 2 B/参数，而更新与前反向一般不同时访问同一份权重。

#### 原理与机制

MindSpeed 的 `--bf16 --reuse-fp32-param` 利用两个读写阶段互斥的条件。FP32 的高 16 位包含符号、8 位指数和最高 7 位尾数。先按整数位型做舍入变换，再把交错的半字转成两个连续区域。下图按逻辑位号绘制，实际缓冲区顺序以小端实现为例。

```mermaid
flowchart TB
    W["更新后 FP32 每项 32 bit"] --> H["位 31 至 16，符号和指数及尾数高位"]
    W --> L["位 15 至 0，尾数低位"]
    H --> R["按完整 32 位加偏移，允许低位向高位进位"]
    L --> R
    R --> A["前半区，变换后低 16 位残差数组"]
    R --> B["后半区，变换后高 16 位 BF16 数组"]
    B --> F["前反向只读计算权重"]
    F --> J["等待最后一次读取，再交织并逆变换"]
    A --> J
    J --> U["原位置恢复 FP32 并更新"]
```

例如普通转换分支对有限值的位型加 `0x8000`，`0x3F809000` 变成 `0x3F811000`。计算权重是 `0x3F81`，残差保存 `0x1000`。若只存原高半字 `0x3F80`，就漏了进位。

```python
bits = 0x3F809000
high, low = divmod((bits + 0x8000) & 0xffffffff, 65536)
assert ((high << 16 | low) - 0x8000) & 0xffffffff == bits
```

正好居中的 `0x3F808000` 应按最近偶数舍到 `0x3F80`。上面普通分支的加法会得到 `0x3F81`。快照中的确定性分支在已有二阶矩时另存修正标志，恢复时逆转修正。要分别测试首步、半途保存和恢复后的逐位一致性。残差是编码后的半字，不能按浮点数直接相加。

#### 适用场景与边界

4B 的非分片状态从 16 降至 14 B/参数，节约 $2\Psi/2^{30}=7.49$ GiB。分布式优化器只有本地的主权重能复用，DP4 时每卡约省 1.87 GiB。转换临时区仍单独计峰值。该特性要求续训保持切分和卡数，排除 fused EMA AdamW，legacy 路径还排除参数聚合重叠。

#### 框架中的使用方式

MindSpeed 使用 `--bf16 --reuse-fp32-param`。续训前先做一次保存、加载、再更新的对照。

> **官方参考文档**：[参数副本复用](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/reuse-fp32-param.md) · [半字转换源码](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/memory/reuse_param/reuse_optimizer.py) · [分片实现](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/memory/reuse_param/reuse_distrib_optimizer.py)

### 逐层激活显存预算

#### 解决什么问题

静态状态能容纳时，仍需计算反向之前同时存活的层数。

#### 原理与机制

假定没有 TP 或 SP，没有 dropout，融合注意力只保留每头每行一个 FP32 统计量。下表是一种保存清单。若后端另存旋转前 Q/K、最大值和行和，或复用输入视图，按实际增减。

| 保存内容 | 每 token 字节 |
|---|---:|
| 两个归一化的输入和输出，BF16 | $8H$ |
| 旋转后的 Q、K，V 与注意力输出，BF16 | $4h_q+4h_k$ |
| Gate 和 Up 的输出、Down 的输入，BF16 | $6I$ |
| 每头一份 log-sum-exp | $4N_q$ |

$$
M_{\rm layer}=bs(8H+4h_q+4h_k+6I+4N_q).
$$

T04 取 $b=4,s=2048$，单层为 $8192(32768+20480+73728+128)=993$ MiB，36 层约 34.91 GiB，已经超出余量。若整层重算、只留各层 BF16 入口，每层 $2bsH=64$ MiB，36 层共 2.25 GiB。反向仍要临时重建当前层，不能把 2.25 GiB 当成峰值。

```mermaid
flowchart LR
    subgraph layer["T04 · 每层 8192 行"]
        A["归一化 256 MiB"] --> M["单层共 993 MiB"]
        B["注意力张量 160 MiB"] --> M
        C["前馈 576 MiB"] --> M
        D["行统计 1 MiB"] --> M
    end
    M --> S["36 层全留 34.91 GiB"]
    E["重算 · 每层只留入口 64 MiB"] --> U["36 个入口共 2.25 GiB"]
    U --> F["反向还需当前层重建空间"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class S warn
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class U good
```

#### 适用场景与边界

显式展开 KV 会额外产生 $4T h_q$ 字节的两份 BF16 张量，若替换原存储则净增加 $4T(h_q-h_k)$。显式注意力还会产生 $[b,N_q,s,s]$ 的方阵。T05 取 $b=4,s=4096,N_q=32$，单层一个 FP32 概率矩阵就是 8 GiB，六层全留需 48 GiB。与 17.44 GiB 状态相加已经超过物理容量。融合注意力通过分块归约避免保留这些方阵。

#### 框架中的使用方式

用 `--use-flash-attn` 替换显式注意力，配合 `--profile --profile-with-cpu --profile-with-memory` 检查是否仍分配方阵。

> **官方参考文档**：[融合注意力](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/flash-attention.md) · [激活函数重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/activation-function-recompute.md) · [性能采集](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/profile.md)

### 流式分块交叉熵

#### 解决什么问题

T04 的 $8192\times151936$ 个 logits 占 BF16 2.318 GiB，转成 FP32 又需 4.637 GiB。若再物化同样大小的 FP32 对数概率，三者重叠就达到 11.59 GiB。只切已有 logits 上的损失计算，不能消掉第一份整矩阵。

#### 原理与机制

沿 token 轴切 8 块，每块只投影 1024 行，单块 FP32 593.5 MiB。设 $Z_c=H_cW^\top$，$m_{c,t}$ 为行最大值，$N_{\rm valid}$ 为所有块有效标签总数。对非空批，先算对数配分函数和损失增量。

$$
\ell_{c,t} = m_{c,t} + \log \sum_{v=0}^{V-1} \exp\!\left(Z_{c,t,v} - m_{c,t}\right), \qquad
\mathcal{L} \mathrel{+}= \frac{1}{N_{\text{valid}}} \sum_{t\,\mid\, y_{c,t} \neq -100} \left(\ell_{c,t} - Z_{c, t, y_{c,t}}\right)
$$

忽略行的梯度直接置零，不能先拿标签 `-100` 做词表索引。对其他行可在不再需要原 logits 时覆写为梯度。

$$
(\boldsymbol{\Delta}_c)_{t, v} \leftarrow \frac{\mathbb{I}[y_{c,t} \neq -100]}{N_{\text{valid}}} \left(\exp\!\left(Z_{c,t,v} - \ell_{c,t}\right) - \mathbb{I}[v = y_{c,t}]\right)
$$

由矩阵乘求导有 $G_{H,c}=\Delta_c W$，$G_W\mathrel{+}=\Delta_c^\top H_c$。若乘法输入转 BF16，实际执行如下。

$$
\mathbf{G}_{H, c} \leftarrow \operatorname{bf16}(\boldsymbol{\Delta}_c) \, \mathbf{W}_{\text{vocab}}, \qquad
\mathbf{G}_W \mathrel{+}= \operatorname{bf16}(\boldsymbol{\Delta}_c)^\top \mathbf{H}_c
$$

每块立即累加权重梯度、保存对应的隐状态梯度，再释放 logits。此法免去投影重算，代价是要安排好 $G_W$ 的累积精度、上游 loss 缩放和绑定词表的另一份梯度。普通 Python 循环若最后才对所有块的损失做一次 backward，自动求导可能保留所有块。自定义反向还应处理全忽略批次，并让各 rank 一致参与通信。

```mermaid
flowchart LR
    H["取 1024 行隐藏状态"] --> Z["局部投影和交叉熵"]
    Z --> D["立即求局部梯度"]
    D --> W["累加到同一份 dW"]
    D --> X["写入对应区间的 dH"]
    X --> F["释放块内 logits"]
    W --> F
    F --> N["下一块复用工作区"]
    F --> B["末块后用 dH 启动主干反向"]
```

#### 适用场景与边界

对照 910B2 微基准，给定已有的 $2048\times151936$ logits，8 块 CE 把分配峰值从 3.178 降至 1.147 GiB，中位时间却由 4.4737 增至 4.7873 ms。训练里的分块投影和反向有不同的生存期。若词表沿 TP 切开，需跨卡求行最大值、指数和及目标 logit，不能对局部词表分别调用普通 CE。

#### 框架中的使用方式

**流式分块交叉熵（Chunked CE）。** 这里的零重算特指每块词表投影只做一次。MindSpeed-LLM 的 FSDP2 示例用 `--loss-compute-mode chunk --loss-chunk-size 1024`，通过 `loss_ctx` 把投影移入块循环。块大小以行计。

下面用单卡、完整词表、FP32 叶子权重演示梯度桥接。`detach` 让每块反向停在局部输入，参数的 `.grad` 由 autograd 累加。调用前清梯度，实际分布式实现还要处理钩子触发次数和全局分母。

```python
import torch
import torch.nn.functional as F

def streaming_ce(h, w, target, chunk=1024):
    n = target.ne(-100).sum().clamp_min(1)
    dh, total = torch.empty_like(h), h.new_zeros(())
    for i in range(0, len(h), chunk):
        sl = slice(i, i + chunk)
        x = h[sl].detach().requires_grad_()
        loss = F.cross_entropy(F.linear(x, w), target[sl],
                               ignore_index=-100, reduction="sum") / n
        loss.backward()
        dh[sl].copy_(x.grad)
        total.add_(loss.detach())
    h.backward(dh)
    return total
```

例如两块有效行数为 3、1，损失和为 6、4，正确均值为 2.5，先取块均值再平均会得到 3。以整词表 CE 为金标准逐项对比 `total`、`dh` 和 `w.grad`，再测最后不足一块和整块全忽略。

> **官方参考文档**：[ChunkLoss](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/chunk_loss.md) · [FSDP2 参数](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/fsdp2/arguments.md) · [多预测分支分块](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/mtp.md)
