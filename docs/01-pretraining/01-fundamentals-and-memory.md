# 1.1 从模型方程到训练显存

一张 64 GiB 的 910B2 能否全量训练 Qwen3-4B？只数 BF16 权重会得到 7.49 GiB。再放入梯度、主权重和 Adam 的两个矩，就已经用去 59.94 GiB。[硬件章](../00-foundations/01-ascend-hardware-architecture.md)给出的起始预算只有约 60–61 GiB。即使能加载模型，第一次更新也很可能失败。

要找到能省的空间，需要知道每个张量的形状、精度和最后一次被读取的时刻。本章按 PyTorch 的权重存储约定记线性层权重为 $[N,K]$，公式中也会使用转置后的右乘矩阵。微批大小为 $b$，序列长为 $s$，总行数 $T=bs$。

## 一层模型怎样展开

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

### 归一化、位置编码和分组查询

设输入向量长度为 $d$。RMSNorm 为每个通道学习一个缩放因子。

$$
\text{RMSNorm}(\mathbf{x}; \boldsymbol{\gamma}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \qquad \text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}
$$

BF16 输入通常先在 FP32 中求平方和及倒数平方根，再按需要转回。Qwen3 还在各头内部对 Q 和 K 归一化。同一类头共享一组长度为 $d_h$ 的尺度，所以每层 QK-Norm 共 $2d_h$ 个参数。V 不经过这组旋转与归一化。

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

由 $R_m^\top R_n=R_{n-m}$ 得知，同时平移 Q 和 K 的位置不改变理想内积。迁移时要核对半维配对与奇偶配对。两种布局形状一致，但若只换旋转实现却不置换投影通道，结果会不同。可用一个非零位置和一对单位基向量检查正弦项符号。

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

令 $\epsilon=0$、尺度为 1，向量 $(3,4)$ 的 RMS 是 $\sqrt{12.5}$，输出约 $(0.849,1.131)$，均值仍非零。再取一对旋转通道 $(1,0)$，转 $\pi/2$ 后应为 $(0,1)$。若第 5 个 Q 头对两个可见位置的缩放分数是 $(0,\log 3)$，对应 V 头 1 的某通道值是 $(2,6)$，输出应为 $0.25\times2+0.75\times6=5$。检查融合实现时只展开小样本。

```python
# q/k/v 已转成 BNSD，Q/K 已完成头归一化与旋转
import torch.nn.functional as F
ref = F.scaled_dot_product_attention(
    q[:, 4:8], k[:, 1:2].expand(-1, 4, -1, -1),
    v[:, 1:2].expand(-1, 4, -1, -1), is_causal=True)
```

> **官方参考文档**：[RMSNorm](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rms_norm.md) · [RoPE](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/rotary-embedding.md) · [Flash Attention](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/flash-attention.md) · [融合注意力接口](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/fusion_attention.md)

### MLA 的低秩键值与长上下文外推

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

以 32 头为例，单 token 若只留 BF16 压缩向量和共享位置键，载荷为 $2(512+64)=1152$ B。若显式保留每头的内容键和值，再保留一份位置键，则是 $2(32\times256+64)=16512$ B。训练若为了反向保存上投影结果，显存仍包含展开项。应在时间线上检查是否同时物化两种表示。MindSpeed-LLM 的 `--mla-mm-split` 还会改变投影的拆分和检查点键。

```bash
mla_args=(--multi-latent-attention --kv-lora-rank 512 --q-lora-rank 1536
          --qk-head-dim 128 --qk-pos-emb-head-dim 64 --v-head-dim 128)
```

上述片段须配支持 MLA 的模型 spec。扩展已有上下文时，YaRN 按频率区间调整 RoPE，再检查注意力缩放。以 DeepSeek-V2 路径为例，4096 延至 32768 的倍数为 8，可核对 `--rope-scaling-type yarn --rope-scaling-factor 8 --rope-scaling-original-max-position-embeddings 4096`。对比原长度内和跨越原边界后的损失，避免把能运行 32K 等同于长程精度达标。

> **官方参考文档**：[MLA 维度](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/multi-head-latent-attention.md) · [投影拆分与稀疏注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/multi-latent-attention.md) · [YaRN 外推](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/yarn.md)

### SwiGLU 和稀疏专家

设中间宽度为 $I$，Gate 和 Up 各用一个 $H\times I$ 的矩阵，Down 用一个 $I\times H$ 的矩阵。

$$
\text{SwiGLU}(\mathbf{x}) = \left(\text{SiLU}\!\left(\mathbf{x}\mathbf{W}_{\text{gate}}\right) \odot \left(\mathbf{x}\mathbf{W}_{\text{up}}\right)\right)\mathbf{W}_{\text{down}}, \qquad \text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}
$$

预拼 Gate 与 Up 后只要读一次输入就能产出 $[T,2I]$。这可以少一次调用，参数仍有 $3HI$ 个。TP 切分时应让每个 rank 拿到同一组通道的两路值。

MoE 按 token 选择专家。设 $u$ 为归一化后的输入，$N_s$ 个共享专家每次都计算，路由集合 $\mathcal T$ 只含选中的专家，通道混合分支为

$$
G(u)=\sum_{j=1}^{N_s}E^{(s)}_j(u)+\sum_{i\in\mathcal T}g_i E^{(r)}_i(u).
$$

以 Qwen3-30B-A3B 的 128 个路由专家、每 token 选 8 个为例。每专家 $3\times2048\times768=4718592$ 个权重，每层专家合计 603979776 个，单个 token 只走 37748736 个。后者决定单 token 专家乘加量，前者决定权重驻留量。再加上注意力、路由器和词表，才得到模型总量。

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

取某专家的一对通道，Gate 为 $[0,\log 3]$，Up 为 $[5,4]$，门控结果为 $[0,3\log 3]$。若 Down 的某列为 $[2,1]^\top$，输出为 $3\log 3$。交换 Gate 和 Up 会改变结果，可用来检查权重拼接顺序。

**Aux-Loss-Free 路由。** 四个专家本步收到 $[6,4,4,2]$ 行，$\eta=0.02$，初始偏置为零。下步偏置为 $[-0.02,0,0,0.02]$。亲和度 $[0.41,0.40,0.10,0.39]$ 的 token 从选 0、1 改为选 3、1，实际权重是 $39/79,40/79$。这项均衡信号随计数更新，不向主损失添加梯度。序列级辅助损失应单独核查。启用 `--moe-router-enable-expert-bias` 后，若在偏置更新与优化器提交之间中断，要恢复同一步的两份状态。

> **官方参考文档**：[SwiGLU](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swiglu.md) · [共享专家](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/shared-experts.md) · [分组矩阵乘](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/gmm.md) · [Expert Bias 恢复](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/high_availability_expert_bias.md)

### MTP 如何对齐未来 token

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

每个分支用全步有效目标数归一化，再算 $L=L_0+\lambda(L_1+L_2)/2$。若三个损失和为 10、9、4，$\lambda=0.2$，结果是 2.7。直接循环移位会把 E 当成 D 的目标。先在全序列生成各深度掩码，再讨论分片。该快照的 V4 eager 路径要求 TP、CP、PP 都为 1。

> **官方参考文档**：[MTP 与分块损失](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/mtp.md) · [文档边界](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_tnd.md)

### LFM2.5 的门控短卷积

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

设延迟权重为 $[1,2,3]$，上篇末两项 $z=[7,8]$，新篇开头为 $[2,5]$，令 C 为 1。若沿用历史，新篇前两项错误地成为 39 和 33。清空 $K-1=2$ 个槽后，结果是 2 和 9。切片若恰好落在同一篇中间，须传递左侧历史，反向也要把历史梯度送回原片。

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

> **官方参考文档**：[EOD 重置](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/eod-reset.md) · [混合模型的上下文切分](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/mamba_context_parallel.md)

### 从分项还原检查点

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

以 8B 为例，$1244659712+4096+36(41943296+150994944+8192)=8190735360$。检查权重转换时，除了总数还要检查词嵌入和输出头是否共享存储。数值相等的两份独立参数会被更新两次，随后可能分离。

> **官方参考文档**：[HF 与 MCore 权重转换](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/checkpoint_convert_hf_mcore_large_params.md) · [DCP 转 HF](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tools/checkpoint_convert_hf_dcp.md)

## 显存按生存期计算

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

### 哪些条件下是 $16\Psi$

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

例如 8B 在四卡上复制权重，均分梯度与 FP32 状态，理想占用为 $(2+14/4)\Psi=41.96$ GiB/卡。按 60 GiB 规划只剩约 18 GiB。此时再看激活和词表，就能判断需要多大微批。

> **官方参考文档**：[分布式优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/distributed-optimizer.md) · [低精度优化器](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/low-precision-optimizer.md)

### BF16 计算权重怎样复用 FP32 主权重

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

4B 的非分片状态从 16 降至 14 B/参数，节约 $2\Psi/2^{30}=7.49$ GiB。分布式优化器只有本地的主权重能复用，DP4 时每卡约省 1.87 GiB。转换临时区仍单独计峰值。该特性要求续训保持切分和卡数，排除 fused EMA AdamW，legacy 路径还排除参数聚合重叠。

> **官方参考文档**：[参数副本复用](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/reuse-fp32-param.md) · [半字转换源码](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/memory/reuse_param/reuse_optimizer.py) · [分片实现](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/memory/reuse_param/reuse_distrib_optimizer.py)

### 逐张量估算激活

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

显式展开 KV 会额外产生 $4T h_q$ 字节的两份 BF16 张量，若替换原存储则净增加 $4T(h_q-h_k)$。显式注意力还会产生 $[b,N_q,s,s]$ 的方阵。T05 取 $b=4,s=4096,N_q=32$，单层一个 FP32 概率矩阵就是 8 GiB，六层全留需 48 GiB。与 17.44 GiB 状态相加已经超过物理容量。融合注意力通过分块归约避免保留这些方阵。

> **官方参考文档**：[融合注意力](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/flash-attention.md) · [激活函数重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/activation-function-recompute.md)

### 词表投影为什么要和交叉熵一起切

T04 的 $8192\times151936$ 个 logits 占 BF16 2.318 GiB，转成 FP32 又需 4.637 GiB。若再物化同样大小的 FP32 对数概率，三者重叠就达到 11.59 GiB。只切已有 logits 上的损失计算，不能消掉第一份整矩阵。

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

对照 910B2 微基准，给定已有的 $2048\times151936$ logits，8 块 CE 把分配峰值从 3.178 降至 1.147 GiB，中位时间却由 4.4737 增至 4.7873 ms。训练里的分块投影和反向有不同的生存期。若词表沿 TP 切开，需跨卡求行最大值、指数和及目标 logit，不能对局部词表分别调用普通 CE。

**零重算流式分块交叉熵（Streaming Chunked Loss）。** 这里的零重算特指每块词表投影只做一次。MindSpeed-LLM 的 FSDP2 示例用 `--loss-compute-mode chunk --loss-chunk-size 1024`，通过 `loss_ctx` 把投影移入块循环。块大小以行计。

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

## 在重算和卸载之间选择

| 方法 | 反向前保留的设备激活 | 额外代价 | 检查项 |
|---|---|---|---|
| 保留激活 | 全部保存张量 | 无重算或搬运 | 计入第二步状态 |
| 选择性重算 | 除重算项外的中间值 | 重放部分子图 | 实际保存列表和融合边界 |
| 整层重算 | 仅保留层边界等必要量 | 重做层前向 | 随机状态和通信是否重复 |
| 异步卸载 | 未卸载或已预取的部分 | D2H、H2D 和锁页内存 | 预取是否赶上反向 |

先按每节省 1 GiB 增加多少步时排序。v4.5 的 T06 长档补充对照中，重算 8 层使峰值分配从 57.45 降至 53.57 GiB，步时从 2763.52 增至 2896.34 ms，约合 34.2 ms/GiB。预留量只降了 0.45 GiB。排查 OOM 时要分清回收的是活跃张量还是能交还给其他内存池的预留段。

> **官方参考文档**：[激活重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/recomputation.md) · [注意力卸载](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap_attention.md)

### Selective、Full 与图级重算各自保留什么

```mermaid
flowchart TB
    F["同一层前向"] --> A["Selective 保留投影和 FFN 结果"]
    A --> AR["重放选中的注意力子图"]
    F --> B["Full 只留分组入口和必要状态"]
    B --> BR["从入口重放组内前向"]
    F --> C["GraphTrainer 联合前反向图"]
    C --> CR["先保留强制节点，再按策略重放"]
```

在 12 层的单级上，`--recompute-activations` 用于选择性重算。先查 FA 是否已省掉概率矩阵，再估计可丢弃量。legacy 的 FA 与此选择性路径不兼容。Full Recompute 的 `uniform` 每 3 层一组时有 4 个组入口，按上面的 64 MiB 入口估计共 256 MiB，反向要容纳组内重建值。换成 `block` 则只重算开头 3 层，另 9 层仍按常规保存。

```bash
# 两次独立试验，在同一训练脚本中择一追加
uniform_args=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 3)
block_args=(--recompute-granularity full --recompute-method block --recompute-num-layers 3)
```

DeepSeek-V4 GraphTrainer 在联合 FX 图上保留随机状态、反向必需值和 FSDP 强制节点，裁剪和更新在图外。以 `config.compile.memory_policy = "full"` 为基线，再试 `"dsv4-mhc"` 和 `"dsv4-mhc-moe-save"`。后者多存专家激活，减少 W13 或 W1/W3 的重放。检查同一层的 GEMM 计数、参数聚合次数和峰值。如果三者均未变，先看图中是否匹配到了目标算子。

> **官方参考文档**：[重算粒度](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/recomputation.md) · [归一化重算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/norm-recompute.md) · [V4 细粒度重算](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/deepseek4_fine_grained_recompute.md) · [联合图保存策略](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_graph_trainer_recompute.md)

### 注意力激活从卸载到预取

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

MindSpeed 在 FA 上追加 `--use-flash-attn --swap-attention`。MCore 默认预取 self_attention，叠加 `--recompute-num-layers 3` 时每个 PP 级前 3 层的全连接部分另做重算。MindSpeed-LLM 的 `async_save_on_cpu` 可分别指定两个方向的流、块序号和筛选函数。D2H 完成前不能回收源，H2D 完成前不能回收主机槽。

TorchTitan-NPU 的 `activation_offload` 用 saved tensor hooks 配合内置 Remat 策略，适用 PP1 的 eager 或 block_compile。末层留在设备，默认跳过小于 1 MiB 的张量以及参数、非基础格式等。假设每层换出 64 MiB，实测前应先按单向 32 GiB/s 的假定带宽估算，读回约 1.95 ms。若前一段反向只提供 1.2 ms，则仍暴露约 0.75 ms。预取提前一层会多占一个设备槽，还要检查跨 NUMA 访问。

```python
# 各自从基线工厂得到新配置，分开比较
act = make_config()
act.training.enable_activation_offload = True
host = make_config()
host.training.enable_cpu_offload = True
```

`cpu_offload` 改变 FSDP2 权重和梯度的驻留位置。权重从锁页内存预取，RS 后梯度回主存，后续微批可在 NPU 分块累加。该方案默认矩状态仍驻 NPU，另选 `swap_optimizer` 才让矩回主机。对 1 亿本地参数，单份 BF16 权重每次读入 200 MB，若梯度同精度则每次写回也要 200 MB。按实际聚合、累积次数与激活拷贝合计总线需求。

> **官方参考文档**：[swap-attention](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap_attention.md) · [异步激活卸载](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/async_activation_offload.md) · [Remat 预取](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/activation_offload.md) · [FSDP2 CPU Offload](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/cpu_offload.md)

### Virtual Optimizer 与 Muon 的状态和计算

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

`virtual_optimizer` 在 pre-hook 里用 `torch_npu.empty_with_swapped_memory` 构造 `exp_avg` 和 `exp_avg_sq`，只接管未初始化且有梯度的状态。`step` 仍是设备标量。DTensor 只分配本地形状，空分片走普通空张量。1 亿 FP32 元素的两个矩约为 0.745 GiB。映射保留主机访问成本，不能按 HBM 带宽估算更新。下式追加到已有 override，避免覆盖模型选择器。`virtual` 和 `swap_optimizer` 替换同一配置，二选一。

```python
config.override.imports = [
    *config.override.imports,
    "torchtitan_npu.override.common.optimizer.virtual",
]
```

**Muon 的正交化对象是动量矩阵。** 它使用一阶梯度和动量，以矩阵迭代近似极分解的正交因子，不求 Hessian，也不依赖 Adam 的逐元素二阶矩。满秩方阵 $M=U\Sigma V^\top$ 的理想更新方向为 $UV^\top$。以 $\operatorname{diag}(3,1)$ 为例，理想方向为单位阵。下式用基础三次迭代说明小奇异值怎样放大，实际配方的系数、步数和学习率缩放另计。

```python
import torch
x = torch.diag(torch.tensor([3., 1.]))
x = x / x.norm()
for _ in range(10):
    x = 1.5 * x - 0.5 * (x @ x.T) @ x
torch.testing.assert_close(x, torch.eye(2))
```

按行拆开后各自正交化会漏掉跨行内积。NPU 的 DistMuon 用 FlexShard 按矩阵所有权、块或专家维转换布局。参考配方设 `ns_steps=10`、`adjust_lr_fn="match_rms_adamw"`，计算布局为 BF16，持久动量精度另定。其余参数由兜底 AdamW 接收。V4.1 的 Host Engram 表由 CPU SparseAdam 更新。先单独核对矩阵分组，再评估 NovaSwap 的更新流水。

MindSpeed 同名能力另有按 PP 级给定预算的接口。四级流水可用 `--virtual-optimizer 6 5 4 3` 分别指定 6、5、4、3 GB 的目标，合计 18 GB。核对实际卸载量时要看各级本来拥有多少矩状态。TorchTitan 的 virtual override 没有这组容量参数。

> **官方参考文档**：[映射矩状态](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/virtual_optimizer.md) · [DistMuon 与 NovaSwap](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/muon_optimizer.md) · [MindSpeed Muon](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/muon-optimizer.md) · [优化器分块卸载](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/swap-optimizer.md) · [逐级卸载预算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-optimizer.md)

## 910B2 与 950DT 的低精度训练边界

```mermaid
flowchart LR
    W["主权重与激活"] --> B["BF16 基线"]
    B --> A["按张量或组统计幅度"]
    A --> Q["量化值与 scale"]
    Q --> G["选定 GEMM 的前向和两路反向"]
    G --> R["恢复输出尺度并检查数值"]
    B --> H["保留高精度的归一化和路由等路径"]
```

本地 910B2 的 T01–T06 以 BF16 训练，不能据此推算 FP8 吞吐。950DT 属于需要另配 A5 算子环境的评估路径。MindSpeed Transformer Engine 管理缩放状态。Delayed 使用历史最大绝对值，tensorwise 每次看整个张量，局部分块可隔离离群值。例如同一张量两组最大值分别为 1 和 256，共用尺度时小组只利用大组的 $1/256$ 幅度。验证要同时比较前向、输入梯度和权重梯度。

```bash
# MindSpeed MCore 的 TE 片段，需匹配硬件与软件版本
te_args=(--use-mcore-models --transformer-impl transformer_engine --use-flash-attn
         --bf16 --fp8-format e4m3 --fp8-recipe mxfp8)
```

TorchAO-NPU 的 `all_mxfp8` 路径以 32 个 E4M3 元素共享一个 E8M0 尺度。4096 个元素的单向有效载荷为 $4096+128=4224$ B，BF16 为 8192 B。Block FP8 按 $32\times32$ 分块，二维路径还保留两个方向的尺度。对齐、转置缓存、主权重与优化器另计。V4 的 mHC、compressor APE、attention sink 和训练路由器需检查 FP32 保护。低精度 GMM 的 blockwise 限制和低精度通算融合限制按 TE 文档分别检查。记录饱和比例、零值占比、梯度范数和恢复后第一步的 scale，最后比较端到端吞吐。

**优化器量化另算。** 1 亿参数的两份 FP32 矩共 800 MB。若用 `--quant-states mxfp8`，仅按 8 位有效载荷计为 200 MB，实际还要加尺度、对齐和临时反量化区。`--quant-grads` 把 FP32 梯度压成 FP16，需关闭 GEMM 梯度累加融合，两类量化均不与 `--swap-optimizer` 同开。先分别核验主权重差和矩误差，再考虑叠加 GEMM 低精度策略。

> **官方参考文档**：[TE 与缩放策略](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/transformer_engine.md) · [MXFP8 权重管理](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/mxfp8/Zero_Redundancy_Weight.md) · [低精度训练](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/low_precision_training.md) · [FSDP2 量化](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/fsdp2/quantization.md) · [矩与梯度量化](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/low-precision-optimizer.md)

## 变长拼包需要同时隔离前向和监督

长度 $l_1,\dots,l_D$ 的文档拼成 $T$ 行，定义 $c_0=0,c_d=\sum_{i=1}^d l_i$。常见 THD 接口的 `cu_seqlens` 为 $[0,c_1,\dots,c_D]$，本书 TND 自注意力接口的 `actual_seq_qlen` 和 `actual_seq_kvlen` 都为 $[c_1,\dots,c_D]$。不要丢掉最后一个段末。

```mermaid
flowchart TB
    L["文档长度 3 和 2"] --> P["累计段末 3 和 5"]
    P --> A["因果注意力分段"]
    P --> B["位置编号 0 1 2 0 1"]
    P --> C["屏蔽段末预测"]
    P --> D["清空卷积历史"]
```

稠密因果注意力有 $T(T+1)/2$ 对位置，分段后只有 $\sum_d l_d(l_d+1)/2$ 对。4096 行均分 16 段时理论配对数约少 16 倍。910B2 融合 BNSD 单段中位 0.9592 ms，TND 16 段 0.2078 ms。两者执行不同的注意力语义，约 4.62 倍的时间比只说明分段工作量的影响。相同 16 段的 eager 时间为 0.8685 ms。

令 $\delta(t)$ 返回零基位置 $t$ 所属的文档编号，文档从 1 编号。加性掩码应满足

$$
M_{t, \tau}^{\text{packed}} = \begin{cases}
0, & \text{若 } \delta(t) = \delta(\tau) \;\land\; \tau \le t \\
-\infty, & \text{若 } \delta(t) \neq \delta(\tau) \;\lor\; \tau > t
\end{cases}
$$

按题目要求将位置重置为 $t-c_{\delta(t)-1}$。若以当前位置预测下一项，屏蔽 $c_d-1$ 处的跨界目标。若框架内部再移位标签，要在移位后的预测坐标检查，避免多屏蔽一个 token。纯 RoPE 的相对位置性质不能代替标签隔离。

核宽 $K$ 的卷积只读取本段内的历史，越界项跳过。

$$
h_t=\sum_{\tau=0}^{\min(K-1,t-c_{\delta(t)-1})}
w_\tau\odot z_{t-\tau}.
$$

```python
from itertools import accumulate
lengths = [3, 2]
ends = list(accumulate(lengths))
cu_seqlens = [0, *ends]                   # THD
actual_seq_qlen = actual_seq_kvlen = ends  # 本例 TND
positions = [p for n in lengths for p in range(n)]
labels = [12, 13, -100, 22, -100]         # 输入 11 12 13 | 21 22
```

**DeepSeek-V4 的 TND 只在融合核边界出现。** 模型层仍接受按批排列的文档。`positions` 驱动元数据构造，压缩器按篇池化，索引器产生候选，局部展平后的 Q 和键流分别使用各自的边界。不能把普通接口的累计段末直接复制给压缩键。

```mermaid
flowchart LR
    X["原行边界 0 128 384"] --> Q["Q 展平成 TND，共 384 行"]
    X --> K["每篇独立压缩，比例 4"]
    K --> C["压缩键边界 0 32 96"]
    Q --> A["融合稀疏注意力"]
    C --> A
    A --> Y["还原批维与行维"]
```

该配方无 CP 时按压缩比最小公倍数 128 对齐。真实长度 125 和 250 各在 EOS 后补 3 和 6 行，补位标签忽略。连续 CP 按 $128C$、HeadTail 按 $256C$ 对齐，$C=2$ 时分别为 256 与 512。上面的 3、2 行只用于普通变长接口。还要检查压缩块、局部窗口、MTP 目标和短卷积历史是否使用同一文档划分。

> **官方参考文档**：[变长注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/variable_length_flash_attention.md) · [EOD 预训练](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/pretrain/mcore/pretrain_eod.md) · [V4 TND](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_tnd.md) · [压缩键与 CP](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/context_parallel.md)

### 怎样验证隔离

固定随机数和上游梯度，扰动文档 A，只对未改动的 B 施加上游梯度。检查 B 的输出、B 的输入梯度是否变化，并检查 $\partial L_B/\partial X_A$ 是否为零。不要拿共享参数的总梯度做这个判据，改变 A 本来就会改变参数梯度。另做一个故意合并边界的负例，确认探针能发现污染。

| T03 注意力探针 | 16 段 | 4 段 |
|---|---:|---:|
| 默认模式未改文档输出差 | 0 | 0 |
| 默认模式未改文档输入梯度差 | 0.0009765625 | 0.015625 |
| 默认模式跨段梯度最大值 | 0 | 0 |
| 合并边界后跨段梯度最大值 | 2.28125 | 1.140625 |
| 确定性模式 36 层输出差与输入梯度差 | 0 | 0 |

[真机记录](../06-benchmarks/02-pretraining-t01-t06.md)把默认吞吐与确定性验证分开。重复反向有舍入差并不能单独证明跨段泄漏，有限测试通过也不能证明任意输入都隔离。

> **官方参考文档**：[EOD 数据预处理](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/preprocess-eod-data.md) · [确定性计算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_deterministic.md) · [数值对齐](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/numerical_alignment.md)

现在可以按生存期解释显存峰值。[下一章](02-parallelism-and-comm.md)把这些张量分给不同 rank，并算出为此新增的通信量。
