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

### LFM2.5 的门控短卷积

[模型配置](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/config.json)的 16 层中有 10 层使用短卷积。一次输入投影输出三组 $H$ 维通道 $B_t,C_t,\tilde x_t$，令 $z_t=B_t\odot\tilde x_t$，对各通道独立做核宽为 3 的卷积。

$$
\mathbf{h}_t = \sum_{\tau=0}^{2} \mathbf{w}_{:, \tau} \odot \mathbf{z}_{t - \tau} \qquad (\text{当 } t - \tau < 0 \text{ 时取零填充})
$$

输出为 $(C_t\odot h_t)W_{\rm out}$。这里按延迟编号，$w_0$ 对应当前项。PyTorch 的 `conv1d` 按互相关顺序读权重，左侧补两个零时当前项对应存储的最后一列。用单点脉冲验证方向。输入、输出投影和卷积核合计 $4H^2+3H$ 个无偏置参数。TP 不能直接对 $[3H,H]$ 均分，须先分出三路，再切各路相同的通道区间。

### 从分项还原检查点

可以从 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) 与 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 的配置逐项核对下表。先读头维和词表绑定标志，两者都会影响结果。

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

## 在重算和卸载之间选择

| 方法 | 反向前保留的设备激活 | 额外代价 | 检查项 |
|---|---|---|---|
| 保留激活 | 全部保存张量 | 无重算或搬运 | 计入第二步状态 |
| 选择性重算 | 除重算项外的中间值 | 重放部分子图 | 实际保存列表和融合边界 |
| 整层重算 | 仅保留层边界等必要量 | 重做层前向 | 随机状态和通信是否重复 |
| 异步卸载 | 未卸载或已预取的部分 | D2H、H2D 和锁页内存 | 预取是否赶上反向 |

先按每节省 1 GiB 增加多少步时排序。v4.5 的 T06 长档补充对照中，重算 8 层使峰值分配从 57.45 降至 53.57 GiB，步时从 2763.52 增至 2896.34 ms，约合 34.2 ms/GiB。预留量只降了 0.45 GiB。排查 OOM 时要分清回收的是活跃张量还是能交还给其他内存池的预留段。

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

现在可以按生存期解释显存峰值。[下一章](02-parallelism-and-comm.md)把这些张量分给不同 rank，并算出为此新增的通信量。
