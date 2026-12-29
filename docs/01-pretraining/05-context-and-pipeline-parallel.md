# 1.5 上下文并行与流水线调度

承接 [1.4 数据并行、FSDP2、TP 与 MC2](04-dp-fsdp2-and-tp-mc2.md)，本章拆解超长序列上下文并行（Ring / Ulysses / 非对齐 Ulysses / KVAllGather）与流水并行调度（1F1B / VPP / 自动流水 / ZeroBubble / DualPipeV）。

## 4. 上下文并行与长序列

### Ring Attention

#### 解决什么问题

上下文长度增加时，单卡保存整段 KV 或全部注意力分数会挤占反向空间。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as Rank 0
    participant B as Rank 1
    participant C as Rank 2
    participant D as Rank 3
    Note over A,D: 以全可见为例，各卡固定 Q 并计算本地块
    par 发送当前 KV 并接收下一块
        A->>B: KV0
    and 同轮传输
        B->>C: KV1
    and 同轮传输
        C->>D: KV2
    and 同轮传输
        D->>A: KV3
    end
    par Rank 0 合并可见块
        A->>A: Q0 对 KV3 更新行统计
    and 转发
        A->>B: KV3
        D->>A: KV2
    end
    Note over A,D: 沿相同方向轮转，直到覆盖全部可见键
```

SP 只在部分算子间保持序列分片。CP 则把注意力本身分布到多卡。Ring Attention 让第 $r$ 卡保留 $S/C$ 行 Q，逐轮接收其他卡的 K、V。每个块按行计算最大值 $m$、以该值为基准的指数和 $\ell$ 及已归一化输出 $O$。把两份统计量换到同一指数基准再合并。

$$
m_{\text{new}} = \max\!\left(m_{\text{old}},\, m_{\text{blk}}\right), \qquad
\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}}\ell_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}}\ell_{\text{blk}}
$$

$$
\mathbf{O}_{\text{new}} = \frac{e^{m_{\text{old}} - m_{\text{new}}}\ell_{\text{old}}\,\mathbf{O}_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}}\ell_{\text{blk}}\,\mathbf{O}_{\text{blk}}}{\ell_{\text{new}}}
$$

```mermaid
flowchart LR
    A["卡 0 固定 Q0，读 KV0"] --> B["接收 KV3"]
    B --> C["接收 KV2"]
    C --> D["接收 KV1"]
    A --> S["逐行更新最大值与分母"]
    B --> S
    C --> S
    D --> S
    S --> O["卡 0 的输出"]
```

图示完整环，实际因果遮罩可跳过全不可见的块。若两块的 $m$ 为 0 和 $\log 2$、$\ell$ 都为 1、输出分别为 2 和 5，合并后为 $(2/2+5)/(1/2+1)=4$。直接平均会得到 3.5。

#### 适用场景与边界

全掩码块直接跳过，首个非空块直接初始化，避免 $-\infty-(-\infty)$。因果注意力中连续切片使尾部 rank 看见更多键。把序列切为 $2C$ 块，将第 $r$ 与第 $2C-1-r$ 块配对，可减小有效面积差。

以 8B、$S=32768,C=4,b=1$ 为例，一份全长 BF16 KV 占 $2\times32768\times8\times128\times2=128$ MiB。每卡持有 32 MiB，朴素前向交换三轮发 96 MiB。若将其误按 32 个 Q 头计算，会高估四倍。

#### 框架中的使用方式

MindSpeed 以 `--context-parallel-size 4 --context-parallel-algo megatron_cp_algo --use-cp-send-recv-overlap` 测试环传。

> **官方参考文档**：[Ring Attention](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/ring-attention-context-parallel.md) · [双环](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/double-ring.md) · [分块输出合并](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/npu_ring_attention_update.md) · [非对齐环传](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-ring-context-parallel.md)

### 双环窗口调度

#### 解决什么问题

多机环传中，机内链路可能在跨机 KV 到达前长时间空闲。

#### 原理与机制

```mermaid
flowchart TB
    A["窗口 A · Rank 0 持 KV0"] <-->|内环| B["Rank 1 持 KV1"]
    C["窗口 B · Rank 2 持 KV2"] <-->|内环| D["Rank 3 持 KV3"]
    A --> X["全可见示例，Q0 先算 KV0、KV1"]
    C --> Y["Q2 先处理 KV2、KV3"]
    X -->|外环送出 A 窗口的块| V["Q2 再处理 KV0、KV1"]
    Y -->|外环送出 B 窗口的块| U["Q0 再处理 KV2、KV3"]
    X -.->|保留行统计| U
    Y -.->|保留行统计| V
```

把通信域划成窗口，先在内环轮转局部块，再用外环引入其他窗口的数据。每个 Q 块仍须覆盖全部可见键。

#### 适用场景与边界

内环窗口应大于 1、小于 CP 度并能整除 CP 度，且分组应与物理互连对应。四卡窗口为 2 时有两个内环。

#### 框架中的使用方式

在 Ring Attention 的 CP4 脚本中追加 `--cp-window-size 2`，比较跨窗口接收等待。

> **官方参考文档**：[双环](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/double-ring.md)

### Ulysses 头序列转置

#### 解决什么问题

环传需多轮启动，头数充足时可用两次 AllToAll 完成布局转换。

#### 原理与机制

```mermaid
flowchart TB
    S["四卡各有 8192 行，头分为 H0 至 H3"] --> A["Rank 0 · 序列段 S0"]
    S --> B["Rank 1–3 · 序列段 S1 至 S3"]
    A -->|S0 的 H0 留下| C["Rank 0 · 全序列 H0"]
    B -->|各送 H0| C
    A -->|分送 H1 至 H3| D["Rank 1–3 · 各收齐一个头组"]
    B -->|按头组互换| D
    C --> E["每卡在 32768 行上算注意力，8 个 Q 头配 2 个 KV 头"]
    D --> E
    E -->|逆 AllToAll 按行送回| F["各卡恢复本段 8192 行和全部 32 个输出头"]
```

Ulysses 用 AllToAll 把序列分片换成头分片。

$$
\left[b,\; \frac{S}{C},\; N_h,\; d_h\right] \xrightarrow{\text{All-to-All (Seq } \to \text{ Head)}} \left[b,\; S,\; \frac{N_h}{C},\; d_h\right]
$$

#### 适用场景与边界

计算后再做逆变换。若 Q、K、V 都按头均分，需同时满足 $C$ 整除 Q 和 KV 头数。上例每卡从 8192 行、32 个 Q 头和 8 个 KV 头变为 32768 行、8 个 Q 头和 2 个 KV 头。扩大到 16 卡时，8 个 KV 头无法照此均分，要复制 KV、采用混合方案或改用环传。

#### 框架中的使用方式

MindSpeed 选 `--context-parallel-size 4 --context-parallel-algo ulysses_cp_algo`。有 TP 时先用本地头数做整除检查。

> **官方参考文档**：[Ulysses](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/ulysses-context-parallel.md)

### 非对齐 Ulysses CP

#### 解决什么问题

11 行分给四卡，等长收发会补行或截断最后一段。

#### 原理与机制

```mermaid
flowchart TB
    A["Rank 0 · 行 0–2"] -->|3 行| T["Rank 3 收齐头组 H3"]
    B["Rank 1 · 行 3–5"] -->|3 行| T
    C["Rank 2 · 行 6–8"] -->|3 行| T
    D["Rank 3 · 行 9–10"] -->|本地 2 行| T
    T --> V["H3 的 11 行计算完成，按 3、3、3、2 拆回"]
    V -->|各送 3 行| R["Rank 0–2 各拼回本段的 32 个头"]
    V -->|自留 2 行| S["Rank 3 拼回末段的 32 个头"]
    H["H0 至 H2 的结果"] --> R
    H --> S
```

```mermaid
flowchart TB
    A["卡 0 至 2 各 3 行，卡 3 有 2 行"] --> B["按头切为四份"]
    B --> C["AllToAll，每卡收 3 加 3 加 3 加 2 行"]
    C --> D["本地 11 行，8 个 Q 头和 2 个 KV 头"]
    D --> E["按原行数逆 AllToAll"]
    E --> F["恢复各自 3 或 2 行和全部 Q 头"]
```

以 $S=11,C=4$ 为例，商为 2、余 3，前三卡各多一行。每个目的端收 11 行，在 Q 上共有 $11\times8=88$ 个头向量，四卡总数仍是 352。注意逆交换也要携带分段大小。

#### 适用场景与边界

动态计算器读取张量掩码最后一维，传 list 会返回空值。该映射不允许收集维与拆分维同时不整除。legacy 路径不支持，KV cache policy 为 full 或 half 时回到对齐模式。

#### 框架中的使用方式

下面配合 `--context-parallel-size 4 --context-parallel-algo ulysses_cp_algo` 使用。

```python
from mindspeed.core.context_parallel.ulysses_context_parallel.ulysses_context_parallel import (
    DynamicGatherSizeCalculator, UlyssesContextAttention,
)
q, r = divmod(11, 4)
assert [q + (i < r) for i in range(4)] == [3, 3, 3, 2]
attn = UlyssesContextAttention(core_attention, cp_group,
                               gather_size_calculator=DynamicGatherSizeCalculator())
```

> **官方参考文档**：[Ulysses](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/ulysses-context-parallel.md) · [动态长度计算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-ulysses-context-parallel.md) · [非均匀分割源码](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/core/context_parallel/ulysses_context_parallel/unaligned_cp/mapping.py) · [混合 CP](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md)

### Hybrid 混合上下文并行

#### 解决什么问题

CP 度超过可均分的 KV 头数时，全域头切分难以实现。

#### 原理与机制

```mermaid
flowchart TB
    A["Rank 0–3 · 序列前半"] -->|机内 AllToAll| B["每卡负责一个头组"]
    C["Rank 4–7 · 序列后半"] -->|机内 AllToAll| D["每卡负责一个头组"]
    B --> E["R0 · H0 前半"] & F["R1–3 · H1 至 H3 前半"]
    D --> G["R4 · H0 后半"] & H["R5–7 · H1 至 H3 后半"]
    E <-->|同头组环传 KV| G
    F <-->|逐对环传 KV| H
    E --> I["前半 Q 合并可见块，组内逆转置"]
    F --> I
    G --> J["后半 Q 合并可见块，组内逆转置"]
    H --> J
```

若希望兼顾头数上限和远端带宽，可在机内做 Ulysses，组间用 Ring。例如 CP8 分为 4 路头切分和 2 路环传，每路只须分出 4 组 KV。

#### 适用场景与边界

先检查 Ulysses 度能整除 CP 度，再检查 TP 后的头数和跨窗口因果负载。

#### 框架中的使用方式

MindSpeed 设置 `--context-parallel-size 8 --context-parallel-algo hybrid_cp_algo --ulysses-degree-in-cp 4`。

> **官方参考文档**：[上下文并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md)

### KVAllGather CP

#### 解决什么问题

逐轮注意力合并增加调度开销，GQA 的 KV 较窄时可考虑一次收齐。

#### 原理与机制

```mermaid
flowchart TB
    A["Rank 0 · KV0 为 32 MiB"] --> G["四卡 AllGather"]
    B["Rank 1–3 · 各贡献 32 MiB"] --> G
    G --> C["Rank 0 · Q0 读取完整 128 MiB KV"]
    G --> D["Rank 1–3 · 各用本地 Q 读取完整 KV"]
    C -->|反向取出 KV0 对应行| E["汇总四份对 KV0 的梯度贡献"]
    D -->|同一键片的贡献| E
    E --> F["Rank 0 收回 dK0 和 dV0"]
```

```mermaid
flowchart LR
    K["四卡各有局部 K 和 V"] --> A["AllGather，四卡各得全长 KV"]
    Q["Q 留在原卡"] --> F["本地行按全局位置做因果 FA"]
    A --> F
    F --> G["反向产生对完整 KV 的局部贡献"]
    G --> R["累加各卡贡献并还给源片"]
```

仍取 32K、GQA8。每卡以 32 MiB 分片换取 128 MiB 完整 KV，ring AG 每卡也发送 96 MiB，但 FA 启动前要等完整键值。全量 K、V 可简化计算，反向需归约各查询片对同一键的贡献。对很宽的 KV，先比较完整副本与环传工作区的峰值。

#### 适用场景与边界

下方的 16 行示例用于说明整除规则。固定 padding 下要被 $2C$ 整除，11 行补到 16，屏蔽多出的 5 行监督。EOD Reset 要被 $C$ 整除，可补到 12。当前路径限 TE 和 causal，不能把非对齐 Ulysses 的 11 行直接送入。实际长度还要遵守融合核的形状限制。

#### 框架中的使用方式

```bash
kv_args=(--context-parallel-size 4 --context-parallel-algo kvallgather_cp_algo
         --transformer-impl transformer_engine --use-flash-attn
         --attention-mask-type causal --seq-length 16)
```

> **官方参考文档**：[KVAllGather](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/kvallgather-context-parallel.md) · [LLM 长序列配置](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/kvallgather-context-parallel.md) · [KV 缓存策略](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/context_parallelism_kv_cache.md)

## 5. 流水切分与气泡

### 1F1B 流水调度

#### 解决什么问题

先跑完全部前向会在首级压住多份微批激活。

#### 原理与机制

```mermaid
flowchart TB
    S["两级四微批，观察首级保存的入口"] --> A["GPipe · 连做 F0、F1、F2、F3"]
    A --> B["峰值 4 份，等到反向才释放"]
    S --> C["1F1B · F0 预热，再做 F1"]
    C -->|收到微批 0 的梯度| D["B0 释放入口 0，只余入口 1"]
    D --> E["F2、B1、F3、B2 交替，最多 2 份"]
    E --> F["B3 排空，入口清零"]
```

设 $P$ 为物理流水 rank 数，$M=G/(Db)$ 为微批数，单级前向、完整反向耗时为 $F,B$。各级均衡且忽略 P2P 时，GPipe 和非交错 1F1B 都有 $M(F+B)$ 的有效工作及 $(P-1)(F+B)$ 的填充排空时间。因此

$$
f_{\rm bubble}=\frac{P-1}{M+P-1}.
$$

```mermaid
sequenceDiagram
    participant A as PP0
    participant B as PP1
    A->>B: 微批 0 前向激活
    A->>A: 微批 1 前向
    B->>B: 微批 0 前向及反向
    B-->>A: 微批 0 输入梯度
    A->>B: 微批 1 激活
    A->>A: 微批 0 反向
    B-->>A: 微批 1 输入梯度
    A->>A: 排空微批 1 反向
```

#### 适用场景与边界

$P=4,M=8$ 时，空闲占总时间 $3/11=27.27\%$，相对有效工作的额外耗时为 $3/8=37.5\%$。GPipe 要先保留全部 $M$ 份激活，常见 1F1B 第 $s$ 级峰值约 $\min(M,P-s)$ 份，从 0 编号。

两级两微批时首级峰值有两份未回传的入口，末级只有一份。以每份 64 MiB 计，光入口就差 64 MiB。1F1B 首先缩短了激活驻留时间，还要对照最慢级的实际占用时间。

#### 框架中的使用方式

MindSpeed 用 `--pipeline-model-parallel-size 4` 建四级基线，保持非交错调度。记录每级首个反向开始前保留的入口数。

> **官方参考文档**：[流水并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-parallel.md) · [成批收发](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclBatchSendRecv.md)

### VPP 虚拟流水并行

#### 解决什么问题

微批数受全局批量限制，四级八微批仍有 27.27% 的理想空闲。

#### 原理与机制

```mermaid
flowchart TB
    M["24 层分给 4 卡，8 个微批"] --> X["每卡连续 6 层"]
    M --> Y["每卡两块，每块 3 层"]
    X --> A["Rank 0 算完 6 层才发给 Rank 1"]
    Y --> B["Rank 0 算完 3 层即发给 Rank 1"]
    B --> C["Rank 3 回送 Rank 0，开始第二轮"]
    A --> P["前向跨卡 3 次，理想空闲 3/11"]
    C --> Q["前向跨卡 7 次，理想空闲 3/19"]
```

把每级切成 $V$ 个等时虚拟块，理想交错调度可近似为 $(P-1)/(VM+P-1)$，代价是更频繁的边界传输。

```mermaid
flowchart TB
    A["卡 0 层 0 至 2"] --> B["卡 1 层 3 至 5"]
    B --> C["卡 2 层 6 至 8"] --> D["卡 3 层 9 至 11"]
    D --> E["卡 0 层 12 至 14"] --> F["卡 1 层 15 至 17"]
    F --> G["卡 2 层 18 至 20"] --> H["卡 3 层 21 至 23"]
```

#### 适用场景与边界

适用于每级可再均分的模型。短层且 P2P 延迟高时，多出的边界会抵消收益。

#### 框架中的使用方式

图中 24 层、PP4，`--num-layers-per-virtual-pipeline-stage 3` 表示每块三层，每卡两块。调度器用不同微批填充两轮之间的空档。$M=8$ 时理想气泡率从 $3/11$ 降到 $3/19=15.79\%$，前向跨卡边界从 3 个增加到 7 个。加载检查点时核对虚拟级和层号。

> **官方参考文档**：[虚拟流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-pipeline-parallel.md) · [LLM 交错流水](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/virtual_pipeline_parallel.md)

### 自动流水切分与搜索

#### 解决什么问题

相同层数的流水级，因持有的入口数量不同，峰值显存仍会失衡。

#### 原理与机制

```mermaid
flowchart TB
    A["测四级耗时、常驻量和待反传入口数"] --> B{"本次搜索的目标"}
    B -->|容量| C["各 6 层，首级 12 GiB 达峰"]
    C --> D["试排 5、6、6、7 层并评估重算"]
    D --> E["峰值移到第二级 10.5 GiB，复测尾级耗时"]
    B -->|性能| F["固定 8 条样本，尝试微批 1、3、3、1"]
    F --> G["调整前反向次序，比较各级等待"]
    E --> H["整步复测最慢级和峰值，核对有效 token"]
    G --> H
```

MindSpeed 的 Automated Pipeline 先采样每级耗时和显存，再对候选排布建模。假定每层常驻 1 GiB，每份待反传激活每层 0.25 GiB，四级各 6 层对应 $[12,10.5,9,7.5]$ GiB。改成 $[5,6,6,7]$ 后为 $[10,10.5,9,8.75]$ GiB，峰值下降但尾级多算一层。这说明搜索为何同时约束时间与容量。

#### 适用场景与边界

内存优化和性能优化两个模块互斥。前者联合搜索层分布和细粒度重算，后者在固定全局批量下搜索动态微批大小和前反向顺序。若微批从等长改成 1、3、3、1，仍处理 8 条样本，损失应按有效 token 总数归一化。

#### 框架中的使用方式

```bash
# PP 至少为 2，两个搜索模块互斥
mem_args=(--pipeline-model-parallel-size 4 --automated-pipeline)
perf_args=(--pipeline-model-parallel-size 4 --automated-pipeline-perf)
```

> **官方参考文档**：[自动流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/automated-pipeline.md)

### 流水动态形状协商

#### 解决什么问题

微批长度变化时，按最长形状收发会浪费带宽。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as 上游 Rank 0
    participant B as 下游 Rank 1
    Note over A,B: 固定补齐时两批共发 64 MiB
    A->>B: 形状消息，2048 行且隐藏维 4096
    B->>B: 按 BF16 准备 16 MiB 接收区
    A->>B: 微批 0 的激活 16 MiB
    A->>B: 下一批形状变为 4096 行
    B->>B: 调整接收区至 32 MiB
    A->>B: 微批 1 的激活 32 MiB
    Note over A,B: 动态载荷共 48 MiB，另计两次形状消息
```

动态长度还要约定收发形状。`--variable-seq-lengths` 在传激活前先同步形状。BF16、微批 1、隐藏维 4096，2048 行与 4096 行分别发送 16 和 32 MiB，若两批都补到 4096 行共需 64 MiB，动态发送为 48 MiB 加形状消息。

#### 适用场景与边界

固定长度无需多一次协商。快照排除 alltoall_seq 和 allgather 两种 MoE dispatcher。

#### 框架中的使用方式

对收发两端统一启用 `--variable-seq-lengths`，核对每次形状消息和后续载荷长度。

> **官方参考文档**：[动态形状](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/variable_seq_lengths.md)

### 非等层流水布局

#### 解决什么问题

词表头集中在末级时，等层数切分仍可能让末级最慢。

#### 原理与机制

```mermaid
flowchart TB
    subgraph V0["第一个虚拟块 · 共 5 层"]
        A["Rank 0 · 0 层"] --> B["Rank 1–4 · 各 1 层"] --> C["Rank 5 · 1 层"]
    end
    subgraph V1["第二个虚拟块 · 共 5 层"]
        D["Rank 0 · 1 层"] --> E["Rank 1–4 · 各 1 层"] --> F["Rank 5 · 0 层"]
    end
    C -->|激活回到首卡| D
    A -.->|核对嵌入位置| X["零层只表示没有 Transformer 层"]
    F -.->|核对输出头位置| X
```

用二维表显式指定各物理 rank 上每个虚拟块的层数。各元素之和必须等于全网层数。

#### 适用场景与边界

还须满足框架对默认等切配置的检查。零层块要确认嵌入或输出头归属。

#### 框架中的使用方式

文档给出的六级两块布局写作 `--pipeline-num-transformer-layers '[[0,1],[1,1]*4,[1,0]]'`，按展开后总计 10 层核对。

> **官方参考文档**：[虚拟流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/virtual-pipeline-parallel.md) · [LLM 交错流水](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/virtual_pipeline_parallel.md) · [自动流水](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/automated-pipeline.md) · [流水布局](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/pipeline-model-parallel-layout.md) · [动态形状](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/variable_seq_lengths.md) · [非等层切分](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/unaligned-pipeline.md)

### ZeroBubble 反向拆分

#### 解决什么问题

上游已能接收输入梯度时，仍在等本级完成权重梯度。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as 上游级
    participant B as 当前级
    participant W as 待算权重梯度队列
    Note over A,B: 串行示例，算完 B 和 W 才回传
    B->>B: dX 用 1 ms，dW 用 0.7 ms
    B-->>A: 第 1.7 ms 收到 dX
    Note over A,B: 拆分后重新从零计时
    B->>W: 保存计算 dW 所需的输入
    B->>B: B 计算 dX
    B-->>A: 第 1 ms 即回传 dX
    par 提前反传
        A->>A: 开始上游反向
    and 利用空闲
        W-->>B: 取出 W 任务
        B->>B: 空档只够覆盖 0.5 ms，仍有 0.2 ms
    end
    Note over B,W: 全部 dW 归约后才能更新
```

线性层 $Y=XW$ 有 $dX=dYW^\top$ 和 $dW=X^\top dY$。上游只等 $dX$，所以 ZeroBubble 可以推迟 $dW$。排队期间仍要留住 $X,dY$，队列上限由显存决定。仅把权重梯度操作拆开并不能保证气泡为零。

```mermaid
flowchart TB
    G["收到输出梯度"] --> X["计算输入梯度"]
    X --> P["发给上游"]
    G --> W["权重梯度任务入队"]
    W --> S["利用空隙执行"]
    S --> U["归约后更新"]
```

#### 适用场景与边界

拆分后 B 专指输入梯度任务，W 专指权重梯度任务。若 B 用 1 ms，W 用 0.7 ms，后续空档有 0.5 ms，先发 dX 可让上游提前 0.7 ms 启动，仍有 0.2 ms 的 W 需调度。若每项暂留 64 MiB，排队 4 项就会多占 256 MiB。保证 `run_B → send_dX` 以及 `run_W → reduce_dW → step` 两组依赖。

#### 框架中的使用方式

在下节符合条件的 DualPipeV 配置上追加 `--dualpipev-dw-detach`，观察冷却阶段。这个选项只验证拆分机制，完整排程仍由 DualPipeV 决定。

> **官方参考文档**：[权重梯度分离](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/dualpipev.md) · [前反向重叠](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-fb-overlap.md)

### DualPipeV 双向 V 形流水

#### 解决什么问题

单向流水的首尾级会在填充和排空时等待，增加微批数又受批量上限约束。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as Rank 0
    participant B as Rank 1
    participant C as Rank 2
    Note over A,C: 只看稳态中 Rank 1 的两条依赖
    A->>B: 较晚微批的块 0 前向激活
    A-->>B: 较早微批从块 7 回传的 dX
    par 重叠窗口 J
        B->>B: 块 1 前向
    and
        B->>B: 块 6 反向
    end
    B->>C: 块 1 激活交给块 2
    B-->>C: 块 6 的 dX 交给块 5
    Note over A,C: 若两项串行，窗口耗时为前向加反向
```

本书沿用的 DualPipe 理想调度表按逻辑级数 $L_p$ 比较。V 形折叠把两个不同的逻辑级放在同一卡上，所以 $L_p=2P$。令 $W_g$ 为单块权重梯度耗时，$J$ 为前后向重叠执行一对块的实测时间。该表给出的理想气泡**时长**为

$$
T_{\rm bubble}=(L_p/2-1)(J+B-3W_g).
$$

不能直接读成百分比。若 4 张卡承载 8 级，假设 $J=2.5,B=2,W_g=1$ ms，则气泡为 4.5 ms。若同一调度表的总时长为 54.5 ms，气泡率为 $4.5/54.5=8.26\%$。这是代入示例。实际统计可把各 rank 空闲区间求和再除以 $P T_{\rm step}$，重叠区间只算一次。比较相同卡数时还要重算每块层数和参数驻留。

```mermaid
flowchart TB
    A["卡 0 块 0 输入"] --> B["卡 1 块 1"] --> C["卡 2 块 2"] --> D["卡 3 块 3"]
    D --> E["卡 3 块 4"]
    E --> F["卡 2 块 5"] --> G["卡 1 块 6"] --> H["卡 0 块 7 输出"]
    H -.-> G
    G -.-> F
    F -.-> E
```

实线表示单个微批的 V-Cut 前向，虚线标出反向起始方向。稳态在同一卡交错不同微批的前反向。32 层切 8 块，每块 4 层，每卡共 8 个不同层，全网仍是 **1× 权重**。首尾同卡还要加 embedding 和输出头。

**MindSpeed 的表采用另一种排程。** 记单块前向耗时为 $F$，完整反向为 $B$，其表中重叠段记为 $J$，则 $T_{\rm MS}=(P-1)(J+B-W_g)-F$。仍用上例数值并取 $F=1$ ms，得到 9.5 ms。两张表的冷却安排和计时项须成套使用，不能把该结果代入上一张表的总时间。MindSpeed 默认在冷却期关闭 dW 分离以降低峰值。

#### 适用场景与边界

实现前检查层数能否分成两段一组，微批能否填满预热，以及是否支持分离权重梯度。仓内 MindSpeed 方案要求 $P>1,L\ge2P,M\ge2P-1$，示例开启 `dw_detach`，并检查 CP、虚拟流水、custom FSDP 和 TP MC2 的互斥关系。通过配置检查后仍需以实际调度图确认各 rank 收发顺序。

上游要求层数被 $2P$ 整除且每组微批至少 $2P$，比前述本地筛选更严。PP4、7 个微批可通过本地下限，仍不符合文档。使用 8 个微批起测，排除 VPP、CP、异步 DDP、swap-attention、二维 TP 和 custom FSDP。MoE 另测 `--moe-fb-overlap`，在不均衡输入下检查最慢级。

`DualpipeVFeature.validate_args` 的代码下限同样为 $2P-1$，还检查 `--untie-embeddings-and-output-weights` 并拒绝 `--overlap-grad-reduce`。后续启动示例选择原本就不绑定词表的模型。用绑定词表的检查点做基准时，不能为了通过检查悄悄改变模型。

#### 框架中的使用方式

```bash
pipe_args=(--pipeline-model-parallel-size 4 --schedules-method dualpipev
           --untie-embeddings-and-output-weights)
# 对照组再开启冷却段分离
pipe_args+=(--dualpipev-dw-detach)
```

> **官方参考文档**：[DualPipeV 调度与气泡表](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/dualpipev.md) · [参数校验](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/features_manager/pipeline_parallel/dualpipev_feature.py) · [跨微批掩盖](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-fb-overlap.md)
