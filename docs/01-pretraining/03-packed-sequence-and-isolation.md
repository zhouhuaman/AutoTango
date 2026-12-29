# 1.3 长序列变长拼包与跨段零泄漏

承接 [1.2 重算、卸载、优化器与低精度](02-recompute-offload-and-precision.md)，本章聚焦变长拼包（THD/TND）下的跨文档注意力与短卷积状态零泄漏证明，以及由单卡显存预算反推多卡并行切分轴的方法。

## 7. 变长拼包与跨段隔离

### THD/TND 变长拼包

#### 解决什么问题

多篇短文档共用一条长序列时，普通因果掩码允许后篇读取前篇。

#### 原理与机制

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

#### 适用场景与边界

按题目要求将位置重置为 $t-c_{\delta(t)-1}$。若以当前位置预测下一项，屏蔽 $c_d-1$ 处的跨界目标。若框架内部再移位标签，要在移位后的预测坐标检查，避免多屏蔽一个 token。纯 RoPE 的相对位置性质不能代替标签隔离。

核宽 $K$ 的卷积只读取本段内的历史，越界项跳过。

$$
h_t=\sum_{\tau=0}^{\min(K-1,t-c_{\delta(t)-1})}
w_\tau\odot z_{t-\tau}.
$$

#### 框架中的使用方式

```python
from itertools import accumulate
lengths = [3, 2]
ends = list(accumulate(lengths))
cu_seqlens = [0, *ends]                   # THD
actual_seq_qlen = actual_seq_kvlen = ends  # 本例 TND
positions = [p for n in lengths for p in range(n)]
labels = [12, 13, -100, 22, -100]         # 输入 11 12 13 | 21 22
```

MindSpeed-LLM 预处理追加 `--append-eod`，训练加入 `--reset-attention-mask`。需要段内位置时设置 `--reset-position-ids`。若按 MindSpeed 的 CP causal 路径补齐，还要启用 `--variable-seq-lengths`。

> **官方参考文档**：[EOD 重置](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/eod-reset.md) · [变长注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/variable_length_flash_attention.md) · [EOD 预训练](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/pretrain/mcore/pretrain_eod.md)

### V4 压缩键分段

#### 解决什么问题

压缩后键流与查询行数不同，共用同一组偏移会把窗口移入相邻文档。

#### 原理与机制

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

#### 适用场景与边界

该配方无 CP 时按压缩比最小公倍数 128 对齐。真实长度 125 和 250 各在 EOS 后补 3 和 6 行，补位标签忽略。连续 CP 按 $128C$、HeadTail 按 $256C$ 对齐，$C=2$ 时分别为 256 与 512。上面的 3、2 行只用于普通变长接口。还要检查压缩块、局部窗口、MTP 目标和短卷积历史是否使用同一文档划分。

#### 框架中的使用方式

在 TorchTitan-NPU V4 的 `_flash_config` 中，无 CP 的该例可传 `per_doc_alignment=128`。启用 CP 时保留工厂按并行度生成的默认对齐。

> **官方参考文档**：[变长注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/variable_length_flash_attention.md) · [EOD 预训练](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/pretrain/mcore/pretrain_eod.md) · [V4 TND](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/deepseek_v4_tnd.md) · [压缩键与 CP](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/context_parallel.md) · [V4 训练工厂](https://gitcode.com/cann/torchtitan-npu/blob/master/torchtitan_npu_recipes/models/deepseek_v4.py)

### 跨段零泄漏探针

#### 解决什么问题

输出相同仍可能有跨段梯度。

#### 原理与机制

固定随机数和上游梯度，扰动文档 A，只对未改动的 B 施加上游梯度。检查 B 的输出、B 的输入梯度是否变化，并检查 $\partial L_B/\partial X_A$ 是否为零。不要拿共享参数的总梯度做这个判据，改变 A 本来就会改变参数梯度。另做一个故意合并边界的负例，确认探针能发现污染。

```mermaid
flowchart LR
    subgraph test["固定随机数和 B 的上游梯度"]
        A["原样 A 与 B 分段运行"]
        P["只扰动 A"]
    end
    A --> O["对比 B 输出与 B 输入梯度"]
    P --> O
    P --> G["仅从 B 反传，检查 A 输入梯度"]
    O -->|"均无变化"| Y["两项都要满足"]
    G -->|"应为零"| Y
    Y --> Z["合并段界应能检出污染"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class Z warn
```

#### 适用场景与边界

| T03 注意力探针 | 16 段 | 4 段 |
|---|---:|---:|
| 默认模式未改文档输出差 | 0 | 0 |
| 默认模式未改文档输入梯度差 | 0.0009765625 | 0.015625 |
| 默认模式跨段梯度最大值 | 0 | 0 |
| 合并边界后跨段梯度最大值 | 2.28125 | 1.140625 |
| 确定性模式 36 层输出差与输入梯度差 | 0 | 0 |

[真机记录](../06-benchmarks/02-pretraining-t01-t06.md)把默认吞吐与确定性验证分开。重复反向有舍入差并不能单独证明跨段泄漏，有限测试通过也不能证明任意输入都隔离。

#### 框架中的使用方式

MindSpeed-LLM 对同一批样本加 `--npu-deterministic` 复测，并保留合并边界的负例。

> **官方参考文档**：[EOD 数据预处理](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/preprocess-eod-data.md) · [确定性计算](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/npu_deterministic.md) · [数值对齐](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/developer_guides/numerical_alignment.md)

## 8. 从显存预算选择切分轴

回到开头的 4B 模型。按 60 GiB 预算扣除 59.94 GiB 的满额状态，仅剩约 0.06 GiB。即使把词表投影切得很细，反向仍要保留各层入口。应先降低常驻量，再按实测峰值选择分块和重算粒度。若只有末端投影冲高，则先试分块 CE，避免重放整层前向。

[下一章](04-dp-fsdp2-and-tp-mc2.md)把这些张量分给不同 rank，并算出为此新增的通信量。
