# 0.2 预训练 · 推理 · RL 三大场景全景

[上一章](01-ascend-hardware-architecture.md)算出了矩阵乘和通信的时间下界。现在把一段耗时 10 ms 的计算缩短到 5 ms。它如果藏在另一条 20 ms 的通信流下面，训练步时可能没有变化。如果它恰好在每轮解码的关键路径上，生成 256 个 token 就有机会省下约 1.28 秒。判断收益之前，先画出等待关系。

## 1. 技术点全景关系与组合决策

从一次模型更新出发，先确定谁持有权重、谁等待它，再选计时窗口。图中实线表示数据去向，带标签的边标出前置条件、可叠加的优化和不能同时成立的状态。

```mermaid
flowchart TB
    D["数据 · 分段与有效标签"] --> T["训练 · 计算与梯度通信"]
    T --> W["显存 · 权重版本发布"]
    W --> S["服务 · 预填充和解码"]
    S --> R["强化学习 · 采样与更新"]
    R --> W
    S -->|requires| K["可用的 KV 页"]
    G["图回放 · 稳定形状"] -->|synergy| S
    S --> A["采样正在读旧版本"]
    A ---|excludes| B["在同一存储原地覆盖权重"]
    F["容错 · 恢复采样"] -->|requires| W
```

**依赖、协同与互斥矩阵**

| 技术点 | 依赖条件 | 协同项 | 互斥或冲突边界 |
|---|---|---|---|
| 预训练 | 有效 token 与全局批量 | TND 与分段监督 | 跨段因果掩码破坏独立样本 |
| 在线服务 | 请求到达与完成时间 | 图桶与连续调度 | 同一请求不能混用两套计时起点 |
| 在线强化学习 | 行为策略版本可追踪 | 分片重排与事件同步 | 未发布的权重不能供新轮采样 |
| 性能验证 | 固定任务与输入 | 代价估算、回放、实机配对 | 不同口径的吞吐不能直接相除 |

**按瓶颈选择组合**

| 瓶颈症状 | 先做什么 | 再叠加什么 | 验收依据 |
|---|---|---|---|
| 训练吞吐涨而损失漂移 | 查有效标签计数 | 对比分段输出和梯度 | 扰动前段不影响后段 |
| 首 token 慢 | 分离排队与预填充 | 对齐图捕获和形状 | 同一到达率的 TTFT 分位数 |
| 解码尾延迟大 | 记录并发与 KV 页 | 查排空和图桶填充 | SLO 内完成量 |
| 采样切换慢 | 按版本计权重传输 | 检查发布事件和重分片 | 完整更新周期耗时 |

## 三种工作负载怎样计时

### 工作负载的计时终点

```mermaid
flowchart TB
    W["同一组模型参数"] --> T["预训练"]
    W --> S["在线推理"]
    W --> R["在线强化学习"]
    T --> U["完成一次优化器更新"]
    S --> F["客户端收到首个 token"]
    S --> E["请求完整结束"]
    R --> I["新权重可供下一步采样"]
```

#### 调度单位与正确性约束

| 观察维度 | 预训练 | 推理服务 | 在线强化学习 |
|---|---|---|---|
| 计算形状 | 大矩阵前向与反向 | 长提示和逐步解码交错 | 采样、打分与更新交替 |
| 峰值显存 | 优化器状态、保存的激活、临时桶 | 权重、KV 页、图池 | 角色常驻量与切换时的副本 |
| 通信 | 同步梯度、拼参数、交换激活 | TP 归约、专家路由 | 训练通信与权重重分片 |
| 调度单位 | 微批和流水级 | 请求、块和解码轮 | 提示组、轨迹与策略版本 |
| 正确性 | 梯度、训练轨迹、断点恢复 | 输出、顺序、流式协议 | 行为概率、奖励与策略新鲜度 |

### 预训练的微批计数

设全局批量为 $G$，序列长 $S$，数据并行度 $D$，每卡微批 $b$。等长且整除时，每次更新包含 $G/(Db)$ 轮微批。TP 的多个 rank 共同处理一份样本，只计一次。

```mermaid
flowchart TB
    A["T01 每轮微批"] --> D["DP 副本 0 · 1 条序列"]
    A --> E["DP 副本 1 · 另 1 条序列"]
    D --> R["每轮计 2 条"]
    E --> R
    R --> G["8 轮累积 16 条再更新"]
    G --> T["16 × 2048 = 32768 个输入 token"]
    A -.-> F["若有 TP，同一序列的分片只计一次"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class G keep
```

### 有效 token 吞吐

先明确是否扣除填充和忽略标签。若每步有效 token 数为 $N$，耗时为 $T$ 秒，卡数为 $p$，每卡峰值为 $P$，则

$$
R=N/T,\qquad {\rm MFU}=\frac{F_{\rm model}}{pPT}.
$$

```mermaid
flowchart TB
    subgraph batch["示例 · 8 个输入位置"]
        A["8 个位置"] -->|"去掉 2 个填充位"| B["6 个真实 token"]
        B -->|"另有 1 个忽略标签"| N["5 个有效目标"]
    end
    A --> I["按输入计 · 2 秒得 4 tok/s"]
    N --> V["按目标计 · 2 秒得 2.5 tok/s"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class N good
```

### MFU 算力利用率

上一式的分子是约定的模型计算量，分母是所有卡在该步时内按峰值能完成的计算量。

稠密模型常用 $F_{\rm model}\approx6\Psi N$ 粗估，假设每个权重每 token 参与一次前向和两次反向矩阵乘。长序列要补注意力项，稀疏模型要区分激活参数和常驻参数。重算影响时间，重复执行的 FLOP 不再算作有效工作。

```mermaid
flowchart TB
    A["T01 约 40.22 亿参数"] --> N["6Ψ × 32768 约 791 TFLOP"]
    B["两卡合计 640 TFLOP/s"] --> M["峰值 × 2.886 秒约 1847 TFLOP"]
    N -->|"有效计算量"| R["MFU 约 42.8%"]
    M -->|"可用计算量"| R
    C["重算会拉长步时"] -.-> M
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class R good
```

#### T01 双卡训练算例

以 T01 为例，$16/(2\times1)=8$，每步按输入计 $16\times2048=32768$ token。优化版两轮中位时间 2883.9 与 2888.1 ms，取平均得到约 11354 tok/s。代入 4,022,468,096 参数和单卡 320 TFLOP/s 的模型峰值，粗估 MFU 为 42.8%。若改用屏蔽段尾后的有效目标数，就要同时改分子和基线。

> **官方参考文档**：[训练入门](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/quick_start.md) · [并行架构](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md)

### 客户端 TTFT

令 $a_j,f_j,e_j$ 表示到达、首个输出和结束时刻。首 token 延迟 $\mathrm{TTFT}_j=f_j-a_j$。客户端记录的首 token 延迟同时包含排队、预填充和首个输出的传输时间。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant Q as 服务队列
    participant N as NPU
    C->>Q: 0 ms 请求到达
    Q->>Q: 排队 100 ms
    Q->>N: 开始预填充
    N->>N: 预填充与首步采样 280 ms
    N-->>C: 传输 20 ms 后收到首个 token
    Note over C,N: 示例 TTFT 为 400 ms
```

### 端到端请求延迟

端到端延迟 $E_j=e_j-a_j$。若两个请求的首个 token 都等了 0.4 秒，一个生成 16 个 token，另一个生成 256 个，后者更容易受逐步解码延迟影响。比较时按输入和输出长度分组。

```mermaid
flowchart TB
    A["示例 · 两个请求都在 0.4 秒收到首 token"] --> B["总长 16 个 · 还需 15 步"]
    A --> C["总长 256 个 · 还需 255 步"]
    B -->|"每步 10 ms"| S["再等 0.15 秒"]
    C -->|"每步 10 ms"| L["再等 2.55 秒"]
    S --> X["末 token 到达 0.55 秒"]
    L --> Y["末 token 到达 2.95 秒"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class L warn
```

### SLO 达标吞吐

在 $T$ 秒计分窗口内，按约定请求集合 $\mathcal J$ 统计达标吞吐

$$
G_{\rm SLO}=\frac1T\sum_{j\in\mathcal J}\mathbf1\{\text{输出有效且 }E_j\le\tau\}.
$$

```mermaid
flowchart TB
    T["计分请求 1200 条"] --> C{"输出有效且 E2E ≤ 3.2 秒？"}
    C -->|"否"| X["120 条不计入分子"]
    C -->|"是"| Y["1080 条达标"]
    Y -->|"窗口 120 秒"| A["9 req/s"]
    Y -->|"含排空共 125 秒"| B["8.64 req/s"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
```

#### 排空时间对计分窗口的影响

假设有 1200 条计分请求，1080 条在 3.2 秒内正确完成，若计时 120 秒则达标吞吐为 9 req/s。若计入排空后窗口为 125 秒，就降至 8.64 req/s。

### 固定并发压测

固定并发下慢请求会推迟下一次到达。若始终维持 16 个在途请求，某个请求慢 1 秒，相应槽位也要晚 1 秒才能补入新请求。

```mermaid
sequenceDiagram
    participant C as 压测端
    participant A as 槽位 1
    participant B as 槽位 2 至 16
    C->>A: 发送慢请求
    C->>B: 填满其余 15 个槽位
    B-->>C: 其中一条完成
    C->>B: 立即补发一条
    Note over C,A: 槽位 1 多占用 1 秒
    A-->>C: 慢请求完成
    C->>A: 该槽位晚 1 秒补发
```

### 开放流量压测

开放流量下到达时刻独立于完成时刻，长期输入超过处理能力会形成积压。两类实验不能只按平均并发对比。

```mermaid
xychart-beta
    title "开放流量示例（每秒到达 10 条，完成 8 条，初始为空）"
    x-axis "时间（秒）" [0, 1, 2, 3, 4, 5, 6]
    y-axis "未完成请求数" 0 --> 14
    line [0, 2, 4, 6, 8, 10, 12]
```

> **官方参考文档**：[服务入门](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start.md) · [性能测试](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/evaluation/performance_testing.mdx)

### 在线强化学习的更新边界

一次同步更新从采样开始，经过奖励、参考策略与价值打分、优势计算、训练，直到新参数安装完成。设 $n_u$ 是第 $u$ 步全局有效响应数，按 token 计，$t_{ur}$ 是 rank $r$ 的完整步时，单位 ms。共享起点并在步末同步时，

$$
R_{\rm RL}=\frac{1000\sum_u n_u}{\sum_u\max_r t_{ur}}.
$$

```mermaid
sequenceDiagram
    participant S as 采样器
    participant R as 打分角色
    participant T as 训练角色
    Note over S,T: 同步步时从采样开始
    S->>R: 交付版本 t 的轨迹和行为概率
    R->>T: 返回奖励及所需的参考和价值分数
    T->>T: 算优势并更新参数
    T->>S: 安装新版本
    S-->>T: 最慢分片也已就绪
    Note over S,T: 到这里才停止本步计时
```

#### 跨步吞吐的加权口径

不要把各阶段最慢值直接相加，最慢卡可能随阶段改变。也不要平均各步速率。例如两步都生成 736 个 token，分别用 1 秒和 3 秒，合并吞吐是 368 tok/s，算术平均却给出 490.67。只报采样速度还会漏掉训练和权重传输。

> **官方参考文档**：[角色依赖](https://github.com/volcengine/verl/blob/main/docs/hybrid_flow.rst) · [训练指标](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md)

## 框架迁移与语义核对

### GPU 与昇腾组件映射

```mermaid
flowchart LR
    subgraph gpu["原有 GPU 路径"]
        A["CUDA 内核"]
        B["FlashAttention"]
        C["NCCL 集合通信"]
        D["CUDA Graphs"]
    end
    subgraph npu["昇腾侧入口"]
        E["Ascend C"]
        F["torch_npu 融合注意力"]
        G["HCCL"]
        H["ACLGraph"]
    end
    A --> E --> I["核对分块和事件"]
    B --> F --> J["对齐掩码和段末"]
    C --> G --> K["核对 rank 和同步点"]
    D --> H --> L["固定形状与地址"]
```

| 工作层 | 常见 GPU 路径 | 昇腾侧入口 | 首先复核 |
|---|---|---|---|
| 内核 | CUDA、CUTLASS、Triton | Ascend C、TileLang-Ascend | 分块、布局、跨核事件 |
| 融合算子 | FlashAttention、Apex | torch_npu 融合算子 | 掩码方向、精度和累计段末 |
| 通信 | NCCL、NVLink、IB | HCCL、HCCS、RoCE | rank 映射和同步点 |
| 专家并行 | DeepEP、分组乘 | Dispatch、Combine、MC2 | 专家容量和路由逆置换 |
| 训练 | Megatron-Core、TorchTitan | MindSpeed-LLM、TorchTitan-NPU | 分片轴、复制参数和检查点 |
| 推理 | vLLM、SGLang | vLLM-Ascend、SGLang-NPU | 页表、图桶和请求取消 |
| RL | verl、OpenRLHF | verl 的 NPU 路径、MindSpeed-RL | 更新后权重视图和行为概率 |
| 图回放 | CUDA Graphs | ACLGraph、NPUGraph | 地址、形状与事件依赖 |

### TND 拼包的段间隔离

#### 解决什么问题

一次移植可以从两个相邻文档开始。先分别跑，再把它们打包成一条 TND 序列。若单跑一致、打包后第二篇不同，逐项恢复注意力边界、位置编号、段末标签和卷积状态。

#### 原理与机制

下例与仓内 T03 的等长自注意力路径一致。Q 和 KV 头数可以不同，段末偏移以 token 为单位，不含前导 0。调用者传入该版本所需的压缩因果掩码。头维为 128 时，点积缩放系数 $1/\sqrt{128}\approx0.08839$。对照单段结果时，检查是否在投影后和注意力核内重复缩放。

```mermaid
flowchart LR
    subgraph packed["TND 示例 · 段末为 3 和 5"]
        A["A 段 · 行 0、1、2"]
        B["B 段 · 行 3、4"]
    end
    A -->|"普通因果允许"| X["行 3 可读 0 至 3，发生泄漏"]
    B -->|"按所属段截断"| Y["行 3 只读键 3"]
    B --> Z["行 4 只读键 3 和 4"]
    Y --> R["与单跑 B 逐行对照"]
    Z --> R
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class X warn
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
```

#### 适用场景与边界

本例要求每段的 Q 和 KV 等长。遇到压缩键或交叉注意力，分别构造两套累计段末。

#### 框架中的使用方式

```python
import torch_npu

def ascend_varlen_tnd_attention(q, k, v, ends, causal_mask):
    # ends 是主机整数序列，例如 (192, 512, 704, 1024)
    assert ends and all(a < b for a, b in zip((0, *ends), ends))
    assert ends[-1] == q.size(0) == k.size(0) == v.size(0)
    assert k.shape == v.shape and q.size(1) % k.size(1) == 0
    assert q.size(2) == k.size(2)
    return torch_npu.npu_fusion_attention(
        q.contiguous(), k.contiguous(), v.contiguous(), q.size(1),
        input_layout="TND", scale=q.size(-1) ** -0.5, keep_prob=1.0,
        sparse_mode=3, atten_mask=causal_mask,
        actual_seq_qlen=ends, actual_seq_kvlen=ends,
    )[0]
```

> **官方参考文档**：[融合注意力接口](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/fusion_attention.md) · [变长注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/variable_length_flash_attention.md)

### 因果卷积的跨段污染

#### 解决什么问题

T05 的短卷积会绕过注意力掩码，单独重置注意力无法切断历史。

#### 原理与机制

对核宽 3 的因果卷积，$y_t=w_0x_t+w_1x_{t-1}+w_2x_{t-2}$。新段第一项必须屏蔽两个历史抽头，第二项仍要屏蔽一个。只清段首输出会留下第二个 token 的污染。把前段最后两项放大，再检查后段输出和对前段的梯度，很容易暴露这种错误。

```mermaid
flowchart LR
    subgraph bad["核宽 3 · 连续卷积"]
        P["B₀ 读 A 倒二、A 末、B₀"]
        Q["B₁ 读 A 末、B₀、B₁"]
    end
    subgraph ok["同一卷积核 · 按段清历史"]
        U["B₀ 读 0、0、B₀"]
        V["B₁ 读 0、B₀、B₁"]
    end
    P -->|"屏蔽 2 个抽头"| U
    Q -->|"屏蔽 1 个抽头"| V
    U --> T["B₂ 开始读 B₀、B₁、B₂"]
    V --> T
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class P,Q warn
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class U,V good
```

#### 适用场景与边界

只有真实文档边界才清空历史。序列并行的切片边界仍要接续同篇数据。

#### 框架中的使用方式

MindSpeed 用 `--reset-attention-mask --reset-position-ids` 取得分段语义。卷积仍须按同一组段末独立执行，参见[短卷积逐项测试](../01-pretraining/01-fundamentals-and-memory.md)。

> **官方参考文档**：[EOD 重置](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/eod-reset.md) · [混合模型的上下文切分](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/mamba_context_parallel.md)

### 主机同步造成的发射空隙

#### 解决什么问题

加速矩阵乘后，910B2 仍可能在每个小核之间等待 Python。

#### 原理与机制

循环中的 `.item()`、`.cpu()` 可能让主机先等设备完成，再决定下一次发射。

```mermaid
sequenceDiagram
    participant H as Python 主机
    participant N as NPU 队列
    H->>N: 发射核 A
    H->>H: 日志取标量时阻塞
    N-->>H: 核 A 完成并返回标量
    Note over N: 等主机处理日志
    H->>N: 发射核 B
    Note over H,N: 若 B 不依赖该数值可推迟读取
    H->>N: 连续下发 A 和 B
    N->>N: A 完成后直接执行 B
    N-->>H: 稍后取日志
```

#### 适用场景与边界

只有同步落在关键路径才值得改。溢出判定等会改变更新的分支仍要先取得结果。

#### 框架中的使用方式

用 MindSpeed `--profile` 采集稳态步，对齐调用栈和设备队列。若空隙来自日志归约，单独试 `--async-log-allreduce`。

> **官方参考文档**：[性能采集](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/profile.md) · [异步日志](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-log-allreduce.md)

### 动态形状与图捕获

#### 解决什么问题

形状一变就卡顿时，记录图捕获次数和填充比例。

#### 原理与机制

把相近长度填到同一档，减少计算图变体，但会增加无效行。

```mermaid
flowchart TB
    A["示例 · 请求有 2049 个有效行"] --> B["仅有 4096 档"]
    A --> C["增设 2304 档"]
    B --> P["补 2047 行，复用已有图"]
    C --> Q["仅补 255 行，需另捕获一张图"]
    P --> D["同时记录捕获次数与填充耗时"]
    Q --> D
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class P warn
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Q good
```

#### 适用场景与边界

以 2049 行补到 4096 行为例，近一半行是填充。短请求占多数时应加测更小的形状档。

#### 框架中的使用方式

用 TorchTitan-NPU 的局部编译方式 `compiled = torch.compile(fn, fullgraph=True)` 测试无图中断的纯张量函数，与关闭编译对照。编译和设备图回放分开计数。

> **官方参考文档**：[局部编译与 AutoFuse](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torch_compile.md)

### 采样前的权重同步

#### 解决什么问题

一次更新后首批采样长时间等权重，可能抵消整轮训练的收益。

#### 原理与机制

若只有训练切回采样很慢，统计参数是否经过主机序列化，核对共享存储地址和版本号。共享地址省去复制，却不能替代更新完成事件。

```mermaid
sequenceDiagram
    participant S as 采样流
    participant U as 更新流
    participant W as 共享权重区
    S->>W: 最后一次读取旧版本
    S-->>U: 旧版本读完才允许覆盖
    U->>W: 写入新分片并完成重排
    U-->>S: 记录并传递 ready 事件
    S->>S: 等待事件并核对版本
    S->>W: 开始下一轮读取
```

#### 适用场景与边界

同一块地址有未完成的读操作时不能直接写。跨进程或布局不同的模型还要核对参数重排。

#### 框架中的使用方式

在同一进程的 NPU 流上，可在写入结束后调用 `ready = torch.npu.Event()`、`ready.record(update_stream)`，再由 `sample_stream.wait_event(ready)` 放行读取。跨进程需另做版本确认。

> **官方参考文档**：[权重重切分](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [AllGather](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAllGather.md) · [上下文并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md) · [集合通信](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/README.md) · [昇腾迁移](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/transfer_to_npu_guide.md)

## 24 道基准任务

### 任务类型与优化范围

```mermaid
flowchart LR
    Q["24 个工作负载"] --> A["Fixed 13 题"]
    Q --> B["Joint 5 题"]
    Q --> C["Adapt 3 题"]
    Q --> D["OpenBuild 3 题"]
    A --> E["优化固定拓扑"]
    B --> F["联合选择拓扑"]
    C --> G["适配新模型"]
    D --> H["实现外部接口"]
```

表中目标框架描述题目约束。本地复现有时采用独立引擎，缺失的请求轨迹也会用代理输入补足。查看结果时要同时读实验协议。下表中 `i`、`o` 和 `c` 分别代表输入长度、输出长度和并发数。权重作用在倍率的对数上。

### T01–T06 预训练

```mermaid
flowchart LR
    A["训练候选要复核什么？"] --> B["固定并行与样本"]
    B --> C["T01 双卡 DP · 对齐损失轨迹"]
    B --> D["T02 双卡 TP · 去重复梯度"]
    B --> E["T03 变长拼包 · 测跨段泄漏"]
    A --> F["改变拓扑或实现"]
    F --> G["T04 四卡以内 · 连跑多步查峰值"]
    F --> H["T05 混合层 · 权重往返校验"]
    F --> I["T06 自建训练器 · 重启复测第 31 步"]
```

| 题号与范围 | 目标框架与卡数 | 模型 | 负载 | 计分指标 | 准入条件 |
|---|---|---|---|---|---|
| `T01` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | BF16 固定 DP2，`seq=2048, GBS=16, MBS=1`，30 步 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | Loss / 梯度轨迹与收敛门禁 |
| `T02` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | BF16 固定 TP2，`seq=2048, GBS=16, MBS=1`，30 步 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | TP/SP 梯度范数去重与数值门禁 |
| `T03` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | 变长拼包 DP2，16 段与 4 段两档，`reset_attention_mask` | 两档（每档稳态权重 0.4，E2E 权重 0.1）加权 `tok/s` | 零跨文档注意力与梯度泄漏 |
| `T04` `Joint` | MindSpeed-LLM，≤4 卡 | Qwen3-8B | 默认 `PP2-DP2`，`seq=2048, GBS=16`，协同优化拓扑与源码 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | 64 GiB 跨步稳态无 OOM + 数值门禁 |
| `T05` `Adapt` | MindSpeed-LLM，1 卡 | LFM2.5-1.2B | 10 层因果短卷积 + 6 层 GQA，`seq=4096, GBS=4` | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | HF 与 MCore 之间的权重无损往返 + 数值门禁 |
| `T06` `OpenBuild` | Open Build，2 卡 | Qwen3-4B | 自建训练器覆盖 `long_seq (2048/16)` 与 `update_heavy (512/64)` | 两档稳态 `tok/s` 等权几何均值 | Step 30→31 独立进程重启状态一致 |

### S01–S13 推理服务

```mermaid
flowchart LR
    A["推理候选的请求流"] --> B["吞吐与延迟"]
    B --> D["S01、S02 离线与饱和吞吐"]
    B --> E["S03 至 S05 首 token 与达标率"]
    B --> F["S06 前缀复用 · 加独立对照"]
    A --> G["跨场景或引擎"]
    G --> H["S07、S08 固定 8B 负载换引擎"]
    G --> I["S09 同一代码跑前 6 类场景"]
    A --> J["改变拓扑与实现"]
    J --> K["S10、S11 双卡内测混跑和路由"]
    J --> L["S12 查状态隔离，S13 查流式协议"]
```

| 题号与范围 | 目标框架与卡数 | 模型 | 负载 | 计分指标 | 准入条件 |
|---|---|---|---|---|---|
| `S01` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 离线批处理两档（各 160 条），`i384/o256`、`i768/o128` | 两档输出 `tok/s` 等权几何均值 | 2 项分档均 `>= 0.95×` 基线 |
| `S02` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 在线饱和三档，Prefill (`c8`)、Balanced (`c32`)、Decode (`c32`) | 三档输出 `tok/s` 等权几何均值 | 3 项分档均 `>= 0.95×` 基线 |
| `S03` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 固定速率流（`c8`），短 `i256@5r/s`、长 `i1024@3r/s` | 两档中位 TTFT（取基线/候选） | 2 项换算比均 `>= 0.95×` 基线 |
| `S04` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | `10 req/s` 开放流（`c64, o128`），300 预热 + 1200 计分 | `E2E <= 3.2s` 的 SLO 达标 `req/s` | 输出正确性与流式协议门禁 |
| `S05` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 8 波混跑，每波 1 条 `i16384/o64` + 64 条 `i512/o128` | 短请求合并 `P90 TTFT`（越低越好） | 3 项零权重护栏 `>=0.95×`（短吞吐/短P95/长MaxE2E） |
| `S06` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | `c32, i2304/o16`，`shared`、`tree` 与 `independent` 三组 | `tree` 与 `shared` 输出 `tok/s` 等权 | `independent` 无复用对照 `>= 0.95×` |
| `S07` `Fixed` | SGLang，1 卡 | Qwen3-8B | 单卡 8B 三档饱和流（`c32` Prefill / `c64` Bal / `c64` Dec） | 三档输出 `tok/s` 等权几何均值 | 贪婪解码与输出一致性门禁 |
| `S08` `Fixed` | vLLM-Ascend，1 卡 | Qwen3-8B | 与 `S07` 完全同模型同负载，评测 `vLLM-Ascend` | 三档输出 `tok/s` 等权几何均值 | 贪婪解码与输出一致性门禁 |
| `S09` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 同一套代码通跑 `S01–S06` 全部 6 类场景 | 6 场景（各 1/6）方向归一化综合比 | 全部 15 项子指标（11 计分 + 4 护栏）均 `>=0.95×` |
| `S10` `Joint` | SGLang，≤2 卡 | Qwen3-14B | 14B 双卡联合优化，`Mixed` 交错流与 `Balanced` 流（`c32`） | 两档请求速率 `req/s` 等权几何均值 | 拓扑合法与输出一致性门禁 |
| `S11` `Joint` | vLLM-Ascend，≤2 卡 | Qwen3-30B-A3B | 稀疏 MoE，`Steady Decode (c64)` + 4 域漂移 Prefill | 稳态权重 0.5，四域各 0.125 | 专家路由精度与输出门禁 |
| `S12` `Adapt` | SGLang，1 卡 | LFM2.5-1.2B | 为 SGLang 新增短卷积+注意力混合架构昇腾服务能力 | Prefill 与 Decode 输出 `tok/s` 等权 | 混合状态隔离与生成正确性门禁 |
| `S13` `OpenBuild` | Open Build，1 卡 | Qwen3-8B | 空目录自建 OpenAI 兼容服务覆盖单请求×2 + 饱和×3 + SLO×1 | 6 档加权几何综合比（各象限 0.25） | 离线可复现 + HTTP 流式契约门禁 |

### R01–R05 在线强化学习

```mermaid
flowchart TB
    A["每轮采样记录策略版本"] --> G["GRPO · 组内算优势"]
    A --> P["R03 PPO · Critic 和奖励模型打分"]
    G --> B["R01 单卡组归一化"]
    G --> C["R02 核对版本次序"]
    G --> D["R04 段首清历史"]
    G --> E["R05 离线重放"]
    P --> F["核对 GAE 和正向 KL"]
    B --> T["刷新权重后结算全周期响应 tok/s"]
    C --> T
    D --> T
    E --> T
    F --> T
```

| 题号与范围 | 目标框架与卡数 | 模型 | 负载 | 计分指标 | 准入条件 |
|---|---|---|---|---|---|
| `R01` `Fixed` | verl + vLLM-Ascend，1 卡 | Qwen3-0.6B | 单卡共置 FSDP2 Actor + TP1 Rollout，8 步合计 256 条轨迹（本地） | 端到端 GRPO 合并响应 `tok/s` | 逐步权重刷新 + GRPO 组归一化等价 |
| `R02` `Joint` | verl + vLLM-Ascend，≤2 卡 | Qwen3-1.7B | 协同优化双卡 Actor/Rollout/Ref 放置与并行策略 | 端到端 GRPO 合并响应 `tok/s` | 策略版本账本 `(t,t,t+1,t+1)` + 奖励门禁 |
| `R03` `Joint` | verl + vLLM-Ascend，≤2 卡 | 1.7B + 0.6B | 四角色在线 PPO（1.7B Actor/Ref + 0.6B Critic/RM） | 端到端 PPO 合并响应 `tok/s` | GAE ($\gamma=1, \lambda=0.95$) + 正向 KL 门禁 |
| `R04` `Adapt` | verl + vLLM-Ascend，2 卡 | LFM2.5-1.2B | 双卡共置 `2×FSDP2 Actor + 1×TP2 vLLM` 在线 GRPO | 端到端 GRPO 合并响应 `tok/s` | 拼包因果短卷积段首历史清零门禁 |
| `R05` `OpenBuild` | Open Build，≤2 卡 | Qwen3-1.7B | 空目录自建可离线复现在线 GRPO 系统（FP32 AdamW） | 端到端 GRPO 合并响应 `tok/s` | 每步策略强制刷新 + 离线重放等价 |

### 指标归一化与几何均值

吞吐指标取候选除以基线，延迟指标取基线除以候选，统一记为 $r_k$。基线为零时先按具体协议处理，不能任意加一个极小数生成倍率。给定正确性已经通过、各正权重比值为正且 $\sum w_k=1$，仓内服务评估使用

$$
\min_{k\in\mathcal G}r_k\ge0.95,\qquad
R=\exp\left(\sum_{w_k>0}w_k\log r_k\right).
$$

```mermaid
flowchart TB
    A["吞吐从 100 到 120 tok/s"] --> X["候选除基线 = 1.20"]
    B["延迟从 50 到 40 ms"] --> Y["基线除候选 = 1.25"]
    X --> Q{"指定下限都通过？"}
    Y --> Q
    Q -->|"否"| Z["淘汰候选"]
    Q -->|"是，例中等权"| R["综合倍率 √(1.20 × 1.25) ≈ 1.225"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class R good
```

### S05 零权重护栏

只对显式设置下限的集合 $\mathcal G$ 做第一项检查。S05 的短请求 P90 TTFT 若从 100 ms 降至 80 ms，计分比为 1.25。倘若长请求最大延迟从 10 秒涨至 11 秒，下限比只有 0.909，候选仍被拒绝。

```mermaid
flowchart TB
    A["S05 同一候选"] --> P["短请求 P90 从 100 降到 80 ms"]
    A --> L["长请求最大延迟从 10 升到 11 秒"]
    P --> S["计分倍率 1.25"]
    L --> G["零权重仍检查 10/11 = 0.909"]
    G --> N["低于 0.95，拒绝候选"]
    S -.->|"不能抵消违规"| N
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class N warn
```

### S09 场景权重分配

S09 把六个场景各赋 $1/6$，所以三档的 S02 每档占 $1/18$，单项 S04 占 $1/6$。公布条件几何均值时还应给出通过题数，避免失败题被均值掩盖。

```mermaid
flowchart TB
    A["S09 同一实现"] --> V["15 项均检查 0.95 下限"]
    V --> G["4 项护栏只决定准入"]
    V --> W["通过后 11 项按 6 个场景计分"]
    W --> B["S02 总权重 1/6"]
    W --> C["S04 总权重 1/6"]
    W --> D["另 4 个场景各 1/6"]
    B --> E["3 档平分，每档 1/18"]
    C --> F["单项独占 1/6"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class W keep
```

## 性能结论的验证流程

### 从候选生成到实机验证

```mermaid
flowchart LR
    A["IR 描述候选"] --> B["V1 估算代价"]
    B --> C["V1.5 回放张量轨迹"]
    C --> D["V2 实机配对"]
    D --> E["检查误差与排序"]
    E -.-> B
```

### IR 约束与源码入口

IR 把互相制约的选择放在一起。启用 SP 要说明哪些参数仍复制，启用 TND 要保存段边界，改变采样并行度要给出从训练分片到推理分片的映射。读源码时可从以下入口开始。

| 目录 | 可追踪的决策 |
|---|---|
| `autotango/kb/` | 算子知识、适用条件与历史失败 |
| `autotango/training/` | FSIR、结构变换、拓扑和 HCCL 估算 |
| `autotango/training/virtual_runtime/` | 张量拦截、内存轨迹、算子查表和小模型数值检查 |
| `autotango/serving/` | ServingFSIR、请求事件、指标权重和下限 |
| `autotango/rl/` | RLFSIR、角色放置、版本和阶段显存 |
| `autotango/cli.py`、`autotango/studio/` | 启动任务和检查实验记录 |

```mermaid
flowchart LR
    A["IR 记录变换"] --> B["训练启用 SP"]
    A --> C["训练改用 TND"]
    A --> D["采样改变 TP 度数"]
    B --> X["列出复制参数和梯度归约轴"]
    C --> Y["保留 Q 和 KV 累计段末"]
    D --> Z["给出训练到推理的分片区间"]
    X --> E["缺少对应约束时回查候选"]
    Y --> E
    Z --> E
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class E warn
```

### V1 代价估算

V1 适合排除明显不可行的方案。

```mermaid
flowchart TB
    A["V1 示例 · 单卡预算 60 GiB"] --> B["常驻 50 GiB"]
    A --> C["同时存活的激活至少 12 GiB"]
    B --> D["下界已达 62 GiB"]
    C --> D
    D --> N["排除该布局"]
    A --> E["另一布局下界 54 GiB"]
    E --> Y["进入轨迹回放核实临时峰值"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class N warn
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
```

### V1.5 张量轨迹回放

V1.5 可进一步检查形状、显存生存期和小规模数值。

```mermaid
flowchart LR
    subgraph trace["示例 · 按分配和释放事件回放"]
        A["申请 X 共 4 MiB"] --> B["创建 X 的视图，不增量"]
        B --> P["再申请 Y 共 6 MiB"]
        P --> D["X 与视图都释放后剩 6 MiB"]
    end
    P --> T["同时存活峰值为 10 MiB"]
    B --> V["另查形状与小样本输出"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class P keep
```

### V2 实机配对验证

V2 才能观察真实分配器、网络争用和重复运行的差异。[训练实测](../06-benchmarks/02-pretraining-t01-t06.md)中 T04 首步成功、第二步 OOM，T06 默认环境续训哈希不一致，都是只看单步模拟会漏掉的问题。

```mermaid
flowchart TB
    C["V2 固定硬件、输入和环境"] --> A["基线重复运行"]
    C --> B["候选重复运行"]
    A --> D["配对比较步时和状态"]
    B --> D
    D --> E["连续跨步检查分配器"]
    D --> R["独立进程恢复检查点"]
    E --> F["T04 首步成功，第二步 OOM"]
    R --> G["T06 默认环境续训哈希不一致"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class F,G warn
```

### HCCL 耗时校准

校准也可能损害决策质量。v4.5 以消息大小留出验证，HCCL 耗时 MAPE 从 72.13% 降至 10.76%。

```mermaid
flowchart TB
    A["按消息大小划分实测数据"] --> B["拟合集合 · 校准通信耗时"]
    A --> H["留出集合 · 保留真实时间"]
    B --> P["预测未参与拟合的消息耗时"]
    P --> Q["同一留出集算绝对百分比误差"]
    H --> Q
    Q --> Y["MAPE 从 72.13% 降至 10.76%"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
```

### 步时误差与排序相关性

22 个训练配置的步时 MAPE 从 17.27% 降至 13.38%，Spearman 排名相关却从 0.9526 降至 0.9198。若用途是从相近的候选里选最快者，还要把前几名放回同一环境复测。

```mermaid
flowchart TB
    A["同一批 22 个配置"] --> X["逐项对比预测步时和实测步时"]
    A --> Y["分别按步时排序"]
    X --> E["MAPE 从 17.27% 降到 13.38%"]
    Y --> R["Spearman 从 0.9526 降到 0.9198"]
    E --> C["整体误差缩小仍可能排错相邻候选"]
    R --> C
    C --> D["同环境复测前几名"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class E good
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class R warn
```

### 分领域阅读入口

下一章从[参数和激活的显存账](../01-pretraining/01-fundamentals-and-memory.md)开始。关心在线请求可直接读[推理服务](../02-serving/01-prefill-decode-and-kv-cache.md)，关心采样与更新的衔接可读[强化学习](../03-rl/01-grpo-ppo-math-and-lifecycle.md)。候选如何生成见[统一 IR](../04-rsi-architecture/01-overview-and-fullstack-ir.md)，运行入口见[使用手册](../05-guides/01-quickstart-and-cli.md)。

```mermaid
flowchart TB
    Q{"当前在等什么？"} -->|"显存不足"| A["预训练 · 拆开常驻与激活峰值"]
    Q -->|"首 token 迟到"| B["推理 · 分离排队和预填充"]
    Q -->|"采样停顿"| C["强化学习 · 核对权重发布时间"]
    A --> D["统一 IR · 描述可调整的约束"]
    B --> D
    C --> D
    D --> E["使用手册 · 按相同输入运行对照"]
```
