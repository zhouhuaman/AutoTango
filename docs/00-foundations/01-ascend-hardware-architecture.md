# 0.1 昇腾达芬奇微架构与 Roofline 模型

把 Qwen3-4B 的 Gate 和 Up 投影拼在一起，得到一块 $19456\times2560$ 的权重。预训练一次送入 2048 行，解码一次只送入 16 行。前者要做的乘加多了 128 倍。若两次都从 HBM 读一遍权重，执行时间也会差 128 倍吗？

先跟踪一块数据从显存到乘加阵列再回到显存的路径。读者只需熟悉矩阵乘法。全书容量按 $1\,\mathrm{GiB}=2^{30}$ B 换算，速率用十进制 GB/s、TB/s，乘加计两次浮点运算。

## 1. 技术点全景关系与组合决策

先在时间线上找出拖慢整步的区间。核内数据搬运、矩阵乘和通信可以并发，下面的互斥标记只约束同一时刻对同一块存储的访问。

```mermaid
flowchart TB
    G["显存 · GM 与 HBM"] --> M["搬运 · MTE 分块"]
    M --> C["计算 · AIC 矩阵乘与写回"]
    M --> V["计算 · AIV 归一化"]
    C --> H["通信 · HCCL 集合操作"]
    V --> H
    D["双缓冲"] -->|requires| E["槽位释放事件"]
    D -->|synergy| M
    D --> R["计算仍在读槽 0"]
    R ---|excludes| W["搬运覆盖槽 0"]
```

**依赖、协同与互斥矩阵**

| 技术点 | 依赖条件 | 协同项 | 互斥或冲突边界 |
|---|---|---|---|
| Cube 分块 | L0 容量与布局 | FixPipe 写回 | 尾块不可越界读写 |
| UB 双缓冲 | 两套槽位放得下 | MTE 与向量计算并发 | 同槽读完前不能复用 |
| AIV 通信 | 算子与机型支持 | 分桶提前归约 | 与向量算子争核和带宽 |

**按瓶颈选择组合**

| 瓶颈症状 | 先做什么 | 再叠加什么 | 验收依据 |
|---|---|---|---|
| 大矩阵算力低 | 按 Roofline 核对强度 | 查 Cube 分块与尾核 | 有效 FLOP/s |
| 小批解码慢 | 算权重读取下界 | 合并投影或增大批量 | HBM 流量和延迟 |
| 核间空隙大 | 对齐主机发射与设备事件 | 再试双缓冲 | 空隙缩短且步时下降 |
| 步尾归约长 | 比较 Ring 与折半倍增 | 调桶和通信核配额 | 最晚完成的桶 |

## 1C2V 核内数据路径

### AIC 与 AIV 分工

昇腾分离架构的矩阵核 AIC 和向量核 AIV 有各自的指令流。混合算子可以按一个 AIC 配两个 AIV 组织工作，简称 1C2V。Scalar 负责循环、地址和派发。迁移内核时要确认数据在哪块存储里，哪个引擎能读它，谁发出允许覆盖的信号。

![昇腾达芬奇微架构与异步流水](../assets/svg/ascend-davinci-microarch.svg)

图中 950DT 的 144 GiB 是一种训练配置示例。容量规划时读取实际设备值。

### GM 地址空间与片上存储

GM 是程序可见的全局地址空间，HBM 是主要的物理存储介质。L2 命中会使实际 HBM 流量小于逻辑读写量。L1、L0 和 UB 由程序或编译器显式安排装入和复用。熟悉 GPU shared memory 的读者可以沿用按块复用的思路，但还要给矩阵输入、累加和向量暂存各做一份容量预算。

```mermaid
flowchart LR
    L{"GM 读命中 L2？"}
    L -->|"否"| H["HBM 回填"]
    H --> R["返回数据"]
    L -->|"是"| R
    subgraph chip["片上显式分配"]
        A["L1 矩阵块"] --> B["L0A 与 L0B"]
        B -->|"Cube"| C["L0C 部分和"]
        U["UB 向量缓存"]
    end
    R --> A
    R --> U
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class H keep
```

### FlashAttention 行负载

以 FlashAttention 为例，Cube 先算 $S=QK^\top$，AIV 按行求最大值、指数与行和，Cube 再把概率块乘以 $V$。两颗 AIV 可各接一半行。若一半要处理大量掩码或离散页，另一半先算完也无法使等待整个概率块的乘法提前启动。此时应看两条向量流水完成时刻的差值。单看 Cube 利用率，很容易误判成矩阵分块太小。

```mermaid
sequenceDiagram
    participant C as Cube
    participant A as AIV 0
    participant B as AIV 1
    C->>A: 分发得分矩阵前 64 行
    C->>B: 分发后 64 行
    par 前半块
        A->>A: 逐行求最大值和指数和
        A-->>C: 前半概率就绪
    and 后半块
        B->>B: 处理额外掩码后再归一化
        Note over C: 等待后半概率
        B-->>C: 后半概率就绪
    end
    C->>C: 整块概率乘 V
```

### AIC Cube 矩阵乘

按 $M,K,N$ 记一个 BF16 基本块为 $16\times16\times16$。两个输入块各占 512 B，FP32 累加块占 1024 B，完成 8192 FLOP。若低精度指令把 $K$ 扩到 32，同样面积的输出块对应 16384 次运算。指令耗时还取决于类型与流水。

```mermaid
flowchart LR
    subgraph inbuf["BF16 输入各 512 B"]
        A["L0A · 16 行 × 16 个 K"]
        B["L0B · 16 个 K × 16 列"]
    end
    A --> M["Cube 算 256 个点积"]
    B --> M
    M --> C["L0C · 16 × 16 个 FP32 共 1024 B"]
    M --> F["每点 16 次乘加"]
    F --> O["256 × 16 × 2 = 8192 FLOP"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class C keep
```

#### FRACTAL_NZ 装入顺序

ND 到 FRACTAL_NZ 的转换把常用小块排到相邻地址，装入 L0A、L0B 时还需核对左右操作数各自的转置约定。

### L0C 累加与 FixPipe 写回

把 $K$ 切成多块时，第一块可用 `clear_C` 初始化 L0C，后续块累加。若已有偏置或部分和，要保留初值。经 FixPipe 搬出结果时可合入支持的类型转换、量化或布局转换。在线 Softmax 更新行最大值后，需要以每行不同的系数修正旧输出，这一步通常交给 Vector。误把 L0C 当作能任意逐行读改写的 UB，会低估搬运量，也会漏掉同步。

```mermaid
flowchart LR
    A["无初值 · clear_C"] --> M["加 A₀B₀"]
    B["有偏置 · 保留"] --> M
    subgraph acc["L0C 驻留"]
        M --> N["检查 K 进度"]
        N -->|"还有块"| P["累加下一块"] --> N
    end
    N -->|"末块"| F["FixPipe 可合并转型"]
    F --> G["直接写回 GM"]
    F -->|"需逐行修正时"| V["送至 UB 由 Vector 缩放"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class F good
```

### MXFP8 尺度装入

950DT 上还要区分普通 FP8 和按块共享尺度的 MXFP8。以每 32 个元素配一个 8 位指数尺度为例，完整块平均占 $33/32$ B/元素，未计对齐。接口若按一对尺度打包，64 个数据对应两个尺度。使用 `MMAD_MX` 路径时，随数据一起检查尺度的分组轴、L1 排布和 MTE1 装入顺序。拿相邻组量级差几个数量级的输入做对照，比全 1 尺度更容易发现错位。

```mermaid
flowchart LR
    subgraph pack["L1 中的 64 个 FP8 值和一对尺度"]
        A["元素 0 至 31 · 32 B"] --- SA["尺度 s₀ · 1 B"]
        B["元素 32 至 63 · 32 B"] --- SB["尺度 s₁ · 1 B"]
    end
    A --> X["MTE1 装入第 0 组"]
    SA --> X
    B --> Y["MTE1 装入第 1 组"]
    SB --> Y
    X --> M["MMAD_MX 按组使用尺度"]
    Y --> M
    SB -.-> E["错配到第 0 组会改变整组量级"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class E warn
```

### AIV SIMD 与 UB 对齐

常见向量指令一次 repeat 覆盖 256 B，即 128 个 BF16 或 64 个 FP32 元素。以 32 B 数据块为单位检查搬运步长，尾块用支持的非对齐搬运或掩码。

```mermaid
flowchart LR
    R["示例 · 一行 130 个 BF16"] --> A["前 128 个共 256 B"]
    R --> B["末 2 个共 4 B"]
    subgraph ub["UB 按 32 B 块安排"]
        A --> V["8 块正好一次 repeat"]
        B --> M["尾槽 32 B 仅 2 个元素有效"]
    end
    M --> W["只写回有效的 4 B"]
    B -.-> E["直接多搬 28 B 可能越界"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class M good
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class E warn
```

#### Bank 冲突与 Scalar 等待

满足对齐仍可能有 bank 冲突。若 Vector 队列经常空而读写量也低，检查 Scalar 是否在内层循环反复除模、查表或等待动态形状。

### Ascend C 分块与核间分工

下面的 Ascend C 片段只展示分工。容量常数是此例给分块的预算，实际 tiling 应读取目标平台资源，并计入其他同时存活的缓冲区。

```mermaid
flowchart LR
    subgraph mat["AIC 的累加预算"]
        C["单槽 64 KiB"] --> D["双槽 128 KiB"]
        D --> F["写出并通知"]
    end
    F --> A["V0  从 0 行起"]
    F --> B["V1  从 64 行起"]
    subgraph tail["示例 · 尾块只有 90 行"]
        A --> X["行 0 至 63 共 64 行"]
        B --> Y["行 64 至 89 共 26 行"]
    end
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class C keep
```

```cpp
// 1C2V 的分支和累加器容量检查
static constexpr uint32_t NUM_AIV_PER_AIC = 2;
static constexpr uint32_t BLOCK_M = 128;
static constexpr uint32_t BLOCK_N = 128;
static constexpr uint32_t L0C_CAPACITY_BYTES = 256 * 1024; // 256 KiB FP32 累加预算

// 检查累加器是否超出示例预算
static_assert(BLOCK_M * BLOCK_N * sizeof(float) <= L0C_CAPACITY_BYTES,
              "Tile accumulator exceeds Da Vinci L0C example budget!");

__aicore__ inline void fused_attention_step(/* ... */) {
    if ASCEND_IS_AIC {
        // 1. AIC 矩阵核分支执行 MTE2(GM->L1) -> MTE1(L1->L0A/L0B) -> Cube MMAD -> FixPipe
        // 首块 K 置 clear_C = true，省去独立清零指令
    }
    if ASCEND_IS_AIV {
        // 2. AIV 向量子核分支的 sub_id 取值 0 (V0) 或 1 (V1)
        uint32_t sub_id = static_cast<uint32_t>(get_subblockid());
        uint32_t rows_per_aiv = BLOCK_M / NUM_AIV_PER_AIC; // 每个 AIV 处理 64 行 (对齐分形高度 16 的倍数)
        uint32_t row_offset = sub_id * rows_per_aiv;
        // 在 UB Ping-Pong 双缓冲内执行 Online Softmax 与缩放修正
    }
}
```

#### L0C 容量与尾块限界

一个 $128\times128$ 的 FP32 累加块占 64 KiB，双缓冲占 128 KiB。两个 AIV 分别处理第 0 至 63 行和第 64 至 127 行。实际内核还要对不足 128 行的尾块限界，并在跨核交接处配对事件。

### RMSNorm 的 UB 预算

再给每个 AIV 做一份 RMSNorm 预算。每次处理 $R$ 行，行宽 $H$，输入和输出各有两份 BF16，另有一份可原地复用的 FP32 临时张量和一份 BF16 权重。令 $p(x)=32\lceil x/32\rceil$，按行对齐后，若其他临时区占 $U$ 字节，则需要

$$
4R\,p(2H)+R\,p(4H)+p(2H)+U\le C_{\rm UB}.
$$

#### 192 KiB 分块算例

取 $H=2560$，给定 192 KiB 预算，先令 $U=0$。每行 30720 B，权重 5120 B，最多放 $\lfloor(196608-5120)/30720\rfloor=6$ 行，只剩 7168 B。规约工作区超出余量时应减小分块。

```mermaid
flowchart TB
    A["每行 4 份 BF16 各 5120 B"] --> P["每行占 30720 B"]
    B["每行 1 份 FP32 占 10240 B"] --> P
    P --> S["6 行占 184320 B"]
    W["共享权重 5120 B"] --> T["共 189440 B"]
    S --> T
    T --> R["192 KiB 还剩 7168 B"]
    R -->|"工作区 U 放得下"| G["每块处理 6 行"]
    R -->|"U 超出余量"| H["减少行数再预算"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class R warn
```

#### 48 核尾块分配

2048 行分给 48 个 AIV，32 个核各取 43 行，另外 16 个各取 42 行。分块为 6 时，最慢核多一轮只算一行的尾块。也可按整块分发再比较尾部利用率。

## 异步流水与搬运开销

### 六路异步流水与 MTE 双缓冲

Scalar 派发之外，矩阵路径经过 MTE2、MTE1、Cube、FixPipe，向量路径经过 MTE2、Vector、MTE3，合计六类数据管道。一条队列内的顺序不能保证另一条队列已经读完。核内常用 `SetFlag` 和 `WaitFlag` 表达依赖，跨核需要相应的跨核同步机制。

#### 输入槽和输出槽的释放时序

```mermaid
sequenceDiagram
    participant I as MTE2
    participant V as Vector
    participant O as MTE3
    I->>V: 输入槽 0 就绪
    par 加载下一块
        I->>I: 写输入槽 1
    and 计算当前块
        V->>V: 读输入槽 0 写输出槽 0
    end
    V-->>I: 释放输入槽 0
    V->>O: 输出槽 0 就绪
    I->>V: 输入槽 1 就绪
    par 读取
        I->>I: 加载块 2
    and 计算
        V->>V: 计算块 1
    and 写回
        O->>O: 写回块 0
    end
    O-->>V: 释放输出槽 0
```

图中输入槽和输出槽分开分配，所以块 2 的读入可以和块 0 的写回并行。若两者原地复用同一地址，必须等写回结束。

### 双缓冲流水耗时模型

对 $n$ 个等长块，设读、算、写各耗时 $a,b,c$，资源独立且缓冲充足时，

$$
T_n\simeq a+b+c+(n-1)\max(a,b,c).
$$

```mermaid
flowchart LR
    subgraph serial["串行 · 每块独占 10 μs"]
        A["读 3 再算 5 再写 2"] --> B["8 块共 80 μs"]
    end
    subgraph pipe["双缓冲 · 读算写重叠"]
        C["首块完成于 10 μs"] --> D["最慢的计算段每 5 μs 放行一块"]
        D --> Y["末块在 10 + 7 × 5 = 45 μs 完成"]
    end
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
```

#### 八块流水的收益边界

若三段分别耗时 3、5、2 μs，8 块串行要 80 μs，理想流水要 45 μs。若增加一套缓冲后必须把分块减半，先重测三段时间，再决定是否保留双缓冲。

## 硬件画像与测量口径

### 硬件模型的峰值假设

下表采用仓内 `autotango/training/virtual_runtime/op_lut.py` 的解析先验。峰值指模型使用的上界，不能用它替代具体板卡的规格书或持续吞吐。950DT 一列用于外推，本章微基准来自 910B2。

| 模型输入 | Ascend 910B2 | Ascend 950DT |
|---|---:|---:|
| AIC / AIV | 24 / 48 | 32 / 64 |
| BF16 Cube 峰值（TFLOP/s） | 320 | 432 |
| FP32 Vector 峰值（TFLOP/s） | 24 | 48 |
| HBM 标称带宽假设（TB/s） | 1.6 | 3.2 |
| 设备单波 / 满网格启动（μs） | 2.2 / 8.5 | 1.05 / 6.5 |
| 集合通信默认带宽先验（GB/s） | 100 | 360 |

```mermaid
flowchart TB
    A["解析模型的输入"] --> X["910B2 · 24 AIC 和 48 AIV"]
    A --> Y["950DT · 32 AIC 和 64 AIV"]
    X --> B["BF16 上限 320 TFLOP/s"]
    X --> C["HBM 假设 1.6 TB/s"]
    Y --> D["BF16 上限 432 TFLOP/s"]
    Y --> E["HBM 假设 3.2 TB/s"]
    B --> T["同一工作量 W 分别求 W/P"]
    D --> T
    C --> M["同一流量 Q 分别求 Q/B"]
    E --> M
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class X,Y keep
```

### 910B2 硬件画像

910B2 卡上有 64 GiB HBM。考虑运行时、通信域和其他常驻开销，本书按约 60–61 GiB 作初始分配预算。可用量随进程和内存池变化。

```mermaid
flowchart TB
    A["64 GiB 物理容量"] --> B["初估留出 3 至 4 GiB"]
    B --> C["初始分配预算 60 至 61 GiB"]
    C --> D["建通信域并预热至少两次更新"]
    D --> F["设备读数 · 全卡空闲量"]
    D --> R["框架 reserved"]
    R --> L["allocated · 活跃分配"]
    R --> P["同刻差值 · 含可复用缓存"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class C keep
```

#### 预热后的显存读数

启动通信域、预热并运行至少两次完整更新后，同时读取设备空闲量、框架 allocated 和 reserved。后两者相减含可复用缓存，且两次峰值可能发生在不同时间。

### 950DT 架构演进

```mermaid
flowchart TB
    A["910B2 机内 HCCS"] <-->|"跨机 RoCE"| B["另一 HCCS 域"]
    C["950DT 本地互联平面"] <--> D["Leaf"]
    D <--> E["Spine"]
    E <--> F["远端 Leaf"]
```

#### 多平面 Clos 上行争用

下半图采用仓内 `topology.py` 的多平面模型。用 Multi-NetLayer Clos / UBoE 描述跨域路径时，要单列叶交换机上行争用。模型中的本地 360 GB/s 与 Clos 400 GB/s 分属不同资源，不能相加。部署时按[HCCL 架构文档](https://gitcode.com/cann/hccl/blob/master/docs/zh/architecture/architecture-brief.md)核对支持的协议，再按现场拓扑确认实际路径。

### 910B2 跨机 RoCE 线速

910B2 的 100 GB/s 是集合通信默认值，不能据此反推 HCCS 单链路线速。上半图若配 200 Gbit/s RoCE，原始线速为 25 GB/s，协议和并发流还会降低有效速率。

```mermaid
flowchart LR
    subgraph net["跨机 RoCE 单链路算例"]
        R["200 Gbit/s"] -->|"每字节 8 位"| S["25 GB/s 原始上限"]
        S -->|"协议开销与多流共享"| E["单流有效速率更低"]
    end
    subgraph model["集合通信模型"]
        A["默认先验 100 GB/s"] --> D["不能据此推断 HCCS 单链路线速"]
    end
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class D warn
```

## Roofline 与发射上限

### Roofline 拐点推导

令 $W$ 为 FLOP 数，$Q$ 为穿过目标存储层的字节数，$I=W/Q$。给定有效算力 $P$、带宽 $B$ 和主机连续下发的平均间隔 $t_h$，独立任务在稳态下的平均时间下界和吞吐上界为

$$
t\ge\max(t_h,W/P,Q/B),\qquad
P_{\rm attained}\le\min(W/t_h,P,BI).
$$

发射项与总工作量有关。同一算术强度下，小核仍可能受发射限制。对于单个同步请求，应把不可重叠的主机与设备时间串起来。计算与访存相交于 $I^*=P/B$。

```mermaid
xychart-beta
    title "910B2 BF16 理论上限（忽略发射限制，拐点为 200 FLOP/B）"
    x-axis "算术强度（FLOP/B）" [0, 50, 100, 150, 200, 250, 300, 350, 400]
    y-axis "吞吐上限（TFLOP/s）" 0 --> 360
    line [0, 80, 160, 240, 320, 320, 320, 320, 320]
```

#### 算力与带宽的取值口径

| 估算口径 | 算力 TFLOP/s | 带宽 TB/s | 拐点 FLOP/B |
|---|---:|---:|---:|
| 910B2 BF16 标称模型 | 320 | 1.6 | 200 |
| 910B2 FP32 向量模型 | 24 | 1.6 | 15 |
| 910B2 通用 LUT 效率 0.62、0.65 | 198.4 | 1.04 | 190.77 |
| 推理敏感性算例，效率 0.62、0.75 | 198.4 | 1.2 | 165.33 |
| 950DT BF16 标称模型 | 432 | 3.2 | 135 |

#### 950DT 拐点敏感性

若另取 4.0 TB/s 做假设，950DT 拐点变为 108。若 FP8 路径达到两倍 BF16 运算率，在 3.2 TB/s 下则为 270。比较数据类型还要重算 $Q$，包括尺度和未量化输出。以下测量见[单算子与通信校准报告](../06-benchmarks/01-operator-rsi-and-910b2-calibration.md)及仓内 v4.5 原始汇总。

### GEMM 算术强度

BF16 矩阵乘 $Y=XW^\top$，假设两个输入各读一次、结果写一次，无额外转置与累加读回。则

$$
I_{\text{GEMM}}(M, N, K) = \frac{2MNK}{2(MK + KN + MN)} = \frac{1}{\frac{1}{N} + \frac{1}{K} + \frac{1}{M}}
$$

```mermaid
flowchart TB
    W["同一份 BF16 权重 19456 × 2560"] --> B["每次至少读 99614720 B"]
    B --> P["预训练 · 2048 行复用"]
    B --> D["解码 · 16 行复用"]
    P --> T["1074.92 FLOP/B 高于拐点 200"]
    D --> U["15.89 FLOP/B 低于拐点 200"]
    T --> M["优先检查 Cube 吞吐"]
    U --> L["仅权重读取就需至少 62.3 μs"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class T good
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class U warn
```

#### GateUp 预训练实测

回到开头的 GateUp。$M=2048$ 时，$I=1074.92$ FLOP/B，约 204.01 GFLOP。910B2 的 Event 中位数为 0.7379 ms，故实测约 276.48 TFLOP/s，约为模型峰值的 86.4%。同一微基准均值为 0.7118 ms。

#### 小批解码的读权重下界

$M=16$ 时强度降至 15.89，光读权重就要 99614720 B，在 1.6 TB/s 下至少约 62.3 μs。小批的时间不会按乘加数等比缩短。

### RMSNorm 融合访存量

$$
y_i = \frac{x_i}{\sqrt{\frac{1}{H}\sum_{j=1}^H x_j^2 + \epsilon}} \cdot \gamma_i
$$

RMSNorm 的平方、规约和缩放约需每元素 4 到 5 次简单运算。$S=2048,H=2560$ 时，理想 BF16 输入、输出和权重总共 $4SH+2H=20976640$ B，强度约 1 FLOP/B。若 eager 把 FP32 平方结果单独落到 HBM，再由规约读回，仅这一项就多 $8SH=40$ MiB。融合版中位时间从 0.2932 降至 0.0922 ms。按最低逻辑流量折算约 228 GB/s，不能据此认定 HBM 已饱和。

```mermaid
flowchart LR
    X["2048 × 2560 个 BF16"] --> A["逐元素平方"]
    X --> B["分块读入 UB"]
    subgraph eager["分开执行"]
        A --> H["FP32 写出 20 MiB 再读 20 MiB"]
        H --> R["行规约和缩放 · 共 0.2932 ms"]
    end
    subgraph fused["融合执行"]
        B --> U["平方与行规约留在片上"]
        U --> Y["缩放后写回 · 共 0.0922 ms"]
    end
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class H warn
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class U good
```

### 910B2 单算子实测

| 910B2 测项 | 中位时间 ms | 读数时要控制的变量 |
|---|---:|---|
| 4B LM Head，2048 行 | 5.9549 | 151936 列的 BF16 输出约 622 MB |
| RoPE，2048 行 | 0.1962 → 0.0568 | 位置表读取和布局 |
| SwiGLU，4096 行 | 0.5230 → 0.1605 | 两路输入和一路输出 |
| BNSD 注意力，4096 长度 | 18.4403 → 0.9592 | 单张 32 头 BF16 方阵就有 1 GiB |
| TND，4096 分 16 段 | 0.8685 → 0.2078 | 只同等长分段的 eager 比 |
| 深度卷积，2048 通道、4096 长度 | 0.1612 | 核宽 3，未含周围门控 |
| FP32 AdamW，16 个百万级张量 | 4.3260 → 1.4114 | foreach 改变启动次数与临时空间 |

```mermaid
flowchart TB
    Q["4096 行注意力 · 先固定可见范围"] --> A["BNSD 单段"]
    Q --> B["TND 等分 16 段"]
    A --> C["同语义对照 18.4403 → 0.9592 ms"]
    B --> D["同语义对照 0.8685 → 0.2078 ms"]
    C --> Z["两组之间配对数不同"]
    D --> Z
    Z --> N["跨组时间比混入了分段收益"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class Z warn
```

### MoE 分组矩阵乘复用率

MoE 的分组矩阵乘还要逐专家代入 $M_e$。平均每个专家 64 行，可能由少数大块和许多不足 16 行的小块组成。直接把所有行相加会假定不同专家共享权重，高估复用率。

```mermaid
flowchart LR
    T["例 · 256 次路由到 4 个专家"] --> A["专家 0 收 232 行"]
    T --> B["其余 3 个各收 8 行"]
    subgraph split["权重彼此独立"]
        A --> C["W₀ 被 232 行复用"]
        B --> D["W₁、W₂、W₃ 各只供 8 行"]
    end
    T -.-> E["均值 64 行掩盖了 3 个小矩阵"]
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class E warn
```

### 识别主机发射空隙

在 32 个 BF16 元素的原地加法上，预热 64 次，每组连续下发 100 次，40 组测得每次发射中位数 20.00 μs，含 Python 与队列背压，组末同步在计时外。若一次解码有 450 个类似调用，主机约需 9 ms。设备可能已在并行执行，直接给 Event 时间再加 9 ms 会重复计费。先在时间线上找设备队列断流，再比较相同形状下的图回放。

```mermaid
sequenceDiagram
    participant H as 主机 Python
    participant Q as 发射队列
    participant N as NPU
    H->>Q: 下发第一个小核
    Q->>N: 取出 32 元素加法
    par 主机准备下次调用
        H->>H: 连续发射间隔中位 20 μs
    and 设备执行
        N->>N: 小核结束
        Note over N: 队列空才出现等待
    end
    H->>Q: 下发下一核
    Q->>N: 恢复执行
    Note over H,N: 450 次发射约 9 ms 与设备执行部分重叠
```

## 集合通信的资源与时延

### AIV 通信引擎选择

AIV 路径用向量核参与搬运和规约，AI CPU 路径由设备处理器编排，支持 CCU 的平台还有 `CCU_SCHED`、`CCU_MS` 等模型选项。能否使用取决于硬件、软件版本和通信原语。换引擎后仍可能争用 HBM。

```mermaid
flowchart TB
    P["按平台和原语筛选可用路径"] --> A["AIV · 向量核搬运和规约"]
    P --> B["AI CPU · 设备处理器编排"]
    P --> C["CCU · 核对调度模式支持"]
    A --> V["核对剩余向量核数"]
    A --> H["测并发时 HBM 读写量"]
    B --> H
    C --> H
    V --> T["与计算独占时长对照"]
    H --> T
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class H warn
```

### AIC/AIV 资源争用与通信核配额

设 48 个 AIV 中有 $c$ 个分给通信，原核完全受向量吞吐限制且可线性扩展，则耗时放大约 $48/(48-c)$。取 8 得 1.2。

```mermaid
flowchart TB
    A["通信和向量计算同时运行"] --> Q{"哪种资源已饱和？"}
    Q -->|"向量核"| V["48 核中通信占 8 核"]
    V --> R["剩 40 核 · 计算耗时约 ×1.2"]
    Q -->|"HBM"| M["测出被占的带宽 ΔB"]
    M --> W["剩 B − ΔB · 耗时约 ×B/(B − ΔB)"]
    R --> T["按瓶颈选估算式，两项不相乘"]
    W --> T
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class V,M keep
```

#### HBM 带宽争用估算

若受带宽限制，通信占用 $\Delta B$，放大约 $B/(B-\Delta B)$。两种估算分别适用于不同瓶颈，不应直接相乘。集合通信的逻辑 GB/s 也不能直接代入 $\Delta B$，规约可能多次读写本地缓冲。

### Ring 集合通信时间模型

令 $P$ 为卡数，$M$ 为完整逻辑张量字节数，$\alpha$ 是一步启动延迟，$B_{\rm link}$ 为每卡单向有效注入带宽。在均匀分块的 ring 上，每卡每步发 $M/P$，走 $P-1$ 步。AllReduce 由 ReduceScatter 和 AllGather 组成。

$$
T_{\rm RS}\simeq T_{\rm AG}\simeq(P-1)\alpha+
\frac{P-1}{P}\frac{M}{B_{\rm link}},\qquad
T_{\rm AR}\simeq T_{\rm RS}+T_{\rm AG}.
$$

```mermaid
flowchart LR
    subgraph ring["四卡同向环 · 每步各发 M/4"]
        A["卡 0"] --> B["卡 1"] --> C["卡 2"] --> D["卡 3"] --> A
    end
    A -->|"跟踪卡 0"| R["RS 走 3 步，留下归约后的 1 片"]
    R --> G["AG 再走 3 步，集齐 4 片"]
    G --> S["单卡共发 6 × M/4"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class R keep
```

### 折半倍增的启动开销

当 $P$ 是 2 的幂，折半规约再倍增收集可把启动项变为 $2\log_2(P)\alpha$，总发送字节相同。

```mermaid
flowchart TB
    A["8 卡 AllReduce · 看单卡每轮发送量"] --> R["Ring 两阶段各 7 轮"]
    A --> H["折半归约 · M/2、M/4、M/8"]
    H --> G["倍增收集 · M/8、M/4、M/2"]
    G --> F["启动 6 次 · 共发 7M/4"]
    R --> S["启动 14 次 · 共发 7M/4"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class F good
```

### 全连接直发的注入带宽

全连接直发若能同时启动所有对端，可用一次启动加聚合注入时间估计 AG。

```mermaid
flowchart LR
    A["四卡 AG · 卡 0 持有 M/4"] --> I["共用一个注入带宽 B"]
    subgraph peers["同时发往 3 个对端"]
        I --> B["卡 1 收 M/4"]
        I --> C["卡 2 收 M/4"]
        I --> D["卡 3 收 M/4"]
    end
    B --> T["理想耗时 α + 3M/(4B)"]
    C --> T
    D --> T
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class I warn
```

### 分层算法的分段计时

分层算法则要分开记录域内归约、域间交换和域内分发。

```mermaid
sequenceDiagram
    participant A as 域甲各卡
    participant X as 甲出口
    participant Y as 乙出口
    participant B as 域乙各卡
    par 域内归约
        A->>X: 汇合甲域分片
    and 同时归约
        B->>Y: 汇合乙域分片
    end
    Note over X,Y: 记录两域各自就绪时刻
    X->>Y: 交换甲域部分和
    Y->>X: 交换乙域部分和
    par 域内分发
        X-->>A: 送回全局结果
    and 同时分发
        Y-->>B: 送回全局结果
    end
    Note over A,B: 最晚收齐的卡决定完成时刻
```

### 四卡集合通信实测

| 四卡逻辑消息 | AR 中位 ms | RS 中位 ms | AG 中位 ms |
|---|---:|---:|---:|
| 4 MiB | 0.4453 | 0.3317 | 0.2906 |
| 32 MiB | 1.1541 | 0.7540 | 0.5850 |
| 128 MiB | 4.1540 | 2.5928 | 1.7052 |
| 256 MiB | 8.1223 | 4.9122 | 3.2092 |

```mermaid
flowchart TB
    A["四卡 AG · 每次取最慢 rank"] --> T["多次中位时间 3.2092 ms"]
    T --> L["逻辑张量 256 MiB"]
    T --> S["Ring 单卡发送 3 × 64 MiB"]
    L --> P["逻辑带宽 83.64 GB/s"]
    S --> Q["折算注入带宽约 62.73 GB/s"]
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class T keep
```

#### 逻辑带宽与单卡发送量

逐次取最慢 rank 再求中位数。256 MiB 的 AG 按完整张量除以时间得 83.64 GB/s。按 ring 单卡发送量折算只有它的 $3/4$。使用实测表插值时，不再乘一次 ring 系数。

### ReduceScatter 分桶

```python
# 同样搬运 256 MiB，比较串行小桶和大桶，不含反向重叠。
rs_ms = {4: 0.3317, 32: 0.7540, 128: 2.5928, 256: 4.9122}
for size, ms in rs_ms.items():
    print(size, round((256 // size) * ms, 3))
```

```mermaid
sequenceDiagram
    participant B as 反向计算流
    participant R as RS 通信流
    participant U as 优化器
    B->>R: 第 1 桶 32 MiB 就绪
    par 继续反向
        B->>B: 生成后续梯度
    and 提前归约
        R->>R: 第 1 桶独占中位 0.754 ms
    end
    B->>R: 依次交付剩余 7 桶
    Note over B,R: 最后一桶就绪后开始计步尾
    R-->>U: 所需分片全部完成后消费
    Note over B,U: 若合为单桶则此时段需容纳整次 256 MiB 归约
```

#### 梯度就绪与步尾延迟

64 个小桶串行约 21.23 ms，单桶约 4.91 ms。单桶要等最后一份梯度就绪才能启动，可能比八个 32 MiB 桶留下更长的步尾。把每个桶的就绪、发出、完成和首次消费时刻画在反向时间线上，再试着让 RS 与大矩阵重叠。若开启异步后两条流都变慢，回到 AIV 配额与 HBM 争用检查。

[下一章](02-llm-infra-landscape.md)把这些时间放进训练、推理与在线强化学习的时间线，讨论每种工作负载应该用什么作分母。
