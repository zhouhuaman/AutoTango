# 4.6 v6.0 演进蓝图：面向元编译器与可学习策略的下一代昇腾 AI Infra

在 [4.5 V1/V1.5 虚拟拦截与 Sim2Real 校准](05-virtual-runtime-and-sim2real.md) 的末尾，我们看到了一组揭示当前架构边界的实测对照：引入 86 个 Ascend 910B2 真机样本校准 `HardwareOpLUT` 后，36 个 HCCL 通信定点的整组留出 MAPE 从 `72.1318%` 降至 `10.7646%`，22 个全深训练配置的步时 MAPE 从 `17.2737%` 降至 `13.3831%`，但候选排序相关系数 Spearman 却从 `0.9526` 微降至 `0.9198`。这一现象并非样本采集失误，而是暴露了「静态查表 + 区间线性归并」在刻画达芬奇 AIC/AIV/CCU 多引擎并发争用与主机下发队列饱和时的表达力上限。

将视野扩展至整个 AutoTango v5.2 全栈闭环（见 [4.1 总体架构与全栈统一 IR](01-overview-and-fullstack-ir.md) 与 [4.2 全栈知识库、Atom 与 7-Slot 护栏](02-knowledge-base-and-guards.md)），当前系统的进化产物主要有两类：算子层的确定性核函数调度（`Tango-KIR` / `RSIGenome`）与系统层的静态离散配置补丁（通过 `Atom` 修改 `FSIR`、`ServingFSIR` 或 `RLFSIR` 的枚举和标量字段）。然而在线上长周期训推负载中，流量分布、多轮工具调用深度、前缀复用局部性与 MoE 专家路由倾斜度均随时间非平稳漂移——没有任何一组静态标量阈值能在未知提示词冷启动、突发长短混排与跨步路由突变下始终停留在帕累托前沿；而若直接把数十亿参数的通用大模型放进毫秒级系统调度热路径充当在线裁判，其推理时延与显存开销又会彻底反噬被优化的系统本身。

本章给出 **AutoTango v6.0** 的前瞻架构与工程演进蓝图：将旗舰编码与推理大模型从「热路径在线执行者」升格为离线/旁路**元编译器（Meta-Compiler）**，按需合成并验证体积小于 `50 KiB`、单次执行小于 `20 us` 的**可学习运行时策略微模型（Learned Runtime Policies）**与确定性工具，在严守昇腾确定性数据面安全红线的前提下，推动昇腾 AI Infra 从「静态参数调优」迈向「权重空间微策略合成与自进化运行时底座」。

> [!IMPORTANT]
> **蓝图边界与事实口径声明**：本章为 **AutoTango v6.0 前瞻架构与演进路线图蓝图**（当前处于架构规划与接口冻结阶段，**尚未在仓库 v5.2 代码基线中实装**）。阅读本章时请严格区分三类事实口径：
> 1. **业界公开技术范式与工程先例**：包括权重空间编程（Weight-Space Programming，如以智能体直接生成、训练或手术式编辑微网络与增量权重的 Astra 类元编译范式）、代码即工具与搜索即代码（Code-as-Tool / Search-as-Code，以单次旗舰模型规划调用换取高频本地微秒级执行）以及长驻多模态编程智能体沙箱闭环；
> 2. **AutoTango v5.2 已落地验证基线**：包括 `FSIR` / `ServingFSIR` / `RLFSIR` 统一中间表示、`289` 条离线（`343` 条实仓校验）系统 `Atom`、`635` 条 `Tango-KIR`、`133` 条 `Lesson`、`171` 个可执行护栏、86 样本 910B2 校准表、`LL-TRAIN-004` 成熟度封顶门禁以及 `T01–T06` / `R01–R05` / `S01–S13` / `openPangu` 全栈资产；
> 3. **AutoTango v6.0 规划模块与验收门禁**：包括 `PolicyAtom` 热插拔 ABI 契约、四大训推 RSI 可学习控制靶点、四大昇腾底层运行时重构以及 `v6.0-alpha / beta / GA` 三阶段定量验收红线。

---

## 1. 范式转移全景与控制面/数据面红线

在 AutoTango v5.2 中，一次进化搜索的终点是选出一份静态冻结的 `xxIR` 配置实例与一组确定性算子内核；进入 v6.0 后，进化引擎新增一条**控制面策略编译通路**：元编译器智能体读取来自虚拟拦截带 `EventTape`、线上 `Omni-Trace` 与白盒探针的结构化轨迹，自动生成特征提取代码并在受控 NPU 沙箱中训练或直接构造小于 `50 KiB` 的微模型权重（或原位稀疏 Delta 补丁），经 `V1.5` 数值等价校验与 `V2` 真机配对门禁核验后，封装为 `PolicyAtom` 存入 `Tango-HGR` 语义注册中心，通过零分配 C-ABI 热插拔至训推引擎控制面钩子。

```mermaid
flowchart TD
    subgraph V52["AutoTango v5.2 已落地基线 (静态配置与确定性算子闭环)"]
        IR5["统一负载与静态方案 (FSIR / ServingFSIR / RLFSIR)"]
        AT5["系统层 Atom (离散字段 Edit) + 算子层 Tango-KIR"]
        EV5["V0 护栏 · V1/V1.5 仿真拦截 · V2 910B2 配对回执"]
        IR5 --> AT5 --> EV5
    end

    subgraph V60["AutoTango v6.0 规划蓝图 (元编译器合成微模型与工具闭环)"]
        TEL["多源运行遥测 (EventTape / Omni-Trace / 4 KiB 白盒探针摘要)"]
        MC["旗舰元编译器 Agent (Weight-Space Programming + Code-as-Tool)"]
        SYN["按需合成产物 (50 KiB 以内微模型权重 / 稀疏 Delta 补丁 / 确定性 C 工具)"]
        SBX["高密度 NPU 脉冲超分沙箱 (Pre-Device Zygote + CoW 快照 + 配对门禁)"]
        REG["Tango-HGR 语义策略注册中心 (PolicyAtom + 负载分布指纹 + LL-TRAIN-004)"]
        ABI["零分配热插拔控制面 ABI (20 us 以内执行 + 原位保址热更 + 硬件断路器)"]
        DP["100% 确定性数据面 (Tiling / 显存围栏 / HCCL 组序 / ACLGraph 基址 / 数学等价)"]

        TEL --> MC --> SYN --> SBX --> REG --> ABI
        ABI -->|"仅输出排序/配额/切分比/残差分数"| DP
        DP -.->|"异常或超时 1 tick 瞬时回退确定性基线"| ABI
    end

    EV5 ==>|"v6.0 扩展控制面策略维"| TEL
```

### 1.1 从「大模型硬算一切」到「元编译器按需合成微模型与工具」

```mermaid
flowchart LR
    A["线上非平稳轨迹与瓶颈暴露"] --> B["旗舰大模型单次离线/旁路规划 (秒级, 合成特征与微网络结构)"]
    B --> C["权重空间编译 (50 KiB 以内 INT8/FP16 微模型或低秩 Delta 补丁)"]
    C --> D["沙箱编译验数与确定性限幅包装"]
    D --> E["热路径本地微秒级执行 (百万次级调用, 单次 20 us 以内, 零 NPU 抢占)"]
    E -->|"分布漂移越过监控阈值"| A
```

#### 解决什么问题

在复杂训推系统中，控制面每秒需要做出成百上千次细粒度资源决策：一条刚进入网关且无历史记录的 Agentic RL 提示词应当分入 `Bulk` 池还是 `Tail` 快车道？一批刚落入 Host DDR 的长上下文 KV 块在未来 30 秒内被复用的概率是否值得占用紧缺的 PCIe/HCCS 带宽提前预取？当前微批的 MoE 专家命中分布是否即将发生倾斜？

面对这些非平稳决策，传统工程陷入两难：若采用手工启发式规则（如 `FIFO`、朴素 `LRU` 或固定倍率常数），面对分布跳变时召回率与命中率急剧退化；若采用业界常见的「大模型硬算一切」（例如在每次调度前同步调用一个数十亿参数的 LLM Judge 估时或打分），单次调用耗时高达 `50–500 ms`，比 `vLLM-Ascend`、`SGLang` 或 `LocalDataflow` 所需的微秒级调度周期慢 3 至 4 个数量级，还会挤占原本属于主训练或主推理任务的达芬奇 Cube 算力与 HBM 容量。

#### 核心原理与架构设计

AutoTango v6.0 吸收业界前沿的**权重空间编程（Weight-Space Programming）**与**代码即工具（Code-as-Tool / Search-as-Code）**范式，将大模型彻底移出高频执行热路径，确立「一次元编译规划、百万次微秒级摊销执行」的二阶架构：

1. **权重空间编程与微网络直接合成**：元编译器智能体不再只输出自然语言建议或顶层 YAML 开关，而是把**微型神经网络权重与确定性特征算子**共同作为编译目标。针对特定控制钩子，智能体从历史回放账本中提炼低维物理与结构不变量（通常为 `8–32` 维连续/离散特征），自动编写零动态内存分配的 C/Cython 特征提取器，并在沙箱内通过闭式岭回归、分位数梯度提升或小型多层感知机（如 `24 -> 64 -> 32 -> 3` 的 INT8/FP16 Micro-MLP）直接拟合并导出紧凑权重块（体积严格控制在 `< 50 KiB`，可常驻鲲鹏 ARM64 CPU 的 `64 KiB` L1 数据缓存）。
2. **手术式增量权重编辑（Surgical Delta Weight Edits）**：当线上负载发生局部领域漂移（例如 RL 训练从数学推理切入多文件仓库修复，或投机解码草稿头面临新代码库分布）时，元编译器无需重训完整模型，而是在权重空间直接计算稀疏索引增量 $\Delta W = \{(i_k, \delta_k)\}_{k=1}^{s}$ 或极低秩因子 $\Delta W = U V^{\mathsf{T}}$（秩 $r \le 4$），生成千字节级补丁实施原位手术式热更新。
3. **搜索即代码（Search-as-Code）的摊销延迟经济学**：设一次旁路元编译（含沙箱特征合成、微网络拟合与门禁核验）总耗时为 $T_{\text{compile}} + T_{\text{verify}}$，热路径单次本地微模型推理耗时为 $T_{\text{exec}}$，在有效生命周期内服务 $N$ 次调度决策，则单次决策摊销时间成本为：

$$
T_{\text{amortized}}(N) = \frac{T_{\text{compile}} + T_{\text{verify}}}{N} + T_{\text{exec}}
$$

以典型参数 $T_{\text{compile}} + T_{\text{verify}} = 15\text{ s}$、鲲鹏 920 单核 SIMD 执行 $T_{\text{exec}} = 12\text{ }\mu\text{s}$ 核算：在一轮包含 $N = 10^6$ 次块淘汰或批次调度的训推窗口内，摊销总开销仅为 $15\text{ }\mu\text{s} + 12\text{ }\mu\text{s} = \mathbf{27\text{ }\mu\text{s}}$，相比在线调用小模型 Judge（哪怕单次压至 `30 ms`）降低三个数量级以上，且实现**零 NPU 算力抢占**。

#### 适用场景与安全边界

- **适用条件**：决策频率在 $10^1\text{–}10^5\text{ Hz}$ 之间、具备可采集历史轨迹或在线反馈信号、且决策质量连续影响吞吐或尾延迟的控制面环节（准入排序、缓存分级、负载均衡预判、代价残差校准）。
- **禁止与退化边界**：
  1. 当目标场景累计有效轨迹样本数不足统计显著门限（如 $N_{\text{trace}} < 200$）时，禁止强行拟合微网络，必须保持确定性先验规则；
  2. 严禁将元编译与微网络训练过程置于用户在线请求的同步阻塞路径上——所有编译与验证均在旁路异步沙箱中完成，仅在通过门禁后执行微秒级指针或原位权重切换。

#### 规划接口与落地路径

在 v6.0 规划目录 `autotango/meta_compiler/synthesizer.py` 中定义 `MetaPolicySynthesizer` 接口，输入结构化轨迹切片与目标钩子规格 `HookSpec`，输出标准化的策略产物包 `PolicyBundle`（包含无 GIL 特征提取共享库描述符、64 字节缓存行对齐的 `TangoFlatWeights` 二进制块以及静态边界声明清单 `manifest.json`），交由下游沙箱验证器统一审计。

---

### 1.2 工程分界红线：确定性数据面 vs. 可学习控制面

```mermaid
flowchart TD
    IN["运行时待决策点或候选变异请求"] --> CLS{"是否触碰地址、同步、集合通信拓扑或数学计算语义?"}
    CLS -->|"是 (划入确定性数据面红线)"| DET["100% 确定性代码与硬护栏 (171 个可执行 Guard + EquivalenceGate)"]
    DET --> D1["算子 Tiling / UB 地址 / 达芬奇流水 Flag"]
    DET --> D2["显存分配器 / StoreLedger 全 TP 围栏 / NPU 清卡确认"]
    DET --> D3["HCCL 集合通信组序 / ACLGraph 静态基址 / PAD 槽隔离"]
    DET --> D4["PPO GAE / GRPO 优势 / KL / R04 短卷积重置 / LSE 注意力合并"]

    CLS -->|"否 (仅改变调度次序、缓存层级、波次比例或性能估时)"| LRN["可学习控制面 (50 KiB 以内 PolicyAtom 微模型)"]
    LRN --> WRAP["确定性投影限幅器 (区间 Clamp + NaN/Inf 拦截 + 超时断路器)"]
    WRAP -->|"正常且未超预算"| EXEC["注入调度优先级 / 预取阈值 / EPLB 预摆位 / Surrogate 残差"]
    WRAP -->|"越界、异常或超时"| FB["零开销瞬时回退 v5.2 确定性基线 (FIFO / LRU / 1.1*T*K / LUT)"]
```

#### 解决什么问题

将机器学习引入底层系统架构时，最危险的工程灾难是**职责越界**：如果允许一个神经网络直接预测算子在达芬奇 Unified Buffer（UB）中的读写偏移量、直接决定某张 Rank 是否跳过一次 HCCL 集合通信、或者直接近似计算强化学习的优势函数与 KL 散度，哪怕微模型具备 `99.99%` 的准确率，万分之一的分布外（OOD）异常输出也会立即引发 HBM 越界踩踏（`EZ9999`）、跨卡集合通信永久死锁、`ACLGraph` 静态地址失效（`107025`）或强化学习策略梯度静默坍塌（正如 [6.4 推理服务 S01–S13 真机实测](../06-benchmarks/04-serving-s01-s13.md) 中 `S10`/`S11` 因跨拓扑首 Token 分歧被门禁坚决拒收，以及 `rl_evo.py` 中 `R04` 短卷积漏重置引发的跨样本边界泄漏）。

#### 核心原理与架构设计

AutoTango v6.0 确立**数据面与控制面正交解耦公理（Data/Control Plane Orthogonality Axiom）**：设系统在输入 $X$ 下的语义输出与安全状态不变量为 $\mathcal{S}_{\text{data}}(X)$，端到端耗时与缓存资源开销为 $\mathcal{C}_{\text{perf}}(X; \pi)$。任何可学习策略 $\pi_\theta$ 被允许接入系统的充要条件是：对定义域内**任意**（含极端对抗或随机噪声）经过外层确定性投影包装器 $\Pi_{\mathcal{U}}$ 裁剪后的控制动作 $u = \Pi_{\mathcal{U}}(\pi_\theta(x)) \in \mathcal{U}_{\text{safe}}$，系统严格满足**零数值与状态等价风险**：

$$
\forall \theta,\ \forall x:\quad \mathcal{S}_{\text{data}}\!\big(X \;\big|\; \Pi_{\mathcal{U}}(\pi_\theta(x))\big) \equiv \mathcal{S}_{\text{data}}\!\big(X \;\big|\; \pi_{\text{base}}(x)\big)
$$

换言之，微模型**只能改变「谁先算、放哪层缓存、第一波切多大比例、候选在虚拟仿真中排第几」**，绝不能改变「算什么数、写哪个指针、哪几张卡进集合通信、何时才算释放完物理页」。表 1-1 给出了昇腾全栈训推系统的硬性分界红线矩阵。

**表 1-1：AutoTango v6.0 确定性数据面与可学习控制面工程分界红线矩阵**

| 系统层次 | 严禁可学习化的确定性数据面（必须为 100% 确定性代码 + 硬护栏） | 允许接入 `< 50 KiB` 微模型的可学习控制面 | 外层强制包裹的确定性安全围栏 |
| :--- | :--- | :--- | :--- |
| **算子与图执行层** | `UB/L1/L0C` 分块偏移、`PIPE_MTE2/MTE3` 同步 Flag、`ACLGraph` 捕获张量 `data_ptr()` 基址、Prefill 独立无效 `PAD` 槽隔离（`_pin_pad_request_slot`） | 动态多形状路由分派的预热档位选择、冷启动图编译优先级排序 | 静态形状谓词校验、地址代次核对与 Eager 确定性回退 |
| **显存与全局缓存层** | `NPUCachingAllocator` 块拆分合并、`StoreLedger` 全 TP Rank 唯一落池回执围栏、NPU 沙箱流排空与 HBM 回收确认、`MoME` 256-Token 卷积回退重算长度 | `HBM <-> 本地 DDR <-> 远端 FusionPool` 块淘汰打分、异步预取触发阈值、前缀亲和路由权重动态折算 | 活跃引用计数锁、未完结 `StoreLedger` 页硬写保护、总线拥塞上限门控 |
| **集合通信与并行层** | `HCCL` 通信组参与成员顺序、`FusionComm` 整批同进同退开关、`FlexMoE` 零余量 Rank 参与第二波集体通信契约、`HCCL_DETERMINISTIC=STRICT` | MoE 跨步专家热度前瞻预测、`HIXL` EPLB 冗余副本预迁移时机、`FlexMoE` 第一波定长切分倍率 $\hat{\alpha}_l$ | EP/TP 组内控制元数据对称广播、`_tbo_rest_wave` 超限自动扩容零丢 Token |
| **强化学习与推理算法层** | `ppo_gae`、`grpo_advantages`、`kl_divergence`、`packed_short_conv` 边界重置、`PolicyVersion` 版本守恒、`tis_sc` 采样头对齐、`LiteAttention` 在线 LSE 合并 | 无历史 `prompt_key` 冷启动轨迹耗时分位数预测、LPT 准入重排、`Bulk/Tail` 跨池迁移候选打分、动态 Prefill 分块与让出预算 | `move_billing` 互斥转账与三步反向回滚、`rl_evo.check_equivalence`、`S09` 15 维 `0.95x` 护栏 |
| **RSI 仿真与知识治理层** | `Frozen Ruler`（`ruler.sha256`）成对回放标尺、`TinyNumericalGate`、`LL-TRAIN-004` 虚拟证据成熟度封顶（`<= L1_PATTERN`） | 物理 Roofline/LUT 之上的多流并发争用与通信暴露残差微网络（Hybrid Surrogate） | 物理理论最短时间非负下界裁剪、版本哈希强制成对重放 |

#### 适用场景与安全边界

- **铁律一（无裸输出直连）**：任何微模型推理函数禁止直接驱动底层执行器，其输出必须先通过无分支确定性投影函数 $\Pi_{\mathcal{U}}(u) = \operatorname{clamp}(u, u_{\min}, u_{\max})$，若检测到 `NaN`、`Inf` 或单次耗时超出 `latency_budget_us`，硬件计数器立即置位并在当前步无缝回退至默认确定性函数。
- **铁律二（群组对称一致性）**：凡涉及多卡协同的控制参数（如 `FlexMoE` 第一波预算系数 $\hat{\alpha}_l$），严禁各 Rank 用各自局部非对称特征独立推理决定集合通信分支；必须仅基于跨 Rank 严格一致的全局聚合元数据求值，或由组内主 Rank 计算后随既有控制头对称下发。

#### 规划接口与落地路径

在 `TRAINING_GUARD_REGISTRY` 中新增静态注册门禁 `guard_v60_control_plane_boundary`：任何注册入库的 `PolicyAtom` 必须绑定白名单枚举内的控制面钩子 `HookID`；凡试图修改数据面字段（如 `train.reset_conv_state`、图捕获裸指针或通信组拓扑掩码）的策略包在 `V0` 静态检查阶段即被一票否决。

---

## 2. AutoTango v6.0 扩展：PolicyAtom 与四大训推 RSI 靶点

为了在不破坏 AutoTango v5.2 既有资产体系的前提下纳入可学习策略，v6.0 将控制面微模型抽象为一等公民资产 **`PolicyAtom`**，并锁定当前训推基准中静态启发式边际收益已见顶的**四大高价值 RSI 靶点**精准切入。

### 2.1 PolicyAtom 与热插拔插件 ABI 契约设计

```mermaid
flowchart TD
    subgraph IR["AutoTango 全栈知识与策略资产三元组"]
        KIR["算子层 KnowledgeAtomIR (635 条代数变换与后端投影)"]
        ATM["系统层 Atom (289/343 条 FSIR/ServingFSIR/RLFSIR 离散 Edit)"]
        POL["控制面 PolicyAtom (v6.0 规划 · 50 KiB 以内微模型/Delta/C 工具插件)"]
    end

    POL --> ABI["零分配热插拔 C-ABI (tango_policy_abi_v1 · 限时 latency_budget_us + 确定性 fallback)"]
    ABI --> V1["V1/V1.5 轨迹回放验证 (受 LL-TRAIN-004 约束封顶 L1_PATTERN, receipt_ids 为空)"]
    V1 --> V2["V2/V3 昇腾真机反序配对验证 (写入 Receipt.active_hooks 实证摘要)"]
    V2 --> HGR["Tango-HGR 五通道检索与语义缓存 (既有四通道 + 16 维负载分布指纹余弦匹配)"]
    KIR -.->|"协同叶节点"| ATM
    ATM -.->|"绑定运行时钩子"| POL
```

#### 解决什么问题

在 AutoTango v5.2 的 `autotango/training/contracts.py` 与 `autotango/kb/kir.py` 中，`Atom` 通过 `edits: Tuple[Edit, ...]` 描述对 `FSIR`、`ServingFSIR` 或 `RLFSIR` 静态字段的离散替换（如把 `kv.kv_tier` 从 `"hbm_only"` 改为 `"cpu_offload"`），`KnowledgeAtomIR` 则描述算子分块与流水原语。这两类契约均无法表达一个包含数千个量化权重参数的编译态微模型，也缺乏对微模型**字节体积上限**、**微秒级主机推理时延预算**、**输出安全不变式**以及**跨工作负载分布语义复用**的形式化约束。此外，若微模型以常规 Python `nn.Module` 形态在调度循环中直接运行，Python 解释器派遣与全局解释器锁（GIL）抖动本身就会吞噬数十至数百微秒。

#### 核心原理与架构设计

v6.0 在 `Atom` 与 `KnowledgeAtomIR` 旁并列引入不可变契约 **`PolicyAtom`**，并配套设计零动态分配的热插拔插件 ABI 与成熟度治理闭环：

1. **`PolicyAtom` 核心 Schema 设计**：

```python
# AutoTango v6.0 规划契约示意 (拟扩展于 autotango/training/contracts.py)
@dataclass(frozen=True)
class InvarianceContract:
    output_min: Tuple[float, ...]
    output_max: Tuple[float, ...]
    fallback_policy_id: ID            # 如 "deterministic.fifo" / "deterministic.lane3"
    symmetric_group_axis: Literal["none", "tp", "ep", "world"] = "none"
    zero_numeric_drift: Literal[True] = True

@dataclass(frozen=True)
class PolicyAtom:
    policy_id: ID                     # 如 "POL-RL-COLDSTART-MLP-001"
    layer: Layer                      # "sched" | "parallel" | "graph" | "comm" | "kir"
    target_hook: ID                   # 白名单控制钩子标识
    payload_kind: Literal["micro_mlp_weights", "delta_patch", "deterministic_code"]
    payload_digest: ID                # SHA-256 校验摘要
    payload_bytes: Unsigned           # 硬门禁 <= 51200 (50 KiB)
    feature_schema_id: ID             # 输入特征向量版本签名
    latency_budget_us: Positive       # 单次 P99 时延预算 (如 20 us)
    invariance_contract: InvarianceContract
    applies: Tuple[ID, ...]
    triggers: Tuple[ID, ...]
    guards: Tuple[ID, ...]
    sources: Tuple[SourceRef, ...]
```

2. **零分配热插拔 C-ABI 契约（`tango_policy_abi_v1`）**：所有运行在主机调度热路径上的 `PolicyAtom` 均编译或装载为无堆分配（Zero-Heap-Allocation）、无 GIL 依赖的紧凑 C 函数表：`infer_batch_f32(const void* weights_slot, const float* feat_in, int32_t batch, float* out_clamped)`。底层权重区按 64 字节缓存行对齐，利用鲲鹏 ARM64 NEON/SVE 向量指令在栈内完成小矩阵乘加与激活裁剪；连续 64 次调用滑动窗口的 P99 耗时一旦突破 `latency_budget_us`，外层钩子自动熔断切回 `fallback_policy_id`。
3. **严守 `LL-TRAIN-004` 的 V1 -> V2 成熟度晋级阶梯**：`PolicyAtom` 完全复用 `autotango/kb/training_hgr.py` 中 `_clamp_posterior_maturity` 的反作弊铁律——任何仅在 `V1` 模拟器回放（`simulate_rl`、`simulate_serving`、`VirtualTrainingEnv`）或留出轨迹集上取得收益的微模型，其 `Posterior.maturity` **硬性封顶于 `L1_PATTERN`**（`receipt_ids = ()`），严禁污染高优标准库；唯有在真实 Ascend 910B2（`V2`）或超节点（`V3`）上通过反序配对（`ABBA`）实测、且将 `policy_id` 写入 v5.2 已预留的 **`Receipt.active_hooks`** 字段并通过全量数值门禁后，方能按胜率与跨负载次数依次晋升至 `L2_DRAFT`、`L3_VALIDATED` 与 `L4_STANDARD`。
4. **`Tango-HGR` 语义策略缓存与第五检索通道**：在现有 `TrainingHGR` 四通道（`BM25F + 硬件特征余弦 + 分桶 UCB + 跨层耦合度`，见 [4.3 四通道 Tango-HGR 混合图检索](03-tango-hgr-retrieval.md)）基础上，为 `PolicyAtom` 增设 16 维**工作负载分布指纹通道（Workload Distribution Fingerprint）**（编码提示词长度分位数、每百 Token 工具调用密度、前缀树复用熵与 MoE 专家命中基尼系数）。当新会话的实时负载指纹与已验证 `PolicyAtom` 的适用域余弦相似度高于 `0.92` 时，直接微秒级命中复用，免去重复元编译开销。

#### 适用场景与安全边界

- **载荷与执行红线**：`payload_bytes > 51200`（`50 KiB`）、包含动态 `malloc/new` 系统调用、尝试发起文件/网络 I/O 或依赖 Python GIL 的插件包一律拒绝装载。
- **可审计重放要求**：`Receipt.active_hooks` 必须同时记录生效的 `policy_id` 与 `payload_digest`，确保任意一次线上加速结论均可逐比特复现当时的微模型权重状态。

#### 规划接口与落地路径

在 `autotango/training/contracts.py` 扩展 `PolicyAtom` 与 `InvarianceContract` 数据类，复用既有 `Receipt.active_hooks: Tuple[ID, ...]` 锚点；在 `autotango/kb/training_hgr.py` 增加 `PolicySemanticRegistry` 子索引，保持对现有 289/343 条静态 `Atom` 检索得分的 100% 向后兼容。

---

### 2.2 靶点一（RL）：冷启动慢轨迹预测器与 Bulk/Tail 动态迁移微模型

```mermaid
sequenceDiagram
    participant GW as 多轮 Agentic Gateway
    participant FE as C 特征提取器与轮次遥测
    participant MLP as PolicyAtom 分位数微模型
    participant DF as LocalDataflow 与 move_billing
    participant TAIL as Tail 低时延快车道池

    GW->>FE: 新轨迹冷启动准入或沙箱工具轮次返回
    FE->>MLP: 输入 24 维结构与运行期遥测特征向量
    MLP-->>DF: 20 us 以内输出剩余耗时分位数 Q50 与 Q90
    DF->>DF: 按 epoch 升序 源批序号升序 预测代价降序选优
    DF->>DF: 锁内 move_billing 划转信用并写路由意图 失败反向回滚
    DF-->>TAIL: 下一轮 LLM 请求边界无损切入 Tail 池且零数值漂移
```

#### 解决什么问题

在 [7.2 openPangu Agentic RL 与十万级异构沙箱平台](../07-openpangu/02-openpangu-rl-and-sandbox.md) 中，我们深入拆解了 `Bulk/Tail` 异构 PD 分池与 `R6` 慢轨迹动态迁移的收益拐点：在 505B 同规模对照下，异构分池使 Coder 混训生成吞吐提升 `+53.1%`，但慢轨迹调度的每步 Rollout 节时率存在陡峭的**召回率非线性门槛**——批内前 10% 慢轨迹召回率 `Recall@10%` 低于 `40%` 时几乎零收益，`50.9%` 时仅节时 `2.5%`，唯有 **`Recall@10% >= 70%`** 时每步节时率才跃升至 **`10%–11.5%`**。

现有 `infer_stats_table.py` 高度依赖 `(pipeline, payload.task_id, selected_harness)` 组成的精确历史复合键 `prompt_key` 查中位数。一旦训练进入**全新课程数据集、合成代码任务冷启动、或同一题目在多轮沙箱工具交互中因环境报错产生重度分叉**（同时涵盖 [6.3 在线强化学习 R01–R05 真机实测](../06-benchmarks/03-rl-r01-r05.md) 向多轮动态长尾扩展的评测场景），历史 `prompt_key` 全部未命中：退回仅看初始提示词长度的 LPT 近乎随机猜测（`Recall@10% ~ 10%`），而调用外部小模型 LLM Judge 估时则会引入额外推理服务部署与毫秒级排队开销。

#### 核心原理与架构设计

元编译器针对 `rl.tail_admission_scorer` 钩子离线从过往多领域轨迹树账本中合成一个**体积小于 `20 KiB` 的两阶段分位数预测微模型（Quantile Micro-MLP）**：

1. **冷启动结构特征与运行期沙箱遥测融合（$x_t \in \mathbb{R}^{24}$）**：
   - **准入冷启动段（第 $t=0$ 轮，无历史键）**：提取 14 维零分词开销文本结构素描，包括代码块与报错堆栈出现频次、跨文件相对路径引用数、挂载工具 Schema 数量、目标沙箱类型编码（Linux / NPU 算子编译 / 鸿蒙模拟器 / QEMU）以及字符压缩信息熵比；
   - **运行期动态段（第 $t \ge 1$ 轮，每次沙箱工具返回时刷新）**：注入 10 维实时轨迹状态，包括当前已执行轮数、沙箱编译/测试累计墙钟耗时、非零退出码连续失败次数、代码 Diff 增删行速率以及上下文增长斜率。
2. **非对称分位数损失与保守上置信度打分**：多轮长尾耗时呈强右偏重尾分布，均值回归容易低估极端慢轨迹。元编译器使用非对称 Pinball 分位数损失在 $\tau \in \{0.50, 0.90\}$ 上同时训练 `24 -> 64 -> 32 -> 3` 的 INT8 量化微网络（权重加哈希桶仅约 **`14.5 KiB`**），同时预测剩余工具轮数、中位剩余耗时 $\widehat{Q}_{50}(r)$ 与 90 分位剩余耗时 $\widehat{Q}_{90}(r)$，构造风险感知排序分：

$$
\widehat{C}_{\theta}(r) = \widehat{Q}_{50}(r) + \beta \cdot \max\!\big(0,\; \widehat{Q}_{90}(r) - \widehat{Q}_{50}(r)\big)
$$

在单核鲲鹏 ARM64 CPU 上，约 `3,680` 次乘加运算耗时 **`< 12 us`**（严格满足 `< 20 us` 预算），直接替换 `LocalDataflow._maybe_migrate` 中的历史代价项，同时**原封不动保留较早批次优先的字典序准则**：

$$
\text{Priority}(r) = \Big(\text{epoch}(r)\ \uparrow,\quad \text{source\_batch\_idx}(r)\ \uparrow,\quad \widehat{C}_{\theta}(r)\ \downarrow\Big)
$$

#### 适用场景与安全边界

- **零数值等价风险证明**：该微模型仅改变活跃会话在下一轮 LLM 请求边界被路由至 `Bulk` 还是 `Tail` 实例的先后次序；模型采样温度、冻结 Token ID 轨迹树（`TrajectoryTree`）、`tis_sc` 采样头对数概率以及 `autotango/rl/rl_evo.py` 中 `check_equivalence` 核验的 `ppo_gae`、`grpo_advantages`、`kl_divergence`、`conv_reset` 与 `PolicyVersion` 步进关系**保持 100% 数学等价**。
- **硬护栏约束**：继续强制执行 `guard_pangu_rl_tail_credit_and_turn_boundary`、`later_step_shared_slots` 跨批借用上限与 `move_billing` 三步原子回滚；当在线监控发现当前批次实际完结轨迹的 `Recall@10%` 连续 3 步低于 `55%` 时，触发旁路增量重拟合或平滑退回确定性 `lpt_within_route`。

#### 规划接口与落地路径

在 `autotango/rl/rl_simulator.py` 中扩展多轮工具耗时轨迹回放钩子 `rl.tail_admission_scorer`，使 `evolve_rl` 能在掩盖 `prompt_key` 的留出集上执行 `V1` 召回率与排空耗时评估；面向 `openPangu-RL-system` 导出与 `infer_stats_table.py` 签名兼容的 C 扩展插件接口。

---

### 2.3 靶点二（Serving）：KV 分级卸载预取/淘汰微模型与 S09 动态 SLO 调度器

```mermaid
flowchart TD
    REQ["在线混合请求流与多轮会话到达"] --> PXY["三级前缀池与单进程混排调度器"]
    PXY --> M1["PolicyAtom 1 · KV 复用风险率微模型 (25 KiB 以内)"]
    PXY --> M2["PolicyAtom 2 · S09 动态分块与让出预算器 (16 KiB 以内)"]

    M1 -->|"预测窗口复用收益高于 H2D 拥塞成本"| TIER["HBM 与本地 DDR 及远端 FusionPool 双向升降级 (超 48 块对齐 1/N AllGatherV)"]
    M2 -->|"映射队列水位与 P90 TTFT"| SCH["动态调整 chunk_tokens / Prefill 让出边界 / 短请求老化权重"]

    TIER --> FENCE["确定性数据面围栏 (StoreLedger 全 TP 落池锁 + 256-Token MoME 回退隔离)"]
    SCH --> GUARD["S09 帕累托底线守护器 (离线 15/15 项达标 0.95x + 在线 0.97x 滑窗熔断回退 lane3)"]
```

#### 解决什么问题

在长上下文与混合 SLO 推理服务中，当前静态策略面临两处典型的结构性失配：
1. **分级 KV 池的朴素 LRU 抖动与盲目预取反噬**：在 [2.2 分级 KV 卸载、PD 分离与 SLO 治理](../02-serving/02-kv-offload-pd-and-slo.md) 与 [7.3 openPangu 超节点推理与 GenRec-Infer 实践](../07-openpangu/03-openpangu-inference-system.md) 中，`Pangu-FusionPool` 管理跨机高达 `2560 GiB` 的 Host DDR 与紧缺的 NPU HBM。当多轮 Agent 或长文档办公（`Work` 负载均长 `46K`）会话进入长达 `20–60 s` 的外部工具执行或人工阅读停顿时，纯按最近访问时间排序的 `LRU` 会将即将恢复的高价值长文档公共前缀逐出 HBM，而盲目激进的后台 H2D 预取又会在小碎片（如 `<= 48` 块回退点对点读取）上挤占正在执行的 Prefill/Decode 主机内存带宽。
2. **多目标混排场景下的静态分块刚性**：在 [6.4 推理服务 S01–S13 真机实测](../06-benchmarks/04-serving-s01-s13.md) 的综合题 `S09` 中，我们的同进程统一配置 `lane3` 取得了 **`1.9857x`** 门禁有效几何均值，且全部 `15/15` 项指标越过 `0.95x` 护栏底线（最低项为 `0.9931x`）。但 `lane3` 依赖固定的 `8K` 边界让出与固定短请求优先参数；面对真实线上潮汐流量（突发大量短提示追问与超长文档批处理交替涌入），单一静态分块预算无法在每个瞬时窗口内同时把 `median_ttft` 与长请求 `max_long_e2e` 推向动态最优。

#### 核心原理与架构设计

v6.0 在推理服务控制面规划两组协同工作的微策略插件，并以**硬性帕累托底线守护器（Pareto Floor Guardian）**兜底：

1. **`HBM <-> DDR <-> Pool` 复用概率与带宽净收益微模型（`serving.kv_tier_evict_prefetch`，`< 25 KiB`）**：
   - 提取每个 Radix 前缀树节点或块组的 12 维轻量统计特征：`(prefix_token_depth, radix_subtree_fanout, session_turn_index, inter_turn_gap_ewma, current_tier [HBM|LocalDDR|RemotePool], hit_count_decay, bus_h2d_utilization)`；
   - 微网络输出未来时间窗 $\Delta W$ 内的条件复用概率 $\hat{p}_{\text{reuse}}(b; \Delta W)$。淘汰器淘汰期望重算损失 $\hat{p}_{\text{reuse}}(b) \cdot T_{\text{recompute}}(b) / \text{Bytes}(b)$ 最低的未锁定块；预取器仅在满足净收益不等式时才发起跨层换入，并在 MLA 同构 KV 场景下自动凑齐 `> 48` 块分批对齐 `Pangu-FusionComm` 的 `1/N` `HcclAllGatherV` 传输粒度：

$$
\hat{p}_{\text{reuse}}(b; \Delta W) \cdot T_{\text{recompute}}(b) - C_{\text{H2D}}\!\big(\text{Bytes}(b),\; \rho_{\text{PCIe/HCCS}}\big) > \tau_{\text{promote}}
$$

2. **S09 动态 SLO 预算器与 15 维 `0.95x` 底线守护器（`serving.slo_chunk_budgeter`，`< 16 KiB`）**：
   - 在每个调度周期入口读取 8 维实时队列状态（活跃解码序列槽占用率、排队预填充总 Token 分布分位数、最近窗口 `P90 TTFT` 滑窗值、最老长请求已等待时长、HBM 空闲块比例），在 `< 10 us` 内映射出当前步最优的 `(chunk_tokens, prefill_yield_tokens, sjf_aging_slope)`；
   - **双重防退化护栏**：离线准入阶段，候选微策略必须在 `autotango/serving/serving_evo.py` 的 `check_guardrails` 下跑满全部 6 大场景、**15 项指标（含控制项 `req_s`、`p95_e2e`、`max_long_e2e` 等）无一低于 `0.95x` 地板**；在线运行阶段，内置**滑窗饥饿熔断器**，一旦监测到任一长请求预计等待逼近 `0.97x` 控制预算，无需等待下一轮离线进化，当步立即在内存内切回经过真机验证的静态 `lane3` 参数。

#### 适用场景与安全边界

- **状态与数值安全红线**：
  1. 淘汰与预取微模型**严禁触碰活跃请求仍持有的 Radix 匹配路径**，更**严禁绕过 `StoreLedger` 的全 TP Rank（含 0 字节空闲 Rank）落池完成围栏**提前复用源物理页（`guard_pangu_serve_pd_pool_lifetime`）；
  2. 动态改变 Prefill 分块与拼批顺序时，必须保持 `MoME` 256-Token 回退重算与短余长 `FULL` 图的独立无效 `PAD` 槽隔离（`guard_pangu_serve_graph_state`），确保贪心解码输出维持 **`100.00%` 逐位置一致**。

#### 规划接口与落地路径

在 `autotango/serving/des_simulator.py` 的 `_simulate_profile` 与 `RadixTree` 淘汰/预取接口中挂载 `serving.kv_tier_evict_prefetch` 与 `serving.slo_chunk_budgeter`；通过 `serving_evo.pareto_evolve` 联合搜索静态拓扑配置与微策略超参，并在 `vLLM-Ascend` / `SGLang` 调度器侧提供 Cython/C-ABI 插件桥。

---

### 2.4 靶点三（MoE 训练与推理）：前瞻路由热点预测与 EPLB/FlexMoE 自适应切分

```mermaid
flowchart LR
    A["浅层门控直方图与近窗路由轨迹"] --> B["前瞻路由倾斜微模型 (32 KiB 以内, 15 us 以内)"]
    B -->|"跨步热点持续超滞回阈值"| C["前瞻 HIXL EPLB 预摆位 (后台流迁移热点专家权重 + 步边界原子换表)"]
    B -->|"基于 EP/TP 组对称全局聚合统计"| D["自适应计算 FlexMoE 第一波系数 alpha_l (Clamp 1.02..1.85)"]
    D --> E["第一波定长 gather1 + FFN_part1 (a_l = floor(alpha_l*T*K), 精准盖住 800 us 主机空泡)"]
    E --> F["第二波动态零头 FFN_part2 与 combine_part1 并行 (超 3TK 自动扩容零丢 Token + 空尾必进集合通信)"]
```

#### 解决什么问题

在大规模稀疏 MoE 预训练与超节点推理（见 [2.7 MoE 专家并行与动态负载均衡推理](../02-serving/07-moe-ep-and-eplb-serving.md) 与 [7.3 openPangu 超节点推理与 GenRec-Infer 实践](../07-openpangu/03-openpangu-inference-system.md)）中，专家负载倾斜引发两类显著算力损耗：
1. **事后响应式 EPLB 的滞后空泡**：现有动态专家负载均衡（EPLB）通常统计过去数十至数百步的历史命中直方图，待严重负载倾斜已经阻塞 `AllToAllV` / `dispatch_combine` 后才被动触发权重搬移；遇到多领域交替请求流（如代码、数学、多语言混排）时，事后迁移往往刚好踩在流量切换的反相点上。
2. **`FlexMoE` 固定常数切分倍率 $1.1$ 的双向失配**：在 `openPangu-inference-system` 的 Prefill 两段式重叠（TBO，`total_len * TP > 16384`）中，系统按硬编码经验常数 $a = \lfloor 1.1 \cdot T \cdot K \rfloor$ 直接发射第一波定长 `gather1 + FFN_part1`，用以遮蔽约 `800 us` 的 `D2H + Host` 专家计数解析空泡。然而，当实际路由高度均匀（本卡命中 $m \approx 1.0 \cdot T \cdot K$）时，第一波平白多算 `10%` 的无效占位行；而当突发领域倾斜使热点卡命中飙升至 $m \approx 1.7 \cdot T \cdot K$ 时，$1.1$ 的第一波严重欠配，导致第二波遗留巨大的动态尾段 $m_{\text{rest}} = m - a$，远超 `combine_part1` 通信时长所能掩盖的窗口。

#### 核心原理与架构设计

v6.0 利用深层 MoE 网络固有的**跨层路由互信息**（第 $l - \Delta l$ 层门控分布对第 $l$ 层热点具有强预示性）与**短时序列自相关性**，设计前瞻路由预测与自适应两波切分机制：

1. **跨层/跨步前瞻路由热点预测微模型（`moe.eplb_lookahead_placer`，`< 32 KiB`）**：
   - 输入最近 $W$ 步压缩专家命中基尼系数、Top-$M$ 热点专家指数移动平均斜率以及当前批次前导浅层（如第 `3–6` 层）聚合路由直方图素描；
   - 预测下一调度窗口各物理专家槽的负载分位数分布 $\widehat{\mathbf{h}}_{w+1}$ 及第 $l$ 层跨 EP Rank 的最大倾斜倍率 $\hat{\gamma}_l = \max_r \widehat{m}_{l,r} / (T \cdot K)$；
   - 当预测某专家热度将在未来窗口持续越过复制收益阈值时，提前在后台 `HIXL` 传输流上将该专家权重与量化尺度（如 `W4A8` 权重与行和补偿）预拷贝至空闲冗余物理槽，并在微步边界原子切换逻辑到物理专家映射表。
2. **群组对称的 `FlexMoE` 自适应第一波预算系数（`moe.flexmoe_wave1_ratio`）**：
   - 依据**全 EP/TP 组严格一致的全局同步摘要特征**（严禁使用单卡私有未同步特征），在满足第一波矩阵乘耗时足以遮蔽主机 `800 us` 解析空泡的前提下，最小化两波总关键路径耗时：

$$
\hat{\alpha}_l = \operatorname{clamp}\!\Big(\underset{\alpha \in [\alpha_{\min}, \alpha_{\max}]}{\arg\min}\ \Big[t_{\text{FFN}_1}\!\big(\lfloor \alpha T K \rfloor\big) + \max\!\big(t_{\text{FFN}_2}\big(\max(\widehat{m}_{\max, l} - \lfloor \alpha T K \rfloor,\; 0)\big),\; t_{\text{Combine}_1}\!\big(\lfloor \alpha T K \rfloor\big)\big)\Big],\; 1.02,\; 1.85\Big)
$$

   - 由此令均匀分布时 $\hat{\alpha}_l \to 1.03$ 削减空算行，高倾斜但序列极长时适当上调 $\hat{\alpha}_l$ 压平第二波暴露尾段。

#### 适用场景与安全边界

- **严守三条确定性不变式**：
  1. **零丢 Token 铁律**：保留 `_tbo_rest_wave` 超容量自动动态扩容机制，即便微模型严重低估倾斜度导致真实 $m > \lfloor 3 T K \rfloor$，也只损失重叠效率而**绝不丢弃任何一个路由 Token**；
  2. **集合通信对称参与铁律**：当某张卡本地余量 $m_{\text{rest}} = \max(m - a_l, 0) = 0$ 时，该卡**严禁单边跳过第二波集体通信**（`guard_pangu_serve_prefill_partition`）；
  3. **门控精度与路由确定性铁律**：微模型绝不介入 `mlp.gate` 的 FP32 Top-$K$ 选路数值计算，杜绝类似 `S11` 的跨拓扑路由输出分歧。

#### 规划接口与落地路径

在 `autotango/training/contracts.py` 的 `ParallelIR`（已有 `dynamic_expert_placement: bool` 字段）与 `ServingFSIR.parallel` 上挂载 `moe.eplb_lookahead_placer` 与 `moe.flexmoe_wave1_ratio` 策略引用，接入 `MindSpeed` / `torchtitan-npu` 与 `openPangu` `FlexMoE` 仿真及适配器。

---

### 2.5 靶点四（RSI 底座自进化）：物理先验 + 微网络混合 Surrogate 代价模型

```mermaid
flowchart TD
    TAPE["EventTape 事件序列与硬件拓扑 (Ascend 910B2 / 950)"] --> PRIOR["物理先验主干 · 解析 Roofline + 86 样本 HardwareOpLUT (T_LUT)"]
    TAPE --> FEAT["并发窗口争用特征提取 (AIC/AIV 并发度 / HBM 带宽压 / CCU_MS 引擎 / 跨层流量)"]
    FEAT --> RES["Astra 合成残差微网络 (40 KiB 以内单调受限 MLP · 输出有界修正 Delta_T)"]
    PRIOR & RES --> PROJ["物理下界投影 T_hyb = max(T_roofline_floor, T_LUT + Delta_T)"]
    PROJ --> LOSS["双目标联合校准 (步时 MAPE 损失 + 成对候选排序 Hinge 损失)"]
    LOSS --> RULER["写入版本化 Frozen Ruler (更新 ruler.sha256 并强制基线/候选成对重放)"]
```

#### 解决什么问题

回到本章开篇指出的 [4.5 V1/V1.5 虚拟拦截与 Sim2Real 校准](05-virtual-runtime-and-sim2real.md) 与 [6.1 算子 RSI 与 910B2 硬件校准基准](../06-benchmarks/01-operator-rsi-and-910b2-calibration.md) 核心痛点：当前 `HardwareOpLUT` 用 50 个单算子计算定点与 36 个 HCCL 通信定点把通信留出 MAPE 压到了 `10.7646%`、22 个全深训练配置步时 MAPE 压到了 `13.3831%`，但**全深候选排序的 Spearman 相关系数却从 `0.9526` 滑落至 `0.9198`**。

其物理根因在于：`VirtualAscendProfiler.profile` 目前假设「单算子独立查表耗时不变 + 计算流与通信流在时间轴上做简单几何区间求交」，忽略了昇腾达芬奇架构下三项强烈的**多流非线性耦合残差**：
1. 当 `HCCL` 采用 `AIV` 或 `CCU_MS` 展开模式与主计算流并发重叠时，集合通信读写会直接争抢同一片 HBM 带宽与 L2 Cache 容量，使被重叠的 GEMM/Attention 实际耗时拉长 `8%–25%`；
2. 连续小算子突发下发时，主机侧 TaskScheduler 队列积压会产生与单算子体积无关的非线性气泡；
3. 跨网络平面（机内 HCCS FullMesh 与机间 RoCE Clos）同时存在多组集合通信时，端到端有效带宽并非各平面独立定点的简单线性叠加。

#### 核心原理与架构设计

若抛弃物理公式改用纯黑盒神经网络端到端预测步时，一旦进化搜索跳出训练集形状区间就会发生荒谬的物理违背（如预测耗时低于光速/带宽理论极限）。v6.0 采用**物理先验主干 + 有界残差微网络（Physics-Informed Hybrid Surrogate）**使 RSI 评估器自身实现自进化：

1. **带物理硬下界的加性/乘性混合分解**：对任意事件带窗口集合 $\mathcal{W}(\mathcal{E})$，混合预测步时定义为：

$$
\widehat{T}_{\text{hyb}}(\mathcal{E}) = \max\!\left(T_{\text{phys\_floor}}(\mathcal{E}),\quad T_{\text{LUT}}(\mathcal{E}) + \sum_{w \in \mathcal{W}(\mathcal{E})} \phi_{\text{bound}}\!\big(g_{\theta}(z_w)\big)\right)
$$

其中 $T_{\text{LUT}}(\mathcal{E})$ 为现有 86 样本校准表与依赖排程给出的基准时间；$z_w$ 为并发重叠窗口 $w$ 的 16 维硬件争用特征（含计算流 AIC/AIV 活跃比、并发通信字节率、`Op.engine` 模式 `[AI_CPU | AIV | CCU_SCHED | CCU_MS]`、网络层跨平面并发流数及主机下发间隔密度）；$\phi_{\text{bound}}$ 将微网络 $g_\theta$（`< 40 KiB`）的残差修正幅度平滑约束在合理物理区间内；$T_{\text{phys\_floor}}(\mathcal{E})$ 为不可逾越的硬件光速与峰值带宽硬下界：

$$
T_{\text{phys\_floor}}(\mathcal{E}) = \max\!\left(\frac{\text{FLOPs}(\mathcal{E})}{P_{\text{peak}}},\; \frac{\text{Bytes}_{\text{HBM}}(\mathcal{E})}{B_{\text{HBM}}},\; \max_{c \in \mathcal{E}_{\text{comm}}}\left(\alpha_{\text{plane}(c)} + \frac{\text{Bytes}(c)}{B_{\text{plane}(c)}}\right)\right)
$$

2. **误差压缩与候选排序保持的双目标损失**：针对 Spearman 下降问题，元编译器在导入配对 `V2/V3` 注册回执（`Sim2RealCalibrationMemory.fit`）拟合 $g_\theta$ 时，联合优化留出步时 MAPE 与**成对候选排序间隔损失（Pairwise Ranking Hinge Loss）**：

$$
\mathcal{L}_{\text{surrogate}}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\frac{\big|\widehat{T}_{\text{hyb}}(\mathcal{E}_i) - T_{\text{V2}, i}\big|}{T_{\text{V2}, i}} + \lambda_{\text{rank}} \frac{1}{|\mathcal{P}|}\sum_{(i,j)\in\mathcal{P}} \max\!\Big(0,\; \delta_{ij} - \operatorname{sign}\!\big(T_{\text{V2}, i} - T_{\text{V2}, j}\big)\big(\widehat{T}_{\text{hyb}}(\mathcal{E}_i) - \widehat{T}_{\text{hyb}}(\mathcal{E}_j)\big)\Big)
$$

直接惩罚相邻候选配置之间的次序颠倒，目标在按拓扑/形状整组留出的交叉验证上将全深步时 MAPE 从当前的 `10.76%–13.38%` 压降至 **`< 5.0%`**，同时将 Spearman 排序相关系数恢复并推升至 **`>= 0.96`**。

#### 适用场景与安全边界

- **严守 `Frozen Ruler` 冻结标尺铁律**：每次更新残差微网络权重 $g_\theta$，必须同步重新计算并锁定包含残差权重摘要在内的 `ruler.sha256`；严禁拿新版混合 Surrogate 的候选预测去和旧版 LUT 的基线预测跨标尺比大小，一切对照必须在同一冻结标尺下成对重放。
- **严守 `LL-TRAIN-004` 证据隔离铁律**：即便混合 Surrogate 的留出 MAPE 降至 `5%` 以内，其输出依然属于 `Result.level = "V1"`（或 `V15VerificationResult.verified_npu = False`），绝不能替代真实昇腾 NPU 的 `V2` 配对回执作为知识原子晋级 `L2+` 的依据。

#### 规划接口与落地路径

在 `autotango/training/virtual_runtime/op_lut.py` 与 `profiler.py` 中新增可选的 `HybridResidualModel` 插件槽，默认保持无参确定性 `HardwareOpLUT` 以兼容全部既有 `ruler.sha256` 回归测试，显式传入校准版本 ID 时启用混合残差估时。

---

## 3. 面向 Astra 范式的下一代昇腾 AI Infra 四大底座重构

现有主流训推框架（`vLLM-Ascend`、`SGLang`、`MindSpeed`、`verl`）在架构设计之初均假设「模型权重在数小时内静态不变、沙箱以分钟级重容器运行、工具循环靠文本 JSON 通信、线上运行期关闭内部张量观测」。要支撑元编译器高频合成微模型、原位手术式热补丁与多模态智能体深度诊断，必须在昇腾运行时底座上实施四项系统级重构。

### 3.1 微秒级微模型加载与保 ACLGraph 地址稳定的 Delta 权重热更

```mermaid
sequenceDiagram
    participant INIT as 引擎初始化期
    participant ARENA as 常驻扁平槽 ResidentArena
    participant HOST as Host mmap 零拷贝与暂存环
    participant STREAM as NPU 原位热更流
    participant GRAPH as ACLGraph 图回放流

    INIT->>ARENA: 预分配 512B 对齐扁平 HBM 槽并执行 Parameter.set_ 永久绑址
    INIT->>GRAPH: 基于固定基址 ptr_0 完成各分桶 ACLGraph 预热与捕获
    Note over HOST,GRAPH: 运行期元编译器下发 50 KiB 以内微模型或稀疏低秩 Delta 补丁
    HOST->>HOST: mmap 预填充 15 us 以内零拷贝映射二进制扁平权重
    HOST->>STREAM: aclrtMemcpyAsync 异步拷入设备暂存环缓冲
    GRAPH-->>STREAM: 等待上一轮图回放完成事件
    STREAM->>ARENA: AIV 原位覆写或稀疏增量叠加并保持 data_ptr 恒等于 ptr_0
    STREAM-->>GRAPH: 记录写入完成事件并递增资源代次 epoch
    GRAPH->>ARENA: 下一轮图回放直接读取原地址新权重且零次重捕获零次 107025 报错
```

#### 解决什么问题

当前推理与训练引擎的模型加载链路是为「启动时一次性装载数十 GB 静态权重」设计的：通过 Python 解析 `safetensors` 或 `pickle` 字典、逐张量向分配器申请新内存、再逐层重新绑定 `nn.Parameter`。这一路径带来两道致命阻碍：
1. **百毫秒至秒级的装载延迟**：哪怕只是一个 `30 KiB` 的控制微模型或几 MB 的领域适配补丁，走标准 Python 反序列化与框架加载器也要耗时数十至数百毫秒，无法满足在线高频策略热切换需求；
2. **`ACLGraph` 静态虚拟地址失效与重捕获风暴**：在昇腾 CANN 图模式下（见 [2.3 图捕获、分段编译与异步调度](../02-serving/03-graph-capture-and-async-sched.md) 与 [3.3 控制器、权重重切分与图地址稳定](../03-rl/03-weight-resharding-and-graph-stability.md)），`ACLGraph` 在捕获瞬间会将所有权重张量的设备虚拟首地址 `tensor.data_ptr()` 固化进底层任务描述符。一旦热更新分配了新张量改变了 `data_ptr()`，要么触发全部分桶（如 `S09` 的 `1..160` 八档解码图或 `openPangu` 的 `128..768` 六档 Prefill 图）长达数秒至数十秒的图重捕获停顿，要么直接读到旧内存甚至抛出 CANN `107025` 运行时异常。

#### 核心原理与架构设计

v6.0 直接借鉴并升华我们在 [3.3 节 R05 六桶常驻原位更新](../03-rl/03-weight-resharding-and-graph-stability.md)（`SixBucketResidentUpdater` 用 `flat_buf` + `p.set_(flat_buf.narrow(...))` 消除独立副本并保住采样图基址）中验证过的核心工程经验，构建**主机 `mmap` 零拷贝 + 设备常驻扁平槽原位 Delta 热更底座**：

1. **图捕获前预置常驻扁平权重槽（Resident Flat Weight Slots）**：在引擎启动、`ACLGraph` 预热捕获**之前**，按 512 字节对齐预先在 HBM（及主机 2 MiB 大页锁页内存）中划出固定基址的常驻策略与热补丁扁平池 `ResidentPolicyArena`，所有可变微模型槽位与可热更投影层通过 `set_()` 永久绑定至池内固定偏移区间，确保生命周期内基地址恒定：

$$
\forall v \ge 0:\quad \operatorname{data\_ptr}\!\big(W^{(v+1)}\big) \equiv \operatorname{data\_ptr}\!\big(W^{(v)}\big) = \text{ptr}_0 + \text{offset}
$$

2. **`mmap` 零拷贝平面格式（`TangoFlatWeights`）**：摒弃切碎的 Python 张量字典，所有 `< 50 KiB` 主机控制面微模型导出为带 64 字节固定魔数头（含 `schema_hash`、`arch_flags`、`crc32`）的连续内存映像。加载器仅执行一次 `mmap` 与指针强转校验，主机端装载耗时压至 **`< 15 us`**。
3. **流有序原位稀疏/低秩 Delta 热覆盖与双槽原子切换**：
   - 对设备端入图层的手术式权重微调，元编译器下发紧凑的稀疏坐标增量 $(I, \Delta V)$ 或低秩对 $(U, V)$，先异步 DMA 至独立设备暂存环，再在两轮 `ACLGraph` 回放间隙由单次达芬奇 AIV 向量核 `index_add_` / Cube `addmm_` **原位改写 `flat_buf` 内容**，通过流间 `aclrtEvent` 严格串行化「上一轮图读完 -> 原位写新值 -> 下一轮图开读」；
   - 对入图微网络分支，在常驻池内预置 $(S_0, S_1)$ 双缓冲槽，后台流写完空闲槽 $S_{1-b}$ 后，仅原位翻转一个 4 字节设备常驻 `int32` 索引张量 $b \leftarrow 1 - b$，实现**零重捕获、零停顿原子热切换**。

#### 适用场景与安全边界

- **适用条件**：`ACLGraph` / `NpuGraphEx` 常驻下的微策略权重刷新、手术式稀疏/低秩 Delta 热补丁、多领域投机草稿头或轻量 Adapter 在线秒切。
- **重捕获硬边界**：原位保址热更的前提是**张量形状、内存步长（Stride）、数据类型、量化分组粒度及算子分派路径完全不变**；若元编译器提出的变更改变了网络层宽或切换了底层算子融合分支，必须走离线旁路编译并通过 `npugraph_cache` 后台预热新图，严禁强行原位覆写不同布局的缓冲区。

#### 规划接口与落地路径

规划 `autotango/runtime/resident_arena.py` 及配套 C++/ACL 轻量扩展，向上对接 `PolicyAtom` 的 `micro_mlp_weights` 与 `delta_patch` 两类载荷，向下兼容 `vLLM-Ascend` 图捕获工作区与 `SixBucketResidentUpdater` 地址校验协议。

---

### 3.2 高密度 NPU 共享超分沙箱与 CoW 轻量快照

```mermaid
sequenceDiagram
    participant AG as 长驻多模态编程与元编译器 Agent
    participant ZYG as Pre_Device_Zygote 未开卡母进程
    participant COW as OverlayFS 写时复制快照工作区
    participant LEASE as 节点级脉冲 NPU 租约协调器
    participant NPU as 专用超分池物理昇腾卡

    AG->>ZYG: 基于当前构建态并发分叉 16 条候选搜索分支
    ZYG->>COW: 50 ms 以内创建 CoW 文件系统与零卡进程快照
    COW->>COW: ARM64 CPU 并行编译微模型 C_ABI 或昇腾算子且零占卡
    COW->>LEASE: 编译通过分支申请 50 至 200 ms 脉冲 NPU 验证租约
    LEASE->>NPU: 核验前序流已静止且 HBM 余量达标后授予设备可见锁
    COW->>NPU: 延迟初始化 NPU 上下文并执行数值验数与微基准计时
    NPU-->>LEASE: 进程退出且驱动确认计算流停止与 HBM 全量释放
    LEASE-->>AG: 回收卡租约转授下一分支并提交胜出快照丢弃失败分支
```

#### 解决什么问题

在 [7.2 openPangu Agentic RL 与十万级异构沙箱平台](../07-openpangu/02-openpangu-rl-and-sandbox.md) 中，`openPangu-sandbox-system` 通过在 K8s 资源清单中显式声明 `huawei.com/ascend-1980: "0"` 让 ARM64 编译环境常驻、仅在算子验证瞬间按需绑卡，实现了在线沙箱驻留超分 `> 10x`（Ascend 950DT 8 卡承载 104 个实例，达 `13:1`）与 NPU 利用率提升 `> 8x`。

然而，面向 v6.0 的长驻多模态编程智能体与 Astra 式元编译器（Search-as-Code），单条进化任务需要在数十秒内从同一工程状态并发分叉出 8–32 个候选补丁分支，分别编译微模型或昇腾算子并上卡微测。现有容器级沙箱在此暴露出两项瓶颈：
1. **进程冷启动与工具链导入重税**：每次新起独立子进程或克隆完整容器目录，仅 Python 启动、`import torch`、编译头文件加载与工作区拷贝就要消耗 `3–8 s`，远超 `< 50 KiB` 微模型几十毫秒的训练与测速本身；
2. **粗粒度外部锁缺乏亚秒级脉冲租约治理**：`openPangu-sandbox-system` 控制面本身不内置跨业务全局互斥选卡守护服务，业务脚本级文件锁难以安全调度毫秒级（`50–200 ms`）高频脉冲上卡请求。

#### 核心原理与架构设计

v6.0 在 `openPangu` 常驻零卡工作区架构之上，向下深化出**写时复制（CoW）状态分叉 + 延迟开卡 Zygote 母进程 + 节点级脉冲 NPU 租约守护进程**：

1. **严守驱动安全边界的 `Pre-Device Zygote` 进程快照**：
   - 在昇腾 CANN（与 CUDA 类似）底层驱动约束下，**一旦进程已调用 `aclInit()` 或 `torch.npu.set_device()` 打开了 `/dev/davinci*` 设备上下文，严禁直接执行操作系统 `fork()`**，否则子进程会继承损坏的驱动句柄导致死锁或段错误；
   - 因此，沙箱内置一个**预导入但未开卡的 `Pre-Device Zygote` 母进程**：预先将 Python 科学计算栈、AST 静态护栏检查器、`static_kernel_cache` 索引与 C/AscendC 编译器前端热加载进只读物理内存页，配合底层 `OverlayFS` / `btrfs` 轻量目录快照。当元编译器发起 16 路并行搜索时，Zygote 在 **`< 50 ms`** 内通过写时复制（CoW）分叉出 16 个隔离工作区进程在 ARM64 CPU 上零占卡并行构建，失败分支毫秒级直接销毁回滚。
2. **亚秒级脉冲 NPU 租约协调器（Pulse NPU Lease Daemon）**：
   - 仅当某条 CoW 分支在 CPU 上完成构建并通过 `V0` 静态护栏后，才向节点级守护进程 `PulseLeaseDaemon` 申请一张空闲卡（或满足显存水位隔离的同卡互斥槽位）的短脉冲租约（典型窗口 `50–500 ms`）；
   - 获准子进程在此时才首次调用设备初始化绑定目标卡、跑完精度门禁与计时微基准并立即退出进程；
   - **硬清卡回收门禁**：守护进程严格继承 [7.2 节 `LL-PANGU-RL-005`](../07-openpangu/02-openpangu-rl-and-sandbox.md) 红线——收到子进程退出或超采取消信号后，**必须轮询底层设备句柄与 HBM 账本确认在途核函数流已彻底排空、显存已 100% 归还**，方可将该卡租约授予队列中的下一个脉冲请求，从而在受控研发/进化池内将常驻沙箱密度从 `13:1` 推向 **`32:1–64:1`**。

#### 适用场景与安全边界

- **适用条件**：受信任的内部元编译器进化池、算子自动生成（`Tango-KIR`）微基准验证与多轮 CodeAgent 编译冒烟集群。
- **安全隔离红线**：
  1. **严禁开卡后 `fork()`**：`guard_v60_zygote_no_device_context` 在每次分叉前强制断言 `/dev/davinci*` 文件描述符集合为空；
  2. **物理分池铁律**：脉冲超分节点池必须与申请正整数卡的长稳预训练/生产推理独占池物理隔离，严禁向不受信任的外部公有云多租户裸露共享物理设备节点。

#### 规划接口与落地路径

在沙箱执行器侧规划 `PreDeviceZygoteServer` 与节点级 `AscendPulseLeaseDaemon`，向上承接 `ATOM-PANGU-RL-12` 与 `guard_pangu_rl_runtime_readiness_and_npu_release` 的控制契约，同时服务算子 `run-rsi` 与控制面 `PolicyAtom` 验证闭环。

---

### 3.3 旗舰 LLM、微模型与代码沙箱的异构 DAG 零拷贝编排

```mermaid
flowchart LR
    subgraph CTRL["异构 DAG 控制面 (仅传递 64B ArenaSliceHandle 句柄与完成围栏)"]
        SCH["异构 DAG 编排调度器 (支持 K-of-M 分叉级联取消与微模型投机预判)"]
    end

    subgraph DATA["统一零拷贝数据面 (消除重复 JSON / Base64 / 重分词往返)"]
        SHM["主机 2 MiB 大页只读封印共享内存 (memfd Arrow / 冻结 Token ID / EventTape)"]
        UVA["设备 HBM 与 MRv2 UVA / HIXL 统一缓冲 (KV 前缀块 / 多模态视觉特征张量)"]
    end

    LLM["旗舰推理节点 (vLLM-Ascend / openPangu)"] <-->|"零拷贝直读 Token IDs 与视觉嵌入"| DATA
    MIC["控制面微模型节点 (ARM64 NEON 20 us 以内)"] <-->|"缓存行直读特征块"| SHM
    SBX["同机/超节点 CoW 代码沙箱"] <-->|"F_SEAL_WRITE 只读映射输入 + 独立写回槽"| SHM

    SCH --> LLM
    SCH --> MIC
    SCH --> SBX
```

#### 解决什么问题

在多模态编程智能体与「搜索即代码」工作流中，一次复杂任务不再是单次 `Prompt -> Response`，而是由**旗舰大模型推理实例、多个控制/路由微模型、代码执行沙箱以及多模态观测器（如性能火焰图/UI 截图理解）**交织而成的数十跳异构有向无环图（DAG）。

当前业界普遍采用「HTTP + UTF-8 JSON / Base64 字符串」串联上述节点，在高频多跳循环下产生惨重的**序列化与重分词税**：
1. 就像 [3.3 节](../03-rl/03-weight-resharding-and-graph-stability.md) 中 R02 A 因主机逐张量字节序列化使刷新耗时高达 `26,164.9 ms`（占整轮 `56.6%`）一样，在多跳工具循环中把数万长度的上下文、几 MB 的 `EventTape` 剖析数组或多模态视觉张量反复编码为 JSON/Base64 字符串通过 Socket 拷贝，每跳白白消耗 `20–150 ms` 的 CPU 与内存带宽；
2. 更严重的是，文本级 JSON 往返迫使网关与推理引擎在每一跳重新执行 BPE 分词——正如 [7.2 节 `TrajectoryTree`](../07-openpangu/02-openpangu-rl-and-sandbox.md) 所警示的，跨轮次重分词极易引发边界 Token 合并漂移，直接破坏前缀缓存（Prefix Cache）命中率与强化学习动作掩码对齐！

#### 核心原理与架构设计

v6.0 将异构智能体工作流重构为**控制句柄与零拷贝共享内存数据面彻底分离的异构 DAG 编排器（`HeteroDAGOrchestrator`）**：

1. **64 字节轻量描述符控制流（Descriptor-Only Control Plane）**：DAG 节点间通过 Unix Domain Socket 或无锁环形队列仅交换固定 64 字节的 `ArenaSliceHandle`（含 `arena_id`、`byte_offset`、`byte_len`、`dtype`、`shape_digest`、`producer_event_id`），彻底消灭大体积负载的用户态/内核态多次拷贝。
2. **主机 `memfd` 大页封印池与设备 UVA/HIXL 直通数据面**：
   - **主机侧零重分词与 Arrow 列式直读**：输入文本在入口网关（如 `Omni-Proxy` 8 线程安全边界并行 BPE）仅分词一次，生成的冻结 `int32` Token ID 数组、结构化代码 AST 表与沙箱标准输出直接写入基于 2 MiB 大页的 `memfd` 共享内存段，并在生产者写毕瞬间施加 `fcntl(F_SEAL_WRITE)` **内核级只读封印**。同机微模型、沙箱与推理进程直接通过虚拟内存映射零拷贝读取，既杜绝重分词前缀漂移，又从操作系统层面防止沙箱恶意或意外篡改推理引擎正在读取的缓冲区；
   - **设备侧多模态特征与 KV 零落地流转**：同机或 Atlas A3 / 950 超节点内部的多模态编码器输出张量与预填充 KV 页常驻 HBM 或 `MRv2` 统一虚拟寻址（UVA）锁页槽，跨进程通过 CANN IPC 共享句柄或 `HIXL` / HCCS 单边传输直达下游推理节点，全程不退回 Python 字符串层。
3. **DAG 级联背压与 K-of-M 亚毫秒取消传播**：当上游微模型判定某分支无望或 `K-of-M` 超采样已收齐 $K$ 个有效终态时，编排器沿 DAG 有向边瞬时广播 `cancel_fence`，同步中止在途 Decode 生成并通知 3.2 节的 `PulseLeaseDaemon` 回收下游沙箱排队租约。

#### 适用场景与安全边界

- **适用条件**：单机多卡或超节点内部署的 AutoTango 多 Agent 协同进化、多模态代码诊断以及高吞吐 Agentic RL 采样闭环。
- **跨网与隔离边界**：当沙箱位于跨公网或不可信远端集群时，数据面自动降级为紧凑二进制 Arrow Flight / Protobuf 流（经 `/ws/tcp` 半关闭排空隧道传输，严守 [7.2 节](../07-openpangu/02-openpangu-rl-and-sandbox.md) 客户端共享 `nf_conntrack` 表 `50%` 容量预算公式）；任何跨进程设备 IPC 句柄必须绑定生产者代次租约，严禁裸传设备虚拟地址整数。

#### 规划接口与落地路径

规划 `autotango/runtime/dag_orchestrator.py`，统一封装本机 `memfd` 只读封印池与远端二进制流回退协议，并与 `TrajectoryTree` 冻结 Token 增量格式及 `StructuredHandoffPackage`（见 [5.3 排障与多 Agent 协同](../05-guides/03-troubleshooting-and-multi-agent.md)）无缝衔接。

---

### 3.4 在线低开销白盒激活与注意力探针（White-box Telemetry Hook API）

```mermaid
flowchart LR
    subgraph NPU["NPU 设备端 · ACLGraph 图内零阻塞采样 (严格只读源张量)"]
        FWD["前向计算流 (RMSNorm / 注意力 / MoE Gate)"]
        RED["融合或隔步 AIV 轻量归约 (每层仅提炼 8 个标量统计素描)"]
        RING["固定基址 MRv2 UVA 环形槽 (64 槽 x 4 KiB = 256 KiB, data_ptr 恒定)"]
        FWD -->|"步计数器 mod K_stride == 0"| RED --> RING
    end

    subgraph HOST["主机异步诊断面 (零 .item() 隐式同步, 稳态开销不超 1.5%)"]
        READ["异步轮询已完成步事件后读取 4 KiB 摘要槽"]
        DIAG["诊断与元编译器 Agent (定位注意力熵坍塌 / 激活尖峰 / 专家基尼突跳层)"]
        ACT["生成结构化 Query.signals 检索 PolicyAtom 或触发分层混合精度回退"]
        RING -.->|"DMA / UVA 异步可见"| READ --> DIAG --> ACT
    end
```

#### 解决什么问题

在预训练、长上下文推理与异步强化学习中，许多棘手故障在系统表层指标（吞吐、显存水位）上毫无征兆，其真实病灶隐藏在**模型内部表示层**：例如异步 RL 在策略滞后放大时特定层的注意力熵骤降引发无限重复工具调用死循环、MoE 某几层门控输出坍塌到极少数专家、或者如 [7.3 节 `W4A8C8` 混合精度实践](../07-openpangu/03-openpangu-inference-system.md) 所揭示的第 `42`、`43` 等末端敏感层出现激活离群尖峰导致长程推理退化。

目前昇腾生态的主流精度诊断工具（如 [1.9 预训练排障指南与生态文档索引](../01-pretraining/09-pretraining-pitfalls-and-docs.md) 介绍的 `msprobe` 全量或统计量张量 Dump）面向**离线重现排障**设计：开启钩子通常会打断 `ACLGraph` / `TorchAir` 整图捕获，或插入类似 `aten._local_scalar_dense`（`.item()`）的阻塞式主机同步与大体积磁盘落盘，导致端到端步时膨胀 `2x–20x`。结果线上服务与长稳 RL 被迫处于「黑盒盲飞」状态——诊断智能体只能看到任务最终超时或得分为零，却拿不到任何逐层白盒证据来合成靶向修复策略。

#### 核心原理与架构设计

v6.0 将重型离线 Dump 演进为 **`ACLGraph` 原生兼容的在线低开销白盒激活与注意力探针（White-box Telemetry Hook API）**：

1. **图内零同步的设备端向量素描归约（In-Graph AIV Epilogue Sketch）**：绝不向主机拷贝 `[B, S, H]` 原始激活张量（单层即达数十至数百 MiB），而是在指定采样步距 $K_{\text{stride}}$（由设备常驻步计数器控制）通过轻量 AIV 归约核或算子尾声（Epilogue），为每层提炼仅 **8 个 `float32` 标量摘要**（每层 `32 B`，100 层大模型单步总计仅 **`3.2 KiB` < `4 KiB`**）：
   - 激活幅值健康度：层输出 `max_abs`、`rms_norm` 与 `nan_inf_bitmap`；
   - 注意力分布健康度：采样头注意力近似香农熵均值 `attn_entropy_sketch` 与首帧汇聚占比 `sink_token_mass`；
   - 稀疏路由与量化健康度：MoE 门控 Top-1 集中度（或基尼系数近似 `moe_gini_sketch`）、动态量化截断率 `quant_clip_ratio` 及跨层残差余弦增量 `hidden_cosine_delta`。
2. **固定基址 `MRv2` UVA 环形缓冲区异步导出**：
   - 在图捕获前预先分配一块大小恒定为 $64\text{ 槽} \times 4\text{ KiB} = \mathbf{256\text{ KiB}}$ 的 `MRv2` 统一虚拟寻址（UVA）锁页环形缓冲区（不支持 UVA 的机型则在主步末尾由低优先级侧流执行单次 `4 KiB` `aclrtMemcpyAsync`）；
   - 图内写地址由设备端标量步号按位与 `(step_idx & 63) * 4096` 直接寻址在固定 `data_ptr()` 缓冲内，**全程零 `.item()` 阻塞同步、100% 兼容 `ACLGraph` / `NpuGraphEx` 静态图回放**；
   - 主机侧诊断线程仅在主计算流完成事件置位后异步消费已封口槽位，稳态端到端吞吐损耗严格控制在 **`<= 1.5%`**。
3. **白盒信号直驱 `Tango-HGR` 与靶向修复**：诊断 Agent 实时解析 `4 KiB` 白盒摘要流，一旦捕获「第 42 层 `quant_clip_ratio` 突增伴随 `attn_entropy_sketch` 坍塌」或「某会话连续 8 步隐藏态余弦增量趋零（复读死循环）」，立即将其编码为标准诊断信号（如 `"layer_outlier_clip"`, `"moe_routing_collapse"`, `"decode_loop_stall"`）填入 `autotango/training/contracts.py` 的 **`Query.signals`**，检索或由元编译器合成靶向修复动作（如单层精度回退 `INT8/BF16`、提前终止死循环轨迹回收沙箱卡、或注入路由温度微调补丁）。

#### 适用场景与安全边界

- **多流并发读写安全红线**：深刻吸取 [7.3 节](../07-openpangu/03-openpangu-inference-system.md) 图捕获下采样侧流与 `mHC` 写入发生数据竞争的工程教训——白盒探针内核对主干前向激活张量**严格只读（Read-Only）**，且主干流复用该激活缓冲前必须等待探针归约完成事件，绝不允许引入任何改变主干计算结果或随机数种子状态（`torch.npu.manual_seed`）的副作用。
- **开销自适应降频与隐私脱敏**：若短序列极高吞吐场景下监测到探针开销接近 `1.5%` 红线，设备端自动倍增采样步距 $K_{\text{stride}} \leftarrow 2 K_{\text{stride}}$；探针仅输出二阶统计矩与信息熵标量，零原始用户文本或 Token 序列外泄，天然符合 `autotango` 存储层 `sanitize_text` 安全审计规范。

#### 规划接口与落地路径

规划 `autotango/runtime/whitebox_probe.py`（`WhiteboxTelemetryRing` 与 `GraphSafeProbeHook`），输出的标准化异常信号直接对接 `TrainingHGR` 检索器 `Query.signals` 字段与 Studio 训练/推理快照面板。

---

## 4. 分阶段演进路线图、接口衔接与验收门禁

AutoTango v6.0 拒绝「推倒重来式」的激进重写，严格遵循渐进式、可证伪、每阶段均可退回 v5.2 确定性基线的三阶段工程演进路线：**第一阶段（`v6.0-alpha`）**在现有 Python 与 C-ABI 边界冻结 `PolicyAtom` 契约，在 `V1` 轨迹回放与留出校准集上跑通 RL、Serving 与混合 Surrogate 三条闭环；**第二阶段（`v6.0-beta`）**攻克昇腾设备端常驻扁平槽原位 Delta 热更与 Pre-Device Zygote 脉冲超分沙箱，在真实 Ascend 910B2 集群上完成 `ABBA` 反序配对 `V2` 实证并解锁 `LL-TRAIN-004` 成熟度晋级；**第三阶段（`v6.0-GA`）**全面落地异构 DAG 零拷贝编排器、图内白盒激活探针与跨平台语义策略注册中心。

```mermaid
flowchart LR
    subgraph P1["Phase 1 · v6.0-alpha (契约与 V1 回放闭环)"]
        A1["冻结 PolicyAtom / InvarianceContract 与 C-ABI 规范"]
        A2["RL 冷启动分位数微模型 + Serving KV/S09 动态预算 V1 回放"]
        A3["物理先验 + 残差混合 Surrogate (锁定新版 ruler.sha256)"]
        A1 --> A2 --> A3
    end

    subgraph P2["Phase 2 · v6.0-beta (910B2 V2 配对实证与热更底座)"]
        B1["ResidentPolicyArena 保址原位 Delta 热更 (0 次图重捕获)"]
        B2["Pre-Device Zygote + CoW 快照 + 脉冲 NPU 租约沙箱"]
        B3["Ascend 910B2 反序 ABBA 配对 V2 回执与 LL-TRAIN-004 晋级"]
        B1 --> B2 --> B3
    end

    subgraph P3["Phase 3 · v6.0-GA (零拷贝 DAG、白盒探针与全栈注册表)"]
        C1["异构 DAG 零拷贝编排器 (memfd 只读封印 + UVA/HIXL)"]
        C2["ACLGraph 兼容在线 4 KiB 白盒激活与注意力探针"]
        C3["Tango-HGR 五通道语义微模型/工具注册中心 (910B2/A3/950)"]
        C1 --> C2 --> C3
    end

    P1 ==>|"通过全部 V0/V1 护栏与留出交叉验证"| P2
    P2 ==>|"通过 910B2 真机 100% 数值等价门禁"| P3
```

所有规划模块在准入各里程碑分支前，必须逐项通过表 4-1 所列的硬性定量验收门禁（任何一项触碰安全否决线即自动回滚至 v5.2 静态策略）。

**表 4-1：AutoTango v6.0 三阶段演进定量验收指标（KPI）与一票否决安全红线**

| 演进阶段 | 核心交付模块 | 定量性能与精度目标（Acceptance KPI） | 一票否决安全红线（Hard Veto Gate） |
| :--- | :--- | :--- | :--- |
| **`v6.0-alpha`** | `PolicyAtom` 与热插拔 C-ABI | 单策略载荷 `<= 50 KiB`；鲲鹏 ARM64 单核单次推理 P99 `<= 20 us`；熔断回退耗时 `<= 1` 调度步 | 出现任何堆内存泄漏、未捕获 `NaN/Inf` 或试图绑定数据面钩子 |
| **`v6.0-alpha`** | RL 冷启动慢轨迹微模型（靶点一） | 掩盖历史 `prompt_key` 的未知领域留出集上慢轨迹 **`Recall@10% >= 70%`** | 违反 `rl_evo.check_equivalence` 任一检查项（`ppo_gae` / `grpo` / `kl` / `conv_reset` / `policy_version`）或 `move_billing` 账目失衡 |
| **`v6.0-alpha`** | 混合 Surrogate 代价模型（靶点四） | 整组留出全深训练步时 **MAPE `< 5.0%`**（v5.2 基线 `13.3831%`），**Spearman `>= 0.96`**（v5.2 校准后 `0.9198`） | 违背物理理论硬下界 $T_{\text{phys\_floor}}$、未锁定 `ruler.sha256` 跨标尺混比、或绕过 `LL-TRAIN-004` 虚报等级 |
| **`v6.0-beta`** | Serving KV 分级与动态 SLO（靶点二） | 910B2 反序 `ABBA` 实测潮汐多轮负载 TTFT 或有效吞吐较静态基线净增 `>= 10%` | `S09` **15/15 项护栏任一低于 `0.95x`**、贪心逐位置 Token 一致率 `< 100.00%`、或破坏 `StoreLedger` 全 TP 围栏 |
| **`v6.0-beta`** | MoE 前瞻热点与自适应 `FlexMoE`（靶点三） | 倾斜路由基准下第一波空算与第二波暴露气泡合计削减 `>= 15%` | 发生任何超载丢 Token、零余量 Rank 单边跳过集体通信死锁、或跨拓扑首 Token 路由分歧 |
| **`v6.0-beta`** | 常驻扁平槽原位 Delta 热更底座 | 主机 `mmap` 装载 `<= 50 us`；设备端原位稀疏补丁刷新 `<= 500 us`；热更前后 **`ACLGraph` 重捕获次数 `= 0`** | `tensor.data_ptr()` 发生偏移、触发 CANN `107025` 错误或读写未加流间事件栅栏 |
| **`v6.0-beta`** | Zygote + CoW + 脉冲 NPU 超分沙箱 | Pre-Device Zygote 分叉耗时 `<= 50 ms`；共享研发池常驻沙箱密度达 **`>= 32:1`** | 开卡后违规 `fork()`、或前序超时任务流与 HBM 未 100% 排空即提前转授卡租约 |
| **`v6.0-GA`** | 异构 DAG 零拷贝编排与在线白盒探针 | 多跳工具/多模态特征传递消除 JSON 往返拷贝；图内白盒探针稳态吞吐损耗 **`<= 1.5%`** | 共享内存漏加 `F_SEAL_WRITE` 只读封印、探针触发 `.item()` 隐式主机同步或改写前向激活 |

为确保研发落地期间与现有代码库平滑咬合，表 4-2 给出了 v6.0 全部规划组件对 AutoTango v5.2 现有核心 Python 模块的精确接口映射关系。

**表 4-2：AutoTango v6.0 规划组件与 v5.2 现有代码库模块接口衔接矩阵**

| AutoTango v5.2 现有源码模块 | v5.2 既有核心类型与函数锚点 | v6.0 规划扩展内容与向后兼容契约 |
| :--- | :--- | :--- |
| `autotango/training/contracts.py` | `FSIR`、`Atom`、`Posterior`、`Receipt`（**已预留 `active_hooks: Tuple[ID, ...]`**）、`Query`（**已预留 `signals: Tuple[ID, ...]`**） | 新增冻结数据类 `PolicyAtom` 与 `InvarianceContract`；真机评测时将生效的 `policy_id@digest` 直接填入既有 `Receipt.active_hooks`，保持 `autotango.fsir.v1` 线格式零破坏 |
| `autotango/kb/training_hgr.py` | `TrainingHGR`、`_clamp_posterior_maturity`（强制 `LL-TRAIN-004`）、`_TRAINING_SYNONYMS`、`_TRAIN_HW_AXES` | 新增第五通道「16 维工作负载分布指纹余弦匹配」与 `PolicySemanticRegistry`；原封不动复用 `_clamp_posterior_maturity` 将无 `V2/V3` 回执的 `PolicyAtom` 封顶在 `L1_PATTERN` |
| `autotango/serving/serving_evo.py` & `des_simulator.py` | `ServingFSIR`、`check_guardrails`（`0.95x` 地板校验）、`GuardReport`、`pareto_evolve`、`RadixTree`、`_simulate_profile` | 在 `RadixTree` 与 `_simulate_profile` 暴露 `serving.kv_tier_evict_prefetch` 与 `serving.slo_chunk_budgeter` 回调槽；复用 `check_guardrails` 作为离线准入门禁并衍生在线 `0.97x` 滑窗断路器 |
| `autotango/rl/rl_evo.py` & `rl_simulator.py` | `RLFSIR`、`check_equivalence`、`EquivalenceGate`、`NumericalReplay`、`PolicyVersion`、`simulate_rl` | 在 `simulate_rl` 挂载多轮冷启动耗时预测钩子 `rl.tail_admission_scorer`；将 `check_equivalence`（校验 `ppo_gae`、`grpo`、`kl`、`conv_reset`、`policy_version`）固化为不可绕过的 `V0/V1.5/V2` 数值红线 |
| `autotango/training/virtual_runtime/op_lut.py` & `profiler.py` | `HardwareOpLUT.for_arch("Ascend910B2", calibrated=True)`、`VirtualAscendProfiler.profile`、`ruler.sha256` | 在 `HardwareOpLUT` 与 `VirtualAscendProfiler` 区间归并层挂载可选的 `HybridResidualModel`；未显式开启时 100% 保持既有 86 样本输出与 `ruler.sha256` 校验值不变 |

至此，本书第四部分完整走过了 AutoTango 从单算子调度基因（`Tango-KIR` / `Tango-EGIR`）、训推全栈统一中间表示（`FSIR` / `ServingFSIR` / `RLFSIR`）、四通道混合图检索（`Tango-HGR`）、虚拟拦截与 910B2 Sim2Real 校准，直至 v6.0 面向元编译器与可学习控制策略的下一代演进蓝图。下一部分（[5.1 快速上手与 CLI 全景指南](../05-guides/01-quickstart-and-cli.md)）将回到当前 v5.2 可直接运行的工程代码，手把手演示如何在本地与真实昇腾集群上复现全栈检索、虚拟仿真与闭环进化实验。
