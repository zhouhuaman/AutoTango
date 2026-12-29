# 7.3 openPangu 超节点推理与 GenRec-Infer 实践

同样是把在线推理的等待时间压到交互阈值之内，面向多轮长文档办公的 505B 混合注意力大模型与面向十万级并发召回的 1B 生成式推荐模型，面对的是两套截然不同的状态拓扑与硬件瓶颈。前者在 Atlas 900 A3 超节点上运行 `openPangu-2.1-Pro`（505B），单条会话横跨数万至数十万上下文，调度器必须先算清前缀在 HBM、本机 DDR 与远端节点 DDR 中各命中多少块、如何在丢弃大体积线性卷积历史后只回退 256 个 Token 安全重建状态，以及如何把专家路由的 `800 μs` 主机统计空泡藏进定长第一波矩阵乘；后者在昇腾 950（及 Atlas A2 对照平台）上运行 `openPangu-1B-Rec`，单次请求通过「1 次 Prefill + 2 次 Decode」在百毫秒内吐出三段语义 ID（SID）组成的高宽 Beam Search 候选树，核心矛盾转向如何让上百条活跃候选零拷贝共读同一份用户历史 KV、用在线对数配分函数（LSE）无损合并私有后缀注意力，并在受限商品目录与紧凑图回放之间消除每一次多余的主机同步。

承接 [0.1 昇腾达芬奇微架构与 Roofline 模型](../00-foundations/01-ascend-hardware-architecture.md)、[2.2 分级 KV 卸载、PD 分离与 SLO 治理](../02-serving/02-kv-offload-pd-and-slo.md)、[2.7 MoE 专家并行与动态负载均衡推理](../02-serving/07-moe-ep-and-eplb-serving.md) 以及 [4.2 全栈知识库、Atom 与 7-Slot 护栏](../04-rsi-architecture/02-knowledge-base-and-guards.md)，本章基于 `openPangu-inference-system`（上游基线提交 `8db52c20c540`）与 `openPangu-genrec-Infer`（上游基线提交 `80cf94165cf2`）的技术报告与实仓实现，系统拆解两套推理栈的架构耦合、数学不变量与工程边界，并给出其在 AutoTango 服务层中间表示 `ServingFSIR` 中的 `ATOM-PANGU-SERVE-01..16`、`LL-PANGU-SERVE-001..008` 与可执行防呆护栏映射。涉及底层算子核内流水（如 Grouped SFA、Lightning Indexer 与 Mega mHC）的达芬奇微架构重写细节，可与 [7.4 openPangu-op 昇腾核心算子重写与 Tango-KIR 映射](04-openpangu-ascend-ops.md) 对照阅读。

---

## 1. 双栈总体架构、基准口径与跨模块耦合路线图

展开单项优化之前，需要先建立两套系统在全局控制流与数据流上的模块咬合关系。`openPangu-inference-system` 与 `openPangu-genrec-Infer` 虽然都建立在 `vLLM` / `vLLM-Ascend` 生态之上并接入了 Mooncake 分布式内存池，但二者的**最小调度单位**与**跨阶段状态契约**完全不同，任何性能指标与配置参数都不能脱离各自拓扑直接互换。

1. **`openPangu-inference-system`（Atlas 900 A3 超节点长上下文多轮推理栈，基线 `8db52c20c540`）**
   - **网关与池化前缀层（`Omni-Proxy` + `Pangu-Fusion`）**：请求进入 `Omni-Proxy` 后，先经 8 线程安全边界并行 BPE 分词生成共享 Token IDs，省去 Prefill/Decode 重复分词开销；随后调度器综合各 Prefill 实例的 HBM 命中、本机 DDR 命中与跨机 DDR 命中（`100 / 90 / 80` 阶梯折算）、排队积压与在途请求底噪执行 `work-aware` 缓存亲和路由。底层 `Pangu-FusionPool` 将多台 Prefill 与 Decode 节点的 Host DDR 聚合为统一前缀池，并由 `Pangu-FusionComm` 利用 MLA 完整 KV 跨卡同构特性，通过机内分片 H2D 加 HCCS `HcclAllGatherV` 把主机到设备搬运总量压缩至 `1/N`；配合混合模型 `MoME` 层的 **256-Token 回退重算**，持久缓存池只需保存注意力 KV 页而彻底剔除逐块膨胀的卷积状态。
   - **Prefill 执行层（`FelixCP` + `FlexMoE` + 六档 `FULL` 图）**：面对长输入或低命中请求，`FelixCP` 在层间维持连续序列并行（SP），在层内为 DSA 切换首尾镜像配对的 Zigzag 上下文并行（CP）、为 SWA 保留本地全头 SP、为 MoME 仅用 `AllToAllV` 交换同请求上游 `K-1` 个卷积边界位置；进入 MoE 层后，`FlexMoE` 先发射固定预算 $a = \lfloor 1.1 T K \rfloor$ 的第一波 `gather1 + FFN_part1` 盖住约 `800 μs` 的 `D2H + Host` 计数解析空泡，再让真实超额尾段 `FFN_part2` 与 `combine_part1` 重叠。面对高命中后的短余长请求（70% 以上余长 `< 1024`），Prefill 切换至 `128..768` 六档 `FULL` ACLGraph 并用独立无效 `PAD` 槽隔离补齐行，辅以图产物、静态 Kernel 与 `pre-PWAL` 权重三级冷启动缓存。
   - **PD 交付、Decode 执行与可观测层（`MultiConnector` + `W4A8C8` + `Omni-Inference` + `Omni-Trace`）**：Prefill 与 Decode 实例（如 `2P8-1D8` 或 `4P8-1D8`）通过 `LLMDataDist`（顺序拉取或并行推送）完成当轮 KV 交付，且其生命周期与 `NPUMooncakeStoreConnector` 的后台落池账本 `StoreLedger` 严格解耦。Decode 侧启用 `Attention DP + MoE EP` 与 `MTP7` 投机解码，叠加 `W4A8C8` 分层混合精度量化（505B 权重从 `517 GB` 压至 `270 GB`，DSA/SWA 有效 KV 压至 `786 / 656 B/token`）、DSA 主侧双流并发、`QLI / SFA / Mega mHC` 融合算子、`MRv2` UVA 异步调度与 `NpuGraphEx` 图优化；全链路排队、搬运与计算耗时最终由 `Omni-Trace` 按归一化请求号执行成对时间戳归因。
2. **`openPangu-genrec-Infer`（昇腾 950 亲和的生成式推荐推理栈，基线 `80cf94165cf2`）**
   - **时域 PD 分离与用户级二级缓存层（`GR-Cache` / `LiteCache` + `LiteTransfer`）**：生成式推荐围绕「用户 ID + 0.1K–10K 历史行为序列」工作。系统在低峰期离线预计算用户历史 KV 存入 Mooncake DRAM 二级池（L2），高频活跃用户驻留 HBM 一级缓存（L1）并以**完整用户（含未填满的末尾半页）**为单位做整进整出 LRU 管理；在线未命中时触发近线 Prefill，与前置召回、粗排及特征准备并行重叠。跨层换入时，`LiteTransfer` 将离散物理页按「用户 + 层」聚合批量提交，并在整图设计中通过 `ExternalEvent` 建立主机拉取线程到设备计算流的逐层就绪栅栏（公开单机演示则收缩于同步 Eager `openpangu_sync` 边界）。
   - **受限 Beam Search 引擎与分离注意力层（`GR-Engine` + `LiteAttention`）**：一次推荐生成固定经历 1 步 Prefill 与 2 步 Decode，产出三段语义 ID `(a, b, c)`。`async_beam_search` 将三步合并为单次引擎生命周期，将存活路径、累计 FP32 对数概率与父指针常驻 NPU，每步先按 CSR 稀疏合法商品目录过滤（可选 `SIDLMHead` 紧凑投影）再做动态宽度（$w_t \in [1, 256]$）Top-K 选择。`LiteAttention` 让同一用户的所有候选共享唯一一份分页历史 KV，仅为 3 步生成后缀维护按活跃宽度连续排布的私有 `[B, W, H_kv, S, D]` 缓冲区，通过在线 Softmax LSE 权重精确合并两段注意力，并在非末步按请求内局部父索引无别名重排私有历史。
   - **多流限核、精简调度与图编译层（`GR-Scheduler` + `Jagged ACLGraph / TorchAir`）**：针对小参数推荐模型单流难以吃满昇腾 950 算力的问题，调度器支持按流划分 Cube/Vector 核配额并用独立拷贝流异步回传最终 SID；`LiteScheduler` 针对定步生成裁掉通用持久化批重排与冗余元数据构造（预处理从 `5.5 ms` 降至 `2.5 ms`）；图执行层通过 Jagged 紧凑 TND 拼批消除逐用户对齐空行，并以 `(num_tokens, B, W_in, generation)` 复合签名隔离不同 Beam 几何的 `ACLGraph`（另提供独立门控的 `TorchAir` 图编译路径）。

```mermaid
flowchart TD
    subgraph A3["openPangu-inference-system · Atlas 900 A3 超节点 505B 长上下文栈 (8db52c20c540)"]
        PXY["Omni-Proxy · 8线程安全BPE预分词 + 100/90/80缓存亲和 work-aware 路由"]
        POOL["Pangu-Fusion · FusionPool跨机DDR全局池 + StoreLedger围栏 + FusionComm 1/N AllGatherV"]
        MOME["MoME 256-Token 回退重算 · 仅持久化DSA/SWA页, 单层单活动状态块"]
        PRE["Prefill 实例 (TP16 / SP+CP+EP) · FelixCP镜像均衡 + FlexMoE两段掩盖800us + 六档FULL图"]
        DEC["Decode 实例 (DP16+EP16+MTP7) · W4A8C8混合精度 + DSA双流/融合算子 + MRv2异步UVA"]
        TRC["Omni-Trace · encode/prefill/decode 跨角色请求归一与成对时间戳归因"]

        PXY --> PRE
        PXY <--> POOL
        POOL <--> MOME
        MOME --> PRE
        PRE -->|"LLMD 拉取/推送 (与落池账本解耦)"| DEC
        POOL <--> DEC
        PRE --> TRC
        DEC --> TRC
    end

    subgraph GR["openPangu-genrec-Infer · 昇腾 950 生成式推荐 1B 推理栈 (80cf94165cf2)"]
        TPD["时域PD分离与 GR-Cache · 离线/近线Prefill + HBM L1整用户LRU + Mooncake DRAM L2 (EKPool)"]
        LTR["LiteTransfer · 用户按层页聚合批量H2D + 整图逐层 ExternalEvent 栅栏 (公开样例走同步Eager)"]
        ENG["GR-Engine · 1P+2D请求合一 async_beam_search + CSR目录受限TopK + 动态Beam宽度 (1..256)"]
        LAT["LiteAttention · 单份分页共享Prompt KV + 连续私有后缀Bank + 在线Softmax LSE精确合并"]
        SCH["GR-Scheduler & 图编译 · 多流限核权衡 + LiteScheduler精简预处理 + Jagged复合签名ACLGraph/TorchAir"]

        TPD --> LTR
        LTR --> ENG
        ENG --> LAT
        LAT --> SCH
    end
```

引用上游性能数据时，必须严格区分不同负载与硬件拓扑的基准口径。在 `openPangu-inference-system` 技术报告中，A3 超节点的三组核心指标分别对应**单请求极限时延（单机混部）**、**单物理卡解码吞吐（`2P8-1D8` 分离）**与**多轮办公首字体验（`4P8-1D8` Work 负载）**，三者的模型版本、量化位宽、并行拓扑与批次规模同时变化，严禁跨表拼凑单因子消融收益。

**表 1-1：Atlas 900 A3 超节点 `openPangu-2.1-Pro`（505B）三组官方基准与口径边界**

| 基准场景与负载特征 | 部署拓扑与并发口径 | 对照基线（Pro-630） | 当前版本（Pro） | 核心收益与归因边界说明 |
| :--- | :--- | :--- | :--- | :--- |
| **单请求极限低时延**（输入 `128K` + 输出 `1K`） | 单机 `PD-mix`（8 物理卡 / 16 逻辑 Rank，`TP16`），全局并发 `1` | `W8A8C16` · TPOT = **`9.55 ms`** | `W4A8C8` · TPOT = **`4.80 ms`** | TPOT 加速 **`1.99x`**（单 Token 耗时减少 `49.74%`）；模型版本、量化与运行时共同演进，不能单独归因于 INT4 权重 |
| **高吞吐解码基准**（输入 `128K` + 输出 `8K`） | `PD 分离`：单张**物理 A3 卡**承载 `BatchSize = 24`（每逻辑 Rank `12` 条序列） | `2P16-1D32` · TPOT = `18.1 ms`，TPS = **`1326 tok/s/NPU`** | `2P8-1D8` · TPOT = **`12.5 ms`**，TPS = **`1920 tok/s/NPU`** | 单物理卡吞吐满足 $24 \times 1000 / 12.5 = 1920$，提升 **`1.45x`**；切勿将 16 个逻辑 Rank 误计为 16 张物理卡或乘上 Prefill 卡数 |
| **Work 多轮办公负载**（总请求率 `4 QPS`，均长 `46K`） | `PD 分离`（10,144 条真实分布：`20K–50K` 5191 条、`50K–100K` 2609 条，两桶占 **`76.9%`**） | `4P8-1D16` · 命中率 `84%`，TTFT `2504 ms`，TPOT `21 ms` | `4P8-1D8` · 命中率 **`94%`**，TTFT **`460 ms`**，TPOT **`8.4 ms`** | 全系统端到端 TTFT 缩短 **`5.44x`**（省 `2044 ms`）。其中池化协同贡献命中率 **`+10%`**、TTFT **`-440 ms`**；Prefill `FULL` 图相对 Eager 为 **`536 -> 460 ms`**（`-14.18%`），分项无共同基线不可相加 |

与之对照，`openPangu-genrec-Infer` 围绕 `openPangu-1B-Rec`（`Beam Width = 128`，生成 3 个 SID Token）在 Atlas A2 与昇腾 950 单卡上给出了从向量化 Beam Search 基线到 `v1`、`v2`、`v3` 的四代演进实测（表 1-2）。阅读该表有两个关键口径细节：第一，报告表 1 中的性能优化基线 E2E 恰好等于表 7 的 `E2E v1`，且数值严格等于 `Prefill + Decode`（即表 1 单列的 `KV 拉取` 耗时已包含在分段统计内，不得二次累加）；第二，昇腾 950 在 `1K` 序列上已达 **`27 ms`**，而在 `10K` 序列上 `v3` 为 **`114 ms`**，距业务图谱提出的 `< 100 ms` 目标仍高出 `14 ms`，其中 Prefill 占 `94 / 114 = 82.46%`，继续压降 `10K` 尾延迟的首要矛盾仍在历史 Prefill 暴露时间。

**表 1-2：`openPangu-1B-Rec`（`Beam Width = 128`）在 Atlas A2 与昇腾 950 上的版本演进实测（单位：ms）**

| 硬件平台 | 输入序列长度 | 向量化 Baseline | `E2E v1`（减调度 + 用户级 KV，含独立列出的 KV 拉取） | `E2E v2`（叠加 `LiteAttention`） | `E2E v3`（叠加请求合一 + 异步 + 受限生成） | `v3` 分段（`Prefill` + `Decode`） | 相对 Baseline 总降幅 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Atlas A2** | `1K` | `822` | `230`（P=`29`, KV=`5.87`, D=`201`） | `169` | **`46`** | `24` + `22` | **`94.4%`**（`17.87x`） |
| **Atlas A2** | `10K` | `3951` | `1330`（P=`268`, KV=`61.91`, D=`1062`） | `513` | **`261`** | `230` + `31` | **`93.4%`**（`15.14x`） |
| **Ascend 950** | `1K` | `403` | `108`（P=`17`, KV=`2.58`, D=`91`） | `92` | **`27`** | `11` + `16` | **`93.3%`**（`14.93x`） |
| **Ascend 950** | `10K` | `1709` | `499`（P=`161`, KV=`27.2`, D=`338`） | `313` | **`114`** | `94` + `20` | **`93.3%`**（`14.99x`） |

**表 1-3：两套推理系统核心机制依赖、协同与互斥冲突矩阵**

| 核心技术模块 | 所属系统与作用层 | 强依赖前置条件 | 协同增效组合 | 互斥或错误使用红线 |
| :--- | :--- | :--- | :--- | :--- |
| **FusionPool + FusionComm `1/N` 搬运** | A3 推理 · 存储通信层 | MLA 跨 TP Rank 共享同构完整 KV；`>48` 块触发规划 | `Omni-Proxy` 三级缓存折算路由、`MoME` 256-Token 回退 | 用 LLMD 发送完成代替 `StoreLedger` 全 TP Rank 落池围栏；TP 组内单边开启 `TE_ENABLE` |
| **MoME 256-Token 回退重算** | A3 推理 · 混合状态层 | 50 层主干双层宽 3 卷积（误差传播界 `200 <= 256`） | APC 仅持久化 DSA/SWA 页、`C8` 256 块长对齐 | 重放区间覆盖已有 DSA/SWA 页；丢弃分块跨步状态或漏传 P->D 末端卷积状态 |
| **FelixCP + FlexMoE 两段重叠** | A3 推理 · Prefill 并行层 | 静态宽可被 `2P` 整除；量化路径 `total_len * TP > 16384` | 六档 `FULL` 图（短余长分流）、`HIXL` 动态 `EPLB` | 将 DSA Zigzag 顺序泄漏进 SWA/MoE；跨请求借用卷积历史；本地尾段为空时跳过集体通信 |
| **Prefill 六档 `FULL` 图 + `MRv2`** | A3 推理 · 图与运行时 | 纯 Prefill 步且余长 `<= 768`；UVA 固定主机槽事件 | 独立无效 `PAD` 请求槽、MTP 同档重切分、DSA 双流 | 把补齐行并入末条真实请求污染卷积状态；图捕获下开启采样侧流引发与 mHC 写竞争 |
| **W4A8C8 分层混合精度** | A3 推理 · 算子与缓存层 | A3 `512+64` MLA 后端、AICPU 元数据、对称权重（ENK） | `QLI` / `SFA` 融合读写量化、256 块长混合页瘦身 | 对 42/43 层、MTP 专家、FP32 门控或 BF16 `kv_b_proj`/RoPE 一刀切 INT4；按 656B 裸算 SWA 缓冲 |
| **三阶段 SID 动态 Beam + `LiteAttention`** | GenRec · 搜索与注意力 | NPU 异步路径、完整同计划批（$w_t \in [1,256]$）、Dense 模型 | CSR 合法商品过滤、`SIDLMHead`、末步省去 KV 重排 | 用 Tokenizer 长度代替含 pad 的 logits 步长 `V`；直接算术平均共享/私有归一化注意力输出 |
| **多流限核 + Jagged `ACLGraph`** | GenRec · 调度与编译层 | 复合图键 `(num_tokens, B, W_in, generation)` 一致 | `LiteScheduler` 精简预处理、预分配 `BeamSearchBufferPool` | 对 1B 模型盲目套用 `5 Cube / 10 Vector` 导致延迟翻倍；`2x64` 与 `1x128` 混用同一捕获图 |
| **用户级 `LiteCache` + `LiteTransfer`** | GenRec · 二级缓存层 | 完整 UID 历史保护、末尾半页精确有效长度计算 | `EKPool` 联合管理（报告 E2E `+30%–40%`） | 在公开同步 `openpangu_sync` 演示中混开异步/图/分层加载；无设备 `ExternalEvent` 桥时整图异步拉取 |

---

## 2. Atlas A3 超节点 PD 分离与 Pangu-Fusion 全局缓存体系

### 2.1 A3 超节点物理-逻辑映射、PD 分离拓扑与 MTP7 投机协同

#### 解决什么问题

`openPangu-2.1-Pro`（505B）同时包含门控线性注意力混合模块（MoME）、滑动窗口注意力（SWA）、DeepSeek 稀疏注意力（DSA，含 Lightning Indexer `LI` 与 Sparse Flash Attention `SFA`）以及大规模路由专家（MoE）。若在多并发长上下文服务中沿用单机混部（`PD-mix`），Prefill 阶段对数万 Token 的高算力矩阵吞吐需求会与 Decode 阶段对全专家权重及海量 KV 缓存的高访存带宽需求在同一组 NPU 上剧烈争抢，导致 TPOT 恶化且单卡解码批次难以做大；同时，Atlas 900 A3 超节点单机包含 **8 张物理 NPU 卡、对应 16 个逻辑设备（Die / Rank）**，若混淆物理卡与逻辑 Rank 的映射关系或耦合本轮 P->D 交付与全局缓存落池生命周期，极易造成显存/DDR 配额算错、吞吐虚报乃至页面提前释放踩踏。

#### 核心原理

系统根据时延与吞吐目标将部署架构划分为**单机极低时延混部**与**超节点 PD 分离部署**两类，并在分离拓扑下为 Prefill（`P`）与 Decode（`D`）赋予异构并行策略与 `MTP7`（7 个草稿 Token）投机解码协同：

1. **物理卡到逻辑执行形状的精确映射**
   每台 A3 服务器拥有 8 张物理卡（16 个逻辑 Rank）。
   - **单机 `PD-mix`（并发 1 极低时延）**：采用 `TP16, DP1`（关闭 EP），在 SWA 与 MoE 上走 TP；报告架构中 DSA 的 LI/SFA 在 P 走 CP、D 侧 LI 复制整份而 SFA 借冗余权重切 TP（实仓低时延混部样例 `low_latency_505b_DSA_A3_INT4_hybrid_serve.yml` 则配置 `ena_context_parallel=false` 走 `allreduce`）。开启 `MTP7` 后，单条序列一步验证 `1 + 7 = 8` 个位置，Decode 图仅捕获宽度 `8`（编译档 `1` 与 `8`）。
   - **`2P8-1D8` 与 `4P8-1D8` 分离拓扑**：`2P8-1D8` 由 2 台 8 卡 Prefill 节点（每台 `TP16`）与 1 台 8 卡 Decode 节点（`TP1, DP16, EP16`）组成，`Omni-Proxy` 可与 `P0` 同机部署。Prefill 侧 SWA 与 MoME 走序列并行（SP）、DSA 内 LI 与 SFA 走上下文并行（CP）、MoE 走专家并行（EP，策略 `allgather_reducescatter`）；Decode 侧 Attention 走 `DP16`、MoE 走 `EP16`（策略 `dispatch_combine`）。在 `2P8-1D8` 中，Decode 每个逻辑 Rank 承载 `12` 条并发序列，对应**每张物理 A3 卡 `BatchSize = 24`**；叠加 `MTP7` 后，单逻辑 Rank 每步图执行宽度为：

     $$
     W_{\text{decode\_rank}} = B_{\text{rank}} \times (N_{\text{draft}} + 1) = 12 \times (7 + 1) = 96
     $$

     因此 Decode 侧配置 `FULL_DECODE_ONLY` 并编译 `12` 与 `96` 两档，按单张物理卡实测 `TPOT = 12.5 ms`，对应单物理卡吞吐 $\text{TPS} = 24 \times 1000 / 12.5 = \mathbf{1920\text{ tok/s/NPU}}$（较 `2P16-1D32` 基线的 `1326 tok/s/NPU` 提升 `1.45x`）。
2. **`2P8-1D8` 主机内存与序列上限的三本独立账**
   以每台节点 16 个逻辑 Rank 核算，`2P8-1D8` 的主机内存包含三项**不可直接相加**的预算：
   - **全局缓存池 DDR 配额**：2 台 P 每 Rank `64 GiB`、1 台 D 每 Rank `32 GiB`，跨机全局池合计 $2 \times 16 \times 64 + 16 \times 32 = \mathbf{2560\text{ GiB}}$（`4P8-1D8` 样例则为 P/D 每 Rank 各 `64 GiB`）；
   - **本地传输/工作缓冲**：P 每 Rank `1 GiB`、D 每 Rank `8 GiB`，三台合计 $2 \times 16 \times 1 + 16 \times 8 = \mathbf{160\text{ GiB}}$；
   - **操作系统 2 MiB 大页预留**：P 每台至少预留 `1216 GiB`、D 至少预留 `640 GiB`（包含池段与运行时大页映射，与上述 `2560 GiB` 属于包含关系而非叠加关系）。
   此外，`2P8-1D8` 配置 `max_model_len = 139274`，在 $1\text{K} = 1024$ 口径下，`128K + 8K = 131072 + 8192 = 139264` Token，距硬上限仅余 **10 个 Token**，线上或压测套用对话模板时必须严格核对特殊符号开销。
3. **本轮 PD 传输与跨请求前缀落池的双通道解耦**
   运行时模板通过 `MultiConnector` 组合两类职责正交的连接器：其一是负责本轮 P->D 交付的 `LLMDataDistConnector`（`2P8-1D8` 顺序模式由 D 拉取，`4P8-1D8` 并行模式由 P 通过 `LLMDataDistPushConnector` 推送）；其二是负责跨请求前缀复用的 `NPUMooncakeStoreConnector`（另一可选统一路径为 `MooncakeStorePDConnector`，采用 `pangu-store-pd-v3` 轮换单写者，先发计划、待数据与调度全部就绪后才发布 `:final`）。Decode 节点向全局池贡献 `32/64 GiB/rank` 的 DDR 容量用于驻留池化前缀，并不意味着 Decode 每步自回归都会自动回写全局池。

```mermaid
flowchart LR
    subgraph TOPO["Atlas 900 A3 超节点 2P8-1D8 物理与逻辑拓扑 (每机 8 物理卡 = 16 逻辑 Rank)"]
        P0["Prefill 节点 P0 (8卡 / TP16) · SWA/MoME走SP, DSA走CP, MoE走EP · 池段 16x64=1024 GiB"]
        P1["Prefill 节点 P1 (8卡 / TP16) · 最大4序列, chunk=49152, 六档FULL图 · 池段 16x64=1024 GiB"]
        D0["Decode 节点 D0 (8卡 / TP1+DP16+EP16) · 每Rank 12序列(每物理卡BS=24) x (MTP7+1) = 图宽96 · 池段 16x32=512 GiB"]
    end

    CONN1["本轮 P/D 交付通道 · LLMDataDist (2P8顺序D拉取 / 4P8并行P推送)"]
    CONN2["跨请求全局池通道 · NPUMooncakeStoreConnector (合计 2560 GiB 全局 Host DDR 池)"]

    P0 --> CONN1
    P1 --> CONN1
    CONN1 --> D0
    P0 <--> CONN2
    P1 <--> CONN2
    D0 <--> CONN2
```

#### 适用场景与边界条件

- **物理卡与逻辑 Rank 换算红线**：A3 单卡双 Die 在软件栈表现为 2 个逻辑 Rank，汇报单卡吞吐（`tok/s/NPU`）时必须将单逻辑 Rank 的并发序列数乘以 2（如 `12 -> 24`），严禁将 `DP16` 当作 16 张物理卡计算，亦不得把仅承担解码步的每卡 TPS 乘到 Prefill 节点卡数上。
- **采样多流与对齐补丁限制**：图捕获模式下须关闭采样侧流（防止与 `mHC` 写入发生数据竞争）；专用于高吞吐压测的「对齐 Decode 一次性放行补丁」（扣留已完成 P 的请求直到所有 DP Rank 攒齐门限，如 `DP8 x 12 = 96` 条）会显著抬高首字 TTFT，严禁在低时延或 Work 体验基线中误开。

#### 在框架与系统中的使用方式

部署层通过 Ansible 剧本（如 `low_latency_505B_DSA_A3_INT4_2P8_1D8_fusion_pool_mtp7_server.yml` 与 `xiaoyiclaw_505B_DSA_A3_INT4_4P8_1D8_fusion_pool_mtp7_server.yml`）配合模型侧 JSON 配置（P 侧 `pangu_v2_moe_bf16_a3_505B_xp1d_p_kv_offload.json`、D 侧 `pangu_v2_moe_bf16_a3_505B_xp1d_d_claw.json`）设定 `num_speculative_tokens: 7`、`rejection-sample-method`、`draft-sample-method` 与 `omni_proxy_pd_policy`。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-01-A3-PD-MTP`（设置 `parallel.disagg_mode = "pd_mooncake"`、`graph.draft_tokens = 7`），受教训 `LL-PANGU-SERVE-001` 与护栏 `guard_pangu_serve_pd_pool_lifetime` 约束。

> **官方参考文档与源码**：[A3 超节点高性能推理实践报告](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/docs/openPangu%20%E5%9F%BA%E4%BA%8E%E6%98%87%E8%85%BEA3%E8%B6%85%E8%8A%82%E7%82%B9%E7%9A%84%E9%AB%98%E6%80%A7%E8%83%BD%E6%8E%A8%E7%90%86%E5%AE%9E%E8%B7%B5.md) · [2P8-1D8 部署配置](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/deploy/ansible/low_latency/low_latency_505B_DSA_A3_INT4_2P8_1D8_fusion_pool_mtp7_server.yml) · [4P8-1D8 部署配置](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/deploy/ansible/xiaoyiclaw_505B_DSA_A3_INT4_4P8_1D8_fusion_pool_mtp7/xiaoyiclaw_505B_DSA_A3_INT4_4P8_1D8_fusion_pool_mtp7_server.yml)

### 2.2 Pangu-Fusion 全局 KV 缓存池与 1/N 分片聚合传输

#### 解决什么问题

在多轮长文档办公（平均 46K、大量会话处于 20K–100K）场景中，单台服务器即便配备 2 TB DDR 内存也无法容纳全集群活跃会话的历史 KV，且朴素随机打散放置会把同一条长前缀切碎分布到多台机器上，引发严重的跨机读取放大。与此同时，全局池化在工程落地上潜伏着两道深水区：
1. **源页面异步生命周期竞态**：当一条 Prefill 请求已完成 HTTP 响应、已完成 `LLMD` 向 Decode 的发送、甚至被客户端中途取消且请求 ID 被新请求复用时，后台 `MooncakeStore` 的异步 `PUT` 作业仍可能在读取这批源 HBM 页；一旦提前回收改写，轻则触发重复完成断言崩溃，重则静默污染后续会话的缓存内容。
2. **MLA 同构 KV 的 $N$ 倍重复 PCIe/H2D 搬运**：在单机 $N$ 个 TP Rank（如 `TP16`）下，MLA 架构的每个 Rank 都需要读取同一份大小为 $S$ 字节的完整压缩潜空间 KV。若 16 个 Rank 各自独立从 Host DDR 执行 H2D 拉取，主机到设备总线将承受 $N \cdot S = 16S$ 的冗余流量。

#### 核心原理

`Pangu-Fusion` 由负责全局池化与生命周期治理的 **`Pangu-FusionPool`** 和负责机内高速分片交换的 **`Pangu-FusionComm`** 两部分协同解决上述瓶颈（与路由及重算优化合力在 Work 4 QPS 基准上将前缀命中率从 **`84%` 推升至 `94%`**，贡献 TTFT **`-440 ms`**）：

1. **前缀亲和放置与 `StoreLedger` 双阶段围栏（`store_lifetime.py` / `store_lifetime_worker.py`）**
   - **同节点亲和写入**：`NPUMooncakeStoreWorker` 默认优先将前缀段分配在本机 DDR（`prefer_alloc_in_same_node`），配合网关亲和路由让后续续写尽量回到持有该前缀的节点，仅在容量水位或副本受限时溢出至远端节点（当前调度器契约限定 `PP = PCP = DCP = 1`）。
   - **按 Epoch 与作业快照锁页**：每次发起落池保存均分配独立 `epoch` 与作业序号，`StoreLedger` 快照记录涉及的物理块号、哈希与 Token 序列，并在入队前注册本地事件围栏。任何试图写入重叠物理页的新任务必须等待该本地围栏，**严禁以 HTTP 结束或 `LLMD.finished_sending` 代替落池完成**。
   - **全 TP 唯一回执与失败保护**：一次保存不仅要等主模型与 `MTP` 的 KV 全部写完，还要求 TP 组内**每一个预期 Rank（包括本次无实际拷贝负载的空闲 Rank）各自准确上报一次成功**（重复回执被幂等忽略）。一旦任一 Rank 超时或报错，严禁向外发布缓存键可用事件，且涉及的源内存页继续维持写保护直至安全退休。在 `505B 1P1D`（1024 请求、并发 48、2 req/s）压力回放中，该账本消除了原有的异步回收断言崩溃，完成 `17,316` 次 `PUT` 与 `9,456` 次 `GET` 零键失败。
2. **MLA 同构 KV 的 `1/N` H2D 分片加载与 HCCS `AllGatherV`（`pangu_trans_engine`）**
   设单机 $N$ 个 TP Rank 均需加载总量为 $S$ 字节的完整 MLA KV。规划器 `TransPlanner` 将待读取的缓存块按唯一副本持有者分摊给各 Rank，第 $r$ 个 Rank 仅负责通过 PCIe/DMA 将自身分担的 $s_r$ 字节（满足 $\sum_{r=0}^{N-1} s_r = S$）搬入默认 `32 MiB` 的设备暂存区（Staging Buffer），随后利用昇腾超节点机内高带宽 HCCS 互联执行变长集合通信 `HcclAllGatherV` 交换全部分片，最后在设备内通过 `D2D` 散布写入各自的目标非连续分页地址：

   $$
   V_{\text{H2D, baseline}} = N \cdot S \quad \longrightarrow \quad V_{\text{H2D, FusionComm}} = \sum_{r=0}^{N-1} s_r = S = \frac{1}{N} V_{\text{H2D, baseline}}
   $$

   由于额外引入了暂存拷贝、集合通信同步与 `D2D` 散布，实际端到端耗时并不简单等于加速 $N$ 倍，但彻底解除了主机内存通道带宽瓶颈。当整批地址条目总数 $\le 48$（或阈值置 0）、存在不唯一副本、或任一 Rank 无法完成对称轮次规划时，`pangu_trans_engine/store.py` 会**整批一致回退**至原生点对点读取路径，杜绝部分 Rank 进入 `AllGatherV` 而另一部分走单边回退导致集合通信死锁。（注：同仓 `trans_engine/transfer.py` 另有一条按描述符顺序切分、接收区补齐至 $\text{TP} \cdot \max_r(b_r)$ 的等长 `AllGather` 辅助分支，不能与上述 `Store` 包装器的 `AllGatherV` 默认路径混为一谈；此外 `preempt_offload` 提供每 Rank `32 GiB`、最多 3 请求的本地抢占保存，不可当作跨机容灾池。）

```mermaid
flowchart TD
    subgraph LIFE["生命周期解耦 · StoreLedger 异步源页围栏"]
        REQ["Prefill 完成计算 (主模型 + MTP KV 就绪)"] --> SNAP["注册 Epoch/Job 快照与本地页围栏"]
        REQ --> LLMD["LLMD P->D 传输完成 (不可释放落池源页)"]
        SNAP --> PUT["MooncakeStore 后台异步 PUT"]
        PUT --> ACK["收齐全部 TP Rank 唯一回执 (含0字节空闲Rank)"]
        ACK -->|"全部成功"| PUB["发布全局前缀索引并解除源页保护"]
        ACK -->|"超时或任一失败"| HOLD["禁止发布键并保持源页隔离直至安全排空"]
    end

    subgraph COMM["搬运减量 · FusionComm 1/N H2D + HCCS AllGatherV (>48块激活)"]
        DDR["Host DDR 全局池 (总需求 S 字节)"] -->|"Rank r 仅拉取 s_r 字节 (Sum s_r = S)"| STG["32 MiB 设备暂存区 (总 H2D 降至 1/N)"]
        STG --> AGV["机内高速 HCCS HcclAllGatherV (不等长分片交换)"]
        AGV --> D2D["设备内 D2D Scatter 回填各 Rank 目标 KV 页"]
    end
```

#### 适用场景与边界条件

- **仅限跨卡同构 KV 语义**：`1/N` 分片 `AllGatherV` 的代数前提是同一 TP 组内各 Rank 需要相同的完整 KV（如 MLA 潜空间缓存）；对于按注意力头切分且各卡所需 KV 互不相同的标准 MHA/GQA 分片层，不能直接套用该路径。
- **TP 组对称开关与 DMA 排空红线**：环境变量 `PANGU_FUSION_COMM_TE_ENABLE` 默认关闭，开启时同一 TP 组内所有进程必须**同开同关**；发生传输超时切换到原生回退路径前，验收时必须确认设备上在途的旧 DMA 已彻底静止，严禁仅凭主机超时返回就立即复用目标物理页（长会话乱码排查可按需开启默认关闭的 `pool_transfer_check`，按 `4 MiB` 分段做 SHA-256 与两侧 `64 B` 邻区越界校验）。

#### 在框架与系统中的使用方式

部署模板 `_fusion_pool_runtime.sh.j2` 配置 `NPUMooncakeStoreConnector`、每 Rank 池段容量及 `PANGU_FUSION_COMM_TE_ENABLE`。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-02-FUSIONPOOL-FUSIONCOMM`（设置 `kv.kv_tier = "cpu_offload"`、`kv.radix = True`，关联算子知识 `KIR-ECO-DI-03-STORE_KV_CACHE` 与 `KIR-ECO-DI-04-LOAD_PAGED_KV_CACHE`），绑定教训 `LL-PANGU-SERVE-001` 与护栏 `guard_pangu_serve_pd_pool_lifetime`。

> **官方参考文档与源码**：[Mooncake Store 生命周期设计](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/docs/mooncake-store-lifetime.md) · [Pangu TransEngine 设计规范](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionComm/pangu_trans_engine/pangu_trans_engine.md) · [Pool 传输完整性校验说明](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionPool/pool_transfer_check/README.md)

### 2.3 Omni-Proxy 缓存亲和工作量路由与并行 BPE 预分词

#### 解决什么问题

接入跨机全局缓存池后，请求网关在首字关键路径上面临两项显著瓶颈：
1. **唯命中深度路由引发热点排队反噬**：若路由器只把请求发给前缀命中深度最大的 Prefill 节点，热门共享前缀会把大量并发会话集中推向同一台实例，使其排队积压远超多算几千个 Token 的代价；反之，若在评估命中收益时把同一段已被 HBM 覆盖的前缀又在本地或远端 DDR 池里重复记分，则会严重低估剩余计算量。
2. **长文本串行分词阻塞首字时延**：46K–128K 级别的长提示词在单线程 Tokenizer 下单次耗时可达 **`100 ms`**，且若 Prefill 与 Decode 各自独立对原始文本分词，还会造成双倍 CPU 开销。

#### 核心原理

`Omni-Proxy` 通过**三级去重缓存折算的 `work-aware` 负载均衡算法**与**安全边界并行 BPE 预分词**同时压缩排队等待与前端处理耗时：

1. **去重三级命中折算与工作量代价函数（`omni_scheduler.c` / `omni_work_aware_policy.c`）**
   报告定义的通用选路目标为最小化节点综合代价 $\text{score}_i = w_a C_i + w_b Q_i + w_f F R_i$。在实仓 C 策略模块中，设输入提示长度为 $L$、缓存块长为 $B$，节点 $i$ 上探测到的 HBM 命中块数、全局池总命中块数与本机 DDR 池命中块数分别为 $d_{\text{hbm}}, d_{\text{pool}}, d_{\text{local}}$。为严防重叠前缀双计，先计算互不重叠的三段覆盖长度：

   $$
   H = \min(L,\; B \cdot d_{\text{hbm}}), \qquad E = \max\!\big(0,\; \min(L,\; B \cdot d_{\text{pool}}) - H\big), \qquad U = \min(E,\; B \cdot d_{\text{local}})
   $$

   其中 $H$ 为零搬运的 HBM 命中长度，$U$ 为超出 HBM 之外的本机 DDR 增量命中长度，$E - U$ 为远端节点 DDR 增量命中长度。按阶梯权重（Proxy 默认 `100 / 90 / 60`，`2P8-1D8` 部署样例配置 `100 / 90 / 80`，满足 $0 \le w_{\text{remote}} \le w_{\text{local}} \le w_{\text{hbm}} \le 100$）折算本次剩余等效计算 Token 数 $C_i$ 与总工作量 $\text{work}_i$：

   $$
   C_i = L - \left\lfloor \frac{100 H + 90 U + 80 (E - U)}{100} \right\rfloor, \qquad \text{work}_i = C_i + Q_i + 4096 R_i
   $$

   式中 $Q_i$ 为该节点当前排队工作量，$R_i$ 为在途运行请求数，`4096` 为每在途请求的服务底噪常数。在所有健康且容量达标的候选节点中，凡与全局最小 $\text{work}_{\min}$ 差距不超过一个块长 $B$（即 $\text{work}_i - \text{work}_{\min} \le B$）的节点视为近似平局，依次按「整段 Prompt 排队积压更少 -> 在途请求数 $R_i$ 更小 -> 轮换起点后的候选列表顺序」决胜。

   **表 2-1：`Omni-Proxy` 工作量路由手算演算示例（设 $L = 8192,\; B = 256$，两节点全局池均命中 `6144`）**

   | 候选节点 | HBM 命中 $H$ | 池增量 $E$ | 本机 DDR 增量 $U$ | 远端 DDR 增量 $E-U$ | 折算剩余计算 $C_i$ | 排队 $Q_i$ 与在途 $R_i$ | 综合代价 $\text{work}_i = C_i + Q_i + 4096 R_i$ | 路由结论 |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
   | **节点甲** | `4096` | `2048` | `2048` | `0` | $8192 - \lfloor(409600 + 184320)/100\rfloor = \mathbf{2253}$ | $Q=1024,\; R=1$ | $2253 + 1024 + 4096 = \mathbf{7373}$ | 虽缓存更热，但排队与底噪高，落选 |
   | **节点乙** | `2048` | `4096` | `0` | `4096` | $8192 - \lfloor(204800 + 327680)/100\rfloor = \mathbf{2868}$ | $Q=0,\; R=0$ | $2868 + 0 + 0 = \mathbf{2868}$ | 多算 `615` 等效 Token 却免排队，**获选** |

2. **安全切点并行 BPE 预分词与 Token ID 捎带（`omni_tokenizer.py` + Rust `tokenizers_chunk_ext`）**
   将分词前移至 `Omni-Proxy`，使用 8 线程对 `4K` 以上长文本并行编码，分词耗时降低 **`30%+`**。为避免在任意字节切分破坏 BPE 合并词界或 UTF-8 多字节字符，一条实现路径先做整体归一化与预切分再按字节预算打包词片，原始串切分路径则严格寻找换行后的非空白安全起点（找不到安全切点时不强拆），最后由 Rust 扩展 `encode_batch_interleaved_with_stats` 保序拼接并确保仅在首段插入一次 `BOS`。生成的 Token IDs 随请求转发以供下游复用。

```mermaid
flowchart LR
    TXT["客户端长文本请求 (如 46K-128K)"] --> TOK["Omni-Proxy 8线程安全边界并行BPE分词 (>4K耗时降30%+, 防BOS双插)"]
    TOK --> DEDUP["三级命中区间去重 · H (HBM) / U (本机DDR增量) / E-U (远端DDR增量)"]
    DEDUP --> SCORE["计算节点综合代价 work_i = C_i + Q_i + 4096*R_i (100/90/80 折算)"]
    SCORE --> TIE["1个块长 B=256 容差内平局决胜 (比整段积压 -> 比在途数 R_i -> 轮换起点)"]
    TIE --> ADMIT["发往获选健康 Prefill 节点 (max_num_seqs=4, chunk_size=49152)"]
```

#### 适用场景与边界条件

- **长度门限与高可用（HA）互斥边界**：部署样例仅在 $L < 98,304$ 时启用 `work-aware` 池感知策略（门限设为 `0` 表示不限长），且需同时打通 Prefill 原生 HBM 事件、Mooncake Master 事件与管理面；样例开启 HA 模式时会主动关闭池感知。
- **Decode 跳过分词配置核实**：虽然 Proxy 支持通过 `OMNI_PIGGYBACK_INPUT_IDS=1` 捎带输入 Token IDs，但 `2P8-1D8` 样例中同时显式设置了 `OMNI_SKIP_DECODE_TOKENIZE=0`，排查线上延迟时必须核对实际环境变量，不能仅凭架构图推定所有部署均已跳过 Decode 侧分词；联调还须覆盖客户端提前断连（HTTP 200 可能早于后台 KV 拉取完成）的取消回收路径。

#### 在框架与系统中的使用方式

Ansible 部署配置通过 `omni_proxy_schedule_algo`、池折算权重及 Prefill 侧 `--max-num-seqs 4`、`--enable-chunked-prefill`（`chunk_size: 49152`）协同控流。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-03-OMNI-PROXY-WORK-AWARE`（设置 `kv.radix = True`、`sched.max_sequences = 4`、`sched.batch_tokens = 49152`、`sched.chunk_tokens = 49152`），绑定教训 `LL-PANGU-SERVE-002` 与护栏 `guard_pangu_serve_prefix_replay`。

> **官方参考文档与源码**：[FusionPool Proxy 参数说明](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionPool/docs/README.md#L202-L222) · [Decode 前缀亲和调度](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/omni-proxy/docs/decode_prefix_affinity.md) · [请求取消与连接生命周期](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/omni-proxy/docs/request_cancellation.md) · [健康感知调度 RFC](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/omni-proxy/docs/rfc_health_aware_scheduling.md)

### 2.4 混合架构 MoME 256-Token 回退重算与单块状态驻留

#### 解决什么问题

开启 `MTP` 后，`openPangu-2.1-Pro` 的混合主干与草稿层共包含 **18 层 DSA、33 层 SWA 与 51 层 MoME**，在 vLLM 混合缓存管理器中按每 18 层一组划分为 `1 + 2 + 3 = 6` 个同构页管理组。当块长为 `128` 时，DSA、SWA 与 MoME 单页大小分别为 `160.25 KB`、`144 KB` 与 `180 KB`（报告口径）。棘手之处在于：MoME 的物理状态其实只需要保留 **2 个卷积历史位置与 7 个投机位置**，却为了与混合分页对齐被迫向上填充到三者最大的 `180 KB`，并在每一个自动前缀缓存（APC）块边界重复驻留 HBM、重复卸载至 Host DDR，造成巨大的容量浪费与跨机搬运放大。然而，若简单丢弃历史块上的 MoME 卷积状态、下一轮直接从注意力命中点 $H$ 续算，首部缺失的前置卷积上下文会逐层向后扩散，直接改变续写 Logits！

#### 核心原理

`MoME Replay`（`omni/layers/mome/mome_replay.py`）利用层内注意力对已验证 KV 的只读阻断性质，推导出严格的误差传播上界，用**极小窗口的局部回退重算**换取全局卷积状态的免持久化：

1. **50 层主干 `200 -> 256` Token 回退上界的数学推导**
   在单层内部，输入并行经过核宽 $K_{\text{in}} = 3$ 的 Q 短卷积与 KV 短卷积，丢弃块前历史至多使区间开头的 $K_{\text{in}} - 1 = 2$ 个位置失真；由于注意力算子在重放区只读取早已验证固化的历史 KV 缓存（严禁覆写），失真不会借由全局注意力跳跃传播到后续位置；紧随其后的输出短卷积核宽同样为 $K_{\text{out}} = 3$，至多再向后多影响 $K_{\text{out}} - 1 = 2$ 个位置。因此，穿过 $L_{\text{trunk}} = 50$ 层主干后，首部缺失历史能够污染的最大前缀长度保守上界为：

   $$
   \Delta_{\max} = L_{\text{trunk}} \times \big[(K_{\text{in}} - 1) + (K_{\text{out}} - 1)\big] = 50 \times (2 + 2) = 200\text{ tokens}
   $$

   将其向 `128` 或 `256` 的缓存块边界向上取整，即得到确定性回退窗口 **`REPLAY_TOKENS = 256`**。
2. **三段式区间读写掩码与 SWA 额外窗口保留**
   设本次请求总长为 $L$，DSA 与 SWA 的已验证缓存命中长度为 $H$。
   - 若 $H < 256$：回退收益无法覆盖重放窗口，直接从位置 `0` 完整恢复计算（无正跳算量）；
   - 若 $H \ge 256$：设定重放检查点 $c = \max(0,\; H - 256)$（注意 $c$ **不再二次按块向下取整**），将全序列划分为三个严格隔离的执行区间：
     - **$[0,\; c)$ 完全跳过区**：所有计算跳过，注意力直接读取缓存；
     - **$[c,\; H)$ 只读重放区**：前向经过 `256` 个 Token 逐层重建末端精确的 MoME 卷积状态，期间必须打开**重放写屏蔽掩码（Replay Write Mask）**，保持 $[c, H)$ 内已有的 DSA KV、LI 索引缓存与 SWA KV 严格只读不覆写。同时，为了支撑 $[c, H)$ 处的 SWA 重放不越界缺页，SWA 缓存回收策略在常规因果滑窗之外**额外多保留 256 个历史位置**（但注意力算子看到的逻辑因果滑窗宽度维持不变）；
     - **$[H,\; L)$ 正常增量区**：利用刚刚在 $H$ 边界重建精确的 MoME 状态继续前向，正常写入新产生的全部缓存。
   以 $H = 1024,\; L = 1280$ 为例：$c = 1024 - 256 = 768$，系统跳过 `[0, 768)`，在 `[768, 1024)` 仅重建每层唯一的活动 MoME 状态块，在 `[1024, 1280)` 正常写入新 KV。
3. **跨分块续接、P->D 末端交付与混合页消肿双重收益**
   启用回退重算后，APC 持久池彻底免除了按块存储 MoME 页：每层每活跃请求在 HBM 中**仅保留 1 块活动 MoME 状态**（跨 Chunked Prefill 分步原位续接，并在 Prefill 结束时将末端活动状态交付给 Decode），实测 **HBM 占用节省近 `30%`**，**卸载至 Host DDR 的数据量减少 `50%`**。更妙的是，当叠加 `W4A8C8` 并将块长切至 `256` 后，DSA 单页有效载荷变为 $786 \times 256 / 1024 = \mathbf{196.5\text{ KiB}} > 180\text{ KB}$，原先由 MoME 最大页反向撑大的混合组对齐填充浪费也一并消除。

```mermaid
flowchart LR
    subgraph SEQ["前缀命中 H=1024, 总长 L=1280 时的三段式 MoME 回退重算 (c = H - 256 = 768)"]
        S0["区间 [0, 768) · 完全跳过前向计算, 直接复用已驻留 DSA / SWA 历史 KV"]
        S1["区间 [768, 1024) · 256-Token 重放区: 重建每层唯一活动 MoME 块, 屏蔽 DSA/SWA 写入 (SWA多留256历史供读)"]
        S2["区间 [1024, 1280) · 真实增量区: 承接精确重建的 MoME 状态并正常写入新 KV"]
        S0 --> S1 --> S2
    end

    S2 --> HAND["Chunked Prefill 跨步续用 & Prefill 结束向 Decode 交付末端活动 MoME 状态"]
    HAND --> GAIN["收益 · HBM 节省近 30%, Host DDR 卸载量减少 50% (APC 仅持久化注意力页)"]
```

#### 适用场景与边界条件

- **模型结构耦合重算红线**：`256` 的安全性严格建立在「50 层主干 + 输入/输出核宽均为 3 + 注意力只读已固化 KV」三条前提上。一旦更换卷积核宽、增加模型层数、引入跨步递归状态（如全序列无限长 SSM 状态而无截断界）或改变历史读语义，必须重新推导 $\Delta_{\max}$，严禁盲目硬编码 `256`。
- **异步加载边界对齐**：与 `FusionPool` 异步加载联用时，必须先按实际已完成 H2D 校验的可用命中边界计算检查点 $c$；严禁把 `chunk_tokens` 错误缩设为 `256` 或在无末端 MoME 状态交付的情况下直接在 Decode 侧恢复续写。

#### 在框架与系统中的使用方式

部署配置开启 `OMNI_ENABLE_MOME_REPLAY` 并将 KV 与 Mamba 块长统一设为 `256`，由 `mome_replay.py`（`replay_checkpoint`、`prepare_replay_metadata`、`replay_scatter_update`）配合 `patch_single_type_kv_cache_manager.py`、`patch_hybrid_kv_cache_coordinator.py` 执行。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-04-MOME-REPLAY-256`（设置 `kv.conv_state = True`、`kv.radix = True`，关联 `KIR-ECO-DI-17-STATE_CACHE`），绑定教训 `LL-PANGU-SERVE-002` 与护栏 `guard_pangu_serve_prefix_replay`。

> **官方参考文档与源码**：[A3 推理报告 · 混合模型大缓存回退重算（L128–162）](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/docs/openPangu%20%E5%9F%BA%E4%BA%8E%E6%98%87%E8%85%BEA3%E8%B6%85%E8%8A%82%E7%82%B9%E7%9A%84%E9%AB%98%E6%80%A7%E8%83%BD%E6%8E%A8%E7%90%86%E5%AE%9E%E8%B7%B5.md#L128-L162) · [mome_replay.py 实现](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/layers/mome/mome_replay.py)

---

## 3. 长短 Prefill 异构序列并行、FlexMoE 两段重叠与分档整图

### 3.1 FelixCP：层间连续 SP 与算子级异构通信协同

#### 解决什么问题

面对数万至数十万 Token 的长序列 Prefill，单一并行策略无法同时讨好盘古混合架构中的三类序列算子：若全程按连续位置切分序列并行（SP），因果掩码下的长程 DSA 会导致靠后 Rank 的可见历史长度远大于靠前 Rank，产生高达近 2 倍的三角形计算负载失衡；若全程保持传统张量并行（TP）或朴素 Ring/Zigzag CP，SWA 又会被迫引入全量 Query 聚合与输出重排，而 MoME 的短卷积则会在切分点丢失上游相邻 Token 或在多请求打包（Packed）边界把前一个用户的末尾 Token 错误卷入后一个用户的开头。

#### 核心原理

`FelixCP` 确立了**「层间统一维持连续 SP 顺序，层内按算子局部性定制最小通信变换」**的架构原则。设批总 Token 数为 $T$、并行度为 $P$、隐藏维为 $H_{\text{dim}}$：入口词表并行嵌入层（`vocab_parallel_embedding.py`）先将长度补齐至 $P \cdot \lceil T / P \rceil$，查表后直接通过一次 `ReduceScatter` 产出各卡连续的 `SP` 分片 $[\lceil T/P \rceil,\; H_{\text{dim}}]$；此后 DSA、SWA 与 MoME 各自按最优布局执行并在出口严格还原回相同的连续 `SP` 顺序：

1. **DSA 首尾镜像 Zigzag CP 与因果对精确均分证明（`dsa_local_query.py`）**
   将可被 $2P$ 整除的静态序列宽度均分为 $2P$ 段，每段长度 $f = T / (2P)$。执行 `sp_to_cp` 重排，使 Rank $r \in \{0, \dots, P-1\}$ 同时持有正序第 $r$ 段与倒序镜像第 $2P - 1 - r$ 段。
   - **因果工作量均衡推导**：在单条无填充请求、无前置缓存时，从 `0` 起算的第 $j$ 段内第 $t \in [0, f-1]$ 个 Query 可见的因果 Key 数量为 $j f + (t + 1)$，故第 $j$ 段的因果 Q–K 对总数为：

     $$
     W(j) = \sum_{t=0}^{f-1} (j f + t + 1) = j f^2 + \frac{f(f + 1)}{2}
     $$

     将第 $r$ 段与镜像第 $2P - 1 - r$ 段配对后，Rank $r$ 承担的总因果对数为：

     $$
     W(r) + W(2P - 1 - r) = (r + 2P - 1 - r) f^2 + f(f + 1) = 2P f^2 + f = \frac{T}{2P}(T + 1) = \frac{T(T + 1)}{2P}
     $$

     结果与 $r$ 完全无关，**精确均分全部 $T(T+1)/2$ 个因果对**（若存在固定历史缓存 $H_0$，每对镜像段一致增加 $2 f H_0$；当批内打包多条变长请求或经 Top-$K$ 截断后，因果起点按请求重置，实现中通过求取「各请求区间与两个片段的交集」分别独立维护局部累计 Query 长度与可见 KV 长度，严禁向两段传入同一份全局因果长度）。计算时，各卡通过 `AllGather` 共享压缩 KV / Indexer Key，本地 LI 为每个本地 Query 选出 Top-$K$，本地 SFA 仅访问所选稀疏位置，出口经 `cp_to_sp` 逆置换恢复连续 SP。
2. **SWA 原位连续 SP 与全局偏移写缓存（`npu_pangu.py`）**
   SWA 仅依赖局部滑动窗口，无需也不应做 Zigzag 变换：每张卡直接按连续 SP 持有本地 Query 的**全部注意力头**完成滑窗计算，仅汇聚压缩 KV 并按每个 Token 的**真实全局序列偏移**写入缓存，彻底省去全量 Query 的 `AllGather` 与注意力输出重排。
3. **MoME 同请求 `K-1` 卷积光环（Halo）`AllToAllV`（`mome.py`）**
   核宽为 $K$ 的因果短卷积在切分边界处至多只需向上游 Rank 借用**同一请求内**紧邻的 $K - 1$ 个历史 Token。系统通过变长 `AllToAllV` 仅点对点交换这 $K - 1$ 个边界位置（遇到跨请求起点必须严格截断清零，绝不跨用户借历史），并将新产生的末端状态段收拢至该请求所在的最后一个来源 Rank 聚合散射入缓存。

```mermaid
flowchart TD
    EMB["词表并行 Embedding + ReduceScatter · 直接产出层间统一连续 SP 分片 [ceil(T/P), H]"]
    EMB --> DSA["DSA 模块 · sp_to_cp 首尾镜像配对 (r 与 2P-1-r) + AllGather 共享K + 本地LI/SFA + cp_to_sp 逆置换"]
    DSA --> SWA["SWA 模块 · 保持连续 SP 本地全头计算 + 汇聚压缩 KV 按真实全局偏移入缓存 (零Q聚合/零输出重排)"]
    SWA --> MOME["MoME 模块 · AllToAllV 仅借同请求上游最多 K-1 个边界位置 (跨请求头严格截断) + 末源Rank收拢状态"]
    MOME --> NEXT["输出严格对齐连续 SP 顺序 -> 无缝衔接 MoE 专家分发与下一层"]
```

#### 适用场景与边界条件

- **`2P` 整除与补齐行隔离契约**：启用 DSA Zigzag CP 时，当前静态序列宽度必须可被 $2P$（即 $2 \times \text{TP}$）整除，不满足时须选择合法分档或回退；图捕获引入的尾部空行（Padding Rows）不得被当作真实全局位置参与因果可见长度累加或写入持久状态。
- **逆置换完整性红线**：若漏掉 DSA 出口的 `cp_to_sp` 逆置换而把 Zigzag 乱序直接送入后续 SWA 或 FlexMoE，会导致跨位置激活错位且难以通过形状检查发现（建议在 `P=2` 四段输入下专项比对奇数长度与跨 Rank 仅 1 个 Token 的边界请求）。

#### 在框架与系统中的使用方式

Prefill 模型配置 `pangu_v2_moe_bf16_a3_505B_xp1d_p_kv_offload.json` 同时开启序列并行、`ena_context_parallel: true`、SWA 序列并行以及 `mome_sp_token_threshold: 16384`。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-05-FELIXCP-SP-ZIGZAG`（设置 `parallel.cp_mode = "pcp_zigzag"`，关联 `KIR-CB-093-SPARSE_FLASH_ATTENTION_OPTIM`），绑定教训 `LL-PANGU-SERVE-003` 与护栏 `guard_pangu_serve_prefill_partition`。

> **官方参考文档与源码**：[A3 推理报告 · FelixCP 序列与上下文并行（L166–236）](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/docs/openPangu%20%E5%9F%BA%E4%BA%8E%E6%98%87%E8%85%BEA3%E8%B6%85%E8%8A%82%E7%82%B9%E7%9A%84%E9%AB%98%E6%80%A7%E8%83%BD%E6%8E%A8%E7%90%86%E5%AE%9E%E8%B7%B5.md#L166-L236) · [ZigzagQueryLayout 实现](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/v1/layers/attention/dsa_local_query.py)

### 3.2 FlexMoE 两段式静态+动态拆分掩盖 800μs Host 路由空泡

#### 解决什么问题

在大规模 MoE（384 路由专家选 Top-8）的专家并行（EP）长序列 Prefill 中，每个 Rank 实际命中的物理专家行数是数据依赖的动态值。传统路径在门控选路后必须先执行两次 `AllToAll` 并将专家计数直方图经 `D2H` 拷回主机 CPU，待主机解析各专家接收量、构造动态 Grouped MatMul 任务后再下发到 NPU，同时出口还需以 BF16 执行 `Combine` 回传。在 Atlas A3 上，这段 **`D2H + Host 统计解析与动态任务下发` 会在 NPU 计算流上暴露出约 `800 μs` 的纯等待空泡**，每层重复一次便会显著拉长长文 TTFT。

#### 核心原理

`FlexMoE`（`omni/v1/models/pangu/pangu_v2_moe.py` 中的 `_forward_tbo`）将路由专家执行拆分为**「无需精确计数的定长第一波」**与**「仅处理真实超额尾部的动态第二波」**，配合量化激活收集与侧流共享专家实现三级流水掩盖：

1. **定长预算 $a = \lfloor 1.1 T K \rfloor$ 与两波有效行切分**
   设单 Rank 本地输入序列长度为 $T$、每 Token 选路数 $K = 8$。在分发准备阶段，NPU 计算门控 Top-8 并重映射到物理专家槽（含 EPLB 冗余槽映射），构造路由索引与直方图，同时对激活做动态 INT8 量化、`AllGather` 收集 Token 与 Scale，并**异步发起专家计数 `D2H` 回读**。
   此时无需等待主机读回真实命中总数 $m$，计算流立即按接近均匀分布的经验固定形状预算：

   $$
   a = \lfloor 1.1 \cdot T \cdot K \rfloor
   $$

   直接下发**第一段固定形状 `gather1 + FFN_part1`**（其中前 $\min(m, a)$ 行为有效路由行，若 $m < a$ 则末尾 $a - m$ 行为不参与最终累加的空占位行；源码另给出 $\lfloor 3 T K \rfloor$ 作为临时容量提示，当专家严重倾斜使尾部超出该提示时，`_tbo_rest_wave` 会按需动态扩容，**绝不丢弃超载 Token**）。在 NPU 满载执行 `FFN_part1` 的同时，CPU 与侧流并行完成约 `800 μs` 的 `D2H` 计数解析与第二段动态下发准备。
2. **第二波零头计算与第一波回传重叠及侧流归并**
   第一段算完后，通信流立即启动第一段结果的 **`combine_part1`** 回传；与此同时，计算流仅对超出定长预算的真实零头行数：

   $$
   m_{\text{rest}} = \max(m - a,\; 0)
   $$

   执行**第二段动态 `gather2 + FFN_part2`**，使第二波矩阵乘与第一波网络回传重叠。最后在归并阶段，`combine_part2` 与侧流上的 BF16 共享专家（`shared_experts`）并行收尾，经跨流就绪事件同步后统一执行逆置换、乘回量化 Scale 与 Top-8 门控权重并叠加共享专家输出。
   - **数值与临界时间分析**：理想重叠下，第一波仍暴露的主机空泡降至 $\max(0,\; 800\text{ μs} - t_{\text{FFN}_1})$，第二波关键路径耗时约为 $\max(t_{\text{FFN}_2},\; t_{\text{Combine}_1})$。以单 Rank $T = 1024,\; K = 8$ 为演示算例（实际进入前还须满足全局门限），定长预算 $a = \lfloor 1.1 \times 8192 \rfloor = \mathbf{9011}$：若本卡实际命中 $m = 8500$，第一段含 `511` 空行、第二段本地零头为 `0`（但**仍须参与同组其他 Rank 所需的集合通信**）；若倾斜命中 $m = 10000$，第一段吃掉 `9011` 行掩盖主机 `800 μs`，第二段仅补算剩余 **`989` 行**并与 `combine_part1` 并行。
3. **动态负载均衡（EPLB）与短序列分流**
   报告实测总批长 `> 8K` Token 时第一波计算即可稳定盖住 `800 μs` 空泡；而在当前量化实现路径中，触发两段式 TBO 的严格代码条件为 `total_len * TP > moe_tbo_threshold`（P 侧配置 `moe_tbo_threshold = 16384`，恰好等于 `16384` 时走非 TBO 分支）。短序列场景则切换至融合下发的 `MegaMoE`（或单波 `_forward_single`）。此外，`omni/distributed/eplb_communicate.py` 基于 `HIXL` 在线迁移热点专家权重与量化参数并原子更新物理槽路由表，报告在高吞吐场景下单独录得 **`+10%`** 收益（详见 [2.7 MoE 专家并行与动态负载均衡推理](../02-serving/07-moe-ep-and-eplb-serving.md)）。

```mermaid
flowchart LR
    subgraph PREP["阶段 0 · 门控与量化收集"]
        G0["Top-8门控 + 物理专家槽映射 + INT8量化 AllGather + 异步发起计数D2H"]
    end

    subgraph W1["阶段 1 · 定长第一波遮蔽主机空泡"]
        C1["计算流 · 固定形状 gather1 + FFN_part1 (预算 a = floor(1.1*T*K), 有效行 min(m,a))"]
        H1["D2H与Host流 · 读回精确专家直方图 m, 解析并下发动态尾部任务 (约 800 us 被 C1 掩盖)"]
    end

    subgraph W2["阶段 2 · 动态零头与第一波回传并行"]
        C2["计算流 · 动态形状 gather2 + FFN_part2 (仅算余量 max(m-a, 0), 超 3TK 自动扩容不丢Token)"]
        M1["通信流 · combine_part1 回传第一波专家输出"]
    end

    subgraph FIN["阶段 3 · 侧流共享专家与最终归并"]
        M2["通信/侧流 · combine_part2 与 BF16 共享专家并行 -> 事件会合 -> 逆置换恢复Scale加权求和"]
    end

    G0 --> C1
    G0 --> H1
    C1 --> C2
    H1 --> C2
    C1 --> M1
    C2 --> M2
    M1 --> M2
```

#### 适用场景与边界条件

- **`8K` 经验拐点与 `16384` 配置门限区分**：切勿把报告正文描述的 `800 μs` 时间量或 `> 8K` 经验可掩盖区间当作代码配置常数；核查线上是否进入两段式路径必须检验 `total_len * TP > 16384`（严格大于）、当前量化方法以及 `moe_comm_strategy = allgather_reducescatter` 分支。
- **零余量集体通信与跨流接收栅栏**：当本卡 $m \le a$（即 $m_{\text{rest}} = 0$）时，其他 EP Rank 仍可能有非零尾段，本卡**严禁单边跳过第二波集体通信**；在读取接收缓冲执行逆置换前，必须经时间线与压力测试确认两波接收事件与侧流共享专家事件均已真正就绪。

#### 在框架与系统中的使用方式

Prefill 模型配置设定 `"moe_comm_strategy": "allgather_reducescatter"` 与 `"moe_tbo_threshold": 16384`；动态均衡由 `HixlEplbCommunicator` 驱动。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-06-FLEXMOE-TBO-EPLB`（设置 `parallel.topology = "ep2"`、`parallel.moe_dual_path_threshold = 16384`、`parallel.balance_experts = True`，关联 `KIR-ECO-STORY-09-MOE_DISPATCH_AND_COM` 与 `KIR-ECO-DI-06-EPLB_SCHEDULE`），绑定教训 `LL-PANGU-SERVE-003` 与护栏 `guard_pangu_serve_prefill_partition`。

> **官方参考文档与源码**：[A3 推理报告 · FlexMoE 两段式重叠（L238–278）](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/docs/openPangu%20%E5%9F%BA%E4%BA%8E%E6%98%87%E8%85%BEA3%E8%B6%85%E8%8A%82%E7%82%B9%E7%9A%84%E9%AB%98%E6%80%A7%E8%83%BD%E6%8E%A8%E7%90%86%E5%AE%9E%E8%B7%B5.md#L238-L278) · [pangu_v2_moe.py TBO 实现](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/v1/models/pangu/pangu_v2_moe.py#L2103-L2196) · [eplb_communicate.py](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/distributed/eplb_communicate.py)

### 3.3 短余长 Prefill 六档 FULL 图捕获、PAD 槽隔离与冷启动缓存

#### 解决什么问题

在 Work 多轮办公负载中，全局前缀缓存命中率超过 `90%`（达 `94%`），带来一个关键负载变形：**超过 `70%` 的 Prefill 步骤在扣除命中前缀并计入 256-Token 重放后，实际需要计算的剩余长度不足 `1024` 个 Token**。在这种短余长区间内，505B 模型跨越 50 余层混合网络与投机层所需的数千次单算子逐个下发使系统彻底退化为 **Host CPU 下发受限（Host-Bound）**——从表 3-1 可见，Eager 模式下 `128` Token 到 `768` Token 的纯模型耗时几乎僵死在 `186.72–199.38 ms` 水平线上，算的 Token 少 6 倍却省不下一点时间！同时，若直接用静态图对变长输入做尾部补齐，并入最后一条真实请求的 Padding 行会直接改写其 MoME 卷积状态，毒化后续所有 Decode 步；而多档图编译与 505B 权重后处理又会显著拖慢实例冷启动。

#### 核心原理

系统针对短余长 Prefill 设计了 **`128..768` 六档 `FULL` ACLGraph 捕获**、**独立无效 `PAD` 请求槽隔离**以及**三级池化冷启动缓存**：

1. **六档分桶覆盖与纯模型/端到端收益拆解**
   综合步数分布与编译内存开销，Prefill 侧配置 `128, 256, 384, 512, 640, 768` 六个 `FULL` 图捕获档位（依赖 AICPU FA Tiling 元数据动态更新通道），余长 `> 768`（占 `25.9%` 步数）或混有非纯 Prefill 条件时平滑回退至 Eager 模式。

   **表 3-1：Work 负载 Prefill 六档 `FULL` 图与 Eager 纯模型执行耗时实测对照**

   | 捕获图档位（Tokens） | 占全部 Prefill 步数比例 | `FULL` 入图耗时（ms） | `Eager` 模式耗时（ms） | 纯模型加速比 | 负载分布特征说明 |
   | :---: | :---: | :---: | :---: | :---: | :--- |
   | **`128`** | `6.7%` | **`63.69`** | `186.72` | **`2.93x`** | 极短增量追问，下发开销消除最显著 |
   | **`256`** | **`52.0%`** | **`100.44`** | `197.00` | **`1.96x`** | **主峰档位**（含 256-Token MoME 重放对齐） |
   | **`384`** | `7.7%` | **`120.17`** | `197.55` | **`1.64x`** | 中短增量提示 |
   | **`512`** | `3.0%` | **`142.62`** | `199.38` | **`1.39x`** | 计算占比逐步抬升 |
   | **`640`** | `2.6%` | **`164.30`** | `199.07` | **`1.21x`** | 接近计算受限拐点 |
   | **`768`** | `2.0%` | **`181.18`** | `198.71` | **`1.09x`** | 最大入图档位（六档合计覆盖 **`74.0%`** 步数） |
   | **`> 768`（回退）** | `25.9%` | `417.20` | `417.30` | `1.00x` | 算力受限长输入，自动走 Eager + FlexMoE |

   受主峰 `256` 档（占过半步数，`1.96x`）带动，Work 负载端到端平均 TTFT 从 **`536 ms` 降至 `460 ms`**（报告记下降 `15%`，按展示值精确复算为 `14.18%`；评估整体收益时绝不可用仅占 `6.7%` 步数的 `128` 档 `2.93x` 外推全系统）。
2. **独立无效 `PAD` 请求槽隔离与主/MTP 同档重切分（`mome.py` / `pangu_v2_moe_mtp.py`）**
   假设当前步有 $B$ 条真实请求、有效总行数 $N = 251$，向上匹配到档位 $W = 256$。系统**绝不把多出的 `5` 行补在最后一条真实请求末尾**，而是将其单独构造为第 $B+1$ 条虚拟 `PAD` 请求段（累计长度数组 `query_start_loc` 包含 $B + 2$ 个边界点），并为其绑定专用的无效请求槽位（`_pin_pad_request_slot`），在注意力 KV 写入、MoME 卷积历史更新与首字采样处全部屏蔽。与此同时，草稿模型 `MTP` 与主模型绑定同一捕获档位，将其 SP 分片固定在常驻稳定缓冲内按当前档位宽度动态重切分（`_pin_sp_shard`），严防首次捕获档位被错误固化到后续不同宽度的回放中。
3. **Pangu-FusionPool 三级冷启动产物缓存（稳态时间之外的启动加速）**
   为化解多档图编译与 505B 量化打包带来的实例拉起耗时，`Pangu-FusionPool` 提供三套独立校验缓存：
   - **`npugraph_cache`**：按图构建身份与输入摘要索引 `.ngc` 图文件及伴随元数据，校验失配时自动重编；
   - **`static_kernel_cache`**：由 Pod 内 `rank 0` 统一组织清单、有界拉取并完整校验后发布静态算子二进制，缺件回退重编；
   - **`weight_loader`（分层与 `pre-PWAL` 捕获）**：主模型与草稿模型分别绑定 `world_size / rank / 布局 / 配置指纹`，在 `process_weights_after_loading`（PWAL）之前冻结张量快照，热恢复后仅执行一次在线转换，避免重复解包或重复后处理错误。

```mermaid
flowchart TD
    IN["Prefill 待算余长 N (如命中后含重放 N=251)"] --> CHK{"纯 Prefill 且 N <= 768?"}
    CHK -->|"否 (占25.9%步数)"| EAG["回退 Eager 模式 (结合 FelixCP + FlexMoE)"]
    CHK -->|"是 (占74.0%步数, 匹配六档 128..768)"| PAD["构造 B+2 边界 query_start_loc · 将 W-N=5 行隔离至独立无效 PAD 请求槽"]
    PAD --> SYNC["更新常驻输入缓冲 + AICPU FA Tiling 元数据 + 主模型与 MTP 同档重切 SP 分片"]
    SYNC --> REP["ACLGraph 整图回放 (256主峰档 197.00ms -> 100.44ms, Work TTFT 536ms -> 460ms)"]
    COLD["冷启动旁路加速 · npugraph_cache (.ngc) + static_kernel_cache + pre-PWAL 权重快照"] -.->|"仅加速首次拉起/预热"| REP
```

#### 适用场景与边界条件

- **严禁污染末条序列状态**：验收短图回放时，仅检查当步输出的首个 Token 远远不够——若 `PAD` 行误并入末条真实请求，首字采样点仍在真实末尾因而看似正确，但该请求的 MoME 卷积状态已被后 5 行垃圾覆盖，会在**下一步 Decode** 才开始出现隐蔽的续写退化（建议按 `128 -> 768 -> 256` 交替轮换档位做多步 Logits 与 MTP 接受率对齐）。
- **冷启动与稳态口径分离**：三级产物缓存仅缩短冷启动编译与权重装载耗时，不得计入表 3-1 的稳态图回放加速收益。

#### 在框架与系统中的使用方式

`2P8-1D8` 部署文件在 Prefill 段配置 `cudagraph_capture_sizes: [128, 256, 384, 512, 640, 768]`，模型 JSON 开启 AICPU FA Tiling 与 Prefill 图特性（`apply_prefill_cudagraph`）。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-07-PREFILL-FULL-GRAPH`（设置 `graph.capture = "aclgraph"`、`graph.jit_warmup = True`、`graph.draft_tokens = 7`，关联 `KIR-CB-038-P143_ATTENTION_HOST_LAUNCH_M`），绑定教训 `LL-PANGU-SERVE-004` 与护栏 `guard_pangu_serve_graph_state`。

> **官方参考文档与源码**：[A3 推理报告 · Prefill 图模式（L280–316）](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/docs/openPangu%20%E5%9F%BA%E4%BA%8E%E6%98%87%E8%85%BEA3%E8%B6%85%E8%8A%82%E7%82%B9%E7%9A%84%E9%AB%98%E6%80%A7%E8%83%BD%E6%8E%A8%E7%90%86%E5%AE%9E%E8%B7%B5.md#L280-L316) · [NPU 图缓存设计](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionPool/npugraph_cache/docs/npugraph_cache_pool_design.md) · [静态 Kernel 缓存设计](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionPool/static_kernel_cache/docs/static-kernel-cache-design.md) · [Pre-PWAL 权重捕获设计](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionPool/weight_loader/docs/processed-weight-pre-pwal-capture-design.md)

---

## 4. W4A8C8 混合精度量化、Omni-Inference 多流融合与全链路追踪

### 4.1 W4A8C8 分层混合精度与非连续 INT8 KV 页字节布局

#### 解决什么问题

505B 规模的 `openPangu-2.1-Pro` 即便在 `W8A8` 下模型权重仍高达约 **`517 GB`**，不仅占用大量单机 HBM 挤压长上下文 KV 容量，还在 Decode 每步专家权重读取与 `128K–512K` 跨机 P->D KV 拉取上形成沉重的带宽墙。然而，若盲目对全网权重、激活与 MLA/DSA 缓存实施无差别 `W4A8C8` 量化，会立即触发三类精度崩塌：第一，`384 选 8` 的离散专家门控与 Lightning Indexer 选块投影对微小数值扰动极度敏感，量化会直接翻转选出的专家与稀疏上下文块；第二，MLA 矩阵吸收后的 `kv_b_proj` 同时以原方向和转置方向参与乘法，单轴通道尺度会落入内积收缩维导致无法在输出端反量化；第三，RoPE 旋转位置键与末段敏感 MoE 层（如第 42、43 层）在低比特下会出现长程注意力退化。

#### 核心原理

系统采用 **`flex-awq-ssz` 分层混合精度配方**（将占总参数约 `98%` 的路由专家主体压至静态逐输出通道对称 INT4，整模权重从 **`517 GB` 降至 `270 GB`**，缩减 `47.8%`）与**非连续分组动态 `C8` KV 字节布局**：

1. **全网分层精度决策与矩阵吸收尺度方向证明**
   - **为什么 `kv_b_proj` 必须保留 BF16**：设按输出列通道静态量化的权重反量化近似为 $W \approx Q \cdot \operatorname{diag}(s)$。正向线性投影满足 $X W \approx (X Q)\operatorname{diag}(s)$，可在 INT8 整数矩阵乘输出端逐列乘上 $s$；但在 MLA 矩阵吸收（Absorb）变换后，另一侧运算需要计算转置乘法：

     $$
     X W^{\mathsf{T}} \approx X \big(\operatorname{diag}(s) Q^{\mathsf{T}}\big) = \big(X \operatorname{diag}(s)\big) Q^{\mathsf{T}}
     $$

     此时逐通道尺度 $s$ 落入了矩阵乘法的**求和收缩维（Contraction Axis）**，无法提取到矩阵乘外部做统一输出缩放，故 `kv_b_proj` 与低秩入口小矩阵 `q_a_proj / kv_a_proj` 严格保留 `BF16`，而大投影 `q_b_proj / o_proj` 采用 `INT8/INT8`。
   - **敏感层与控制通路保护**：Dense `0–2` 层投影保持 `INT8/INT8`；MoE `3–49` 层路由专家主体采用 `W4A8`（激活逐 Token 动态 INT8），但高敏感的**第 `42`、`43` 层路由专家以及 `MTP` 草稿路由专家显式回退至 `INT8`**；`384 选 8` 的 `mlp.gate` 保持 **`FP32`**；侧流可掩盖的 `shared_experts`、词表头尾、`mHC`、`MTP eh_proj` 以及 `LI` 打分投影（`wq_b / wk / weights_proj`）全部保留 **`BF16`**。在七项权威评测集（`τ²-bench` `+2.28`、`LongBench v2 120K` `+0.79`、`CL-bench` `+0.62`、`HMMT Feb 2026` `+0.57`、`LiveCodeBench v6` `-0.75`、`Longbench-v2-496K` `-1.19`、`GPQA-Diamond` `-1.01`）上，相对 BF16 **平均分微升 `+0.187`**（4 升 3 降）。
   - **Optiquant `SSZ` 迭代与半字节打包**：在 `tools/quant/python/optiquant/int4.py` 中，对称 INT4 取值 $[-7, 7]$（非对称 $[-8, 7]$），固定量化整数 $a = q - z$ 后按最小二乘迭代更新浮点尺度 $s = \frac{\sum (a x)}{\max(\sum a^2,\; 10^{-5})}$（默认 50 步）；存储时每字节高低半字节（Nibble）打包相邻两个输出通道，FP32 尺度的 32 位比特模式编码在 `INT64` 的低 32 位，加载后由 `compressed_tensors_moe.py` 还原并生成 8 倍行和补偿（启用对称权重且非 `mega_moe` 时支持 `W4A8 ENK GMM` 重排）。
2. **`C8` 非连续 KV 缓存逐字节核算、容量跃升与跨机拉取加速**
   对于单条 MLA 潜空间主 KV（`512` 维 `NoPE` + `64` 维 `RoPE`）：`512` 维 `NoPE` 沿特征维切为 `4` 组，每组存 `128` 个 `INT8` 元素配 `1` 个 `FP32`（4 字节）动态 Scale；`64` 维位置敏感 `RoPE` 保留 `BF16`（2 字节）。同时，DSA 层的 LI 检索缓存额外存储 `128` 个 `INT8` 元素配 `1` 个 `FP16`（2 字节）Scale（即「投影权重保持 BF16 稳选块边界，落地索引存 INT8 省带宽」）：

   $$
   \text{Bytes}_{\text{SWA, payload}} = 4 \times (128 \times 1 + 4) + 64 \times 2 = 528 + 128 = \mathbf{656\text{ B/token}}
   $$

   $$
   \text{Bytes}_{\text{DSA, payload}} = 656 + (128 \times 1 + 2) = 656 + 130 = \mathbf{786\text{ B/token}}
   $$

   **表 4-1：`C8` 量化前后单 Token KV 字节、512K 上下文系统容量与 Decode 跨机拉取耗时实测**

   | 评估维度 | 量化前基线（仅 LI 已量化 / `W4A8C16`） | `W4A8C8`（主 KV 与 LI 均量化） | 实测改善幅度与工程核算细节 |
   | :--- | :---: | :---: | :--- |
   | **DSA 有效字段字节** | `1282 B/token` | **`786 B/token`** | 减少 `496 B`（**`-38.69%`**）；写入时融合量化，读时由量化 SFA 反量化 |
   | **SWA 有效字段字节** | `1152 B/token` | **`656 B/token`** | 减少 `496 B`（**`-43.06%`**）；实仓双缓存接口另加 **1 字节占位（`657 B`）** 及混合组对齐填充 |
   | **Prefill 512K 容量** | `659,255 tokens`（`1.26` 份） | **`1,013,555 tokens`**（**`1.93` 份**） | 单实例可驻留 Token 容量提升 **`+53.74%`**（按 `/ 524288` 折算并发份数） |
   | **Decode 512K 容量** | `935,784 tokens`（`1.78` 份） | **`1,691,663 tokens`**（**`3.23` 份**） | 容量提升 **`+80.77%`**（报告亮点中的 `3.23` 指可容纳 512K 上下文份数，非提升 3.23 倍） |
   | **D 侧 `46K` KV 拉取** | `56.85 ms` | **`31.40 ms`** | `47,104` Token 输入（512 请求、并发 128），纯 `pull_ms` 节省 `25.45 ms`（**`-44.77%`**） |
   | **D 侧 `128K` KV 拉取** | `150.15 ms` | **`82.94 ms`** | `131,072` Token 输入，纯 `pull_ms` 节省 `67.20 ms`（**`-44.76%`**，不含排队与建链） |

```mermaid
flowchart TD
    subgraph WMIX["505B 权重与计算分层精度 (517 GB -> 270 GB, -47.8%)"]
        W4["MoE 3-49层路由专家 (除42/43层) · W4A8 静态逐通道对称INT4 + 动态Token INT8"]
        W8["Dense 0-2层 + MoE 42/43层回退 + MTP专家 + MLA q_b/o_proj · W8A8 (INT8)"]
        W16["kv_b_proj(防转置收缩维失配) + q_a/kv_a + LI投影 + 共享专家 + mHC · BF16"]
        W32["384选8 路由门控 mlp.gate · FP32 (防离散Top-8翻转)"]
    end

    subgraph C8["非连续 C8 KV 缓存单 Token 字节布局 (D侧512K容量 +80.77%, KV拉取 -44.8%)"]
        NOPE["512维 NoPE · 4组 x (128B INT8 + 4B FP32 Scale) = 528 B"]
        ROPE["64维 RoPE 位置键 · 64 x 2B BF16 = 128 B"]
        SWA_B["SWA 有效载荷 = 656 B (实仓接口分配 657 B + 混合组对齐填充)"]
        DSA_B["DSA 有效载荷 = 656 B + LI (128B INT8 + 2B FP16 Scale) = 786 B"]

        NOPE --> SWA_B
        ROPE --> SWA_B
        SWA_B --> DSA_B
    end
```

#### 适用场景与边界条件

- **张量文件与最长匹配配置同步红线**：通用 `Optiquant` 脚本 `quant_pangu_v2.py --w4` 默认保护共享专家与门控，但**不会自动把第 42、43 层及 MTP 路由专家切回 INT8**，而运行时 `compressed_tensors.py` 按名称最长匹配规则选路——若仅在 `config.json` 中补写 INT8 例外却仍加载半字节打包的 INT4 权重文件，会导致物理读取步长彻底错乱，上线前必须逐层联合校验实际张量形状、Scale 位模式与运行时分支（非对称零点偏移经 `-s*z` 折叠后严禁二次变号）。
- **后端与真实分配步长契约**：`_init_swa_int8` 明确要求 Atlas A3、`512+64` MLA、AICPU 元数据与 PA 首块（排除 CLA 复用，且另一后端 `npu_dsa.py` 会直接拒绝 `int8_ds_mla`），不可跨硬件直接外推到昇腾 950；分配与跨机拷贝 SWA 页时必须计入 `657 B` 接口占位与混合页最大组件填充，不能按 `656 B` 裸算缓冲区。

#### 在框架与系统中的使用方式

离线量化通过 `tools/quant/quant_pangu_v2.py` 生成权重（注：离线逐层标量工具 `faquant.py` 与线上四组动态 `C8` 布局分属不同路径）；服务部署开启 `int8_ds_mla: true`、非连续 KV 与 `W4A8 ENK GMM`。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-08-W4A8C8-MIXED-PRECISION`（设置 `kir.quant_mode = "w4a8"`、`kv.kv_quant = "int8_dsa"`、`kv.non_contiguous_kv = True`，关联 `KIR-CB-044`、`KIR-ECO-DI-02` 与 `KIR-CB-103`），绑定教训 `LL-PANGU-SERVE-005` 与护栏 `guard_pangu_serve_mixed_precision`。

> **官方参考文档与源码**：[A3 推理报告 · W4A8C8 低比特量化（L318–387）](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/docs/openPangu%20%E5%9F%BA%E4%BA%8E%E6%98%87%E8%85%BEA3%E8%B6%85%E8%8A%82%E7%82%B9%E7%9A%84%E9%AB%98%E6%80%A7%E8%83%BD%E6%8E%A8%E7%90%86%E5%AE%9E%E8%B7%B5.md#L318-L387) · [Optiquant 量化指南](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/quant/README.md) · [compressed_tensors_moe.py](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/layers/quantization/compressed_tensors/compressed_tensors_moe.py)

### 4.2 Omni-Inference 双流重叠、算子融合与 MRv2 异步调度

#### 解决什么问题

进入 Decode 逐词生成阶段（尤其开启 `MTP7` 后单逻辑 Rank 一步处理 `96` 个位置），单步耗时被压缩至十毫秒级，此时三类细粒度损耗浮出水面：第一，DSA 注意力前处理同时包含主查询/主 KV 低秩投影与 LI 检索器的查询/键/权重更新，单流串行执行无法跑满双类计算单元；第二，分立的量化检索器、稀疏注意力与 4 流 `mHC` 残差层产生大量核间 HBM 往返；第三，传统同步执行器在 NPU 跑完第 $k$ 步回传结果后，才由主机 CPU 串行准备第 $k+1$ 步的调度表与页元数据，每步白白多出约 `2 ms` 的主机空隙。

#### 核心原理

`Omni-Inference` 在 Decode 侧联合实施了**主侧双流前处理重叠**、**三大核心融合算子替换**、**`MRv2`（ModelRunner v2）UVA 异步调度**以及 **`NpuGraphEx` 图执行**：

1. **DSA Decode 主侧双流精细事件编排（`_mla_prolog_dsa_multistream`）**
   在 `omni/v1/layers/attention/npu_pangu.py`（L4091–4185）中，前处理被拆到两条并发 NPU 流：
   - **主流（Main Stream）**：计算主 Query、索引 Key 与打分权重，等待侧流的 KV 低秩分支就绪事件后更新**主缓存 0**；
   - **侧流（Side Stream）**：先行执行 KV 下投影并向主流发就绪事件，随后反过来等待主流的 Query 低秩结果及索引 Key/Weight 事件，接续完成索引 Query 投影、RoPE、**缓存 1/2** 更新以及 Lightning Indexer 选块（源码中针对不同子阶段可见 `(16, 24)`、`(8, 24)`、`(12, 24)` 等局部核数配比）。
   实现上刻意保留主缓存的原始张量别名，防止图编译器因虚假别名依赖将主缓存 0 与侧流缓存 1/2 的独立写入重新退化为串行执行，并对所有跨流消费张量显式延长生命周期（`record_stream`）。此外，在 MoE 层同样利用侧流使 BF16 共享专家与路由专家的 `dispatch_combine` 通信重叠。
2. **三大融合算子整网记账（对照 7.4 节微架构内核）**
   推理引擎通过 `ops/_loader.py` 加载面向 Atlas A3 的定制融合内核（注：该提交的 `ops/README.md` 明确说明 A5/950 原生核二进制未随该包发布，核内设计详见 [7.4 openPangu-op 昇腾核心算子重写与 Tango-KIR 映射](04-openpangu-ascend-ops.md)）：
   - **量化检索器 `QLI`（`_apply_lightning_indexer_quant`）**：单算子加速 **`2.6x+`**，带动整网推理收益 **`9%+`**；
   - **量化稀疏注意力 `SFA`（`_apply_kv_int8_attention`）**：单算子加速 **`2x+`**，整网耗时降低 **`3%+`**；
   - **跨层流形超连接 `Mega mHC`（`mhc_sandwich_norm_post_pre`）**：将 `mHC` 算子族在整网中的耗时占比从 **`7%` 压降至 `2%`**（对末层及 `engram` 等不满足跨层三明治合并条件的边界层自动保留独立前后处理）。
3. **`MRv2` 异步调度与 UVA Pinned 槽位事件（`mode.py` / `buffer_utils.py`）**
   启用 `MRv2` 后，主机 CPU 对第 $k+1$ 步的请求调度、分页块表与输入元数据准备完全与 NPU 第 $k$ 步的核函数执行重叠；NPU 设备端在完成第 $k$ 步采样/投机验证后，通过统一虚拟寻址（`OMNI_NPU_V2_UVA`）**直接原地更新已注册的 Pinned 主机内存缓冲区**（`NPUUvaBuffer`）中的 `all_token_ids` 与下一步 `input_ids`，免去主机等待读回再重填 `H2D` 的往返同步，实测直接令 **TPOT 减少 `2 ms`**。每个槽位均绑定独立的按槽 `H2D` 事件（`copy_to_uva_with_slot_event`），确保在发生 `MTP` 投机拒绝回退或请求抢占时，主机绝不会在设备读完旧槽位前提前覆写该槽。

```mermaid
flowchart LR
    subgraph DSA_MS["DSA Decode 双流前处理并发 (_mla_prolog_dsa_multistream)"]
        MS["主流 · 生产主Q + 索引K/W -> 等侧流KV低秩事件 -> 更新主缓存0 -> 执行量化SFA"]
        SS["侧流 · 先算KV下投影并通知主流 -> 等主流Q低秩与K/W -> 算索引Q+RoPE+更新缓存1/2+执行QLI(2.6x+)"]
        SS -->|"KV低秩就绪事件"| MS
        MS -->|"Q低秩与索引K/W事件"| SS
        SS -->|"Top-K稀疏索引就绪"| MS
    end

    subgraph MRV2["MRv2 异步流水与融合执行 (TPOT -2ms, Mega mHC 7%->2%)"]
        CPU["Host CPU · 异步编排第 k+1 步调度与页表 (按槽事件防投机拒绝踩踏)"]
        NPU["NPU 设备 (FULL_DECODE_ONLY + NpuGraphEx) · 执行第 k 步并通过 UVA 直写 Pinned input_ids / all_token_ids"]
        CPU -->|"槽位空闲后异步H2D"| NPU
        NPU -->|"UVA直更下一步输入"| NPU
    end

    DSA_MS --> MRV2
```

#### 适用场景与边界条件

- **采样侧流关闭与尾部层融合豁免**：在开启 Decode 图捕获（`FULL_DECODE_ONLY` / `NpuGraphEx`）的生产配置（如 `pangu_v2_moe_bf16_a3_505B_xp1d_d_claw.json`）中，虽然 `enable_multi_stream: true`，但**采样多流被单独显式关闭**，以防图回放时采样侧流与 `mHC` 写入发生竞态；`Mega mHC` 融合亦不得强行套用于网络最末层或挂载特殊分支的非标准层边界。
- **自定义 CCE 下发环形参数槽深度**：自编算子通过 AIV 参数环（`ops_launch`）异步下发时，环形参数槽数量必须足以覆盖全部在途未完成任务，否则主机过早绕回覆写槽位会引发偶发读旧值故障。

#### 在框架与系统中的使用方式

Decode 部署配置设定 `FULL_DECODE_ONLY`（如 `2P8-1D8` 编译 `12` 与 `96`、`4P8-1D8` 捕获 `8, 16, 24, 32`）、`npugraph_ex_config`、`OMNI_NPU_V2_UVA` 以及模型侧 `dispatch_combine`、`enable_multi_stream`。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-09-OMNI-MULTISTREAM-FUSION`（设置 `graph.capture = "aclgraph"`、`graph.npugraph_ex = True`、`kv.non_contiguous_kv = True`，关联 `KIR-CB-093` 与 `KIR-ECO-STORY-06`），同时受教训 `LL-PANGU-SERVE-004`、`LL-PANGU-SERVE-005` 及护栏 `guard_pangu_serve_graph_state`、`guard_pangu_serve_mixed_precision` 保护。

> **官方参考文档与源码**：[A3 推理报告 · 异步调度与算子优化（L19, L393–405）](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/docs/openPangu%20%E5%9F%BA%E4%BA%8E%E6%98%87%E8%85%BEA3%E8%B6%85%E8%8A%82%E7%82%B9%E7%9A%84%E9%AB%98%E6%80%A7%E8%83%BD%E6%8E%A8%E7%90%86%E5%AE%9E%E8%B7%B5.md#L393-L405) · [ops 目录说明](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/ops/README.md) · [CCE 算子下发与通信协议规范](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/ops/cce/launch/doc.md)

### 4.3 Omni-Trace 跨角色全链路追踪与成对时间戳归因

#### 解决什么问题

在跨多台 A3 节点的 PD 分离服务中，一条请求的端到端首字与解码时延横跨网关分词、Proxy 排队、Prefill 前缀拉取、分档图或 Eager 计算、P->D `LLMD` 跨机拉取以及 Decode 投机步进等多个进程与主机时钟。若直接对不同阶段日志各自求全局算术平均再相减，一旦部分请求因全命中跳过某阶段、因取消缺失右端点、或混入了 `completion` 与 `chat` 两种不同前缀格式的请求 ID，就会算出虚假的负耗时或把异常回退样本掩盖成「极速样本」；此外，还极易把服务端 SSE 流的内部 `yield` 时刻误当作客户端真实收到首个有效字符的 TTFT。

#### 核心原理

`Omni-Trace`（`tools/omni_trace/` 与 `patch_trace.py`）构建了一套**按角色无侵入动态打桩、按归一化 RequestID 对齐、仅在双端共同有效样本集上做差**的全链路时延拆解流水线：

1. **导入前角色绑定与可插拔探针（`ProfilerDynamicPatch`）**
   在进程导入框架前通过环境变量声明 `OMNIINFER_ROOT`、`OMNI_TRACE_OUTPUT_DIRECTORY` 以及严格三选一的进程角色 `OMNI_PD_ROLE in {encode, prefill, decode}`。动态补丁根据 `omnilogger_namelist.yml` 按需挂载轻量级 `timer`、`marker`、`torch_npu` 或 `VizTracer` 包装器（正式测速前须先单独量化探针自身的打点开销）。
2. **请求号归一化与服务端 Yield 语义对齐（`parse_logs.py`）**
   解析器将 `cmpl-...` 与 `chatcmpl-...` 等不同入口产生的请求标识符统一归一化，对同一请求同一动作保留最早有效时间戳，产出请求级 `time_analysis.xlsx` 与步级 `engine_step.xlsx`。在流式服务输出中，由于第 1 次 `yield` 通常对应角色头或空握手帧，解析器将**第 `2, 3, 4` 次 `yield` 依次标记为前三个真实 Decode 输出步**，而客户端侧包含网络传输的首字到达时间（Client TTFT）仍须由压测客户端独立采集对照。
3. **成对有效行均值差公式（`process_time_analysis.py`）**
   对 `time_analysis_rules.yaml` 定义的任意阶段区间（例如 `Start pull kv` 到 `Finish pull kv` 对应的纯 `pull_ms`），令 $t_{i, L}$ 与 $t_{i, R}$ 分别为请求 $i$ 在左、右两个动作上的时间戳，定义双端共同有效样本集合 $\mathcal{V}_{L,R} = \{i \mid t_{i,L} \text{ 有效 且 } t_{i,R} \text{ 有效}\}$。区间平均耗时（毫秒）严格按成对差值计算：

   $$
   \overline{\Delta t}_{L \to R} = \begin{cases} \dfrac{1000}{|\mathcal{V}_{L,R}|} \displaystyle\sum_{i \in \mathcal{V}_{L,R}} \left(t_{i, R} - t_{i, L}\right), & |\mathcal{V}_{L,R}| > 0 \\[10pt] \text{``-''（缺失标记）}, & |\mathcal{V}_{L,R}| = 0 \end{cases}
   $$

   这一配对规则保证了任何缺列或未走过该分支的请求绝不会被当作 `0 ms` 掺入分母，也杜绝了用两个不同样本子集的均值直接相减（$\bar{t}_R - \bar{t}_L$）。同时，由于各阶段有效子集 $\mathcal{V}$ 可能不同且存在多流并发重叠，分析报告要求同时补报有效请求数、跨机 NTP/PTP 时钟偏移以及 `p50 / p99` 分位数，**不同并发区间的平均耗时不可直接线性相加充当 E2E**。当遇到融合后数值或接受率异常时，则切换到另一路独立精度诊断工具 `msprobe`（`omni/diagnostics/msprobe.py`）与 `accuracy_alignment`（先用 `pure_real` 保留生产融合定位首个分歧点，再用 `train_ref` 暂关 `mHC` 与 MLA 前处理融合比对单算子边界）。

```mermaid
flowchart LR
    ROLE["多角色进程打点 · OMNI_PD_ROLE = encode / prefill / decode (按 omnilogger_namelist 注入探针)"]
    ROLE --> PARSE["parse_logs.py · 归一化 chat/cmpl RequestID, 保留首动作时间戳, 第2/3/4次 yield 标为前3个Decode步"]
    PARSE --> PAIR["process_time_analysis.py · 筛选左右时间戳均有效的交集样本 V_LR 计算 1000*mean(t_R - t_L)"]
    PAIR --> OUT["产出 process_time_analysis.xlsx + engine_step.xlsx (缺共同样本标 '-', 无encode须同传 --disable-encode)"]
    DIAG["精度旁路诊断 · msprobe + accuracy_alignment (pure_real 定位首分歧 -> train_ref 拆融合边界)"] -.->|"与性能测速隔离运行"| OUT
```

#### 适用场景与边界条件

- **`--disable-encode` 一致性与跨机时钟要求**：在未独立部署 `encode` 角色的常规文本推理集群中，执行 `parse_logs.py` 与 `process_time_analysis.py` 两步时必须一致传入 `--disable-encode`；跨节点计算 P->D 事件时间差前必须先校准主机时钟偏移，而单节点 D 侧内部的 `pull_ms`（如表 4-1 的 `82.94 ms`）仅度量拉取动作本身，不含前置排队与建链耗时。
- **切勿混淆 `msprobe` 与 `Omni-Trace` 开关**：重度张量转储（`msprobe`）或 `train_ref` 参考对齐模式会破坏图捕获与融合流水，其运行耗时严禁代入生产性能报表。

#### 在框架与系统中的使用方式

上线剖析时配置 `OMNIINFER_ROOT`、`PYTHONPATH=$OMNIINFER_ROOT/tools`、`OMNI_TRACE_OUTPUT_DIRECTORY` 与各实例 `OMNI_PD_ROLE`，事后运行 `parse_logs.py` 与 `process_time_analysis.py` 并按「缓存命中层级 × 剩余长度图档 × MTP 接受长度」分桶联查。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-10-OMNI-TRACE`（设置辅助诊断位 `kir.msprobe_diag = True`，Omni-Trace 本身通过角色环境变量独立启用），绑定教训 `LL-PANGU-SERVE-004` 与护栏 `guard_pangu_serve_graph_state`。

> **官方参考文档与源码**：[Omni-Trace 使用指南](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/omni_trace/README.md) · [Accuracy Alignment 精度对齐说明](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/diagnostics/accuracy_alignment/README.md)

---

## 5. openPangu-GenRec-Infer：昇腾 950 生成式推荐引擎与图调度

### 5.1 时域 PD 分离、请求合一与三阶段受限动态 SID Beam Search

#### 解决什么问题

在生成式推荐（Generative Recommendation）场景中，系统输入用户 `0.1K–10K` 长度的历史交互行为与实时上下文，通过 `openPangu-1B-Rec`（实仓注册为稠密架构 `PanguEmbeddedForCausalLM`）执行 **1 次 Prefill 与 2 次 Decode**，自回归生成由三段离散语义 ID（Semantic ID，`SID = (a, b, c)`）组成的物品编码树，业务延迟红线严苛至**端到端 `< 100 ms`、目标吞吐 `10 万 QPS`**。若直接套用通用大语言模型推理框架，会立即遭遇三道阻塞墙：
1. **在线长历史 Prefill 挤压实时预算**：`10K` 用户历史在单次请求内现算 Prefill 耗时高达百毫秒级，无法与推荐链路的前置召回、粗排并行；
2. **三步分立调用与主机往返风暴**：将 1P + 2D 拆作三次独立调度步并在每步把 `Beam Width = 128` 的全词表 Logits 拷回 CPU 做候选筛选，主机同步开销甚至超过 1B 模型本身的计算耗时；
3. **非法商品幻觉与固定宽度算力错配**：无约束自由 Top-$K$ 会生成大量商品库中根本不存在的无效三元组，而首段语义集中度与末段多样性需求不同，固定等宽搜索在窄分布层浪费算力、在宽分布层又限制召回。

#### 核心原理

`openPangu-GenRec-Infer` 通过**时域 PD 分离**、**单生命周期请求合一（`async_beam_search`）**、**CSR 稀疏目录受限生成**及**动态 Beam 宽度契约**将昇腾 950 上的 `1K` 与 `10K`（`Beam Width = 128`）端到端时延分别从 **`403 ms` 压至 `27 ms`**（`-93.3%`）、从 **`1709 ms` 压至 `114 ms`**（`-93.3%`，Atlas A2 对照分别为 `822 -> 46 ms` 与 `3951 -> 261 ms`）：

1. **时域 PD 分离与前置业务流水重叠**
   不同于 A3 超节点按物理机器划分 P/D 集群的空域分离，推荐系统利用用户历史的强时间局部性实施**时域分离**：在流量低峰期离线预计算用户历史 KV，热点活跃用户驻留 HBM 一级缓存（L1），全量或主体用户存入 Mooncake DRAM 二级池（L2）。在线请求到达时，L1 命中仅需追加最新增量行为，L2 命中按层拉取；即便发生缓存未命中触发近线补算 Prefill，该补算也与推荐上游的传统召回、粗排及 Decode 特征准备同时启动，使暴露在关键路径上的新增等待压缩为：

   $$
   \Delta t_{\text{exposed\_wait}} \approx \max\!\big(0,\; t_{\text{history\_KV\_ready}} - t_{\text{upstream\_prep}}\big)
   $$

2. **请求合一（Request Merge）与设备常驻 FP32 累计选路（`llm.py` / `dynamic_beam.py`）**
   `async_beam_search` 仅向引擎提交一次 `generate` 请求：Prefill 直接产出首段 SID 候选，随后两步 Decode 在引擎内部连续闭环完成。调度器视角始终只维护一条逻辑请求，模型层将存活候选展平为批内行；整个生命周期内**候选 SID、FP32 累计对数概率与父序列指针全程常驻 NPU**，仅在终步完成后挂出一次整批结果。对请求 $b$、父分支 $p$ 与候选词 $j$，动态直接 Top-$K$ 先将 BF16 分数无损升格至 FP32，剔除越界 ID、非有限值及 $\le -10^{19}$ 的屏蔽占位符后，按请求内局部累计得分排序：

   $$
   s(b, p, j) = s_{\text{prev}}(b, p) + \log P(j \mid b, p), \qquad p = \left\lfloor \frac{f}{K_{\text{cand}}} \right\rfloor
   $$

   中间步按父行号稳定重排以便下游局部连续继承 KV——由于合法宽度内的父索引 `0..255` 可被 FP32 尾数精确无损表示，实现中将其转为浮点数参与设备端排序，巧妙绕开了该环境下较慢的 AiCPU 整数排序路径。
3. **CSR 稀疏商品目录约束与可选 `SIDLMHead` 阶段投影（`sid_lm_head.py`）**
   系统在初始化时校验 `A, B, C` 三段连续互不相交的语义词区间及成对提供的两份 CSR 稀疏转移表：首段合法集合、首段到次段的 `prefix1_offsets`、以及两段联合键到第三段的 `prefix2_value_offsets`。其中两段联合全局查找键严格定义为：

   $$
   \text{key}_{A,B} = a \cdot V_{\text{logits}} + b
   $$

   这里的步长 $V_{\text{logits}}$ **必须取包含对齐 Padding 在内的模型 `logits` 输出总列宽**（若误用更短的 `len(tokenizer)` 会导致第三段合法商品查找全部错位）。当满足单请求、`TP = PP = 1`、无量化/无偏置/无 Softcap 且三段各恰好为 `8192` 个连续 ID 时，还可开启 `PANGU_GR_SID_LM_HEAD=1` 独立复制三段紧凑输出头切片，按局部键 $(a - a_0) \times 8192 + (b - b_0)$ 仅投影当段合法子空间。
4. **动态 Beam 宽度显式契约**
   令 $w_0$ 为 Prefill 保留宽度，第 $t \in \{1, 2\}$ 步 Decode 消费 $w_{t-1}$ 条父路径、输出 $w_t$ 条子路径（首段分布集中时可先窄后宽如 `32, 64, 128`，兴趣分散时可先宽后窄如 `128, 64, 32`）。公开运行时契约要求每步宽度满足 $1 \le w_t \le \text{beam\_width} \le 256$ 且 $1 \le \text{num\_return\_sequences} \le \text{result\_width} \le w_{\text{last}}$；由于末步输出宽度 $w_{\text{last}}$ 无需再进入下一轮模型前向，批大小 $B$ 只需满足 Worker Token 容量预算：

   $$
   B \cdot \max(w_0, \dots, w_{S-2}) \le C_{\text{worker\_tokens}}
   $$

```mermaid
flowchart LR
    subgraph TPD["时域 PD 分离 (离线/近线/在线协同)"]
        OFF["低峰离线预计算 -> HBM L1 (热点) / Mooncake DRAM L2 (全量)"]
        NEAR["未命中时近线补算 Prefill (与召回/粗排重叠, 仅暴露 max(0, t_KV - t_prep))"]
    end

    subgraph ENGINE["GR-Engine 单次 generate 三阶段受限动态 Beam Search"]
        S1["Step 0 (Prefill) · 过滤合法 A 段 -> 选出 w_0 条首段 SID"]
        S2["Step 1 (Decode 1) · CSR 查 A->B 合法表 -> FP32 累计分选 w_1 条 (按父号稳定重排)"]
        S3["Step 2 (Decode 2) · 联合键 a*V_logits+b 查 C 合法表 -> 终步选出 w_2 条完整 SID 一次性回传"]
        S1 --> S2 --> S3
    end

    OFF --> S1
    NEAR --> S1
```

#### 适用场景与边界条件

- **模型架构与批次同构边界**：实仓注册表仅内建稠密模型 `PanguEmbeddedForCausalLM`（遇到路由专家层会显式拒绝，不可假设通用后端中的 MoE 组件已在 1B 样例启用）；动态宽度路径要求 NPU 异步执行、整批请求共享同一宽度计划、实际 Prefill 完整无局部前缀恢复，且与投机解码、Grammar 约束互斥（报告正文虽举例提及 `512` 宽度，但当前公开 Runner 契约硬上限为 `256`）。
- **`10K` 序列 `< 100 ms` 客观差距**：在昇腾 950 `10K` 输入下，`v3` 实测 `114 ms`（其中 Prefill `94 ms` 占 `82.46%`、Decode 仅 `20 ms`），汇报时不得声称 `10K` 全量在线直算已达 `< 100 ms`，工程上必须依靠时域 PD 分离与 L1/L2 用户缓存命中削减在线 Prefill 暴露。

#### 在框架与系统中的使用方式

通过 `model_zoo/openpangu/run_inference.sh` 与 `openpangu_vllm_inference.py` 配置 `BEAM_WIDTH`、动态宽度序列（如 `128,64,32`）、两份稀疏目录文件及可选 `PANGU_GR_SID_LM_HEAD=1`。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-11-GENREC-SID-BEAM-SEARCH`（设置 `sched.max_sequences = 256`、`sched.continuous = False`，关联 `KIR-CB-065-DEVICE_SIDE_GATHER`），绑定教训 `LL-PANGU-SERVE-006` 与护栏 `guard_pangu_serve_beam_lineage`。

> **官方参考文档与源码**：[openPangu-GenRec-Infer 技术报告](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/docs/openPangu-GenRec-Infer%E6%98%87%E8%85%BE950%E4%BA%B2%E5%92%8C%E7%9A%84%E7%94%9F%E6%88%90%E5%BC%8F%E6%8E%A8%E8%8D%90%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F.md) · [dynamic_beam.py 宽度契约](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm/vllm/dynamic_beam.py) · [NPU 动态选路实现](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/beam_search/dynamic_beam.py)

### 5.2 LiteAttention 共享前缀与私有后缀分离及在线 Softmax 合并

#### 解决什么问题

在 `Beam Width = 128`、`10K` 用户历史的推荐解码中，通用 PagedAttention 虽然允许 128 条分支通过页表指针指向相同的历史物理块，但每条 Beam 仍需各自重复遍历整张块表读取历史，且仅为后续生成的 `1–3` 个 SID 后缀 Token 就要给每条分支独立分配完整物理页并随每步淘汰重排块表。这导致大量 HBM 带宽与页槽位浪费在极短后缀的碎片化管理上（对应表 1-2 中 `v1` Decode 高达 `338 ms` @ 950 10K、`1062 ms` @ A2 10K）。而在将共享前缀与私有后缀拆成两段独立注意力计算后，若简单对两段已归一化的注意力输出取算术平均，又会因配分函数（分母）失配直接算错注意力结果；在父子路径复制时若原地读写还会发生跨用户串扰或同父多子覆盖。

#### 核心原理

`LiteAttention`（推动 `10K` E2E 从 `v1` 到 `v2` 在 950 上由 **`499 ms` 降至 `313 ms`**、在 A2 上由 **`1330 ms` 降至 `513 ms`**）通过**共享分页前缀 + 连续私有后缀双存储池**、**在线 Softmax 对数配分函数（LSE）精确合并**以及**无别名局部父路径继承**彻底消除解码冗余：

1. **共享/私有物理分离与 `BeamSearchBufferPool` 多档内存核算（`context.py`）**
   - **共享历史段**：每个请求只保留唯一一份分页历史 KV（首维为批请求数 $B$，附带每请求真实共享长度 `actual_shared_kvlen`），全部 $W$ 条候选零拷贝广播共读；
   - **私有后缀段**：跳过常规分页分配器，为总生成步数 $S$ 单独开辟按活跃宽度 $W$ 连续排布的专属张量 `[B, W, H_kv, S, D]`（每步由 `cache_unshared_kv` 按步号与头号直接定址写入）。对固定宽度 $W$、层数 $L$、元素字节数 $d$，私有 K+V 总字节数为 $2 \cdot L \cdot B \cdot W \cdot H_{\text{kv}} \cdot S \cdot D \cdot d$。
   在动态宽度下，`BeamSearchBufferPool` 先按基础容量 `beam_width` 常驻一组缓冲，再按各 Decode 步尚未覆盖的**实际输入活跃宽度**补充独立连续 Bank（因此动态变窄反而可能比固定等宽多驻留一组中间 Bank！）：

   **表 5-1：`BeamSearchBufferPool` 不同宽度计划的私有 KV 内存实算对照（$B_{\max}=1$, 容量 `128`, $S=3, L=16, H_{\text{kv}}=8, D=128$, `BF16`）**

   | 宽度计划 $(w_0, w_1, w_2)$ | Decode 各步实际消费输入宽度 | 缓冲池常驻的连续 Bank 宽度集合 | 私有 K+V 常驻显存精确值 | 内存行为解析 |
   | :--- | :---: | :---: | :---: | :--- |
   | **盲目按 `256` 逻辑槽全预留** | `128, 128` | `256 slots x 128`（错误估法） | `6 GiB`（反例） | 误将最大并发请求槽乘最大 Beam，显存爆炸 |
   | **固定等宽 `128, 128, 128`** | `128, 128` | `{128}` | **`24 MiB`** | 仅需常驻 `128` 一组：$2 \times 16 \times 1 \times 128 \times 8 \times 3 \times 128 \times 2\text{ B}$ |
   | **动态收窄 `128, 64, 32`** | `128, 64` | `{128, 64}` | **`36 MiB`** | `24 + 12 MiB`；末步输出 `32` 不再进下一步前向，无需分配 `32` Bank |
   | **动态扩宽 `32, 64, 128`** | `32, 64` | `{128（基础容量）, 64, 32}` | **`42 MiB`** | `24 + 12 + 6 MiB`；保留基础容量 `128` Bank，末步省去 KV 重排 |

2. **在线 Softmax 分段 LSE 精确合并公式与反例证明**
   对同一条候选 Query，设其在共享历史段与私有后缀段（经有效长度掩码过滤后）的注意力打分向量分别为 $z_1, z_2$，两段子核分别返回局部归一化输出 $o_i$ 与对数配分函数 $\ell_i = \log \sum \exp(z_i)$（$i \in \{1, 2\}$）。令稳定化参考极大值 $m = \max(\ell_1, \ell_2)$，重标度权重 $a_i = \exp(\ell_i - m)$，则全局精确合并输出 $o$ 与合并对数配分函数 $\operatorname{LSE}$ 为：

   $$
   o = \frac{a_1 o_1 + a_2 o_2}{a_1 + a_2}, \qquad \operatorname{LSE} = m + \log(a_1 + a_2)
   $$

   （当某一段为空时如首步私有后缀长度为 0，直接取非空段结果，严禁产生 $-\infty - (-\infty)$ 的 `NaN`。）
   - **直接算术平均的错误反例**：设共享段配分质量 $\exp(\ell_1) = 9$、局部输出 $o_1 = 2$；私有段配分质量 $\exp(\ell_2) = 1$、局部输出 $o_2 = 12$。按上式精确还原分子分母得 $o = (9 \times 2 + 1 \times 12) / (9 + 1) = \mathbf{3}$；若忽略 $\ell_i$ 直接算术平均 $(2 + 12)/2 = \mathbf{7}$，输出偏差超过 `133%`！
3. **请求内局部父索引映射、无别名先读后写与终步免搬移**
   批内第 $b$ 个请求的全局候选父索引必须先减去请求偏移 $b \cdot W$ 转化为请求内局部父序号，绝不允许跨用户继承私有 KV。当出现「同一父分支繁衍多个存活子节点」或「活跃宽度改变」时，`reorder_dynamic_kv` / `select_unshared_kv` 必须**先从旧历史只读收集（Gather）到独立目标区再写回**——例如 $W = 3$ 时第 2 个请求（$b = 1$）全局父索引 `[5, 5, 3]` 转为局部 `[2, 2, 0]`，若原地顺序覆写，槽位 `0` 会在第 3 个子节点读取前就被原槽位 `2` 的内容冲掉！而在最后一步 Decode 选出最终推荐列表后（`openpangu_final_beam_select`），因后续不再有注意力消费者，直接跳过全部层的私有 KV 搬移与终步专属图捕获。

```mermaid
flowchart LR
    Q["当前步活跃候选 Query [B*W, H_q, D]"] --> SH["共享历史段读取 · 单份分页 Prompt KV [B, ...] (按 actual_shared_kvlen 广播共读) -> (o_1, l_1)"]
    Q --> PR["私有后缀段读写 · cache_unshared_kv 写连续 Bank [B, W, H_kv, S, D] -> 读有效步输出 (o_2, l_2)"]
    SH --> LSE["在线 Softmax 精确合并 · m=max(l_1,l_2), a_i=exp(l_i-m), o=(a_1*o_1+a_2*o_2)/(a_1+a_2)"]
    PR --> LSE
    LSE --> LIN{"是否为最后一步 Decode?"}
    LIN -->|"否 (中间步)"| GTH["全局父号减 b*W 转局部父索引 -> 只读 Gather 到独立缓冲防同父多子别名覆盖"]
    LIN -->|"是 (终步)"| SKIP["openpangu_final_beam_select 直接输出最终 SID, 省去无消费者的全部层 KV 搬移"]
```

#### 适用场景与边界条件

- **切勿混淆请求内共享与跨请求 APC**：`LiteAttention` 的共享段解决的是**单次请求内 $W$ 条 Beam 候选共读同一用户 Prompt**，无需打开跨请求前缀哈希 APC 即可生效；反之，向外部内核 `x_attention` 传参时私有块表指针被显式置空（因其为连续 Bank 寻址），不能根据形参名臆断私有区支持任意离散分页重映射。
- **跨计划复用缓冲池计费**：同一 `BeamSearchBufferPool` 实例若先后运行不同动态宽度计划，其常驻显存为历史上所有曾触发过的活跃输入宽度 Bank 的**并集**。

#### 在框架与系统中的使用方式

`vllm_ascend/attention/attention_v1.py`（`_forward_beam_search_decode`）自动在 Beam Decode 步切换至 `cache_unshared_kv` + `x_attention` + `select_unshared_kv`（封装于 `vllm_ascend/ops/xllm_ops.py`）。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-12-GENREC-LITEATTENTION`（设置 `kv.non_contiguous_kv = True`，关联 `KIR-HIST-LONG-02-EXACT_SEGMENTED_SOFTMAX_MERGE` 与 `KIR-ECO-DI-04-LOAD_PAGED_KV_CACHE`），绑定教训 `LL-PANGU-SERVE-006` 与护栏 `guard_pangu_serve_beam_lineage`。

> **官方参考文档与源码**：[GenRec 报告 · LiteAttention 设计（L86–104）](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/docs/openPangu-GenRec-Infer%E6%98%87%E8%85%BE950%E4%BA%B2%E5%92%8C%E7%9A%84%E7%94%9F%E6%88%90%E5%BC%8F%E6%8E%A8%E8%8D%90%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F.md#L86-L104) · [BeamSearchBufferPool 实现](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/beam_search/context.py) · [动态父路径契约单测](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/tests/test_npu_dynamic_beam_contract.py)

### 5.3 多流限核配额权衡、异步解码拷贝与 LiteScheduler 精简预处理

#### 解决什么问题

在单卡高并发生成式推荐服务中，推理引擎在设备利用率与主机调度两端同时存在错配：一方面，`10M–100M` 级轻量推荐模型单次前向的矩阵规模偏小，独占整张 NPU 的全部 AI Core 时核内流水填充不足（例如 `10M` 不限核时 MatMul Cube 利用率仅 `10.6%`），但若不分模型规模盲目把单流核数切得过碎，又会让 `1B` 级大层因算力饥饿导致尾延迟翻倍；另一方面，原生 vLLM 在每步 Decode 前执行的通用请求状态压缩、重排与融合算子元数据构造耗时高达 **`5.5 ms`**（占 Decode 端到端耗时的 **`23.2%`**），严重拖累十毫秒级的生成预算。

#### 核心原理

`GR-Scheduler` 从**按模型规模标定的限核多流并发**、**独立输出拷贝流异步调度**以及 **`LiteScheduler` 定步精简预处理**三个维度协同压榨软硬件空隙：

1. **多流限核的利用率-尾延迟定量权衡（报告表 2 完整实测）**
   报告调度器将多条空闲执行流分别绑定到限定的 Cube / Vector 核分区并发服务多路请求。表 5-2 清晰揭示了不同参数规模下的非线性拐点：

   **表 5-2：不同规模推荐模型在限核配置下的单层耗时与计算单元利用率实测**

   | 模型规模 | 序列规格 | `Embed_dim` / 层数 | Cube 核限额 | Vector 核限额 | 单层耗时（μs） | MatMul Cube 利用率 | PA Cube 利用率 | Mul Vector 利用率 | 工程选型判据 |
   | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
   | **`10M`** | `1K+400` | `256` / `8` | 不限 | 不限 | `310` | `10.60%` | `4.35%` | `0.70%` | 全核空转下发开销反占主导 |
   | **`10M`** | `1K+400` | `256` / `8` | **`5`** | **`10`** | **`262`** | **`58.11%`** | `14.07%` | `5.62%` | 限核反而缩短单层耗时并腾出多流并发度 |
   | **`10M`** | `1K+400` | `256` / `8` | `10` | `20` | `266` | `25.15%` | `9.44%` | `2.44%` | 次优配比 |
   | **`100M`** | `1K+400` | `1024` / `8` | 不限 | 不限 | `460` | `66.90%` | `10.70%` | `1.18%` | 单流基准 |
   | **`100M`** | `1K+400` | `1024` / `8` | `5` | `10` | `660` | `84.50%` | `23.30%` | `11.60%` | 切核过窄，单层慢 `43.5%` |
   | **`100M`** | `1K+400` | `1024` / `8` | **`10`** | **`20`** | **`470`** | **`78.70%`** | `18.86%` | `5.68%` | **甜点配置**：单层仅增 `10 μs`（`+2.17%`），MatMul 升 `+11.8%` |
   | **`1B`** | `8K+400` | `2048` / `16` | 不限 | 不限 | **`1050`** | `62.63%` | `31.65%` | `2.61%` | 大层已具较高饱和度 |
   | **`1B`** | `8K+400` | `2048` / `16` | `5` | `10` | `2387`（反例） | `83.01%` | `45.20%` | `16.07%` | **典型反例**：利用率虽高，单层延迟恶化 **`2.27x`**！ |
   | **`1B`** | `8K+400` | `2048` / `16` | `10` | `20` | `1350` | `87.30%` | `42.19%` | `10.05%` | 仍慢 `28.6%`，须结合目标负载 `p99` 与总吞吐定夺 |

   （注：公开仓库 `vllm_ascend/multistream/` 展示的是面向 MLA、`>= 256` Token、非纯 Decode 的模型内双微批计算通信重叠 `VLLM_ASCEND_ENABLE_DBO`，其切分器 `ms_split.py` 在累计长度首达 $\lfloor T/2 \rfloor$ 处寻找误差**严格小于 `0.1T`** 的序列边界——例如 `[70, 40, 90, 20]` 在 `110` 处平分通过，而 `[40, 60]` 误差恰为 `10%` 则放弃切分；阅读源码时不能将该微批目录直接等同于表 5-2 的跨请求 AI Core 硬件核分区证明。）
2. **异步调度与独立输出拷贝流（报告表 3）**
   通过 `AsyncNPUModelRunnerOutput` 与独立 `D2H` 拷贝流将必要输出异步取回 CPU，并对满足条件的连续受限异步会话开启 `PANGU_GR_BEAM_OUTPUT_ONLY=1` 省去常规中间候选 Logprob 构造。在 Atlas A2 `openPangu-1B-Rec` 专项测试中，`1K` 端到端时延从 **`73 ms` 降至 `51 ms`**（其中纯 NPU 计算 `44 ms`，计算占比达 **`86.3%`**），`10K` 从 **`307 ms` 降至 `282 ms`**（纯计算 `274 ms`，计算占比达 **`97.2%`**）。
3. **`LiteScheduler` 定步精简预处理（报告表 4，`VLLM11_SCHEDULE_SIMPLIFIED=1`）**
   针对固定 3 步 SID 生成，直接透传 Prompt IDs，裁掉通用持久化批压缩、重排及多余 Token 表中转，仅保留必要的分页块表更新、Slot 计数、序列长度、候选边界与资源回收：

   **表 5-3：Decode 前主机调度与数据预处理各子阶段耗时对比**

   | 调度路径 | 预处理总计 | `Add_request + Schedule` | `Update_states` | `Prepare_inputs` | `Deal_metadata`（GR 融合元数据） | 占 Decode E2E 比重 |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | **原生 vLLM** | `5.50 ms` | `1.00 ms`（`18.2%`） | `0.40 ms`（`7.3%`） | `1.60 ms`（`29.1%`） | `2.50 ms`（`45.5%`） | `23.2%` |
   | **`LiteScheduler` 优化后** | **`2.50 ms`** | `0.87 ms`（`34.8%`） | **`0.12 ms`**（`4.8%`） | **`0.96 ms`**（`38.4%`） | **`0.55 ms`**（`22.0%`，**省 `1.95 ms`**） | **`14.8%`** |

```mermaid
flowchart LR
    subgraph CORE["多流限核配额标定 (按模型规模联合评估 p99 与吞吐)"]
        M10["10M/100M 轻量层 · 限核 (如 100M 配 10 Cube / 20 Vector, 单层仅 +2.17%, MatMul 升至 78.7%) 释放多流并发"]
        M1B["1B 较重层 · 严禁盲套 5C/10V (单层 1050us -> 2387us 劣化 2.27x), 须以等负载 p99 验收"]
    end

    subgraph LITE["LiteScheduler (VLLM11_SCHEDULE_SIMPLIFIED=1) + 异步输出流水"]
        PRE["精简预处理 (5.5ms -> 2.5ms) · 保留块表/Slot/序列边界, GR Deal_metadata 2.5ms -> 0.55ms"]
        ASYNC["异步执行 + 独立输出拷贝流 + PANGU_GR_BEAM_OUTPUT_ONLY=1 (A2 计算占比升至 86.3%-97.2%)"]
        PRE --> ASYNC
    end

    CORE --> LITE
```

#### 适用场景与边界条件

- **并发流工作区与事件隔离**：多流并发执行时，每条流必须独占独立的工作区缓冲、捕获图实例与同步事件，严禁在上一轮流尚未会合（Join）前提前复用工作区或模块级微批上下文状态。
- **`LiteScheduler` 退出条件**：一旦会话切换请求顺序、变更生成步数、或调用方显式请求返回完整 `prompt_logprobs` / 常规候选 Logprobs，必须自动退出 `PANGU_GR_BEAM_OUTPUT_ONLY` 快捷分支，且新分配请求槽仍须按完整 Prompt 长度准确初始化 Token 计数。

#### 在框架与系统中的使用方式

启动脚本 `run_inference.sh` 设置 `VLLM11_SCHEDULE_SIMPLIFIED=1`、`ASYNC_SCHEDULING=True`、`MAX_NUM_BATCHED_TOKENS=16384` 及可选 `PANGU_GR_BEAM_OUTPUT_ONLY=1`。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-13-GENREC-MULTISTREAM-LITESCHEDULER`（设置 `sched.batch_tokens = 16384`），绑定教训 `LL-PANGU-SERVE-007` 与护栏 `guard_pangu_serve_stream_capacity`。

> **官方参考文档与源码**：[GenRec 报告 · 限核多流与精简调度（L130–172）](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/docs/openPangu-GenRec-Infer%E6%98%87%E8%85%BE950%E4%BA%B2%E5%92%8C%E7%9A%84%E7%94%9F%E6%88%90%E5%BC%8F%E6%8E%A8%E8%8D%90%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F.md#L130-L172) · [run_inference.sh](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/model_zoo/openpangu/run_inference.sh) · [beam_search_output_policy.py](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm/vllm/beam_search_output_policy.py)

### 5.4 Jagged 紧凑拼批、动态签名 ACLGraph 与 TorchAir 编译适配

#### 解决什么问题

多用户并发推荐请求的行为序列长短悬殊，同时动态 Beam Search 在每步解码中不断改变每个用户展开的候选宽度。这给静态图捕获与回放制造了两重陷阱：
1. **逐用户分桶对齐引发双倍无效空算**：若先把批内每条用户序列各自向上补齐到固定单用户桶，再把整批补齐到图档位，超过一半的矩阵行都是无效零填充；
2. **等总 Token 数但异构 Beam 形状的错图回放事故**：在动态 Beam Decode 中，`2 个用户 × 活跃宽度 64` 与 `1 个用户 × 活跃宽度 128` 展平后的总 Token 行数**同样是 `128` 行**！如果图注册表只按 `num_tokens = 128` 索引 `ACLGraph`，回放时便会把为 `1×128` 固化的请求跨度与共享历史映射强行套在 `2×64` 上，或者在 `BeamSearchBufferPool` 扩容换代后继续读写已被废弃的旧设备地址。

#### 核心原理

系统通过 **Jagged（Packed TND）一次尾补齐布局**、**携带批次/活跃宽度/缓冲池代次的复合图签名**以及**独立门控的 `TorchAir` 图后端**确保变长动态搜索的安全入图：

1. **Jagged 紧凑拼批有效率翻倍演算（报告图 9）**
   设同一批次到达 4 个用户请求，真实历史长度依次为 `[70, 40, 90, 20]`，有效总 Token 数为 $70 + 40 + 90 + 20 = 220$：
   - **传统逐用户先补再拼**：每条请求先补齐至单请求桶 `100` 得 `400` 行，整批再向上补齐至 `512` 图档，总空行高达 $512 - 220 = 292$ 行，有效计算占比仅为 $220 / 512 = \mathbf{42.97\%}$；
   - **Jagged 紧凑 TND 拼批**：将 4 条变长序列首尾紧贴拼成连续一维张量，维护精确累计起点 `query_start_loc = [0, 70, 110, 200, 220]`，仅在整批最末端一次性补 `36` 行对齐到 `256` 图档，有效计算占比跃升至 $220 / 256 = \mathbf{85.94\%}$（翻倍），同时通过累计偏移掩码彻底阻断跨用户注意力串扰与尾部空行写状态。
2. **`(num_tokens, B, W_in, generation)` 复合 `ACLGraph` 注册键（`acl_graph.py`）**
   推理入口默认开启 `FULL` 图模式，候选捕获档位集合覆盖 `{1, 2, 4, 8, 16, 32, 64}` 及 `128` 的 `1..32` 倍（最高手工图档 `4096`，受 `MAX_NUM_BATCHED_TOKENS = 16384` 裁剪）。为了精确隔离不同 Beam 物理布局，`beam_graph_registry_key` 在常规 `(num_tokens, uniform_decode)` 之上强制拼入三维动态描述符：
   - **动态 Beam Decode 步**：签名为 `(B, W_in, generation)`，其中 $B$ 为批请求数，$W_{\text{in}}$ 为当前步消费的活跃父宽度，`generation` 为 `BeamSearchBufferPool` 的内存分配代次；由此将 `(num_tokens=128, B=2, W_in=64, gen=g)` 与 `(num_tokens=128, B=1, W_in=128, gen=g)` 严格映射到两张完全独立的捕获图与任务参数更新表（`update_beam_search_attn_params`）；
   - **原始 TND Prefill 步**：签名为 `(B, 0, generation)`，每次回放前刷新常驻缓冲内的当前累计序列长度；
   - **缓冲池扩容失效机制**：一旦新请求触发缓冲池扩容重新分配张量，`generation` 自增，立即淘汰全部旧代次的固定/动态捕获图、事件与工作区，杜绝悬垂指针回放。
3. **`TorchAir` 编译后端适配边界（`torchair_model_runner.py`）**
   仓库同时集成了基于 `torch.compile(fullgraph=True)` 的 `TorchAir` 图路径（`TorchairGraphConfig` 默认关闭，开启后一般自动接管并关闭 `ACLGraph`）。其自动分档从 $\max(4, \text{TP})$ 起倍增并**优先预热最大档位以复用显存**，在 DP 场景下强制校验所有 DP Rank 的档位表完全一致；非 Prefill 步走延迟编译模型（Lazy Compiled Model），并将 `RotaryEmbedding`、`RMSNorm`、`SiluAndMul`（NPU `SwiGLU`）及词表并行嵌入替换为成图兼容算子（另含按 $\text{TP} \cdot \lceil T/\text{TP} \rceil$ 对齐通信的 SP 辅助逻辑与同构层 $k+1$ 窗口共享权重预取，但报告未单独剥离 `TorchAir` 的加速数据，不得将表 1-2 的 `v3` 收益单归于某一种图编译器）。

```mermaid
flowchart TD
    REQ["变长多用户批 [70, 40, 90, 20] (有效220行)"] --> JAG["Jagged TND 紧凑拼接 · query_start_loc=[0,70,110,200,220] + 末尾单次补36行入256档 (有效率 42.97% -> 85.94%)"]
    JAG --> KEY["构造复合图签名 · num_tokens + uniform_decode + (B, W_in, pool_generation)"]
    KEY --> ISO["精确隔离等行数异构批次 · (128, B=2, W=64, gen) != (128, B=1, W=128, gen)"]
    ISO --> POOL{"BufferPool 是否扩容换代?"}
    POOL -->|"代次未变 (命中已捕获图)"| UPD["刷新持久步缓冲 / 实际共享长度 / 任务组参数并整图回放"]
    POOL -->|"generation 递增"| INV["作废旧代次全部捕获图、事件与工作区 -> 按新地址重新捕获"]
```

#### 适用场景与边界条件

- **切勿混淆三种分档维度**：联调时必须严格区分「请求数档位」、「展平 Token 数档位（如 `4096` 上限 vs 调度器 `16384` 预算）」与「动态 Beam 签名 `(B, W_in, generation)`」，以及区分通信层 $\text{TP} \cdot \lceil T/\text{TP} \rceil$ 补齐与 Jagged 图档补齐。
- **与公开同步用户池样例互斥**：后文 6.1 节的公开单机 `MooncakeUserStoreConnector`（`openpangu_sync=true`）强制要求同步 Eager 模式，严禁在该同步演示配置中强开 `ACLGraph` 或 `TorchAir`。

#### 在框架与系统中的使用方式

异步图加速通过 `ENFORCE_EAGER=False` 启动 `ACLGraphWrapper`（或通过 `ascend_config` 显式启用 `TorchairGraphConfig`，注意自定义 `graph_batch_sizes` 与自动初始化互斥，`super_kernel` 要求 `TP1` 与共享专家多流）。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-14-GENREC-JAGGED-ACLGRAPH-TORCHAIR`（设置 `graph.capture = "aclgraph"`、`graph.jit_warmup = True`），绑定教训 `LL-PANGU-SERVE-007` 与护栏 `guard_pangu_serve_stream_capacity`。

> **官方参考文档与源码**：[GenRec 报告 · Jagged 分档与整图回放（L114–126）](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/docs/openPangu-GenRec-Infer%E6%98%87%E8%85%BE950%E4%BA%B2%E5%92%8C%E7%9A%84%E7%94%9F%E6%88%90%E5%BC%8F%E6%8E%A8%E8%8D%90%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F.md#L114-L126) · [acl_graph.py 动态签名实现](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/compilation/acl_graph.py) · [torchair_model_runner.py](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/torchair/torchair_model_runner.py)

---

## 6. 生成式推荐用户级 KV 缓存（LiteCache）与分层聚合传输（LiteTransfer）

### 6.1 用户级完整历史 KV 管理、尾部半页保留与 EKPool 二级存储

#### 解决什么问题

大语言模型的自动前缀缓存（APC）依赖「对完整输入 Token 序列按满块计算内容哈希」来寻址复用，但这套机制搬到生成式推荐上会出现两处根本性水土不服：
1. **仅传 `UID` 无法内容哈希且末尾半页承载最高价值实时行为**：在线推荐请求往往只携带用户 `UID`（及少量实时新增行为），前端并没有完整历史原文可供重新哈希；更关键的是，用户最近发生的点击、加购等强意图信号恰恰落在**最后一页尚未填满的尾部物理块（Partial Tail Page）**中——按整块截断的传统 APC 会直接丢弃最新行为，而按单块离散淘汰又会把同一用户的历史切得残缺不全；
2. **多块多键元数据开销与稀疏参数割裂**：一个 `8K` 历史用户跨越数十个缓存块，若按块建键向 Mooncake 发起数十次元数据操作会产生额外延迟，且传统架构中大规模稀疏 Embedding 参数服务器（PS）与 KV 缓存池各自为政、抢占带宽。

#### 核心原理

`GR-Cache`（`LiteCache` / `User-Wise KVCache Manager`）将缓存管理原子从「内容哈希块」提升为**「以 `UID` 为键的完整用户历史快照」**，并在架构层与 `EKPool` 统一协同：

1. **单用户键映射 $N$ 块、尾部半页精确有效长度与 `EKPool` 二级架构**
   逻辑上以一个用户身份键（`MooncakeUserKey`，编码 `UID / 模型名 / world_size / worker / 值类别`）统管该用户物理上的 $n$ 个分页块：HBM 一级缓存（L1，默认 `User LRU` 上限 `100` 个用户）按**整用户原子淘汰**，Mooncake 分布式 DRAM 二级池（L2）承接海量低频用户。设分页块长为 $P$、末页有效 Token 余数为 $r \in [0, P-1]$，快照精确记录并恢复完整有效历史长度：

   $$
   L_{\text{user\_valid}} = \begin{cases} n \cdot P, & r = 0 \\ (n - 1) \cdot P + r, & 0 < r < P \end{cases}
   $$

   例如某用户拥有 `257` 个历史 Token、块长 $P = 128$，系统分配 $n = 3$ 页并记录 $r = 1$，换入/换出时第 3 页仅精确传输这 `1` 个有效位置的字节，既不丢失最新行为，也不越界污染后续槽位；查询返回码严格区分 `-1`（L2 命中待换入）与 `0`（完全未命中）。如表 6-1 所示，单用户键统管 $N$ 块相比 $N$ 个独立块键在 64 块规模下稳定削减 Mooncake `PUT / GET` 元数据与调度耗时 `0.22–0.34 ms`；在完整部署架构中，`EKPool` 进一步将管理稀疏特征分块预取的 `EmbAdaptStore` 与管理用户 KV 的 `KVAdaptStore` 纳入统一 `Coordinator` 配额与带宽调度，报告相对传统 `PS + Mooncake` 分立方案取得 **`30%–40%` 的端到端改善**。

   **表 6-1：Mooncake 单用户粒度键（1 Key -> N Blocks）与块粒度键（N Keys）传输耗时实测（单位：ms）**

   | 物理块数 $N$ | 单块大小 | `PUT`（D2H）：用户粒度 vs 块粒度（收益） | `GET`（H2D）：用户粒度 vs 块粒度（收益） |
   | :---: | :---: | :---: | :---: |
   | **`16`** | `512 KB` | **`0.71`** vs `0.75`（`-0.04`） | **`0.56`** vs `0.59`（`-0.03`） |
   | **`16`** | `1024 KB` | **`1.06`** vs `1.12`（`-0.05`，原表列值） | **`0.89`** vs `0.91`（`-0.02`） |
   | **`64`** | `512 KB` | **`1.96`** vs `2.27`（**`-0.31`**） | **`1.68`** vs `1.94`（**`-0.26`**） |
   | **`64`** | `1024 KB` | **`2.73`** vs `3.08`（**`-0.34`**，原表列值） | **`2.85`** vs `3.07`（**`-0.22`**） |

2. **四类活跃状态保护与事务性预留提交（`KVCacheCoordinatorForGR`）**
   在内存压力触发 LRU 淘汰时，管理器强制锁定保护四类用户：**活跃排队请求、当前执行批次、跨步 Beam Search 会话持有者以及正在从 L2 恢复中的待定用户**（`_protected_user_ids`）。一次 L2 换入必须经历严密的三步事务：
   - 先在空单组页表上调用 `reserve_beam_restore` 预留 $\lceil L_{\text{user\_valid}} / P \rceil$ 个空闲页；
   - 执行严格模式 `get_batch`，校验每个键返回的字节数**精确等于**全部有效分段字节总和（且比对 UID 与快照前缀匹配）；
   - 全部校验通过后才调用 `finish_beam_restores` 将页映射与尾长正式纳入 LRU（同样地，`PUT` 必须先同步生产流且每键返回 `0` 后才发布快照）；一旦 `GET` 超时或短读，**仅归还一次预留页并立即中止本次注意力执行**，同时确保 Decode 私有后缀释放绝不触碰持久化的共享历史页。

```mermaid
flowchart TD
    LOOK["按 UID 查询用户历史快照 (区分 HBM全命中 / -1 待从L2换入 / 0 未命中)"]
    LOOK -->|"HBM L1 命中"| REUSE["直接复用完整历史 (含末尾半页 (n-1)P + r 个有效Token), 更新整用户 LRU"]
    LOOK -->|"-1 (Mooncake DRAM L2 命中)"| RES["事务步1 · reserve_beam_restore 在空表预留 ceil(L_valid/P) 页并加入防淘汰保护集"]
    RES --> GET["事务步2 · 单用户键批量严格 GET (仅传有效尾字节, 核对精确返回总字节与前缀身份)"]
    GET -->|"字节精确匹配"| COM["事务步3 · finish_beam_restores 正式提交页表与尾长入 L1 LRU -> 进入推荐生成"]
    GET -->|"超时或短读失败"| ABT["失败回滚 · 预留页准确退还一次, 禁止发布且严禁继续执行注意力计算"]
```

#### 适用场景与边界条件

- **公开同步样例的执行边界与退出检查**：本提交公开的 `MooncakeUserStoreConnector` 演示配置（`openpangu_sync=true`、`register_buffer=true`、`use_layerwise=false`、`load_async=false`）严格限定于**单输入、单卡、进程内、固定 Beam 宽度、恰好 3 个 SID、同步 Eager、ND 格式、Ascend Direct 且不含 MLA** 的受控可信环境（用户键本身不提供多租户安全隔离，且部分 HBM 命中时拒绝覆盖）；上游 `README.md` 亦如实披露进程成功输出后退出阶段仍可能触发底层连接器 `SIGSEGV`，自动化验收须用 `compare_baseline.py`（容差 $10^{-5}$）同时核对三组对照（无池 / HBM 复用 / 强制回读）的输出内容与进程退出码。

#### 在框架与系统中的使用方式

通过设置 `MOONCAKE_CONFIG_PATH` 指向 `model_zoo/openpangu/configs/mooncake.json` 并在 `openpangu_vllm_inference.py` 中显式启用 `MooncakeUserStoreConnector`（`kv_both` 模式）。在 AutoTango 中映射为系统原子 `ATOM-PANGU-SERVE-15-GENREC-USER-KV-LITECACHE`（设置 `kv.kv_tier = "cpu_offload"`、`kv.cache_entries = 100`、`sched.max_sequences = 1`，关联 `KIR-ECO-DI-03` 与 `KIR-ECO-DI-04`；与异步/图/分层原子 `ATOM-11/13/14/16` 显式标记 `excludes` 互斥），绑定教训 `LL-PANGU-SERVE-008` 与护栏 `guard_pangu_serve_user_kv_fence`。

> **官方参考文档与源码**：[GenRec 报告 · 用户级 KV 与 EKPool（L178–282）](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/docs/openPangu-GenRec-Infer%E6%98%87%E8%85%BE950%E4%BA%B2%E5%92%8C%E7%9A%84%E7%94%9F%E6%88%90%E5%BC%8F%E6%8E%A8%E8%8D%90%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F.md#L178-L282) · [GenRec README Mooncake 限制说明](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/README.md#L474-L535) · [Mooncake 契约单测](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/tests/test_openpangu_mooncake_contract.py)

### 6.2 LiteTransfer 页聚合批量搬运与整图 ExternalEvent 逐层流水线

#### 解决什么问题

当在线请求命中二级 DRAM 池（L2）需要把数千 Token 的用户历史拉回 NPU HBM 时，物理分页机制带来了两项棘手的系统瓶颈：
1. **逐页串行提交的固定调度开销失控**：以 `8K` 序列、`Block_size = 128`（64 个块）、`16` 层模型为例，若按单块逐层发起传输请求，共需执行 $64 \times 16 = 1024$ 次串行调用；哪怕每次调用仅有 `50 μs` 的软件栈固定开销，累计空耗也高达 **`51.2 ms`**，吃掉整条 `< 100 ms` 推荐预算的一半以上！
2. **整图回放（Full-Graph）与主机异步拉取之间的同步断层**：为隐藏传输耗时，理想流水线是在计算第 $i$ 层注意力的同时异步预取第 $i+1$ 层的 KV。但在启用 `ACLGraph` 整图捕获后，NPU 计算流上的全部层算子已在图内静态连成一体、回放期间不再穿插任何主机 Python 调用——Mooncake 在主机线程完成的 `future.get()` 并不能自动拦住或放行正在飞驰的设备计算流！

#### 核心原理

报告中的 `LiteTransfer` 架构通过**按「用户 + 层」多页地址聚合批量提交**与**跨主机-设备的逐层 `ExternalEvent` 硬件事件桥**打通整图分层流水线：

1. **按用户与层的离散页批量聚合搬运（报告表 6 完整实测）**
   `LiteTransfer` 将同一用户在单层内所有离散物理页的 K/V 设备地址与字节长度打包成单个多缓冲区批量描述符一次性提交（`batch_get_into_multi_buffers`），由底层传输引擎统一拆分本地拷贝段与远端异步 RDMA/DMA 段，将上层 API 调用次数从 $O(\text{Layers} \times \text{Blocks})$ 压降至 $O(\text{Layers})$。在 `0.1B` 模型（`Embed_dim = 1024`、`8` 层、`FP16`，每层每 Token 的 K+V 为 $2 \times 1024 \times 2\text{ B} = 4096\text{ B}$，故 `2K` 序列整模 KV 为 `64 MiB`、`4K` 为 `128 MiB`）上的 H2D 实测如表 6-2 所示，有效带宽最高达 **`21.26 GB/s`**，全表吞吐提升覆盖 **`12%–57%`**：

   **表 6-2：`LiteTransfer` 离散页聚合前后的 H2D 传输耗时与有效带宽实测（`0.1B` 模型，`8` 层 `FP16`）**

   | `Block_size`（单包容量） | 序列长度 / 总数据量 | 原始逐页耗时（ms） | 页聚合后耗时（ms） | 原始带宽（GB/s） | 页聚合带宽（GB/s） | 带宽提升幅度 |
   | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | **`32`**（`128 KB`） | `2K` / `64 MB` | `9.42` | **`8.39`** | `6.63` | **`7.45`** | **`+12%`** |
   | **`32`**（`128 KB`） | `4K` / `128 MB` | `18.73` | **`13.175`** | `6.67` | **`9.49`** | **`+42%`** |
   | **`64`**（`256 KB`） | `2K` / `64 MB` | `6.28` | **`5.26`** | `9.95` | **`11.88`** | **`+19%`** |
   | **`64`**（`256 KB`） | `4K` / `128 MB` | `10.98` | **`7.53`** | `11.38` | **`16.60`** | **`+46%`** |
   | **`128`**（`512 KB`） | `2K` / `64 MB` | `5.65` | **`4.56`** | `11.06` | **`13.71`** | **`+24%`** |
   | **`128`**（`512 KB`） | `4K` / `128 MB` | `9.03` | **`6.00`** | `13.84` | **`20.83`** | **`+51%`** |
   | **`256`**（`1024 KB`） | `2K` / `64 MB` | `4.77` | **`3.03`** | `13.10` | **`20.63`** | **`+57%`** |
   | **`256`**（`1024 KB`） | `4K` / `128 MB` | `7.86` | **`5.88`** | `15.90` | **`21.26`** | **`+34%`** |

2. **整图逐层 `ExternalEvent` 栅栏与流水线暴露时间推导**
   为让静态捕获的整图安全等待外部异步传输，报告方案在**图捕获阶段**于第 $i$ 层注意力前向计算流插入设备级外部事件 `ExternalEvent[i].wait()` 与随后的 `ExternalEvent[i].reset()`（图内零主机调用）；在**图回放阶段**，主机侧独立加载线程按层调用聚合拉取，在确认第 $i$ 层全部有效字节均已落地设备 HBM 后，在独立控制流上发射 `ExternalEvent[i].record()` 精确放行计算流上的第 $i$ 层注意力，同时继续预取第 $i+1$ 层。
   - **逐层流水遮蔽条件**：设单拷贝流上第 $i$ 层传输耗时为 $t_i$（累计到达时刻 $A_i = \sum_{j=1}^i t_j$），计算流第 $i$ 层耗时为 $c_i$，则各层完成时刻满足递推关系：

     $$
     F_0 = 0, \qquad F_i = \max(A_i,\; F_{i-1}) + c_i \quad (i = 1, \dots, L)
     $$

     当且仅当后续各层均满足 $A_i \le F_{i-1}$（即传输速度跟得上已入图的前序层计算，若用有限双缓冲还需将前槽释放等待计入 $A_i$）时，整条网络暴露在关键路径上的传输等待才收敛至首层拉取时间 $t_1$。

```mermaid
flowchart LR
    subgraph HOST["主机侧后台加载线程 + 控制流"]
        AGG["按 (用户, 层 i) 聚合全部离散页地址 -> 单次批量 H2D 提交 (64MB/128MB 带宽升 12%-57%)"]
        VER["严格校验第 i 层全部有效字节到达设备 HBM (超时或短读则阻断放行)"]
        REC["在设备控制流发射 ExternalEvent[i].record() 并立即预取第 i+1 层"]
        AGG --> VER --> REC
    end

    subgraph GRAPH["NPU 计算流 · 已静态捕获的整图回放 (零图内主机调用)"]
        WAI["层 i 入口 · ExternalEvent[i].wait() 阻塞直至本代次本层数据可见"]
        RST["ExternalEvent[i].reset() 复位防跨代串扰"]
        ATT["执行第 i 层 LiteAttention 计算 (F_i = max(A_i, F_prev) + c_i)"]
        WAI --> RST --> ATT
    end

    REC -->|"设备级事件放行"| WAI
```

#### 适用场景与边界条件

- **技术报告设计与当前开源提交的诚实边界**：必须向工程读者明确区分「报告架构设计」与「提交 `80cf94165cf2` 实仓代码覆盖范围」——在该提交中，`mooncake_user_engine.py` 与 `user_kv_transfer.py` 虽然包含分层生成器、按层多页列表与 Python 线程事件，但其普通接收线程走非严格 `GET` 且 `5 秒` 等待返回值未用来阻断后续提交，FIA 注意力处的 `ExternalEvent` 尚未与用户池接收线程闭环桥接，且公开稳定入口 `openpangu_sync=true` 显式排除了 `use_layerwise` 与 `load_async`。**在缺少经实机验证的主机到设备 `ExternalEvent` 桥接前，绝不可用 Python `threading.Event` 冒充设备流同步，生产与回放必须退回 6.1 节的同步校验模式**。

#### 在框架与系统中的使用方式

`ATOM-PANGU-SERVE-16-GENREC-LITETRANSFER-LAYERWISE` 在 AutoTango 知识库中专门用于编码报告验证的「主机层卸载 + 整图逐层 `ExternalEvent` 流水」目标架构投影（设置 `kv.kv_tier = "cpu_offload"`、`graph.capture = "aclgraph"`，关联 `KIR-ECO-DI-04-LOAD_PAGED_KV_CACHE`，通过 `requires` 依赖 `ATOM-14` 的分层/分代设备事件，并与无事件桥时的同步 `ATOM-15` 标记 `excludes`），统一受教训 `LL-PANGU-SERVE-008` 与护栏 `guard_pangu_serve_user_kv_fence` 严格把关。

> **官方参考文档与源码**：[GenRec 报告 · LiteTransfer 与整图逐层流水线（L106–120, L284–422）](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/docs/openPangu-GenRec-Infer%E6%98%87%E8%85%BE950%E4%BA%B2%E5%92%8C%E7%9A%84%E7%94%9F%E6%88%90%E5%BC%8F%E6%8E%A8%E8%8D%90%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F.md#L284-L422) · [mooncake_user_engine.py](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/distributed/mooncake_user/mooncake_user_engine.py) · [user_kv_transfer.py](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/distributed/mooncake_user/user_kv_transfer.py)

---

## 7. AutoTango ServingFSIR 原子投影、防呆护栏与上游权威索引

为了让 Atlas 900 A3 超节点 505B 推理与昇腾 950 生成式推荐推理这两套系统工程经验能够被 AutoTango 的服务层自动演化引擎（`autotango/serving/serving_evo.py`，详见 [4.1 全栈优化闭环与 Full-Stack IR](../04-rsi-architecture/01-overview-and-fullstack-ir.md) 与 [4.2 全栈知识库、Atom 与 7-Slot 护栏](../04-rsi-architecture/02-knowledge-base-and-guards.md)）安全检索、组合与验证，AutoTango 将两座上游仓库提炼为 **`16` 条服务层优化原子（`ATOM-PANGU-SERVE-01..16`）**、**`8` 条经契约验证的防呆教训（`LL-PANGU-SERVE-001..008`）** 与 **`8` 个可执行护栏规约（`guard_pangu_serve_*`）**，共覆盖 `ServingFSIR`（`autotango/serving/contracts.py`）的 **`35` 处规范字段变换**与 **`53` 条跨原子依赖/互斥边**。

在将原子应用于真实演化搜索时，必须遵守两条核心集成纪律：
1. **禁止无条件全量顺序叠加**：16 条原子各自描述相对基线的定向变换，分属不同模型家族与运行剖面（例如 GenRec 公开同步用户池 `ATOM-15` 与异步/动态图/逐层流水 `ATOM-11/13/14/16` 显式互斥；`ATOM-01..10` 面向 A3 505B 混合架构，而 `ATOM-11..16` 面向稠密生成式推荐）。所有种子仅标注已取证的 `openpangu_infer`、`vllm_ascend`、`serving` 适用域，绝不外推至未经实测的硬件或异构框架。
2. **PD 分离角色拆分评估与护栏实装注册**：在 PD 分离部署中，Prefill（如 `ATOM-01` 的 `pd_mooncake` + `ATOM-07` 六档图）与 Decode（如 `ATOM-09` 的 `npugraph_ex = True`）运行在各自独立的角色配置下；若将 P 与 D 压扁进同一份无角色区分的扁平计划，`ServingFSIR` 旧版单实例兼容规则会因同时看到 `pd_mooncake` 与 `npugraph_ex` 而误判冲突，因此搜索器必须按 P/D 角色分别持有连接器与图证据。同时，新增的 8 个 `guard_pangu_serve_*` 必须在服务评估器中接入真实运行时状态校验（不能仅在白名单挂名而跳过流事件、页步长与父路径血缘检查）。

```mermaid
flowchart LR
    REPO1["openPangu-inference-system @ 8db52c20c540 (A3 505B PD分离 / FusionPool / FlexMoE / W4A8C8)"]
    REPO2["openPangu-genrec-Infer @ 80cf94165cf2 (950 1B-Rec SID Beam / LiteAttention / LiteCache)"]
    ATOMS["16 条服务优化原子 · ATOM-PANGU-SERVE-01..16 (53条 binds/shares/requires/excludes 关系边)"]
    FSIR["ServingFSIR 35项字段投影 · parallel / kv / sched / graph / kir (按 P/D 角色拆分评估)"]
    GUARDS["8 条防呆教训 LL-PANGU-SERVE-001..008 与 8 个护栏 guard_pangu_serve_* 阻断静默失真"]

    REPO1 --> ATOMS
    REPO2 --> ATOMS
    ATOMS --> FSIR
    FSIR --> GUARDS
```

**表 7-1：`ATOM-PANGU-SERVE-01..16` 与 `ServingFSIR` 字段变换、关联算子 `KIR` 及护栏全量映射总表**

| 原子编号（`ATOM-PANGU-SERVE-*`） | 所属层 | `ServingFSIR` 目标字段编辑 | 关联 `KIR` 知识条目 | 绑定教训与可执行护栏 | 核心映射语义与角色边界 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `01-A3-PD-MTP` | `parallel` | `parallel.disagg_mode="pd_mooncake"`, `graph.draft_tokens=7` | — | `LL-001` · `guard_pangu_serve_pd_pool_lifetime` | A3 `2P8-1D8` / `4P8-1D8` 分离拓扑与 `MTP7`（`1920 tok/s/NPU`，Work TTFT `460 ms`） |
| `02-FUSIONPOOL-FUSIONCOMM` | `comm` | `kv.kv_tier="cpu_offload"`, `kv.radix=True` | `KIR-ECO-DI-03`, `KIR-ECO-DI-04` | `LL-001` · `guard_pangu_serve_pd_pool_lifetime` | 跨机 Host DDR 全局池、`StoreLedger` 围栏与 `1/N` `HcclAllGatherV`（命中 `84%->94%`，TTFT `-440 ms`） |
| `03-OMNI-PROXY-WORK-AWARE` | `sched` | `kv.radix=True`, `sched.max_sequences=4`, `sched.batch_tokens=49152`, `sched.chunk_tokens=49152` | — | `LL-002` · `guard_pangu_serve_prefix_replay` | `100/90/80` 去重缓存折算 `work-aware` 路由、P 侧 4 槽分块预算与 8 线程安全 BPE 预分词 |
| `04-MOME-REPLAY-256` | `sched` | `kv.conv_state=True`, `kv.radix=True` | `KIR-ECO-DI-17` | `LL-002` · `guard_pangu_serve_prefix_replay` | 50 层宽 3 卷积 `256-Token` 只读回退重算（单活动块，HBM 省 `~30%`、DDR 卸载减 `50%`） |
| `05-FELIXCP-SP-ZIGZAG` | `parallel` | `parallel.cp_mode="pcp_zigzag"` | `KIR-CB-093` | `LL-003` · `guard_pangu_serve_prefill_partition` | 层间连续 SP、DSA 首尾镜像 Zigzag CP、SWA 原位 SP 与 MoME 同请求 `K-1` 光环 `AllToAllV` |
| `06-FLEXMOE-TBO-EPLB` | `parallel` | `parallel.topology="ep2"`, `parallel.moe_dual_path_threshold=16384`, `parallel.balance_experts=True` | `KIR-ECO-STORY-09`, `KIR-ECO-DI-06` | `LL-003` · `guard_pangu_serve_prefill_partition` | 定长 $\lfloor 1.1TK \rfloor$ 第一波遮蔽 `800 μs` 主机空泡，动态尾波与 `combine_part1` 重叠 + `HIXL` EPLB |
| `07-PREFILL-FULL-GRAPH` | `graph` | `graph.capture="aclgraph"`, `graph.jit_warmup=True`, `graph.draft_tokens=7` | `KIR-CB-038` | `LL-004` · `guard_pangu_serve_graph_state` | 短余长 `128..768` 六档 `FULL` 图（TTFT `536->460 ms`）、独立无效 `PAD` 槽与三级冷启动缓存 |
| `08-W4A8C8-MIXED-PRECISION` | `kir` | `kir.quant_mode="w4a8"`, `kv.kv_quant="int8_dsa"`, `kv.non_contiguous_kv=True` | `KIR-CB-044`, `KIR-ECO-DI-02`, `KIR-CB-103` | `LL-005` · `guard_pangu_serve_mixed_precision` | 505B `517->270 GB`（42/43 层及 MTP 回退 INT8，门控 FP32），`786/656 B` C8 KV（拉取 `-44.8%`） |
| `09-OMNI-MULTISTREAM-FUSION` | `graph` | `graph.capture="aclgraph"`, `graph.npugraph_ex=True`, `kv.non_contiguous_kv=True` | `KIR-CB-093`, `KIR-ECO-STORY-06` | `LL-004` / `LL-005` · `guard_pangu_serve_graph_state` & `mixed_precision` | DSA Decode 主侧双流、`QLI(2.6x+)/SFA(2x+)/Mega mHC(7%->2%)` 融合与 `MRv2` UVA 异步（TPOT `-2 ms`） |
| `10-OMNI-TRACE` | `sched` | `kir.msprobe_diag=True` | — | `LL-004` · `guard_pangu_serve_graph_state` | 跨 `encode/prefill/decode` 归一化请求号与成对有效时间戳均值差归因 + `msprobe` 精度对齐 |
| `11-GENREC-SID-BEAM-SEARCH` | `sched` | `sched.max_sequences=256`, `sched.continuous=False` | `KIR-CB-065` | `LL-006` · `guard_pangu_serve_beam_lineage` | 时域 PD 分离、1P+2D `async_beam_search`、CSR 目录约束与动态宽度（950 `403->27 ms` / `1709->114 ms`） |
| `12-GENREC-LITEATTENTION` | `kir` | `kv.non_contiguous_kv=True` | `KIR-HIST-LONG-02`, `KIR-ECO-DI-04` | `LL-006` · `guard_pangu_serve_beam_lineage` | 单份分页共享 Prompt + 连续私有后缀 Bank + 在线 Softmax LSE 合并 + 局部父路径无别名 Gather |
| `13-GENREC-MULTISTREAM-LITESCHEDULER` | `sched` | `sched.batch_tokens=16384` | — | `LL-007` · `guard_pangu_serve_stream_capacity` | 按规模标定限核多流、独立输出拷贝流与 `LiteScheduler`（Decode 预处理 `5.5->2.5 ms`） |
| `14-GENREC-JAGGED-ACLGRAPH-TORCHAIR` | `graph` | `graph.capture="aclgraph"`, `graph.jit_warmup=True` | — | `LL-007` · `guard_pangu_serve_stream_capacity` | Jagged 紧凑拼批（有效率 `43%->86%`）、`(B, W_in, generation)` 复合签名 `ACLGraph` 与 `TorchAir` |
| `15-GENREC-USER-KV-LITECACHE` | `sched` | `kv.kv_tier="cpu_offload"`, `kv.cache_entries=100`, `sched.max_sequences=1` | `KIR-ECO-DI-03`, `KIR-ECO-DI-04` | `LL-008` · `guard_pangu_serve_user_kv_fence` | 整用户键 `UID` LRU、末尾半页 `(n-1)P+r` 保护与事务恢复（公开 `openpangu_sync` 与异步/图互斥） |
| `16-GENREC-LITETRANSFER-LAYERWISE` | `comm` | `kv.kv_tier="cpu_offload"`, `graph.capture="aclgraph"` | `KIR-ECO-DI-04` | `LL-008` · `guard_pangu_serve_user_kv_fence` | 按用户与层页聚合批量 H2D（带宽 `+12%–57%`）及报告设计的整图逐层 `ExternalEvent` 流水栅栏 |

**表 7-2：`LL-PANGU-SERVE-001..008` 防呆教训、可执行护栏通过条件与上游源码证据定位**

| 教训编号 | 绑定护栏函数 | 典型踩坑事故与根因 | 最小复现实验与护栏放行判据 | 核心源码证据定位 |
| :--- | :--- | :--- | :--- | :--- |
| `LL-PANGU-SERVE-001` | `guard_pangu_serve_pd_pool_lifetime` | 请求完成或取消后源 KV 页被复用，但后台 `FusionPool PUT` 仍在读，引发断言崩溃或跨会话串扰 | 构造两保存作业共享同一源页并撤销其一、重复上报某 Rank：须待全作业全 TP Rank（含空闲 Rank）唯一确认后方可改写；缺副本时严禁单边入 `AllGatherV` | [store_lifetime.py L25–75](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionPool/fusion_pool/connector/store_lifetime.py#L25-L75) |
| `LL-PANGU-SERVE-002` | `guard_pangu_serve_prefix_replay` | 唯深度路由打爆热点节点；丢弃 MoME 状态后直接从命中点 $H$ 续算导致续写 Logits 漂移 | 测试 `255 / 256 / 257` 命中长度（恢复点须为 `0 / 0 / 1`）及跨分块续写：HBM 与池增量严禁双计，重放区注意力页保持只读且续写 Logits 与全量重算一致 | [mome_replay.py L520–532](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/layers/mome/mome_replay.py#L520-L532) |
| `LL-PANGU-SERVE-003` | `guard_pangu_serve_prefill_partition` | 等精确专家计数暴露 `800 μs` 空泡；Zigzag 顺序未还原或跨请求借卷积光环导致序列静默混洗 | 构造两请求共切点及空尾部 Rank：禁止跨用户借卷积历史，逆置换后序号/权重/Scale 与未分片对齐，`total_len * TP == 16384` 严格走非 TBO 分支 | [pangu_v2_moe.py L2103–2196](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/v1/models/pangu/pangu_v2_moe.py#L2103-L2196) |
| `LL-PANGU-SERVE-004` | `guard_pangu_serve_graph_state` | 短 Prefill 补齐行并入末条真实序列毒化下一步 Decode 状态；非配对 Trace 均值掩盖慢阶段 | 围绕 `128 / 256 / 768` 轮换宽度并注入投机拒绝：`PAD` 槽零持久写入，主图与 MTP 同档重切，UVA 槽事件守序，Trace 仅对同请求成对有效时间戳求差 | [mome.py L348–371](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/attention/backends/mome.py#L348-L371) |
| `LL-PANGU-SERVE-005` | `guard_pangu_serve_mixed_precision` | 全网一刀切 `W4A8C8` 翻转门控与选块；按 `656 B` 裸分 SWA 页导致缓冲区不足或跨机拷贝错位 | 逐层核验已加载精度（42/43 层及 MTP 为 INT8、门控 FP32、`kv_b_proj`/RoPE BF16）及张量打包一致；核对 `786 B` DSA 与含占位的 `657 B+` SWA 步长 | [npu_pangu.py L1646–1717](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/v1/layers/attention/npu_pangu.py#L1646-L1717) |
| `LL-PANGU-SERVE-006` | `guard_pangu_serve_beam_lineage` | 用短词表步长算错商品目录键；跨用户继承或原地覆盖同父多子 KV；算术平均两段归一化注意力 | 覆盖等宽、收窄、扩宽与同父多子复制四组用例：校验 `logits` 步长 `V`、局部父索引 `parent - b*W`、先 Gather 后写、LSE 权重合并及终步免 KV 搬移 | [dynamic_beam.py L35–104](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/beam_search/dynamic_beam.py#L35-L104) |
| `LL-PANGU-SERVE-007` | `guard_pangu_serve_stream_capacity` | `2x64` 与 `1x128` 误复用同一捕获图或扩容后回放悬垂地址；1B 模型限核过窄致尾延迟翻倍 | 交替运行 `2x64` 与 `1x128` 并触发缓冲池扩容：验证 `(B, W_in, generation)` 隔离与旧图失效；限核配置必须在目标请求率下同时通过吞吐与 `p99` 门禁 | [acl_graph.py L24–62](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/compilation/acl_graph.py#L24-L62) |
| `LL-PANGU-SERVE-008` | `guard_pangu_serve_user_kv_fence` | 丢弃未满末页丢失用户最新行为；仅凭主机线程通知在整图中提前消费未传完的层 KV | 以 `257 / 128` 部分尾块注入超时、短读与失败 `PUT`：失败零发布且预留页仅退一次；无已验证设备级 `ExternalEvent` 桥时强制退回同步 Eager 配置 | [mooncake_user_store_connector.py L325](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/distributed/mooncake_user/mooncake_user_store_connector.py#L325) |

在实际超节点部署与二次开发联调中，许多性能或精度回归并非单一算子写错，而是多级配置覆盖、压测补丁残留或跨进程边界失配所致。表 7-3 汇总了从线上观测症状快速反推根因的工程排查路径。

**表 7-3：超节点推理生产联调高频回归现象与根因定位速查表**

| 线上或压测回归现象 | 首要核查的执行条件与隐藏陷阱 | 权威定位文档与标准化验收动作 |
| :--- | :--- | :--- |
| **多机启动参数看似相同，部分 Rank 却走入不同代码分支** | 配置分属 `vLLM` 通用参数、`OmniAdditionalConfig` 与依赖模型/量化/设备的 `ModelExtraConfig` 三层，且导入前环境变量可覆盖文件值；只读校验器遇规则自身异常可能仅打 `WARN` 跳过 | 对照 [配置归属指南](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/docs/config_dev_guide.md) 与 [启动校验规则](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/docs/config_validation_rules.md)，逐 Worker 导出并比对最终生效配置摘要 |
| **解码稳态吞吐能对上基准表，但首字 TTFT 异常飙高甚至卡死** | 压测专用的「对齐 Decode 一次性放行补丁」会将已完成 P 或已收妥 KV 的请求扣留，直到所有 DP Rank 均攒够门限（如 `DP8 x 12 = 96` 条），单 Rank 流量不均便会持续干等 | 核查 [Benchmark 对齐补丁说明](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/vllm_patches/patches/models/pangu_v2_benchmark/README.md) 及补丁安装日志，在线低时延服务严禁挂载该压测补丁 |
| **全局缓存命中率上升，但集群出现个别节点饥饿或负载极度倾斜** | 共享前缀偏置掩盖了路由失衡，或流式握手/断连回收泄漏了在途计数 $R_i$ | 先按 [Proxy ST Gate](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/omni-proxy/st_gate/README.md) 用互不相同的前缀去偏置压测（验证无饥饿且最大/最小负载比 $\le 3$），再联查断连回收 |
| **Mooncake `PUT / GET` 返回成功，但多轮长会话偶发输出乱码** | 「接口有返回值」、「设备 DMA 写完」、「有效字节无误」与「相邻 64B 未被越界踩踏」是四个独立命题 | 独立诊断轮开启 [Pool 传输检查](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionPool/pool_transfer_check/README.md)（按 `4 MiB` 分段校验 SHA-256 与两侧 `64 B` 邻区；正式测速时关闭） |
| **Eager 参考精度正常，开启算子或跨层融合后长文续写出现分歧** | 多算子融合隐藏了中间张量边界，或图文模板拼装改变了真实输入 Token 偏移 | 按 [精度对齐流程](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/diagnostics/accuracy_alignment/README.md) 保持同一模板先跑 `pure_real` 定位首分歧层，再切 `train_ref` 暂关 `mHC`/MLA 前处理融合逐界比对 |
| **自定义 CCE 算子换容器后重编或跨卡通信偶发读到上一轮旧值** | AIV 环形参数槽深度不足以覆盖全部在途任务，或 `64 KB` 通信块尚未同步就提前翻转了版本标志位 | 核查 [CCE 下发与通信时序规范](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/ops/cce/launch/doc.md)，确保唯一写入者先同步数据块再翻转版本位 |

**上游权威文档与源码索引**

- **`openPangu-inference-system`（固定基线提交 `8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4`）**
  - 仓库入口与技术报告：[README.md（505B 启动与环境说明）](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/README.md) · [openPangu 基于昇腾 A3 超节点的高性能推理实践](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/docs/openPangu%20%E5%9F%BA%E4%BA%8E%E6%98%87%E8%85%BEA3%E8%B6%85%E8%8A%82%E7%82%B9%E7%9A%84%E9%AB%98%E6%80%A7%E8%83%BD%E6%8E%A8%E7%90%86%E5%AE%9E%E8%B7%B5.md)
  - 典型拓扑部署与模型配置：[单机混部 505B](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/deploy/ansible/low_latency/low_latency_505b_DSA_A3_INT4_hybrid_serve.yml) · [2P8-1D8 低时延分离](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/deploy/ansible/low_latency/low_latency_505B_DSA_A3_INT4_2P8_1D8_fusion_pool_mtp7_server.yml) · [4P8-1D8 长上下文分离](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/deploy/ansible/xiaoyiclaw_505B_DSA_A3_INT4_4P8_1D8_fusion_pool_mtp7/xiaoyiclaw_505B_DSA_A3_INT4_4P8_1D8_fusion_pool_mtp7_server.yml) · [Prefill 模型配置](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/model_config/configs/low_latency/openpangu_v2/pangu_v2_moe_bf16_a3_505B_xp1d_p_kv_offload.json) · [Decode 模型配置](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/omni/model_config/configs/low_latency/openpangu_v2/pangu_v2_moe_bf16_a3_505B_xp1d_d_claw.json)
  - 全局缓存池、路由、量化与追踪组件：[Pangu-FusionPool 文档](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/Pangu-Fusion/Pangu-FusionPool/docs/README.md) · [Omni-Proxy 调度实现](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/components/omni-proxy/omni_proxy/modules/omni_work_aware_policy.c) · [Optiquant V2 量化入口](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/quant/quant_pangu_v2.py) · [Omni-Trace 性能拆解工具](https://atomgit.com/openpangu/openPangu-inference-system/blob/8db52c20c5400d4644c4c8eb0b23b4c55d52c6e4/tools/omni_trace/README.md)
- **`openPangu-genrec-Infer`（固定基线提交 `80cf94165cf279274cdbe898ebbbd2c1bcad236d`）**
  - 仓库入口与技术报告：[README.md（快速开始与能力边界说明）](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/README.md) · [openPangu-GenRec-Infer 昇腾 950 亲和的生成式推荐推理系统](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/docs/openPangu-GenRec-Infer%E6%98%87%E8%85%BE950%E4%BA%B2%E5%92%8C%E7%9A%84%E7%94%9F%E6%88%90%E5%BC%8F%E6%8E%A8%E8%8D%90%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F.md)
  - 推理入口、受限动态 Beam、LiteAttention 与用户缓存：[openpangu_vllm_inference.py](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/model_zoo/openpangu/openpangu_vllm_inference.py) · [model_runner_v1.py](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/worker/model_runner_v1.py) · [BeamSearchBufferPool (`context.py`)](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/beam_search/context.py) · [KVCacheCoordinatorForGR](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm/vllm/v1/core/kv_cache_coordinator.py) · [MooncakeUserStoreConnector](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/80cf94165cf279274cdbe898ebbbd2c1bcad236d/vllm-ascend/vllm_ascend/distributed/mooncake_user/mooncake_user_store_connector.py)
