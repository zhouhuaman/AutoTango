# 7.1 openPangu 505B 预训练与昇腾 950 超节点低精训练系统

在 1024 卡昇腾 950（Atlas 950）超节点上训练总参数 505B、激活参数约 18B 的混合专家大模型（51 层含 MTP，隐藏维 5120，64 头 MLA，前 3 层稠密，384 个路由专家选 Top-8），微缩放低精度 MXFP8 能将稠密与分组矩阵乘（MM / GMM）的纯算术耗时压缩 **1.98x / 1.96x**，计入在线量化算子后仍达 **1.83x / 1.79x**。然而在未叠加细粒度通算融合前，整网单步耗时仅从 BF16 基线的 `53.6 s` 降至 `43.7 s`（步时缩短 `18.5%`，吞吐比约 `1.227x`）；直至打通全栈并行、双轴通信、片上核间直连与通算融合后，整网吞吐才实现 **`+24%`** 跃升，模型算力利用率（MFU，统一按 BF16 峰值标定）从 **`41.1%`** 推至 **`51.0%`**（提升 `9.9` 个百分点）。这一剪刀差揭示了超节点大模型训练的核心工程规律：**当 Cube 矩阵乘耗时从 `25.4 s` 骤降至 `16.1 s` 后，FSDP 与 EP 的暴露通信占比从 `19.2%`（`10.3 s`）逆势抬升至 `28.1%`（`12.3 s`），Vector 与量化耗时从 `9.2 s` 升至 `10.2 s`——矩阵算力越快，异构数据重排、低精尺度方向、片上通信资源配比与故障恢复提交边界就越成为决定集群有效吞吐的真正上限。**

承接 [1.4 数据并行、FSDP2、TP 与 MC2](../01-pretraining/04-dp-fsdp2-and-tp-mc2.md)、[1.6 MoE 专家并行与 HCCL 通信](../01-pretraining/06-moe-ep-and-hccl.md) 与 [4.2 全栈知识库、Atom 与 7-Slot 护栏](../04-rsi-architecture/02-knowledge-base-and-guards.md)，并与算子层深潜章节 [7.4 openPangu-op 昇腾核心算子重写与 Tango-KIR 映射](04-openpangu-ascend-ops.md) 形成上下游咬合，本章基于 `openPangu-training-system`（AtomGit 固定基线提交 [`dda5cba74d68`](https://atomgit.com/openpangu/openPangu-training-system/commit/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6)）与 [《昇腾 950 超节点 openPangu 高性能低精训练系统》技术报告](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=1)（22 页主源报告），系统剖析支撑 505B 预训练与长序列多模态训练的四大子系统、16 项核心工程机制及其在 AutoTango `FSIR` 中的可执行映射。

---

## 1. 全景架构路线图、实验口径与子系统耦合矩阵

从 [《昇腾 950 超节点 openPangu 高性能低精训练系统》第 4 页图 1-1](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=4) 与 [系统架构设计文档](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/system_architecture_design.md#L64) 出发，Atlas 950 在单芯片上构建了对称双计算区（AI Core 经 L2 与内存接口访问 HBM，片上 D2D 互联，边缘集成 PCIe 5.0、UB 控制器与 HiLink），并在微架构层新增了**原生 `32` 元素块微缩放低精指令（MXFP8 / HiF8 / MXFP4）**、**Cube 与 Vector 片上高速直连通道（`L0C -> UB -> L1`）** 以及 **专用集合通信处理单元（CCU）**。注意硬件拓扑边缘的统一总线控制器 `UB CTRL` 与算子核内的片上统一缓冲 `UB` 分属不同层级，阅读架构图时不可混同。围绕这套硬件底座，`openPangu-training-system`（软件栈基线 CANN 9.2.0、PyTorch 2.12.0+cpu、`torch_npu` 2.12.0.post3、`mindio_ttp` 7.2rc1、`omni-ops` 1.7.0）通过 `launch.py -> pretrain -> Trainer.build_trainer -> PanGuTrainer.train_loop` 驱动以下四大子系统协同运转：

1. **并行与分工子系统（设备怎么分、样本怎么排）**
   - **LEGO 异构微批分时调度与 `ScheduleBridge`**：让视觉 ViT、音频编码器与文本 LLM 共用同一组设备分时执行，解耦大微批编码器与小微批解码器，按本地 `embedding_text_lens` 精确切分特征并用锁页内存分组回搬梯度。
   - **Hyper FSDP（HSDP）双视图混合分片**：将 `PP > 1` 的跨段流水线气泡换成 `PP = 1` 下可异步预取的逐参零拷贝 `AllGather` / `ReduceScatter`，为 Dense（`64 复制 x 16 分片`）与 Expert（`16 EP 域 x 8 复制 x 2 分片`）建立独立二维网格与尾部排空屏障。
   - **长序列混合 CP 与文档级 KV-CP 均衡**：按 $\text{CP} = U \cdot K$ 统一管理 Ulysses 与 KV-CP，提供文档内头尾半块 Q 交换（`--use-balance-kv`）与基于分段耗时模型的 Token 级可变 Q 切分（`--use-token-kvcp-balance`）两条因果均衡路线。
   - **文本 LPT 与 FastViT 离线逆排列数据均衡**：在进入注意力或专家路由前，先离线消除跨 DP 副本的打包文档 $\sum \ell^2$ 偏斜与多模态动态分辨率网格偏斜，并以全局有效 Token 损失分母保证变长微批下的梯度无偏。
2. **低精与数值稳定子系统（吞吐怎么拿、收敛怎么守）**
   - **MXFP8 三坐标配方与误差采样账本**：按「层豁免 × 模块白名单 × 矩阵操作数」三维坐标施加 `E4M3FN` + 32 元素块上取幂 `E8M0` 尺度（`scale_alg=1`），配合按步归属对齐的下溢率、MSE、NRMSE 全域采样监控，在 15B/A2B 1T tokens 长稳实验中将 Loss 相对偏差压在 **`< 0.16%`**。
   - **低精权重常驻与双轴方向感知通信**：FP32 主权重更新后原位量化常驻 HBM 供多微批复用；按矩阵乘收缩轴精确区分 `1x32` 行向（`r`）与 `32x1` 列向（`c`）量化对（单方向有效负载 **`1.03125 B/elem`**，双轴 **`2.0625 B/elem`**），依据是否重分片与是否重算前向动态选择收集 `2` 个或 `4` 个物理张量。
   - **三类 QAT 目标解耦**：严格分离面向推理对齐的路由专家权重 MXFP4 QAT（基于 MXFP8 基底续训 Loss 平均相对误差 **`0.173%`**）、DSA 压缩 KV 激活 MXFP4 STE 伪量化与独立 INTx 量化工作流。
   - **无偏 Sigmoid 专家路由与 AutoFuse 入图**：FP32 下用 `s + b` 选专家、取无偏原始 `s` 归一化作混合权重，在 `tp_dp_cp` 域按 `normalized_sgd` 更新 FP32 动态偏置，并通过 `Ascend C` AutoFuse 编译融合削减整网 **`7.7%`** 算子下发、端到端提速 **`+3%`**。
3. **昇腾 950 超节点加速子系统（计算、存储与 CCU 怎么榨干）**
   - **`FsdpMuon` 全矩阵所有权去重正交化**：在副本域按参数尺寸贪心分配 FP32 主状态所有权，在分片域按 `i mod shard_size` 轮转单 owner 收集完整矩阵执行 5 轮 Newton–Schulz 正交化后再广播切片，消除跨分片 Gram 相关性缺失并将重复 NS 计算耗时削减 **`70%`**。
   - **MegaMoE 单核细粒度通算流水**：依托外部 `HyperMulticore` 执行器将 `Dispatch -> GMM1 -> SwiGLU -> GMM2 -> Combine` 压入单核分块流水，使 MXFP8 整网 MFU 从 **`46%`** 进一步推升至 **`51%`**（吞吐 **`+10.9%`**）。
   - **Engram 条件记忆与 `d1shard` 对称内存单边寻址**：将多头 n-gram 嵌入查表从整表 `AllGather` / 双次 `AllToAll` 改为基于 `MemFabric` 对称地址视图的单边按行读取与反向日志槽 `owner_pull`，模块前向提速 **`2.38x`**（`0.93 -> 0.39 ms`）、反向提速 **`1.5x`**（`1.5 -> 1.0 ms`）。
   - **三段式 mHC 侧流掩盖与片上 CV 直连**：将 20 轮 Sinkhorn 双随机归一化放到侧流与主流 Attention/MoE Cube 计算 100% 重叠，利用 950 `L0C -> UB -> L1` 片上直连与 4-Token 对角块拼接将整网步时推进 **`+4%`**。
   - **DSA 闪电索引器与 `IndexCache`**：分稠密预热与 Top-2048 稀疏训练两阶段，跨层按 `1/g` 共享索引器输出，配合 950 片上 `L0C -> UB` 直连与动态阈值过滤（排序量最多降至 `50%+`），算子提速 **`1.35x+`**、整网推进 **`+3%+`**。
   - **HCCL 通信域画像与有限 CCU 预算配比**：针对 1024 卡超节点十余个通信域中 `EP`（**`63.9%`**）与 `TP`（**`23.5%`**）合计占通信时间 **`87.4%`** 的偏态分布，将稀缺硬件 CCU 定向赋予 `EP`（`CCU_SCHED`）与 `TP`（`CCU_MS`），其余 `DP_CP`（**`11.8%`**）与杂项（**`0.8%`**）留给 `AICPU_TS`（配置枚举 `AI_CPU`），整网提速 **`+3%`**。
4. **万卡集群高可用与对账验收子系统（故障怎么秒级恢复、指标怎么复现）**
   - **MindIO TTP Step 级秒级快恢与弹性伸缩**：以优化器提交前全域屏障为分界线，利用同分片跨副本健康邻居与正交于去重组的 Muon 恢复组在线修复内存状态，将**单卡可原地修复 HBM UCE** 的恢复时间从常规 Checkpoint 的约 **`15 min`**（另加历史步重算）压缩至 **`< 1 min`**（仅重试故障当步），并支持 DP 维度的弹性扩缩容。
   - **Hyper DCP 异步落盘与跨拓扑 `DTensor` 重切分**：将同步主机暂存、后台分片规划持久化与持久化成功后的 `latest_checkpointed_iteration.txt` 发布严格解耦，基于多维区间交集与语义化 `gate`/`up` 拆分视图实现跨并行网格的零精度损失续训。

```mermaid
flowchart TD
    HW["昇腾 950 超节点硬件底座 (双计算区 + 原生32元素Block MX + 片上L0C至UB至L1直连 + 硬件CCU + 对称内存)"]

    HW --> S1["并行与分工子系统"]
    HW --> S2["低精与数值稳定子系统"]
    HW --> S3["950 超节点加速子系统"]
    HW --> S4["万卡高可用与验收子系统"]

    S1 --> P1["2.1 LEGO 异构流水与 ScheduleBridge"]
    S1 --> P2["2.2 Hyper FSDP 双视图零拷贝预取"]
    S1 --> P3["2.3 混合 CP 与文档级 KV-CP 双路径均衡"]
    S1 --> P4["2.4 文本 LPT 与 FastViT 逆排列数据均衡"]

    S2 --> L1["3.1 MXFP8 三坐标配方与误差采样账本"]
    S2 --> L2["3.2 权重常驻与双轴方向通信 (1.03125 B/elem)"]
    S2 --> L3["3.3 三类 QAT 解耦 (专家MXFP4 / DSA KV / INTx)"]
    S2 --> L4["3.4 无偏 Sigmoid 路由与 AutoFuse 入图"]

    S3 --> A1["4.1 FsdpMuon 两层所有权去重正交化 (-70% NS)"]
    S3 --> A2["4.2 MegaMoE 单核细粒度通算流水 (51% MFU)"]
    S3 --> A3["4.3 Engram d1shard 对称内存单边寻址"]
    S3 --> A4["4.4 三段式 mHC 侧流掩盖与 CV 直连 (+4%)"]
    S3 --> A5["4.5 DSA 闪电索引器与 IndexCache (+3%+)"]
    S3 --> A6["4.6 HCCL CCU 域级预算配比 (EP 63.9% / TP 23.5%)"]

    S4 --> H1["5.1 MindIO TTP Step级快恢 (单卡UCE小于1分钟)"]
    S4 --> H2["5.2 Hyper DCP 异步落盘发布与跨拓扑重切分"]

    P2 --> A1
    L1 --> L2
    L2 --> A2
    L4 --> A2
    A1 --> H1
    P2 --> H2
    L2 --> H2
```

在引用上述端到端收益数字时，必须恪守严格的科学统计口径：**主源 22 页技术报告的实测指标**与**公开技术报道中的生产案例背景数字**来自不同作业规模、序列长度与对照组，既不能将裸片（dies）、物理卡与逻辑 rank 自行折算，更不能把存在重叠的单项加速百分比直接相加或连乘。表 1-1 汇总了本章涉及的全部关键指标及其证据等级与成立条件。

**表 1-1：主源技术报告实测指标与二手报道案例背景的证据分级与统计口径对照**

| 评估维度 | 实验模型、拓扑与序列条件 | 可引用的定量结论 | 证据等级与出处定位 |
| :--- | :--- | :--- | :--- |
| **MXFP8 长稳收敛精度** | `15B / A2B`（33 层，128 选 8，mHC+SWA+MTP，Muon），4K，30,000 步（约 `1T tokens`）对比同配 BF16 | Loss 相对偏差 **`< 0.16%`**（正文写约 `0.16%`）；537B/738B/906B tokens 六项任务均分 `0.714/0.716`、`0.723/0.729`、`0.734/0.738` | **主源报告** [pp.5–7，表 2-1/2-2](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=6) |
| **路由专家 MXFP4 QAT** | 基于同一 MXFP8 预训练权重续训，仅替换路由专家上下投影量化器对比 MXFP8 续训 | Loss 平均相对误差约 **`0.173%`**（波动区间 **`0.127%–0.215%`**，不代表原生 FP4 GMM 硬件吞吐） | **主源报告** [p.8，图 2-3/2-4](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=8) |
| **505B 低精整网吞吐** | `505B / A18B`，4K，1024 ranks，`EP=64, TP=PP=CP=1`，Hyper FSDP | MXFP8 对比 BF16 整网吞吐 **`+24%`**，MFU（按 BF16 峰值且分子不含优化器 FLOPs）**`41.1% -> 51.0%`**（`+9.9 pp`） | **主源报告** [pp.14–15，图 3-8](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=15) |
| **单项超节点加速幅度** | 950 超节点各专项对照：逐参零拷贝 HSDP / AutoFuse / Muon NS / MegaMoE / Engram / mHC / DSA / CCU | HSDP **`+5%`**；AutoFuse 下发 **`-7.7%`**、整网 **`+3%`**；Muon NS 耗时 **`-70%`**；MegaMoE MFU **`46%->51%`**（`+10.9%`）；Engram 模块前/反向 **`2.38x/1.5x`**；mHC **`+4%`**；DSA **`+3%+`**；CCU **`+3%`** | **主源报告** [pp.10–20](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=10) |
| **单卡 HBM UCE 快恢** | 单卡、可原地修复的 HBM 不可纠正错误（UCE）故障穿刺测试 | 普通 Checkpoint 恢复约 **`15 min`**（另加故障前历史步重算）；Step 级快恢 **`< 1 min`**（仅重试当步） | **主源报告** [pp.20–21，图 8-1](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=20) |
| **多模态编码器共卡复用** | 505B 多模态生产作业，`32K` 及以上上下文，启用 LEGO 异构并行 | 单卡显存约省 **`17 GB`**，随后调整并行配置实现吞吐约 **`+33%`** | **报道/案例背景**（公开报道 p.4，机制对应 2.1 节，仓库无同配日志） |
| **长文本撤除深流水微调** | 505B、`512K` **纯语言微调**作业，以 Hyper FSDP 替代深流水线 | 占用规模约 **`14,000 -> 9,000 dies`**（裸片减少 `35.7%`），集群总吞吐约 **`2.2x`**（`+120%`，等效耗时缩短 `54.5%`） | **报道/案例背景**（公开报道 p.5，机制对应 2.2 节，切勿归功于多模态编码器） |

为了看清 1024 卡 4K 基准配置（[`config/llm/moe_505B_A18B/`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/config/llm/moe_505B_A18B/model_moe_505B_A18B_seq_4K.yaml#L18)）的资源账本与性能瓶颈转移，表 1-2 给出了该基线的并行切分推导与关闭 MegaMoE 时的单步耗时分项对比（据[报告第 16 页表 3-2](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=16) 整理）。在该 4K 配方中，`GBS = 8192`、`seq_len = 4096`、`MBS = 1`、`D = W / (TP * PP * CP) = 1024`，单步梯度累积步数为 $8192 / (1024 \times 1) = 8$，无填充满批工作量为 $8192 \times 4096 = 33{,}554{,}432\text{ tokens/step}$；409,600 样本对应 $50$ 个优化器更新步，按 block 全重算前 40 层，`chunk_seq_num = 4`。

**表 1-2：`moe_505B_A18B`（1024 Ranks，4K，EP64，关闭 MegaMoE）BF16 与 MXFP8 单步耗时分项对照**

| 计时分项（单位：秒/步） | BF16 基线 | MXFP8（关 MegaMoE） | 节省时间（`BF16 - MXFP8`） | 瓶颈演化解读 |
| :--- | ---: | ---: | ---: | :--- |
| **Cube 矩阵计算** | `25.4` | **`16.1`** | **`+9.3`** | GMM/MM 算术加速显著，Cube 占比从 `47.4%` 降至 `36.8%` |
| **Vector 向量与量化** | `9.2` | `10.2` | `-1.0` | 新增在线双轴 Block MX 量化与反量化向量开销 |
| **FlashAttention (FA)** | `2.4` | `2.4` | `0.0` | 注意力核心保持原精度 BF16 计算（`chunk_seq_num=4`） |
| **FSDP 暴露通信** | `0.7` | `1.5` | `-0.8` | Cube 变快后计算窗口缩短，原本被掩盖的分片通信浮出水面 |
| **EP 暴露通信** | `9.6` | `10.8` | `-1.2` | `AllToAllV` 分派/合并未能被缩短后的计算完全掩盖（催生 MegaMoE） |
| **FREE 空闲气泡** | `1.4` | `1.7` | `-0.3` | 主机下发与同步间隙（催生 AutoFuse 图编译融合） |
| **其余项** | `4.9` | `0.9` | `+4.0` | 其他算子与调度收益，不可简单归入纯矩阵乘加速 |
| **报告总步时（含舍入）** | **`53.6`** | **`43.7`** | **`+9.9`** | 名义吞吐 `62.60 万 -> 76.78 万 tokens/s`；暴露通信占比 `19.2% -> 28.1%` |

在组合启用本章 16 项优化特性时，许多加速开关在参数校验层（[`PanGu/utils/arguments/arguments.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/arguments/arguments.py#L4852)）存在强耦合或显式互斥。表 1-3 给出了在架构设计与调优实验前必须核查的全局协同与冲突边界。

**表 1-3：`openPangu-training-system` 核心技术依赖、协同与互斥冲突矩阵**

| 核心技术项 | 拓扑与精度前置契约 | 推荐协同组合 | 显式互斥或禁止边界 |
| :--- | :--- | :--- | :--- |
| **LEGO 异构调度 (`01`)** | `GBS % DP == 0`，编码器 MBS 为文本 MBS 整数倍，本地批整除 $\operatorname{lcm}(v,a)$ | `--swap-encoder-feature`、FastViT 异构离线重排 | 纯语言 SFT `no-fake` 禁开数据重排表、左 padding、DPO 与特征换出 |
| **Hyper FSDP ZeRO-3 (`02`)** | `PP = 1`（仅 Hyper ZeRO-1 有 `PP > 1` 例外），Dense/Expert 双分片整除父域 | `FsdpMuon`、MXFP8 按需双轴 AG、Hyper DCP | 禁配 MCore `DistributedOptimizer`、FP16、`overlap_1f1b`、ZeRO-3 MM 梯度累加融合 |
| **MXFP8 双轴通信 (`03/04`)** | 昇腾 950（`Ascend910_95`/`Ascend950`），dim-0 本地行或 `E_local*M` 为 64 倍数 | Hyper FSDP、分组双轴 SwiGLU 融合、FP32 梯度归约 | `mtp_share_layer_weights` 与 `fp8_param_gather` 混开破别名；严禁将梯度求和改为 FP8 |
| **路由专家 MXFP4 QAT (`05`)** | BF16 + MXFP8 基底，标准 `GroupGemmExperts`，隐藏维/Latent 与 FFN 整除 64 | 同源 MXFP8 Checkpoint 续训、Hyper DCP | 与 **MegaMoE**、MoonEP、EP MC2、动态专家迁移、`freeze_LLM` 全部互斥 |
| **MegaMoE 通算流水 (`08`)** | 标准 grouped GEMM，无偏置无截断 SwiGLU（`swiglu_limit=-1`），`ep_outer_size=1` | MXFP8 双轴分组量化、FP32 无偏 Sigmoid 路由 | 禁开局部 permute/activation 重算换出、`overlap_1f1b`、Latent MoE、动态迁移、原生低精监测 |
| **Engram `d1shard` (`09`)** | `TP = CP = PP = 1`，单微批更新（`accum = 1`），Hyper FSDP + `FsdpMuon`，BF16 表 | `MemFabric` 对称内存池、FP32 `main_grad` 归约 | **禁开一切 Checkpoint 保存/加载与 Hyper DCP**、禁开 LEGO 异构调度与 `comm_fusion` |
| **DSA 与 `IndexCache` (`11`)** | `TND` 变长布局，`CP > 1` 时仅限纯 KV-AG（`ulysses_cp_size = 1`） | 950 动态阈值 Top-2048 索引、SFA 稀疏注意力 | 禁与同层 SWA、`--use-token-kvcp-balance`、`--use-balance-kv`、`overlap_grad_reduce` 混开 |
| **MindIO Step 快恢 (`15`)** | 同分片跨副本数 $\ge 2$，Muon 须设 `--muon-replicate-count N > 1` 且整除双复制域 | Hyper FSDP（如 `S_dense=8`）、确定性计算、Hyper DCP 兜底 | 1024 卡 EP64 下 `S_dense=16` 因副本门槛为 `1` 被拒；禁配 `reuse_fp32_param` 与原地磁盘修复 |

---

## 2. 异构并行、混合分片与长序列数据均衡

### 2.1 LEGO 异构微批分时流水与 ScheduleBridge 梯度回传

#### 解决什么问题

在原生多模态（Omni：视觉 ViT + 音频编码器 + 文本 LLM；或 VLM：视觉 ViT + 文本 LLM）长上下文预训练中，编码器与语言模型的算力访存特征截然相反：ViT 与音频编码器参数量相对较小、图像网格与语音帧长高度可变，需要较大的微批尺寸才能喂饱 Cube 并摊薄核启动开销；而 505B MoE 语言模型激活与专家状态庞大，在 32K 及以上长序列下微批通常只能取 `1` 或 `2`。若采用静态分卡部署（编码器与 LLM 独占不同设备），两阶段计算极易因模态比例波动产生严重的跨池互等空闲；若采用传统共卡同微批流水，编码器被迫迁就语言模型的极小微批而算力利用率低迷，且在解码器全部微批跑完前必须全程驻留庞大的编码器计算图与多模态特征激活，直接引爆单卡 HBM 峰值。

#### 核心原理

[LEGO 异构调度设计](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/parallel/%E5%BC%82%E6%9E%84%E5%B9%B6%E8%A1%8C%EF%BC%88LEGO%EF%BC%89%E7%89%B9%E6%80%A7%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L33)（入口函数 [`hetero_mbs_forward_backward_pipelining`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/hetero_parallel/schedules.py#L23)）令同一组 NPU 设备按时间分片依次扮演编码器与语言模型，执行五段式对称流水：**`ViT 前向 -> Audio 前向 -> 文本 LLM 标准前反向（无流水 / PP / VPP 均可，不要求 PP=3） -> Audio 反向 -> ViT 反向`**（VLM 自动跳过 Audio，纯语言 `no-fake` 仅调度文本）。其数学对齐与跨阶段梯度回传建立在三项核心机制之上：

1. **双层 LCM 微批整除契约**：记每个数据并行副本的本地样本数为 $B = \text{GBS} / \text{DP}$，文本、视觉、音频微批大小分别为 $t, v, a$。系统在 [`HeteroManager._fetch_lcm_data`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/datamanager/hetero_manager.py#L418) 与 [`ScheduleBridge`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/datamanager/bridge.py#L35) 初始化时执行两道整除校验：
   - 第一道（编码器对齐文本）：所有在用编码器的微批必须是文本微批的整数倍，即 $v \bmod t = 0$ 且 $a \bmod t = 0$；
   - 第二道（本地全局批对齐联合边界）：令联合周期 $L = \operatorname{lcm}(v, a)$（Omni 模式）或 $L = v$（VLM 模式），要求 $B \bmod L = 0$，同时预取容量校验比较 $\text{workers} \times \text{prefetch\_factor} \times \text{loader\_batch\_size}$ 与 $B$。
   - **数值演算**：设 $B = 12, t = 2, v = 4, a = 6$，则 $L = \operatorname{lcm}(4, 6) = 12$ 整除 $B$，单步内三路微批数依次为 $B/t = 6$（文本）、$B/v = 3$（视觉）、$B/a = 2$（音频），每个视觉微批精确衔接 $v/t = 2$ 个文本微批，每个音频微批精确衔接 $a/t = 3$ 个文本微批。若误取 $B = 8$，虽能整除 $t=2$ 与 $v=4$，却会切断长度为 $6$ 的音频微批边界（触发 `LL-PANGU-TRAIN-001`）。

2. **多模态分布式插入 `AllToAll` 与精确长度核定**：编码器在自身并行域算完特征后，目标占位符可能散落在不同文本 rank（及 CP 切片）上。[`distributed_insert.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/multimodal/distributed_insert.py#L71) 对源特征区间 $[s, e)$ 与目标文本切片区间 $[u, v)$ 计算精确重叠发送长度：

   $$
   \ell_{\text{send}} = \max\bigl(0,\; \min(e, v) - \max(s, u)\bigr)
   $$

   系统维护 `（目标偏移, 源起点, 源终点）` 三元组路由表，接收端按目标偏移排序并校验连续性；当 `PP > 1` 时仅首流水段执行实际特征插入，其余流水段与零长度发送分支仍保留空的可导视图以维持 `AllToAll` 反向通信图不断裂。多模态特征长度须按合并投影后的真实输出核对：视觉 `UNIT AnyRes` 将 $g^2$ 个相邻 patch 合为 1 个视觉位置（$g=2$ 时 $256\text{ patches} \to 64$）；音频输入 $F$ 帧在 Whisper 下为 $\lceil F/2 \rceil$、寰宇处理器下为 $\lceil F/4 \rceil$，若 `audio_merge_size=2` 再向下整除 $2$（例如 $F=101$ 时分别输出 $25$ 与 $13$ 个位置）。多节点部署时，各 DP 域（编号 $\lfloor \text{rank}/(\text{TP}\cdot\text{CP}) \rfloor \bmod \text{DP}$）包含相同数量的 builder，按迭代号取模轮转广播源。

3. **`ScheduleBridge` 图分离切分与锁页内存分组换出**：分布式插入完成后，[`forward_bridge`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/datamanager/bridge.py#L108) 保留编码器原始计算图引用，同时对 `detach()` 后的接收特征张量按本地各文本微批的实际多模态 token 长度列表 `embedding_text_lens`（允许合法 `0` 长度切片）切分喂给首流水段并重新开启梯度追踪。若开启 `--swap-encoder-feature`，[`swap_manager.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/datamanager/swap_manager.py#L20) 以三类句柄管理生命周期：
   - 前向编码器输出对共享底层存储的视图**先做紧凑副本**，待 `D2H` 事件确认落入主机锁页内存后才释放 NPU 显存；LLM 执行当前文本批时异步预取下一批特征，消费完立即释放；
   - 反向传播时，[`_post_acc_hook`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/datamanager/bridge.py#L262) 利用组内前缀偏移将各文本微批产出的输入特征梯度直接异步 `D2H` 写入 [`EncoderGradientSwapGroup`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/datamanager/swap_manager.py#L130) 的主机锁页缓冲区，凑齐 $\text{encoder\_mbs}/t$ 个文本微批后**每组仅执行一次整块 `H2D` 回搬**交由 [`backward_bridge`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/datamanager/bridge.py#L145) 触发音频与视觉反向（严格区分合法零长度切片与异常缺失梯度）。作为报道/案例背景，公开技术报道指出在 505B 多模态 32K+ 生产作业中，该共卡异构方案单卡约省 `17 GB` 显存，调优并行配置后整网吞吐提升约 `+33%`。

```mermaid
sequenceDiagram
    participant ENC as 视觉与音频编码器大微批前反向
    participant INS as 分布式插入AllToAll
    participant BRG as ScheduleBridge与SwapManager
    participant LLM as 文本语言模型小微批前反向
    ENC->>INS: ViT前向3批与Audio前向2批产出特征但保留编码器计算图
    INS->>BRG: 按源与目标切片重叠区间长度跨卡路由至目标文本Rank
    BRG->>BRG: 紧凑复制后异步D2H换出至主机锁页内存并按embedding_text_lens切分
    BRG->>LLM: 按文本微批6批逐批H2D预取detach特征并重开首段requires_grad
    LLM-->>BRG: 各文本微批反向触发_post_acc_hook按前缀偏移写入主机锁页梯度组
    BRG-->>ENC: 每凑齐encoder_mbs除以t片仅做一次整组H2D回搬驱动Audio与ViT反向
```

#### 适用场景与边界条件

- **适用条件**：编码器与语言模型最佳微批差异显著的 VLM / Omni 多模态长上下文训练，满足 $B \bmod \operatorname{lcm}(v, a) = 0$、$v \bmod t = a \bmod t = 0$，且主机具备充足锁页内存容量（注意保留编码器计算图期间，编码器内部激活仍需计入显存预算或配合重算）。
- **纯语言 SFT 边界与禁止项**：当纯语言微调复用异构加载适配器（`hetero_language=true`、`no-fake` 无虚拟编码器）时，系统从长度 $L+1$ 序列分离输入与右移标签并按 `CP`（开 SP 时为 `CP * TP`）粒度右补齐；此时 [`arguments.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/arguments/arguments.py#L3761) **严禁同时开启离线数据重排表、左 padding、DPO、infer_logp 或 `--swap-encoder-feature`**（无编码器特征可换出），亦不可将纯语言 512K 的吞吐收益归因于编码器解耦。视觉若开启 `visual_ulysses_cp_size > 1`，必须开启 `encoder_dp`、整除视觉头数并禁用窗口注意力。

#### 在框架与系统中的使用方式

在训练配置或命令行启用 `--use-hetero-schedule`、`--micro-batch-size T_MBS`、`--hetero-visual-mbs V_MBS`、Omni 模式下附加 `--hetero-audio-mbs A_MBS`，显存受限时开启 `--swap-encoder-feature`。在 AutoTango 知识库中，该机制对应系统原子 `ATOM-PANGU-TRAIN-01-LEGO-SCHEDULE-BRIDGE`（在 `FSIR` 迁移试验中表达 `sched.micro_tokens: 65536 -> 32768` 与主机换出意图 `sched.async_save_on_cpu: true`）、经验教训 `LL-PANGU-TRAIN-001`、可执行护栏 `guard_pangu_train_lego_lcm_and_grad_slices` / `guard_pangu_train_feature_swap_fences` / `guard_pangu_train_lego_encoder_lengths_and_source_rank` 以及回归套件 `REGR-PANGU-TRAIN-001-LCM` 与 `REGR-PANGU-TRAIN-001-BRIDGE`。

---

### 2.2 Hyper FSDP 双视图零拷贝预取与延迟归约屏障

#### 解决什么问题

对于 505B 级别的稀疏 MoE 大模型，传统 3D 并行往往依赖深度流水线并行（`PP > 1`）切分静态参数与优化器状态。在理想等长非交错流水模型下，$p$ 个流水段、$m$ 个微批的气泡占比高达 $(p - 1)/(m + p - 1)$；而在真实长上下文（如 512K）与异构打包文档场景下，不同层的 MoE 专家负载波动与首尾段损失计算差异还会进一步放大跨段互等气泡与激活驻留峰值。若简单撤掉流水线（`PP = 1`）改用朴素单网格 FSDP，又会撞上三处瓶颈：一是稠密层（受 `CP` 影响）与路由专家层（受 `EP` 影响）对同一批世界 rank 的并行划分完全正交，复用同一分片网格会导致梯度在错误的专家副本间归约（`LL-PANGU-TRAIN-002`）；二是传统 FSDP 为合并通信而将多参数拷入/拷出展平缓冲（Flat Buffer），产生沉重的显存带宽搬运；三是反向 `ReduceScatter` 若每层同步等待会暴露通信，若异步排队却缺乏队满流控与步尾排空屏障，则会导致优化器用未完成归约的残缺梯度提前更新参数。

#### 核心原理

[Hyper Parallel 版本 FSDP（HSDP）](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/parallel/Hyper%20Parallel%E7%89%88%E6%9C%ACFSDP%E7%89%B9%E6%80%A7%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L19) 在 `PP = 1` 下将流水线跨卡等待转化为可提前预取、零展平拷贝且深度可控的分片集合通信：

1. **Dense 与 Expert 正交双二维设备网格**：[`process_group_collection.py · _init_rank_generators`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/process_group_collection.py#L233) 为稠密参数（固定 `EP = 1`）与专家参数（固定 `CP = 1`）构建两套独立视图，满足世界大小恒等式：

   $$
   W = \text{TP} \cdot \text{PP} \cdot \text{CP} \cdot \text{DP} = \text{TP} \cdot \text{PP} \cdot \text{EP} \cdot \text{EDP}
   $$

   两套 HSDP 网格均按 **`(Replicate, Shard)`（先复制域、后分片域）** 构造二维 `DeviceMesh`（[`fully_sharded_data_parallel.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/data_parallel/fully_sharded_data_parallel.py#L286)），要求稠密分片数 $S_d \mid (\text{DP} \cdot \text{CP})$，专家分片数 $S_e \mid \text{EDP}$。以 1024 卡 4K 基准（`TP=PP=CP=1, EP=64, S_d=16, S_e=2`）核算：
   - **Dense 视图**：$\text{DP}\cdot\text{CP} = 1024$ 被划分为 **$64$ 个副本组 × 每组 $16$ 路分片**（全域共 $64$ 个 Dense RS 组）；
   - **Expert 视图**：$1024 / 64 = 16$ 个 EP 域（每卡承载 $384 / 64 = 6$ 个本地路由专家），每个 EP 域内的 $\text{EDP} = 16$ 个同专家 rank 被划分为 **$8$ 个副本组 × 每组 $2$ 路分片**（全域共 $512$ 个 Expert RS 组）。
   - **常驻显存主项**：设 Dense 状态与经 EP 切分后的单域专家状态分别为 $M_d, M_e$，均匀分片下每卡常驻参数/优化器主项降至 $M_d / S_d + M_e / S_e$（另加激活、预取窗口、未排空梯度桶与框架缓冲）。若启用 `--init-model-with-meta-device`，[`materialize_meta_module`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/pangu_module.py#L56) 按「分片后物化存储 -> 初始化参数与 buffer（如缩放正态分布方差 $\sigma^2/(2L)$） -> 参数变换 -> 释放缓存」严格顺序执行，严禁在初始化完成前读取统计量。

2. **逐参零拷贝异步预取（`comm_fusion=false`）**：在 [`hsdp_state.py · unshard`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/hyper_parallel/core/fully_shard/hsdp_state.py#L122) 的非融合路径下，系统直接按单个原始参数（支持不规则尾片的 [`RaggedShard`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/collectives.py#L41) 补齐裁剪）发起异步 `all_gather_into_tensor` 与 `reduce_scatter`，彻底省去构造展平大缓冲区的拷入与拷出开销（主源报告 pp.10–11 实测整网吞吐 **`+5%`**）。模型包装层将共享参数、Router 与 Experts 分离包装，[`PanguModule._fsdp_prefetch_plan`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/pangu_module.py#L485) 沿实际执行拓扑向前预取后续 `4` 个模块、反向逆序预取前序 `4` 个模块，并在消费者读取前严格执行 `wait()` 栅栏。

3. **可配深度 FIFO 反向归约流水与步尾排空屏障**：[反向 RS 流水设计](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/communication/fsdp2%E5%8F%8D%E5%90%91reduce_scatter%E6%B5%81%E6%B0%B4%E6%B7%B1%E5%BA%A6%E5%8F%AF%E9%85%8D%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L89) 在 [`state.py · post_backward`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/hyper_parallel/platform/torch/fully_shard/state.py#L237) 中使用独立通信流（`enable_rs_comm_stream=true`）与专用隔离组 `hsdp_shard_rs` / `hsdp_ep_shard_rs`，按模块归约组维护容量为 $d = \text{reduce\_scatter\_wait\_depth}$（4K 配置取 `3`）的 FIFO 队列：
   - 队列未满时仅异步入队当前层的 `ReduceScatter`；
   - 队列满时严格按 **`等待最老 RS 完成 -> 发射当前层 RS -> 为刚完成 RS 的最老分片发射跨副本 AllReduce`** 三拍推进；
   - 反向传播抵达根节点时，[`_root_backward_hook`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/hyper_parallel/platform/torch/fully_shard/scheduler.py#L179) 强制排空队列中全部剩余 `RS` 与跨副本 `AllReduce`，确保每个参数在 FP32 `main_grad` 上有且仅有一次梯度写入后再交由优化器更新。作为报道/案例背景，公开技术报道给出在 505B `512K` 纯语言微调作业中，以 Hyper FSDP 替代深流水线使硬件占用从约 `14,000 dies` 降至 `9,000 dies`（减少 `35.7%`），集群总吞吐达 `2.2x`（`+120%`）。

```mermaid
flowchart LR
    subgraph MESH["1024 Ranks EP64 正交双二维 HSDP 网格"]
        DM["Dense 视图 (EP=1): 64 副本 x 16 分片"]
        EM["Expert 视图 (CP=1): 16 EP域 x (8 副本 x 2 分片)"]
    end
    DM --> AG["逐参零拷贝异步 AllGather (前/反向各预取4层, 消费前 wait)"]
    EM --> AG
    AG --> BWD["反向梯度产出进入容量 d=3 的独立流 FIFO 队列"]
    BWD --> QFULL["队满三拍调度: 等最老RS -> 发当前RS -> 发最老分片副本AllReduce"]
    QFULL --> DRAIN["根钩子 _root_backward_hook 排空尾部全部RS与AR后写入FP32 main_grad"]
```

#### 适用场景与边界条件

- **适用条件**：长上下文或大规模 MoE 模型的 `PP = 1` 训练，跨节点/超节点带宽足以支撑 `4/4` 预取窗口重叠，且 HBM 可容纳深度 $d$ 积压的未排空梯度缓冲。
- **参数校验红线**：[`_valid_args_fsdp2`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/arguments/arguments.py#L4044) 对 ZeRO-3 强制要求 `PP = 1`（仅 Hyper ZeRO-1 允许特定 `PP > 1` 例外），拒绝 Megatron-Core `DistributedOptimizer`、`FP16` 与 `overlap_1f1b`；Matmul 权重梯度累加融合仅允许在 Hyper ZeRO-1 且同时开启 `fsdp2_apply_grad_on_fp32_main_grad` 与 `fsdp2_reduce_dtype=fp32` 时使用，不可用于 ZeRO-3；含 `RaggedShard` 的不均匀分片不可开启 `comm_fusion=true`。

#### 在框架与系统中的使用方式

在加速 YAML（如 [`model_moe_505B_A18B_seq_4K_device_C_accelerate.yaml`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/config/llm/moe_505B_A18B/model_moe_505B_A18B_seq_4K_device_C_accelerate.yaml#L57)）中配置 Hyper ZeRO-3：`sharding_size: 16`、专家分片 `2`、`num_to_forward_prefetch: 4`、`num_to_backward_prefetch: 4`、`comm_fusion: false`、`reduce_scatter_wait_depth: 3`、`enable_rs_comm_stream: true` 以及双 FP32 梯度累加/归约。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-02-HYPER-FSDP-HYBRID-PREFETCH`（将 `FSIR` 从 `pp=2, fsdp2, dp_shard=512` 变换为 `pp=1, hsdp, dp_shard=16, mesh=explicit, expert_shard=2, expert_replicate=8`）、教训 `LL-PANGU-TRAIN-002`、护栏 `guard_pangu_train_hsdp_dual_mesh_and_drain` / `guard_pangu_train_hsdp_1024_ep64_profile` 以及回归证据 `REGR-PANGU-TRAIN-002-MESH` 与 `REGR-PANGU-TRAIN-002-FIFO`。

---

### 2.3 长序列混合上下文并行与文档级 KV-CP 双路径均衡

#### 解决什么问题

当训练序列推至 32K–512K 时，单卡既装不下整条序列的激活，单路 Ulysses（以注意力头换序列长度）又受限于总头数或 MLA 的 MQA 潜空间约束（`heads % (TP * U) == 0`，MLA MQA 强制 $U = 1$）。引入收集可见历史键值的 `KV-CP`（$\text{CP} = U \cdot K$）虽突破了头数上限，却在 Packed 多文档因果注意力下暴露出两个严重隐患：第一，按等长位置切分后，文档靠后分片需要看见的因果前缀远长于靠前分片，导致末 rank 计算耗时比首 rank 高出数倍；第二，若无视 Packed 文档边界盲目跨文档做首尾块配对或搬移 Query，不仅会造成跨文档注意力泄漏，而且由于同一行 KV 可能同时服务多个目标 rank 的 Query，反向传播若只做简单逆置换而不把重复读取的 KV 梯度逐位置累加，将静默丢失梯度（`LL-PANGU-TRAIN-005`）。

#### 核心原理

[序列并行统一入口 `cp_manager.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/context_parallel/cp_manager.py#L84) 先将总上下文并行度分解为 $\text{CP} = U \cdot K$（满足 $L \bmod \text{CP} = 0$，改变 `CP` 后须同步重算 `DP`、梯度累积步与专家分组）：Ulysses 层通过 `AllToAll` 将张量从 $[L/(UK), H/\text{TP}, d]$ 转为 $[L/K, H/(\text{TP}\cdot U), d]$；[`kv_allgather_context_parallel.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/context_parallel/kv_allgather_context_parallel.py#L20) 则根据 Packed 累计结束点（`reset_ids` 展开去除 `-1`、加行偏移并补行终点，例如行长 6 的三行末点 `{3}`、`{1,4}`、空集展开为 `[3, 6, 7, 10, 12, 18]`）用 `AllGather` 裁剪或默认 `AllToAllv` 仅拉取文档内可见 KV 交集（滑窗层 SWA 另走邻接 P2P 或窗口裁剪）。针对因果三角形不均衡，系统提供两条**互斥**的文档内 Q 负载均衡路线：

1. **路径 A：文档内头尾半块对称交换（`--use-balance-kv`）**
   - **门控与配对规则**：[`packed_seq_params_batch_collator.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/packed_seq_params_batch_collator.py#L357) 要求文档按长度非降排列（可由 `cp_load_balance_repack` 的 `short_to_long` 在构造右移标签前按 EOD 稳定排序）、至少一条文档达到 `min_subseq_len_for_swap` 且每片 Q 长度为偶数。在每条文档内部，仅找出**完全落入该单一文档内**的连续分片区间 $[\text{first}, \text{last}]$，令对称配对节点为：

     $$
     \operatorname{peer}(r) = \text{first} + \text{last} - r
     $$

     跨文档边界的碎块与奇数区间的中点分片不配对。配对双方仅交换各自的后半段 Q，拉取覆盖自身前半与对端后半的可见 KV，分两次调用注意力内核后拼接并逆置换输出；未配对 rank 以 `0-split` 照常参与两次集合通信以防死锁。
   - **精确因果对复算**：从文档内零基位置 $p$ 起连续处理 $q$ 个因果 Query 的有效键值交互对数为：

     $$
     A(q, p) = \frac{q(2p + q + 1)}{2}
     $$

     对单条长度 $512$ 的文档、$K = 4$（每片 $128$ 个位置），原始四片的因果对数依次为 $A(128, 0) = 8{,}256$、$A(128, 128) = 24{,}640$、$A(128, 256) = 41{,}024$、$A(128, 384) = 57{,}408$（尾首比达 `6.95x`）。令 `(0, 3)` 与 `(1, 2)` 各自交换后 `64` 个 Q 后：Rank 0 计算 $A(64, 0) + A(64, 448) = 2{,}080 + 30{,}752 = 32{,}832$，Rank 3 计算 $A(64, 384) + A(64, 64) = 26{,}656 + 6{,}176 = 32{,}832$，Rank 1 与 Rank 2 同样精确收敛至 **`32,832`**，总工作量守恒为 $131{,}328$。

2. **路径 B：基于分段耗时模型的 Token 级可变 Q 切分（`--use-token-kvcp-balance`）**
   - 面向任意打包分布下的稠密 FlashAttention，[`token_kvcp_balance.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/context_parallel/token_kvcp_balance.py#L28) 按对齐粒度 $a = 512$ 为每段 Query 长度 $q$ 与可见 KV 长度 $v = p + q$ 建立分段经验耗时模型（单位：预测 ms）：

     $$
     T(q, v) = A(q, v - q)\cdot\left[5.626696\times 10^{-8} - 1.194181\times 10^{-8}\cdot\mathbb{I}(q \ge 11a) + 2.760699\times 10^{-8}\cdot\left(\frac{q}{v}\right)^2\right]
     $$

     注意在 $q = 11a = 5632$ 处存在阶跃下跳（例如 $q = v = 5631 \to 5632$ 时预测耗时从 `1.3300 ms` 降至 `1.1410 ms`），规划器必须在跳变点两侧**分段二分搜索**！外层以原始末片耗时为上界最多二分 10 次（相对区间 `< 1%` 提前收敛），各 rank 贪心截取不超过预算的最长对齐 Q 段（无解时返回 `None` 安全回退原切分）。在 `32K` 单文档、$K = 4, a = 512$ 下，求得最优 Q 切点为 `[0, 14336, 22528, 28672, 32768]`，四片预测耗时均衡至 `7.3923 / 7.2443 / 7.1713 / 7.1344 ms`（较原始等长末片的 `10.8166 ms` 削峰 `31.6%`）。通信规划器据此生成 Q 的唯一双射路由与 KV 的可重叠覆盖矩阵，**反向交换收发 split 后将多处复用的 KV 梯度按原存储位置精确相加**。

```mermaid
flowchart TD
    INP["长序列 Packed 样本 (L mod CP == 0, CP = U * K, 展开累计末点 actual_seq_len)"] --> ULY["Ulysses 层 AllToAll (头换序列: H 整除 TP*U, MLA MQA 时 U=1)"]
    ULY --> MODE{"选择 KV-CP 因果均衡路径"}
    MODE -->|"路径 A: --use-balance-kv"| PA["单文档内完整块对称配对 peer(r)=first+last-r 交换后半Q (未配对Rank发0-split)"]
    MODE -->|"路径 B: --use-token-kvcp-balance"| PB["按 T(q,v) 在 q=11a 两侧分段二分求可变Q切点 (32K四片削峰31.6%, 无解回退)"]
    PA --> ATT["拉取文档内可见 KV 交集执行注意力并逆置换还原 Q 输出顺序"]
    PB --> ATT
    ATT --> BWD["反向传播: Q梯度一一逆路由, 多目标共享的重复 KV 梯度按源存储段累加"]
```

#### 适用场景与边界条件

- **注意力 Sink 与重算兼容边界**：当把 4K 配置（默认含 128 个 `Param Sink`，需对真实块与 Sink 块按 $M = \max(m_1, m_2), a_i = Z_i \exp(m_i - M)$ 做 FP32 重标定合并，或使用每头单标量分母加 $\exp(s)$ 的 `OSS Sink`）扩展到 `KV-CP > 1` 时，`Param Sink` 融合路径与 `KV-CP > 1` 互斥，`OSS Sink` 要求开启 `mask_compress`，且 `KV-CP > 1` 禁止与当前 Core Attention 局部重算同开。
- **双路径互斥与 MTP 跨片前缀**：`--use-balance-kv` 与 `--use-token-kvcp-balance` 不可同开；DSA 稀疏注意力与显式 `IndexCache` 拒绝这两种均衡（见 4.5 节）。启用 MTP 多头预测时，第 $h$ 个副头（从 0 计）须向下一 CP 分片借取长度为 $h+1$ 的主头前缀补齐右边界（教师交换不走 autograd，末 rank 屏蔽缺失尾部后分别归约分子与有效计数）。此外，`flops.py · _billing_segments` 在 `MBS > 1` 多行输入下直接对展平偏移差分会把首行尾部 pad 计入次行首段（`MBS = 1` 无此跨行问题），核账时应逐行对照 `batch_collator` 复核。

#### 在框架与系统中的使用方式

通过 `--ulysses-cp-size U_CP --kv-cp-size K_CP --kv-cp-comm-mode alltoall`（或 `allgather`）开启混合 CP，按注意力类型二选一附加 `--use-balance-kv` 或 `--use-token-kvcp-balance`，配合 `rank_local_load_monitor` 采集原始前向的 CP 实际负载分布。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-13-LONG-CONTEXT-KVCP-Q-BALANCE`（`parallel.cp: 1 -> 4, parallel.cp_algo: kvallgather`）、教训 `LL-PANGU-TRAIN-005`、护栏 `guard_pangu_train_kvcp_document_scoped_splits` / `guard_pangu_train_kvcp_group_factorization` / `guard_pangu_train_kvcp_q_permutation_kv_accumulation` / `guard_pangu_train_kvcp_sink_and_future_boundaries` 以及回归集 `REGR-PANGU-TRAIN-005-PAIR` 与 `REGR-PANGU-TRAIN-005-TOKEN`。

---

### 2.4 文本打包 LPT 映射、FastViT 逆排列重排与全局损失对账

#### 解决什么问题

即便单卡序列总长固定为 $L$，Packed 样本内部的子文档长度分布（例如一条满长文档对比十条短文档）以及多模态样本的图像分辨率网格 `image_grid_thw` 也会导致不同 DP 副本的单步实际 FLOPs 相差数倍，在集合通信处造成严重的「木桶短板」同步等待。更隐蔽的工程陷阱在于（`LL-PANGU-TRAIN-006`）：离线均衡工具与运行时采样器对样本槽位的步长假设极易错位——文本重排表默认按 DP 交错步长发牌，一旦训练改为连续微批 `MBS > 1` 就会反而加剧偏斜；FastViT 运行时采样器首轮还要施加一次随机置换 $\pi$，若直接顺序写回均衡结果会被二次打乱；此外，数据重排改变各 rank 每微批的有效监督 token 数后，若沿用「各 rank 先求微批局部均值再跨卡平均」的旧习惯，将直接篡改每个 token 的损失梯度权重！

#### 核心原理

系统沿「离线文本索引映射、离线 FastViT 物理重排、在线动态重装与全局分母对账」构建完整的数据均衡与不变量校验链：

1. **文本离线等容量 LPT 索引表（[`tools/dp_data_balanced_rearrange/`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/tools/dp_data_balanced_rearrange/generate_index_map.py#L12)）**
   - 对长度为 $L$ 的打包样本（由 C++ 缺额混合器按 $w_i \max(j, 1) - n_i$ 选源，或由 Omni V2 有界前瞻窗口 $W$ 最佳适配拼接并过滤 `< 1024 tokens` 碎包写入 Training/DCD Lance），提取所有 EOD 的**零基下标**构成边界向量 $[0, e_1, e_2, \dots, L]$，取相邻差 $\ell_m$ 定义注意力平方代价 $\text{cost} = \sum_m \ell_m^2$（例如 EOD 零基下标为 `2, 5` 且 $L = 8$ 时，三段长为 $2, 3, 3$，代价为 $4 + 9 + 9 = 22$，复算时切勿给下标加 1）。
   - 在每个完整 `GBS`（必须整除 `DP`，每桶容量 $B = \text{GBS}/\text{DP}$）内按代价降序执行等容量最长时间优先（LPT）最小堆分配，按 DP 交错步长写出双射索引表 `map[base + j * DP + r] = base + bucket[r][j]`（收益非负时采纳，多进程生成的 `.pth` 经无交叉校验合并）。
   - **MBS 步长匹配铁律**：[`MegatronPretrainingSamplerRearrange`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/data_samplers.py#L200) 在 `drop_last` 前校验从 `consumed` 到 `total` 的每一个键（故离线总样本数须预先对齐整批或补齐尾部键），且每次为每个 rank 切取**连续 `MBS` 条**。仅当 `MBS = 1` 时运行时取样才与离线交错步长一致！例如 8 条样本成本为 `[100, 10, 90, 9, 80, 8, 70, 7]`、`DP = 2`，重排序列为 `[0, 2, 6, 4, 1, 3, 7, 5]`：`MBS = 1` 时两卡总成本均为理想的 **`187`**；若改为 `MBS = 2`，连续切片会使两卡负载恶化为 **`209` 与 `165`**。

2. **FastViT 离线首轮逆排列数据集（[`fastvit_offline_rearrange.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/tools/fastvit_dp_balanced_rearrange/fastvit_offline_rearrange.py#L175)）**
   - 校验 $\text{GBS} \bmod (\text{MBS}\cdot\text{DP}) = 0$（LEGO 模式取 `visual_mbs`），计算编码器桶数为父域大小（常规 $\text{TP}\cdot\text{CP}$，LEGO 再乘 $\text{PP}$）除以 `visual_ulysses_cp_size`。对样本内所有图像的网格体积 $w = T \cdot H \cdot W$ 降序贪心分桶，最小化 $0.5\operatorname{CV}(\sum w) + 0.5\operatorname{CV}(\sum w^2)$；单样本成本取各桶 $C \cdot \#\text{unique}(H, W) + A \cdot \#\text{grids}$ 的最大值（$C$ 为 CNN 层数和，有效注意力调用数 $A$ 随 `full/uniform` 或 `full/block` 重算翻倍或累加）。
   - 在每个完整 `GBS` 内按成本升序执行奇偶反向蛇形（Snake）分配，按常规模式（`微批 -> rank -> 批内偏移`）或 LEGO 异构模式（`微批 -> 批内偏移 -> rank`）展平得到目标引用序列 $b_j$。由于运行时 `OfflineMultipleEpochSampler` 在第 0 轮会按 `seed + 0` 生成随机排列 $\pi$ 取第 $\pi(j)$ 槽位，离线写回器执行**逆置换定点落槽**：

     $$
     \text{out}[\pi(j)] = b_j
     $$

     使运行时经 $\pi$ 抽样后恰好读回均衡序列 $b_j$（不足整批的尾部保持原位，同步产出新 `.bin/.idx/.pkl/_offset.json` 与双缓存，仅对所测首个 epoch 生效，禁止叠加二次均衡）。系统另支持基于 `--balance-strategy` 的在线 raw 样本 `AllToAll` 重装（文本代价 $\sum(\ell^2 + 16384\ell)$，耦合组宽 $\text{EP}/\gcd(\text{CP}, \text{EP})$，拒绝抬高 $\sum_j \max_r \text{work}[r, j]$ 的调整）以及纯语言 FSDP2 ZeRO-3 下的 `--data-balance-planner`（`hetero_dp` 缩放因子门槛 $k_{\min} = \operatorname{lcm}(\text{CP}, S_{\text{dense}}, \text{EP}, \text{EP}\cdot S_{\text{expert}})/\text{CP}$）。

3. **跨微批全局有效 Token 损失分母与分块交叉熵提前反向**：[`loss_normalization.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/training/loss_normalization.py#L44) 在切分 CP 前按 MTP 各预测头统计全步有效监督 mask 总数 $\sum_t m_{ht}$（重试替补坏样本已由 `mask_replacement_sample` 将 mask 置零），经 **DP 求和、TP 广播** 得到全局统一分母 $\max(1, \sum_t m_{ht})$，流水线与日志不再做微批二次平均。例如两个微批有效 token 数为 `2` 和 `4`、局部均值为 `4` 和 `1`，全局归一化给出精确加权均值 $(2\times 4 + 4\times 1)/(2+4) = \mathbf{2.0}$，而直接平均局部均值会误得 `2.5`。配合 `chunk_seq_num = 4` 的 [`chunked_ce_loss.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/loss/chunked_ce_loss.py#L351)，词表并行交叉熵将瞬态 logits 峰值压至 $\lceil S/C \rceil \cdot B \cdot V_{\text{local}}$，并在无 DPO、无 DSA 稠密预热及额外 KL/TV 损失时使用该全步分母对每块提前反传 FP32 hidden 梯度。

```mermaid
flowchart LR
    subgraph TXT["文本离线 LPT 重排 (MBS=1 交错步长)"]
        EOD["提取零基 EOD 算平方代价 sum(l^2)"] --> LPT["完整GBS内等容LPT最小堆写出双射 .pth"]
    end
    subgraph VIT["FastViT 离线首轮逆排列数据集"]
        GRD["网格分桶最小化CV并计 C*unique(H,W)+A*grids"] --> SNK["奇偶蛇形分配并按异构/常规顺序展平为 b_j"]
        SNK --> INV["按 seed+0 随机排列逆向落槽 out_pi_j = b_j"]
    end
    LPT --> RUN["运行时采样器精确还原每Rank均衡工作量"]
    INV --> RUN
    RUN --> NORM["切CP前按MTP头汇总有效mask -> DP求和TP广播全局分母 + 分块CE提前反向"]
```

#### 适用场景与边界条件

- **适用条件**：Packed 文档长度方差大或含多分辨率图像/视频的预训练与多模态训练；文本重排要求分片等长、完整批整除、`MBS = 1` 且同时开启 `--data-rearrange-map` 与 `--sync-loss-at-last-micro-batch`；FastViT 重排要求训练端 `seed`、`GBS`、`DP`、视觉 `MBS`、`simple_blend` 与异构开关同离线制作完全一致，且仅认证首个 epoch。
- **特殊训练目标的计数例外**：多模态偏好训练（Omni DPO，按奇偶配对计算 $-\log\sigma(\beta(\Delta_\pi - \Delta_{\text{ref}}))$，要求 `mask_compress, MBS=1, CP=1`）与图文生成（Flow Matching `T2iTrainer`，按潜在 patch 数 $N$ 计算时间偏移 $\mu = 0.5 + 0.65(N-128)/1920, t = \sigma(z+\mu)$，编辑参考图时间标为 $-\infty$ 不计 MSE，且 `PanguGenDataset` 需独立校验预取 worker 随机状态游标）各自拥有专属有效对/通道归一化逻辑，重排时严禁拆散偏好配对或混用普通文本计数。

#### 在框架与系统中的使用方式

文本侧运行 `generate_index_map.py` 与 `gather_index_map.py` 产出索引表后传入 `--data-rearrange-map MAP_PATH --sync-loss-at-last-micro-batch`；多模态侧运行 `fastvit_offline_rearrange.py`（多节点由 Rank 0 协调并在全部写完后发布 `.ready`）并将训练数据路径指向新目录；变长异构场景开启 `--enable-loss-global-normalization` 与 `chunk_seq_num: 4`。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-14-DP-PACKED-LPT-FASTVIT-REORDER`（将文本 4K 配置修正为 `sched.micro_tokens: 8192 -> 4096` 即 `MBS: 2 -> 1`）、教训 `LL-PANGU-TRAIN-006`、5 项护栏 `guard_pangu_train_dp_*` / `guard_pangu_train_fastvit_first_epoch_inverse_map` / `guard_pangu_train_raw_repack_capacity_and_critical_work` 以及回归集 `REGR-PANGU-TRAIN-006-TEXT` 与 `REGR-PANGU-TRAIN-006-FASTVIT`。

---

## 3. 微缩放低精度训练配方、双轴通信与无偏路由融合

### 3.1 MXFP8 三坐标精度治理、上取幂块尺度与误差采样账本

#### 解决什么问题

在大跨度预训练（数千亿至万亿 tokens）中，若对整网一刀切套用粗粒度张量级 FP8 量化，Embedding、LM Head、注意力核心、归一化层与路由打分极易放大离群值噪声引发梯度尖峰或路由坍缩；即便缩小到微缩放 32 元素块格式（MXFP8），若共享指数尺度采用向下取整（Floor），块内最大绝对值除以尺度后仍会越过 `E4M3FN` 的最大可表示上界 `448` 而发生大面积饱和截断；此外，在 FSDP 与异步 DDP 并存的分布式环境中，若监控工具将第 $T$ 步新更新后的权重与第 $T$ 步前向消费的旧激活错配归入同一步，或对各 rank 的局部误差率做简单算术平均，就会产生虚假的精度告警（`LL-PANGU-TRAIN-003`）。

#### 核心原理

`openPangu-training-system` 在昇腾 950（设备名校验含 `Ascend910_95` 或 `Ascend950`）上用「**层 × 模块 × 操作数**」三维坐标精确定界 MXFP8 作用域，并配套无饱和上取幂尺度与全域等权误差账本：

1. **三坐标细粒度白名单控制**：
   - **层坐标（Layer）**：`--bf16-layers-list` 按 **1-indexed**（上限 $\lfloor \text{num\_layers}/\text{PP} \rfloor$）豁免指定敏感层保持 BF16（注意监测日志内部按 `layer_number - 1` 零基编号，排查时不可直接把日志下标填回配置）。
   - **模块坐标（Module）**：[`LayerQuantPolicy`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/layer_policy.py#L37) 与 [`QuantMeta.initialize_metadata`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/metadata.py#L49) 仅对声明 `policy_governed` 的模块叠加白名单 `--module-names-in-fp8`（默认 `dense,shared_expert,routed_expert,linear_qkv,linear_proj`，4K 配置另含 `prev_proj` 并开启融合 `quant_swiglu`；传空串报错，传 `all` 解除模块筛选）。Embedding、LM Head、FlashAttention、RMSNorm 主体与 Router 打分全部保留高精。
   - **操作数坐标（Operand）**：[`MXFP8Scaling`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/recipe/recipe.py#L36) 前向与反向矩阵乘的输入激活、权重及上游梯度统一采用 **`E4M3FN`** 元素格式（无需切换 `E5M2`），每连续 `32` 个元素共享 1 个 8-bit 纯二次幂指数尺度 **`E8M0`**。

2. **`scale_alg=1` 上取幂无饱和块尺度推导**：设 32 元素块内有限非零最大绝对值为 $m = \max_{i} |x_i|$，`E4M3FN` 最大有限正数为 $448$。当前 [`quantizer.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/recipe/quantizer.py#L74) 在单轴、双轴与分组量化分支统一向底层算子传入 **`scale_alg = 1`**（覆盖早期设计稿中的 `0`），选取覆盖动态范围的**最小上取整二次幂尺度**：

   $$
   s = 2^{\lceil \log_2(m / 448) \rceil}, \qquad \hat{x}_i = \operatorname{round}_{\text{E4M3FN}}(x_i / s) \cdot s
   $$

   **数值对比**：当块内峰值 $m = 1000$ 时，$1000 / 448 \approx 2.232$。若误用向下取幂得 $s_{\text{floor}} = 2^{\lfloor 1.158 \rfloor} = 2$，缩放值 $1000 / 2 = 500 > 448$ 触发硬饱和截断；采用上取幂则得 $s_{\text{ceil}} = 2^{\lceil 1.158 \rceil} = 4$，缩放值 $1000 / 4 = 250 \le 448$ 完整落入线性可表示区间。凭借该配方，`15B/A2B` 模型在 30,000 步（约 `1T tokens`）训练中全程无尖峰，与 BF16 基线的 Loss 相对偏差 **`< 0.16%`**。

3. **步归属对齐的采样监测账本**：[`low_precision_monitor.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/monitor/low_precision_monitor.py#L56) 按 `（模块全名, 前/反向阶段, 左/右操作数, 量化方向, 绝对步号）` 分桶统计总元素数 $N$、有限非零原值量化后下溢为零的个数 $U$，并对原值与同方向反量化值均有限的 $V$ 对元素用 FP32 累加误差平方和 $E = \sum (x - \hat{x})^2$ 与能量和 $S = \sum x^2$。[`tools/low_precision_monitor/reduce.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/tools/low_precision_monitor/reduce.py#L414) 先在对应 decoder / expert 并行域**汇总原始计数与平方和，最后才做除法**（消除负载不均下小 rank 与大 rank 等权平均偏差）：

   $$
   \text{UnderflowRate} = \frac{\sum_r U_r}{\sum_r N_r}, \qquad \text{MSE} = \frac{\sum_r E_r}{\sum_r V_r}, \qquad \text{NRMSE} = \sqrt{\frac{\sum_r E_r}{\sum_r S_r}}
   $$

   同时，[`LowPrecisionMonitorCallback`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/training/callback/common_plugin/low_precision_monitor_callback.py#L56) 严格对齐参数刷新时钟：同步 DDP 与 FSDP 在第 $T-1$ 步优化器更新末尾采集到的量化权重实际归属第 $T$ 步前向，重叠 DDP 则在第 $T$ 步前向桶刷新时归属第 $T$ 步，断点续训首步因缺少前置更新计数自动跳过。

```mermaid
flowchart TD
    CFG["MXFP8 配置入口 (--bf16 --fp8 --fp8-recipe mxfp8, 校验 Ascend950/910_95)"] --> POL["三坐标过滤: 1-indexed豁免层 x policy_governed白名单模块 x 左右操作数"]
    POL --> QNT["E4M3FN + 32元素块 E8M0 上取幂尺度 (scale_alg=1: s = 2^ceil(log2(m/448)))"]
    QNT --> GEMM["昇腾 950 Block MX 矩阵乘 (LM Head/FA/RMSNorm/Router 保持高精)"]
    QNT --> MON["LowPrecisionMonitorCallback (按 T-1 更新归属 T 步对齐权重与激活样本)"]
    MON --> RED["离线域级原始和归约 reduce.py: 先求和 U,N,V,E,S 再算下溢率、MSE 与 NRMSE"]
```

#### 适用场景与边界条件

- **适用条件**：具备原生 Block MX 硬件单元的昇腾 950 训练集群（当前 `get_quant_context` 仅实装 `mxfp8`，解析器中的 `delayed/tensorwise/blockwise` 不可误作可用分支）。
- **性能测速与监控互斥边界**：开启 `--enable-low-precision-monitor` 会执行反量化误差统计并写出监控文件（万卡高频输出有 I/O 压力），必须与端到端吞吐 / MFU 基准测试分开运行，且不可与 MegaMoE 同时开启。新增自定义线性层时须核查其模块命名是否命中 `LayerQuantPolicy` 及是否标注 `policy_governed`。

#### 在框架与系统中的使用方式

命令行传入 `--bf16 --fp8 --fp8-recipe mxfp8 --module-names-in-fp8 dense,shared_expert,routed_expert,linear_qkv,linear_proj,prev_proj --quant-swiglu fused --use-group-quant-dual-axis`，精度排查期按需附加 `--bf16-layers-list` 与 `--enable-low-precision-monitor --low-precision-monitor-start-iteration START_ITER --low-precision-monitor-interval INTERVAL`。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-03-MXFP8-SCALE-POLICY-MONITOR`（`options.quant_recipe = "mxfp8"`）、教训 `LL-PANGU-TRAIN-003`、护栏 `guard_pangu_train_mxfp8_scope_and_scale` / `guard_pangu_train_mxfp8_monitor_weight_step` 以及回归集 `REGR-PANGU-TRAIN-003-POLICY` 与 `REGR-PANGU-TRAIN-003-MONITOR`。

---

### 3.2 低精权重常驻、双轴尺度方向匹配与 FSDP 按需收集

#### 解决什么问题

MXFP8 的块缩放轴必须严格平行于矩阵乘的内积收缩维（K 轴）。然而训练一步内的三次矩阵乘——前向输出 $Y$、反向输入梯度 $dX$ 与反向权重梯度 $dW$——会分别沿操作数的**不同维度**收缩！若每跑一个微批都从 FP32 主权重重新量化生成两个方向的权重，重复量化开销会吞噬低精收益；反之，在 FSDP 分片通信（`--fp8-param-gather`）下，若盲目每次都收集单方向权重，一旦遇到激活重算（Recompute）在反向期间重放前向，或遇到分组专家 GMM 与稠密层相反的存储布局，就会因方向缺失而报错，甚至把数据与错误方向的 `E8M0` 尺度静默配对导致数值崩坏；而若不分青红皂白每次都收集双轴两套数据加尺度，其传输字节数（`2.0625 MN`）甚至比直接传 BF16（`2 MN`）还要多出 `3.125%`（`LL-PANGU-TRAIN-004`）！

#### 核心原理

[报告第 9–10 页](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=9) 与 [`fsdp_adapter.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/fsdp_adapter.py#L91) 联合设计了「步级原位常驻 + 稠密/分组方向翻转识别 + 四态 FSDP 按需收集 + TP-SP 异步双轴重叠」机制：

1. **稠密与分组专家的收缩轴方向与字节账本**：记 `r` 为沿最后一维的 `1x32` 行块量化，记 `c` 为沿倒数第二维的 `32x1` 列块量化（[`quantizer.py · get_storage_shapes`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/recipe/quantizer.py#L62) 对 $[M, N]$ 矩阵的尺度物理形状分别为 $[M, \lceil N/64 \rceil, 2]$ 与 $[\lceil M/64 \rceil, N, 2]$）。
   - **稠密线性层**（权重形状 $[\text{out}, \text{in}]$）：

     $$
     Y = X_r W_r^{\mathsf{T}}, \qquad dX = dY_r W_c, \qquad dW = dY_c^{\mathsf{T}} X_c
     $$

     权重前向消费方向 $F = r$，纯反向 `dX` 消费方向 $B = c$。
   - **分组专家 GMM**（[`gmm_function.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/functions/gmm_function.py#L34)，权重形状 $[E, \text{in}, \text{out}]$）：由于最后两维相对稠密层转置，**权重前向消费方向翻转为 $F = c$，纯反向消费方向翻转为 $B = r$**！
   - **单向与双轴有效字节数**：在维度对齐时，单方向（`1 B` 数据 + 每 32 元素 `1 B` 尺度）每元素占 $1 + 1/32 = \mathbf{1.03125\text{ B/elem}}$（较 BF16 `2 B/elem` 省 **`48.4375%`** 流量）；双轴两套合计占 $2 \times 1.03125 = \mathbf{2.0625\text{ B/elem}}$（较 BF16 多 `3.125%`）。FP32 主权重仅在每次优化器更新后调用 `quantize_and_update` 原位刷新一次（保持 Python 参数对象身份），在同一步的 8 个梯度累积微批间常驻复用；瞬态激活 $X$ 与 $dY$ 则通过单遍双轴算子（详见 [7.4 节双轴 Block MX 算子](04-openpangu-ascend-ops.md)）一次生成两向并在末个消费者完成后立即释放。

2. **FSDP 按需方向选择真值表与 64 行分片对齐门禁**：[`select_mxfp8_all_gather_inputs`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/fsdp_adapter.py#L91) 仅在参数确需跨前反向同时存活，或 [`recompute_api.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/recompute/recompute_api.py#L11) 判定反向会重放读取权重的前向（如 `full + uniform`、`full + block` 中 `layer_number <= recompute_num_layers`，或 MLP/MoE/MLA QKV 等 6 类权重重算开关开启；仅重算激活或 permute 不触发双轴）时才收集双轴 4 张量（固定顺序 `r, c`），其余场景严格只传单轴 2 张量（省近一半带宽）：

   **表 3-1：FSDP + MXFP8 权重 `AllGather` 方向与物理张量数决策真值表**

   | 当前集合通信时机与驻留策略 | 实际矩阵乘消费者 | 收集方向集合 | 物理通信张量数（`data + scale`） |
   | :--- | :--- | :---: | :---: |
   | **前向收集，算完立即重分片**（`reshard_after_forward=True`） | 仅前向输出 $Y$ | 仅 $F$（稠密 `r` / 专家 `c`） | **`2`**（`1.03125 B/elem`） |
   | **前向收集，完整权重留至反向**（`reshard_after_forward=False`） | 前向 $Y$ + 反向 $dX$ | 双轴 `(r, c)` | **`4`**（`2.0625 B/elem`） |
   | **反向重新收集，且无权重前向重放** | 仅反向输入梯度 $dX$ | 仅 $B$（稠密 `c` / 专家 `r`） | **`2`**（`1.03125 B/elem`） |
   | **反向重新收集，且含权重重算重放**（如前 40 层 block 重算） | 重算前向 $Y$ + 反向 $dX$ | 双轴 `(r, c)` | **`4`**（`2.0625 B/elem`） |

   为保证分片拼接后不切断 `32x2` 尺度打包边界，[`get_mxfp8_fsdp_shard_support`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/fsdp_adapter.py#L29) 强制要求 `dim 0` 切分下二维矩阵每片本地行数、或三维均匀专家每片 $E_{\text{local}} \times M$ **必须是 `64` 的整数倍**（例如 $192 \times 64$ 平分两片每片 $96$ 非 64 倍数被拒，分三片每片 $64$ 通过）。

3. **TP + SP 低精异步重叠与归约精度红线**：在张量加序列并行（[`linear_function.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/functions/linear_function.py#L39)）中，列并行前向 `AllGather` 收集 $X_r$ 后立即释放完整激活，反向在计算 $dX$ 并发送 `ReduceScatter` 的同时**异步 `AllGather` 本地 $X_c$（连同尺度一并等待）** 供随后计算 $dW$；行并行反向先收齐 $dY_r$，再将**异步收集 $dY_c$ 与使用 $dY_r$ 计算 $dX$ 完全重叠**（并支持低精 MC2 `AG+MM` / `MM+RS`）。注意在普通 DDP + 分布式优化器路径下，参数 `AllGather` 实际借用梯度缓冲暂存 BF16、收齐后才就地量化；且**一切带跨卡求和语义的梯度归约（`ReduceScatter` / `AllReduce`）严禁降为 FP8**。

```mermaid
flowchart TD
    UPD["优化器 FP32 主权重更新完成"] --> RES["原位刷新常驻双轴 MXFP8 权重 (保持对象身份, 跨8个微批复用)"]
    RES --> CHK{"FSDP AllGather 阶段与重算策略判定"}
    CHK -->|"前向且随后重分片"| F1["仅收集前向方向 F (稠密r / 专家c): 传 2 张量 (1.03125 B/elem)"]
    CHK -->|"纯反向且不重放权重前向"| B1["仅收集反向方向 B (稠密c / 专家r): 传 2 张量 (1.03125 B/elem)"]
    CHK -->|"不重分片 或 反向触发权重重算"| RC["按固定次序收集双轴 (r, c): 传 4 张量 (2.0625 B/elem)"]
    F1 --> SYNC["同时等待 data 与 E8M0 scale 完成并重建逻辑张量 (梯度RS/AR严格保持FP32)"]
    B1 --> SYNC
    RC --> SYNC
```

#### 适用场景与边界条件

- **适用条件**：昇腾 950 上的 MXFP8 + Hyper FSDP（或 TP+SP）大模型训练，分片满足 dim-0 本地行或 $E_{\text{local}} \times M$ 为 64 整数倍且三维专家分片均匀。
- **共享权重与提前释放红线**：当开启 MTP 层共享权重（`mtp_share_layer_weights=true`）时，混开 `fp8_param_gather=true` 可能破坏共享参数别名，须提前核验；前向量化表示与高精激活在残差、重算或自定义钩子仍持有引用时严禁提前释放。

#### 在框架与系统中的使用方式

在 `--fp8 --fp8-recipe mxfp8` 基础上开启 `--fp8-param-gather`（配合 Hyper FSDP 预取及 4K 配置的前 40 层 block 重算，`recompute_api` 自动为前 40 层反向切为 4 张量双轴收集、后 11 层保持 2 张量单轴收集）。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-04-MXFP8-RESIDENT-DIRECTIONAL-AG`（`comm.overlap_param_gather = true`）、教训 `LL-PANGU-TRAIN-004`、护栏 `guard_pangu_train_mxfp8_axes_and_recompute` / `guard_pangu_train_mxfp8_eligible_ag_data_scale_only` / `guard_pangu_train_mxfp8_wait_before_wgrad` 以及回归集 `REGR-PANGU-TRAIN-004-DIRECTIONS` 与 `REGR-PANGU-TRAIN-004-ALIGN`。

---

### 3.3 面向推理对齐的三类 QAT 解耦：路由专家 MXFP4、DSA KV 与 INTx

#### 解决什么问题

为了支撑超大规模 MoE 模型在推理侧部署 4-bit 路由专家权重、4-bit 稀疏注意力潜空间 KV Cache 或传统 INTx 量化权重，训练系统需要在后训练或续训阶段引入量化感知训练（QAT）。工程上最常见的错误是把「一个笼统的 QAT 标签」不加区分地套用到不同对象上：例如把路由专家权重的重标定公式套给压缩 KV 激活、在开启 MegaMoE 通算融合时强开路由专家 QAT 导致量化器被融合内核绕过（`LL-PANGU-TRAIN-003`），或误把基于 MXFP8 GMM 模拟 4-bit 误差的 QAT 当成原生 FP4 硬件矩阵乘去统计训练加速比。

#### 核心原理

`openPangu-training-system` 将三种 QAT 路线按**量化作用对象、前反向数值通路与断点恢复生命周期**彻底物理隔离：

1. **路线一：基于 MXFP8 基底的路由专家权重 MXFP4 QAT（`--moe-mxfp4-qat`）**
   - **精准作用范围**：保留整网 BF16 基底 + MXFP8 激活与稠密/共享专家计算策略不变，仅在标准 [`GroupGemmExperts`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/moe/experts.py#L418) 初始化时，将路由专家的上投影 `weight1`（含 gate）与下投影 `weight2` 替换为 [`MXFP4QATQuantizer`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/recipe/quantizer.py#L178)。
   - **两级重标定量化链**：首先沿末轴（`-1` 轴）每 32 个元素按 `rint` 舍入、`scale_alg = 0` 量化打包为 `E2M1x2`（MXFP4）；随后调用 `mx_to_block_mx_quant` 将该 4-bit 表示重标定转换回共享 **`E4M3FN` 数据加行列双轴尺度**。这样，前向输出 $Y$ 与反向输入梯度 $dX$ 精确携带了 MXFP4 权重量化截断误差，而底层硬件与反向权重梯度 $dW$ 仍复用高吞吐的昇腾 950 MXFP8 Grouped GEMM（因此不可将其宣称为原生 FP4 算力吞吐）。在[主源报告第 8 页](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=8)基于同一 MXFP8 预训练 Checkpoint 的续训对照中，相对纯 MXFP8 续训的 Loss 平均相对误差仅为 **`0.173%`**（范围 **`0.127%–0.215%`**）。

2. **路线二：DSA 压缩 KV 激活 MXFP4 伪量化（`--dsa-kv-quantizer mxfp4`）**
   - 仅作用于非空 DSA 层的**归一化后潜空间压缩 KV 激活**，且严格插在**进入 CP 上下文并行通信之前**；Query、Lightning Indexer、旋转位置分支（`k_pe`）与 SWA 滑窗层均不触碰。[`kv_cache_qat.py · _MXFP4FakeQuantSTE`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/kv_cache_qat.py#L10) 将压缩 KV 量化为 MXFP4 后立即反量化回输入 dtype（要求 `kv_lora_rank` 为 64 的倍数，例如 4K 配置的 `512` 对应每 token $16$ 个 32 元素块），反向按直通估计器（STE）原样回传梯度（注意训练期的 CP 通信与显存并未自动压缩为 4-bit）。

3. **路线三：独立 INTx 通用 QAT 工作流（`--quantization-config`）**
   - 由 [`prepare.py · prepare_qat_`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/qat/prepare.py#L274) 在 DP 包装与优化器构建**之前**按完整参数名精确替换目标层为 INTx QAT 模块（参见 [7.4 节 PyPTO 零缓存 LSQ+ QAT](04-openpangu-ascend-ops.md)），选中的权重避开 `QuantMeta` 叠加，并显式禁止 `--fp8-param-gather`。其恢复分两态：首次接入预训练权重用 `weights_only` 初始化 `scale/offset` 并重建优化器；中断续训用 `resume` 直接恢复已训练的量化步长参数，严禁二次初始化。

```mermaid
flowchart LR
    CKPT["预训练高精/MXFP8 Checkpoint"] --> SPLIT{"按推理部署目标严格分流三类 QAT"}
    SPLIT -->|"1. 路由专家权重 (--moe-mxfp4-qat)"| R1["GroupGemmExperts 替换 weight1/2 为 MXFP4QATQuantizer (E2M1x2 -> mx_to_block_mx_quant 双轴E4M3)"]
    SPLIT -->|"2. DSA 潜空间 KV (--dsa-kv-quantizer mxfp4)"| R2["归一化压缩KV在CP通信前执行 _MXFP4FakeQuantSTE (kv_lora_rank 整除 64)"]
    SPLIT -->|"3. 独立 INTx 工作流 (--quantization-config)"| R3["DP与优化器包装前挂接 prepare_qat_ (禁开fp8_param_gather, 区分weights_only与resume)"]
    R1 --> OUT1["前向与dX注入FP4权重误差, dW保持MXFP8 GMM (续训Loss相对误差 0.173%)"]
    R2 --> OUT2["反向直通STE传梯度, Q/Indexer/RoPE/SWA保持原精度"]
    R3 --> OUT3["独立学习并持久化 INTx scale/offset 步长状态"]
```

#### 适用场景与边界条件

- **路由专家 MXFP4 QAT 的 16 项门禁**：[`_valid_args_moe_mxfp4_qat`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/arguments/arguments.py#L4508) 强制要求：开启 `--bf16 --fp8 --fp8-recipe mxfp8`、存在有效路由专家、白名单包含 `routed_expert` 或 `all`、采用标准 `grouped_gemm`、配合分布式优化器或 FSDP2（二维专家须用 FSDP2）、路由输入宽度（`moe_latent_size` 或 `hidden_size`，如 `5120`）与专家中间维（`1792`）**均整除 `64`**；且**与 MegaMoE、MoonEP、EP MC2、动态专家迁移（`enable_expert_placement`）和 `freeze_LLM` 全部互斥**。

#### 在框架与系统中的使用方式

从同构 MXFP8 预训练断点续训路由专家 QAT 时，保持原 MXFP8 配置不变，关闭 `use_megamoe`，开启 `--moe-mxfp4-qat`（或 `train_config.quantization.moe_mxfp4_qat=true`）；模拟稀疏 KV 量化时独立传入 `--dsa-kv-quantizer mxfp4`。在 AutoTango 中，路由专家路线对应 `ATOM-PANGU-TRAIN-05-ROUTED-MXFP4-QAT-ON-MXFP8`（逻辑配方迁移 `options.quant_recipe: "mxfp8" -> "moe_mxfp4_qat"`，与 `ATOM-PANGU-TRAIN-08` 建立 `excludes` 互斥边）、教训 `LL-PANGU-TRAIN-003`、护栏 `guard_pangu_train_mxfp4_routed_standard_gmm` / `guard_pangu_train_mxfp4_axes64_and_base_recipe` 及回归集 `REGR-PANGU-TRAIN-003-QAT`。

---

### 3.4 无偏 Sigmoid 专家路由、Micro-DP 均衡反馈与 AutoFuse 动态入图

#### 解决什么问题

在 384 选 8 的细粒度 MoE 训练中，专家路由层同时面临数值收敛、跨卡负载偏斜与主机下发瓶颈三重挑战：第一，无辅助损失路由（`noaux_tc`）靠动态专家偏置 $b_i$ 牵引负载均衡，若把偏置 $b_i$ 混入最终专家输出加权系数，或用 BF16/FP16 存储更新偏置，会导致梯度方向失真与微小增量漂移丢失；第二，当全局 DP 极大或序列极长时，固定在单一域统计辅助损失无法灵活匹配实际 EP 分派粒度，且极端热点专家仍可能引发单步瞬态显存溢出或长周期设备失衡；第三，Router 内部包含类型转换、Sigmoid、加偏置、分组掩码、Top-K、去偏置取回、归一化及辅助统计等十余个细碎 Vector/标量小算子，造成明显的 Host 下发空闲气泡（`FREE` 时间）。

#### 核心原理

`openPangu-training-system` 在 [`router.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/moe/router.py#L111)、[`moe_utils.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/moe/moe_utils.py#L809) 与动态放置/换出子模块中将「选择与加权分离、多时钟均衡反馈、AutoFuse 编译融合」融为一体：

1. **FP32 无偏 Sigmoid 路由与分组 Top-K（`noaux_tc`）**：在 `--moe-router-dtype fp32` 下，对 token $t$ 与专家 $i$ 计算原始 Sigmoid 亲和度 $s_i = \sigma(z_i)$：
   - **加偏置选索引**：若开启 `ep-group` 分组限制，先以各组内最大的两个分数之和选出活跃专家组并屏蔽其余组，随后在 **$s_i + b_i$** 上选取 Top-$K$ 专家集合 $\mathcal{K}$（4K 配置 $K = 8$）；
   - **去偏置算权重**：从**不含偏置的原始分数 $s_i$** 中取回命中项做归一化与缩放（`routed_scaling_factor = 2.5`）：

     $$
     w_i = 2.5 \cdot \frac{s_i}{\sum_{j \in \mathcal{K}} s_j + 10^{-20}}, \qquad i \in \mathcal{K}
     $$

     **数值核验**：设四名专家的原始分数 $s = [0.8, 0.7, 0.2, 0.1]$，给第 2 号专家施加负载均衡偏置 $b_2 = +0.9$，则 $s + b = [0.8, 0.7, 1.1, 0.1]$ 使 Top-2 选中索引从 `[0, 1]` 切换为 `[2, 0]`；但混合权重严格按原始分数 $[0.2, 0.8]$ 计算，得出 $w = [0.5, 2.0]$，绝不让人为偏置污染前向特征幅值与反向 logit 梯度！（开启 `RouterReplay` 时同样只重放索引决策、按当前实时分数取权重，低于 `train_infer_IoU` 逐位置匹配阈值时自动回退）。

2. **三层负载均衡与瞬态过载防护时钟**：
   - **步末 `tp_dp_cp` 域 FP32 动态偏置更新**：训练前向累计命中计数，步末在 [`pangu_finalize_model_grads.py · get_updated_expert_bias`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/data_parallel/pangu_finalize_model_grads.py#L324) 中跨 `tp_dp_cp` 全域求和得 $c_i$，令偏差 $\delta_i = \operatorname{mean}(c) - c_i$，在 4K 配置的 `normalized_sgd`（更新率 $\eta = 0.001$）下全程以 FP32 更新并清零步计数：

     $$
     b_i \leftarrow b_i + \eta \cdot \frac{\delta_i}{\sqrt{\operatorname{mean}(\delta^2) + 10^{-8}}}
     $$

     同时支持叠加轻量 Switch 辅助损失 $\alpha E \sum_i (C_i \sum_t p_{ti}) / (N_g D k)$（$\alpha = 2\times 10^{-4}$，无梯度计数 $C_i$ 统计域可通过 `micro-dp` 参数 $q = \text{moe\_aux\_loss\_num\_sequences}/\text{MBS}$ 灵活缩放到 $\text{TP}\cdot\text{CP}\cdot q$ 个 rank，满足 $q \mid \text{DP}$ 且 $\min(q\cdot\text{CP}, \text{EP}) \mid \max(q\cdot\text{CP}, \text{EP})$）与 z-loss $10^{-6}\cdot(\operatorname{logsumexp}(z) - \ln E)^2$。
   - **周期性动态专家迁移（可选，分布式优化器路径）**：[`expert_placement/`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/moe/expert_placement/executor.py#L93) 按原始专家号维护 EMA 负载 $h \leftarrow 0.9h + 0.1c$，默认每 $f = 50$ 步跨 EDP 求均值并用等容量贪心重排（如 4 设备上 8 专家负载 `[12,11,10,9,5,4,3,2]` 从连续放置的 `[23,19,9,5]` 一步拉平至 `[14,14,14,14]`）；当设备总负载变异系数 $\text{std}/\text{mean}$ 降幅达到阈值 `0.08` 时，在步首同步迁移专家权重、**逆映射后的 Router 权重行、FP32 bias、计数与优化器状态槽**。
   - **微批级瞬态过载动态重算换出（`overlap_1f1b` 路径）**：[`MoeTokenTracker`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/moe/moe_token_num.py#L38) 设定存活接收 token 阈值 $\tau = \lfloor S \cdot \text{MBS} \cdot k \cdot A / (\text{CP} \cdot \text{TP}) \rfloor \cdot c$（例如单段 $S=4096, \text{MBS}=1, k=8, A=48, c=1.25$ 时 $\tau = 1{,}966{,}080$），派发累加、反向扣回，仅当本地在途 token 严格超界时按需触发重算/换出。

3. **AutoFuse 图编译与 Ascend C 融合**：[主源报告第 11–13 页图 3-6](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=11) 通过 `--torch-compile` 与 [`compile_when_enabled`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/compile_utils.py#L143)（默认 `npu_backend = "ascendc"`）捕获 `router_forward` 等碎片化小算子子图，自动生成融合 Ascend C 内核，消除了多次 HBM 往返读写并将**整网算子下发次数减少 `7.7%`，带来端到端 `+3%` 吞吐提升**。

```mermaid
flowchart TD
    LOG["Router FP32 Logits z_i"] --> SIG["AutoFuse AscendC 融合子图: s_i = sigmoid(z_i)"]
    BIAS["FP32 动态专家偏置 b_i"] --> SEL["加偏置选索引: 在 s_i + b_i 上执行分组限制 Top-8 选择集合 K"]
    SIG --> SEL
    SIG --> WGT["无偏提取混合权重: 从原始 s_i 取回命中项算 2.5 * s_i / sum(s_j)"]
    SEL --> WGT
    SEL --> CNT["前向累计专家命中计数 (仅原始训练前向, 排除重算重复计入)"]
    CNT --> UPD["步末 tp_dp_cp 全域求和并按 normalized_sgd 更新 FP32 b_i 后清零"]
    UPD --> MIG["可选周期性贪心专家迁移 (CV降幅>=0.08时同步搬移专家、逆映射路由行与优化器槽)"]
```

#### 适用场景与边界条件

- **调用点与编译验证边界**：在本提交源码中，`@compile_when_enabled` 修饰的 `router_forward` 位于 `fb_overlap` 的 `transformer_layer_moe_dropless.py` 调度计划内，而 4K Hyper FSDP 基准 YAML 默认关闭 `overlap_1f1b`——做入图加速复现实验时，必须先确认当前调度路径实际命中了被装饰的目标调用点，排除首次编译冷启动耗时后再核对索引、权重、梯度、bias 增量及图中断次数。
- **动态迁移与动态换出互斥项**：动态专家迁移（`--enable-expert-placement`）要求 `EP > 1` 与分布式优化器，与 MXFP4 QAT 和 MegaMoE 互斥；`MoeTokenTracker` 动态重算换出要求开启 `overlap_1f1b`、`--moe-router-dtype fp32`、`full_ep_size > 1` 并关闭 `moe_activation_with_probs`，不可与静态 `moe_activation_recompute` / `swap_gmm_up` 同开。

#### 在框架与系统中的使用方式

在模型 YAML 中配置 `moe_router_load_balancing_type: noaux_tc`、`moe_router_score_function: sigmoid`、`moe_router_topk: 8`、`moe_router_topk_scaling_factor: 2.5`、`moe_router_enable_expert_bias: true`、`moe_router_bias_update_rate: 0.001`、`moe_router_bias_update_mode: normalized_sgd`、`moe_router_dtype: fp32`，并在支持路径开启 `--torch-compile`（默认 `ascendc` 后端）。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-06-ROUTER-FP32-BIAS-AUTOFUSE`（`graph.mode: "compile", graph.backend: "inductor"` 跨框架迁移试验）、教训 `LL-PANGU-TRAIN-003`、4 项护栏 `guard_pangu_train_router_*` 以及补充回归验证。

---

## 4. 昇腾 950 超节点计算、存储与集合通信协同加速

### 4.1 FsdpMuon 两层状态所有权与全矩阵去重 Newton–Schulz 正交化

#### 解决什么问题

矩阵正交化优化器 Muon 通过对二维参数动量矩阵执行 Newton–Schulz（NS）五阶多项式迭代来替代 AdamW 的逐元素二阶矩缩放。然而在 1024 卡 HSDP 混合分片网格（如 Dense `64 副本 x 16 分片`、Expert 每域 `8 副本 x 2 分片`）下直接落地 Muon 会遭遇两难：第一，**数学上不可分片独立正交化**——若对行切分后的本地分片各自做 NS 迭代，不仅 Frobenius 归一化分母失真，Gram 矩阵 $A = X X^{\mathsf{T}}$ 还会丢失跨分片相关项（在四行测试矩阵回归中，两半独立正交化再拼接与整矩阵正交化的最大绝对误差高达 **`0.52665`**！）；第二，**工程上不可全卡重复正交化**——若让全部 1024 张卡各自 `AllGather` 完整矩阵并重复执行 5 轮三次矩阵乘，既会在副本域浪费 $R$ 倍的 FP32 主参数显存，又会让分片域与副本域的冗余 NS 计算拖垮步末优化器耗时。

#### 核心原理

[`PanGu/optimizer/muon.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/optimizer/muon.py#L657) 中的 `FsdpMuon`（4K 配置选用 `muon_fsdp_comm_strategy: all_gather`）通过**副本域主状态贪心去重**与**分片域批次轮转单点正交化**两层所有权设计，在严格保持整矩阵代数等价的同时消除重复存储与计算：

1. **五阶 Newton–Schulz 整矩阵正交化代数**：在 [`_update_muon_momentum`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/optimizer/muon.py#L1126) 中更新动量 $M_t = \beta M_{t-1} + G_t$，取 Nesterov 组合 $U = G_t + \beta M_t$（未开 Nesterov 时取 $M_t$）。若行数大于列数则先转置使 $m \le n$，转为 BF16 并做全局 Frobenius 归一化 $X_0 = U / (\|U\|_F + 10^{-7})$。随后 [`zeropower_via_newtonschulz5`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/optimizer/muon.py#L65) 执行最多 $s = 5$ 轮变系数迭代（首轮系数为 `(4.0848, -6.8946, 2.9270)`），完成后按需逆转置还原方向：

   $$
   A_k = X_k X_k^{\mathsf{T}}, \qquad X_{k+1} = (a_k I + b_k A_k + c_k A_k^2) X_k, \qquad k = 0, \dots, s-1
   $$

   对批量 $b_0$ 个形状为 $m \times n$（$m \le n$）的矩阵，$s$ 轮三次矩阵乘的计算量为 $2 b_0 s (2 m^2 n + m^3)$ FLOPs。

2. **第一层（副本域贪心去重分配）**：[`_assign_params_by_size`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/optimizer/muon.py#L834) 将所有受管二维参数按**元素总数降序**（同尺寸按模型参数名确定性打破平局）排列，贪心指派给去重组（宽度为 $R$）内当前累计元素最轻的副本 rank。理想均衡下，每副本持有的 FP32 主参数显存从 $4N$ 字节骤降至约 **$4N / R$ 字节**，且无论输入参数枚举顺序如何打乱，各 rank 求出的 owner 映射严格一致。

3. **第二层（分片域轮转收集与融合广播）**：[`_launch_muon_batched_allgather_ns_update`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/optimizer/muon.py#L1524) 先在分片组内异步 `AllGather` 收齐整矩阵 NS 输入，将第 $i$ 批矩阵的正交化计算**唯一指派给分片组内编号为 `i mod shard_size` 的单个 owner rank**（已持有完整逻辑矩阵的未分片专家直接走本地快路径）。正交化完成后，[`_broad_cast_batch_updates`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/optimizer/muon.py#L1787) 由该源 rank 融合广播经矩阵维度校准后的学习率与完整更新量，各分片 rank 再按 `RaggedShard` placement 截取自身本地切片更新参数。据[主源报告第 11–12 页图 3-5](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=12)，该两层去重将重复 Newton–Schulz 正交化计算耗时削减约 **`70%`**。

```mermaid
sequenceDiagram
    participant REP as 副本域去重组宽度R
    participant SHD as 分片域各成员Rank
    participant OWN as 批次唯一计算者
    REP->>REP: 初始化按元素数降序加参数名贪心分配主状态使FP32主参降至4N除以R
    SHD->>OWN: 步末更新动量M_t后异步AllGather汇聚整矩阵BF16输入U
    OWN->>OWN: 转置使行数不大于列数并做全局Frobenius归一化后执行5轮NS迭代
    OWN->>SHD: 融合广播维度校准学习率与完整正交化更新矩阵
    SHD->>SHD: 按RaggedShard布局提取本地分片完成主权重更新与低精原位刷新
```

#### 适用场景与边界条件

- **一维参数分流与 MFU 双口径边界**：一维 LayerNorm/RMSNorm 缩放项、Bias 与 Embedding/Head 参数不进入二维 NS 正交化，由链式组合中的配套标量/向量优化器分支更新。在核对 MFU 时务必注意口径差异：框架通用监控 [`metric_configs.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/monitor/metrics/metric_configs.py#L78) 按 $100 \cdot (F_{\text{模型}} + F_{\text{优化器}} + F_{\text{视觉}} + F_{\text{音频}}) / (t \cdot 10^{12} \cdot W \cdot P)$ 把 Muon 上报的 NS FLOPs 计入分子（配置表常数 `950DT = 432`、`950PR = 378`）；而**主源报告图 3-8（`51.0% MFU`）在分母步时 $t$ 中包含 Muon 耗时，分子却剔除了优化器 FLOPs**（例如 2 ranks `950DT`、步时 `1 s`、模型 `400 TFLOP` + 优化器 `32 TFLOP` 时，通用日志报 `50.0%`，报告口径为 `46.30%`，严禁跨口径直接对比）。
- **容错冗余独立性**：Muon 的副本去重组旨在消除冗余存储，因而去重组内的邻居**持有的是不同参数的优化器状态**，不可互相充当故障恢复源；开启 Step 快恢必须另配正交的 `--muon-replicate-count N > 1` 恢复组（详见 5.1 节）。

#### 在框架与系统中的使用方式

在训练 YAML（[`model_moe_505B_A18B_seq_4K_train.yaml`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/config/llm/moe_505B_A18B/model_moe_505B_A18B_seq_4K_train.yaml#L44)）中设置 `optimizer: muon`、`muon_fsdp_comm_strategy: all_gather`、`muon_tp_mode: duplicated`、学习率 `2e-4 -> 1e-4`（WSD 调度）。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-07-FSDP-MUON-NS-OWNER`（`sched.optimizer: "adamw" -> "muon"`，作为独立训练算法方案评估，不作同优化器等价改写）、教训 `LL-PANGU-TRAIN-002` 与 `LL-PANGU-TRAIN-007`、护栏 `guard_pangu_train_muon_whole_matrix_owner` 以及四行矩阵正交化与 24 种乱序 owner 一致性回归。

---

### 4.2 MegaMoE 路由专家单核细粒度通算流水

#### 解决什么问题

如表 1-2 所示，当昇腾 950 的 MXFP8 将 505B 模型的 Cube 矩阵乘耗时从 `25.4 s` 压缩至 `16.1 s` 后，传统串行 MoE 执行链（`全量 Dispatch AllToAllV -> 动态量化 -> GMM1 -> SwiGLU -> 动态量化 -> GMM2 -> 全量 Combine AllToAllV`）必须等待整批 token 跨 64 卡全部分派落定后才能启动第一块矩阵乘，导致 EP 暴露通信高达 **`10.8 s`**（占单步总耗时近四分之一），Cube 与通信链路在时间轴上严重互斥空转。

#### 核心原理

[MegaMoE 特性设计](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/parallel/MegaMoE%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L31) 与 [`megamoe_experts.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/moe/megamoe_experts.py#L44) 引入外部 **`HyperMulticore`（HMC）** 执行器，在不改变训练框架对 Router、参数分片与 Checkpoint 所有权的前提下，将整个路由专家分支重构为单内核分块通算流水：

1. **单核五阶段分块流水掩盖**：`MegaMoeGroupGemmExperts` 在单个融合设备内核中将 **`Dispatch（pull 拉取模式，dispatch_split = 4096） -> GMM1（上投影与门控） -> SwiGLU 激活 -> GMM2（下投影） -> Combine（combine_split = 4096）`** 按细粒度数据块与 `queue_ready_lookahead = 1` 前瞻队列交错重叠——首批分派分块一抵达本地片上/工作区即刻触发 Cube 矩阵乘与 Vector 激活，后续分块的跨卡传输与前序分块的矩阵计算并行推进；共享专家（Shared Expert）则在独立分支上并行计算并在出口相加。串行执行的各 MoE 层按配置签名通过 `initialize_megamoe_execution_resources` 共享通信与计算工作区内存池。
2. **BF16 与 MXFP8 双精度契约**：在 BF16 路径下，二维本地专家权重按 $[E_{\text{local}}, H, 2I]$ 与 $[E_{\text{local}}, I, H]$ 视图直接传入执行器；在 MXFP8 路径下，执行器要求上下投影同为 MXFP8，且必须联动开启 `--fp8-param-gather`、`--quant-swiglu fused` 与 `--use-group-quant-dual-axis`（反向双轴分组融合见 [7.4 节](04-openpangu-ascend-ops.md)），同时保持无偏置无截断 SwiGLU（`swiglu_limit = -1`）与 Combine 阶段后置概率加权（`moe_activation_with_probs = false`）。据[主源报告第 13 页图 3-7](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=13)，在 MXFP8 基础上打开 MegaMoE 使整网 MFU 从 **`46%` 跃升至 `51%`**（增加 `5` 个百分点，整网吞吐相对提升 $51/46 - 1 \approx \mathbf{+10.9\%}$）。

```mermaid
flowchart LR
    RTR["FP32 Router 输出 Top-8 索引与无偏混合权重"] --> D
    RTR --> SHR["共享专家独立分支并行计算"]
    subgraph FUS["MegaMoE HyperMulticore 单内核分块通算流水 (lookahead=1, 串行层共享工作区)"]
        D["Pull Dispatch (split=4096)"] --> G1["分组双轴量化 + GMM1 (E_local x H x 2I)"]
        G1 --> ACT["无截断融合 SwiGLU (limit=-1)"]
        ACT --> G2["分组双轴量化 + GMM2 (E_local x I x H)"]
        G2 --> C["Combine 加权归并 (split=4096)"]
    end
    C --> ADD["路由专家输出 + 共享专家输出 (MXFP8 整网 MFU 46% -> 51%)"]
    SHR --> ADD
```

#### 适用场景与边界条件

- **适用条件**：`ep_outer_size = 1`、标准 `grouped_gemm`、无偏置无截断 SwiGLU 且不在 FC2 前提前乘路由概率的 MoE 训练；支持整层全重算（Full Layer Recompute）。
- **19 项不兼容禁区**：[`validate_megamoe_config`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/moe/megamoe_experts.py#L17) 明确拒绝局部 `permute` / `activation` 重算与换出、`MoeTokenTracker` 动态重算换出、Latent MoE、`overlap_1f1b`、动态专家迁移、原生 GMM 梯度累加融合、路由专家 MXFP4 QAT（`LL-PANGU-TRAIN-003`）以及 `--enable-low-precision-monitor`。若开启 MegaMoE 内部剖析回调（`megamoe_profiling_callback.py`），要求 `PP = 1`、单模型块、采集步严格晚于起始步（`rank/micro` 从 0 计、`step/layer` 从 1 计），正式测速时必须关闭内部插桩（4K 仓库默认 YAML 中 `use_megamoe` 与内部采集默认置 `false`，压测时显式打开 `use_megamoe`）。

#### 在框架与系统中的使用方式

在 MXFP8 加速配置中设置 `--moe-use-megamoe`（或 `use_megamoe: true`），确保 `--module-names-in-fp8` 含 `routed_expert`，并配齐 `--fp8-param-gather --quant-swiglu fused --use-group-quant-dual-axis`。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-08-MEGAMOE-HMC-FUSED-ROUTED`（在 BF16 GraphTrainer 迁移目标上设置 `comm.dispatcher: "hmc", graph.ep_overlap: "off"` 并清空冲突的 `moe_metadata_pass` / `npu_moe_auto_overlap_pass`）、教训 `LL-PANGU-TRAIN-003` 以及 3 项护栏 `guard_pangu_train_megamoe_*`。

---

### 4.3 Engram 条件记忆模块与 d1shard 对称内存单边寻址

#### 解决什么问题

Engram 条件记忆层在自注意力之前利用多阶 token n-gram 哈希检索大规模多头嵌入表，经投影、归一化与门控后注入残差流（算子侧融合见 [7.4 节 PyPTO Engram](04-openpangu-ascend-ops.md)）。由于多头嵌入表容量庞大且无法每卡全量复制，传统分布式方案要么在每层前向 `AllGather` 整张表分片，要么发起「发送哈希 ID -> 远端查表 -> 传回嵌入向量」的两次双边 `AllToAll` 往返通信，让稀疏查表沦为高延迟的全组同步屏障。

#### 核心原理

[主源报告第 13–14 页](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=14) 提出统一池化管理 CPU DRAM 与 NPU HBM 并以单边读替代整表拉取与双边交换，使 **Engram 模块前向耗时从 `0.93 ms` 降至 `0.39 ms`（提速 `2.38x`），反向耗时从 `1.5 ms` 降至 `1.0 ms`（提速 `1.5x`）**。仓库实装的 `d1shard` 后端完整展示了基于 NPU 对称内存与日志槽协议的单边查表与梯度归并机制：

1. **设备端文档隔离多阶 n-gram 异或模哈希**：[`ngram_hash_npu.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/engram/ngram_hash_npu.py#L140) 对越过文档左边界的历史位置填充 `pad_id`（裁去左补上下文，禁止缺失历史的增量 KV 解码；普通 CP 路径须保证单跳左邻能提供 $K - 1$ 个历史 token），对阶数 $n = 2, \dots, K$ 与头 $j$ 逐级计算哈希并加上头偏移得到全局扁平行号 $u$：

   $$
   h_{n,j}(t) = \left(\bigoplus_{i=0}^{n-1} a_i \cdot \text{token}[t - i]\right) \bmod \text{prime}_{n,j}
   $$

2. **跟随 `FsdpMuon` 主所有者的对称地址单边读**：[`d1_shard_wiring.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/engram/d1_shard_wiring.py#L49) 在 `FsdpMuon` 初始化完毕后，根据 FP32 主参数所有者为每个逻辑嵌入分片绑定唯一合法的权威 world rank，并通过 [`PoolStorageManager.peer_view`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/hyper_parallel/platform/torch/fully_shard/pool_storage.py#L260)（依赖 `MemFabric` 对称内存段地址偏移）建立跨卡直读视图。设原分区行数为 $R$、每分片含补齐行数为 $S$、每分区分片数为 $J$，[`shard_gather_read`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/engram/d1_shard_embedding.py#L15) 由扁平行号 $u$ 直接定位目标分片号 $g$ 与片内行偏移 $\text{row}$：

   $$
   g = \lfloor u / R \rfloor J + \lfloor (u \bmod R) / S \rfloor, \qquad \text{row} = (u \bmod R) \bmod S
   $$

   前向按 $g$ 稳定排序后通过对称内存视图单边读取目标行，再逆置回原始 token 次序。

3. **反向日志槽发布与 `shard_owner_pull` 单次 FP32 累加**：每张表在对称池中开辟 $\text{MBS} \cdot \text{seq\_len} \cdot \text{num\_heads}$ 个梯度日志槽。反向传播时各 rank 将本地命中的行 ID 与 BF16 梯度发布至本地日志槽并推进 `ReadyEpoch`；随后各分片权威 owner 调用 [`shard_owner_pull`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/engram/d1_shard_embedding.py#L77) 等待各 peer 到达相同 epoch，拉取并仅用 FP32 累加归属本分片的行（含重复命中的同一 ID），经回调**有且仅有一次写回 `main_grad`**（二次写回直接抛错）；优化器更新后由 [`D1PoolStep`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/engram/d1_shard_embedding.py#L116) 统一协调读完成事件与下一轮 epoch 标签。

```mermaid
sequenceDiagram
    participant LOC as 本地计算Rank
    participant POOL as MemFabric对称内存池与日志槽
    participant OWN as 分片权威OwnerRank
    LOC->>LOC: 计算文档隔离n-gram异或模哈希定位目标分片g与片内行row
    LOC->>POOL: 按g稳定排序后经peer_view单边寻址直读嵌入行并逆置还原
    LOC->>POOL: 反向将命中行ID与BF16梯度写入日志槽并发布ReadyEpoch
    OWN->>POOL: shard_owner_pull等待同epoch后拉取归属本分片梯度并做FP32累加
    OWN->>OWN: 单次写回FP32 main_grad并在优化器更新后执行D1PoolStep推进epoch
```

#### 适用场景与边界条件

- **`d1shard` 严格门禁与 Checkpoint 互斥红线**：[`_valid_args_engram`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/arguments/arguments.py#L3957) 与 [`_valid_args_pooled_checkpoint`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/arguments/arguments.py#L3929) 规定 `--engram-embedding-backend=d1shard` 仅支持：`TP = CP = PP = 1`、单模型块标准调度、**每次优化器更新仅含 1 个微批（梯度累积步 `accum = 1`，防二次写 `main_grad`）**、Hyper FSDP + `FsdpMuon`、BF16 表与日志、双 FP32 主梯度及归约；且**显式拒绝 `save`、`load`、`pretrained_checkpoint`、`use_hyper_dcp`、`dcp_async_save`、LEGO 异构调度、`overlap_1f1b` 与 `comm_fusion`**（`LL-PANGU-TRAIN-008`）。凡需持久化保存加载或多微批累积的生产任务，必须切换至 `--engram-embedding-backend=alltoall`（并确保重算时全组集合通信顺序一致）。

#### 在框架与系统中的使用方式

单微批无落盘加速实验配置非空 Engram 层列表、`--engram-embedding-backend=d1shard`、`TP=CP=PP=1`、单微批 `GBS = DP * MBS`（注意不可直接套用 4K YAML 的 8 微批累积与 `use_hyper_dcp=true`）；带 Checkpoint 续训场景配置 `--engram-embedding-backend=alltoall`。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-09-ENGRAM-D1SHARD-OWNER-POOL`（`sched.accum: 8 -> 1`，与 `ATOM-PANGU-TRAIN-01` 及 `16` 建立 `excludes` 互斥边）、教训 `LL-PANGU-TRAIN-008` 以及 4 项护栏 `guard_pangu_train_engram_*`。

---

### 4.4 三段式流形约束超连接 mHC：侧流 Sinkhorn 掩盖与片上 CV 直连

#### 解决什么问题

4 流流形约束超连接（mHC）将单路残差扩展为 $n = 4$ 条并行残差流 $X \in \mathbb{R}^{n \times D}$（在 505B 4K 配置中 $D = 5120$，展平宽度 $nD = 20{,}480$），每层围绕 Attention 与 MoE 各执行一次「Pre 汇聚投影 -> 20 轮 Sinkhorn 双随机矩阵归一化 -> Post 多流残差混合」。若按朴素算子逐个下发，海量细碎的行列归一化与多流读写在 Cube 与 Vector 间频繁经 HBM 往返中转，使 mHC 在整网训练步时中的占比高达 **`7%+`**。

#### 核心原理

[`PanGu/models/transformer/pangu_mhc.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/pangu_mhc.py#L33) 与[主源报告第 17–18 页](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=17)从系统流调度与昇腾 950 核内微架构（算子级 3-BF16 残差补偿与跨层 Mega mHC 融合详见 [7.4 节](04-openpangu-ascend-ops.md)）两端同时拆解数据依赖：

1. **三段式代数与侧流 Sinkhorn 100% 并发掩盖**：对每 token 的 4 流状态 $X \in \mathbb{R}^{4 \times 5120}$，先触发投影参数 $\Phi$ 的 FSDP 收集钩子，经 RMS 归一化后由 $\Phi$ 将 $20{,}480$ 维投影至 $2n + n^2 = 24$ 维，再经可学习标量 $\alpha$（初值 `0.01`）与偏置 $\beta$（$\gamma$ 初值 `0.1`）仿射变换拆为三组系数 $(a \in \mathbb{R}^4,\; b \in \mathbb{R}^4,\; C \in \mathbb{R}^{4 \times 4})$：
   - **Pre 阶段**：计算 $p = \sigma(a) + \epsilon$、$q = 2\sigma(b)$（$\epsilon = 10^{-6}$，可选 `hpre_renorm` 令 $\sum p_i = 1$），汇聚单路主干输入 $u = \sum_{i=1}^{4} p_i X_i$ 送入主分支 $F(u)$（Attention 或 MoE）；
   - **Sinkhorn 侧流阶段**：对 $4 \times 4$ 矩阵 $C$ 先做行 Softmax 加 $\epsilon$ 与列归一化，再执行 19 轮交替行列归一化（分母加 $\epsilon$，总计 20 轮，反向缓存归一化中间量与行列和）得到双随机矩阵 $R$。**由于 $R$ 仅依赖 $C$ 而完全不依赖 $F(u)$ 的输出**，系统将 Sinkhorn 正反向置于独立侧流，与主分支沉重的 Attention / MoE Cube 矩阵乘并行执行，**实测 Sinkhorn 耗时 100% 被掩盖**！
   - **Post 汇合阶段**：等待主分支 $F(u)$ 与侧流 $R$ 全部就绪后，按行向量约定混合输出第 $j$ 条残差流（反向同样汇合全部梯度分支）：

     $$
     Y_j = q_j F(u) + \sum_{i=1}^{4} R_{ij} X_i \quad \bigl(\text{矩阵形式 } Y = q \otimes F(u) + R^{\mathsf{T}} X\bigr)
     $$

2. **昇腾 950 片上 `L0C -> UB -> L1` 直连与 4-Token 对角块拼接**：
   - 在 **Pre 反向**中，`C0 -> V2 -> C1` 三段流水直接走昇腾 950 的 **`Cube L0C -> Vector UB -> Cube L1`** 片上高速交换通道，并借助 `RegBase` 在 VF 内合并 Vector 步骤，彻底砍掉中间大张量的 HBM 落盘与重复 UB 搬运（950 上支持 `--mhc-inner-precise` 切换 `float32 = 0` 或 `hifloat32 = 1`）；
   - 在 **Post 反向**中，将连续 **4 个 token** 的 `[4, 5120]` 操作数沿行叠成 `[16, 5120]`、另一侧沿列拼成 `[5120, 16]`，在 Cube 上一次乘出 `[16, 16]` 后**仅提取主对角线上的 4 个 `4x4` 对角块**（256 个乘积元素中取所需的 64 个有效结果，以可控代数冗余换取高 Cube 填充率与独立 Vector 并行，避免跨 token 非对角混叠）。
   - 据[报告第 18 页表 4-1](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=18)，Pre 前向 FP32/HF32 平均优化幅度达 **`41% / 60%`**，Pre 反向达 **`26.2% / 53.3%`**，Post 反向优化幅度达 **`163%`**（注意此处为速度提升幅度而非耗时缩减率），带动**整网端到端提速 `+4%`**。

```mermaid
flowchart LR
    X["4流残差状态 X (4 x 5120, 先触发 Phi 参数收集钩子)"] --> PRE["MhcPre (20480->24 投影拆出 a, b, C 且 950 反向走 L0C->UB->L1 直连)"]
    PRE --> MAIN["主流 Cube 分支: 计算 u = sum(p_i * X_i) 送入 Attention 或 MoE F(u)"]
    PRE --> SIDE["侧流并发分支: 对 4x4 矩阵 C 执行 20 轮交替行列 Sinkhorn 得双随机 R (耗时100%掩盖)"]
    MAIN --> POST["MhcPost 汇合: Y = q * F(u) + R^T * X (反向4-Token拼16x16取4个4x4对角块)"]
    SIDE --> POST
```

#### 适用场景与边界条件

- **流扩展方式与重算互斥边界**：[`_valid_args_mhc`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/utils/arguments/arguments.py#L4405) 规定流扩展方式互斥，多模态训练强制使用 `repeat` 扩展；**层内局部重算与跨层重算互斥**，其中跨层 mHC 重算强制要求同时开启 `overlap_1f1b`、`PP > 1` 与 `overlap_p2p_comm`。当结合 MXFP8 与激活重算时，凡重放 `MhcPre` 读取 $\Phi$ 的路径亦须遵守 3.2 节的权重收集契约（`LL-PANGU-TRAIN-004`）。

#### 在框架与系统中的使用方式

在模型 YAML 中开启 `mhc_num_stream: 4`、20 轮 Sinkhorn 与 `repeat` 扩展，在加速参数中启用 `--use-mhc-ascendc-pre --use-mhc-ascendc-post` 并在昇腾 950 上按精度需求配置 `--mhc-inner-precise 0`（FP32）或 `1`（HF32）。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-10-MHC-PRE-SINKHORN-POST`（在含 mHC 块的 `FSIR` 图上表达选择性重算意图 `sched.recompute: "selective", sched.recompute_policy: "dsv4_mhc"`）、教训 `LL-PANGU-TRAIN-004` 以及护栏 `guard_pangu_train_mhc_branch_join_and_saved_state` 与 `guard_pangu_train_mhc_replay_exclusivity`。

---

### 4.5 DSA 闪电索引器两阶段训练、IndexCache 跨层复用与片上过滤

#### 解决什么问题

将超长序列稠密自注意力的 $\mathcal{O}(L^2 D)$ 复杂度压降至稀疏注意力的 $\mathcal{O}(L k D)$（如 $k = 2048$）必须解决三个系统级问题：第一，未经对齐预热的索引器在训练初期选块近乎随机，直接截断 Top-$k$ 会破坏主干语言模型收敛；第二，若每层都独立运行并反传一套 Lightning Indexer，多层重复扫描全序列上下文的开销依然可观，且跨流水段共享索引器时容易遗漏副本梯度同步；第三，在昇腾 950 上扫描长上下文候选分数时，若把全量 $Q K^{\mathsf{T}}$ 写回 HBM 再全量排序，访存与 Vector 排序将成为新的瓶颈。

#### 核心原理

[DSA 算法设计](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/model_algorithm/attention/DSA%E7%AE%97%E6%B3%95%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L20) 与 [`pangu_dsa_self_attention.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/attention/self_attention/pangu_dsa_self_attention.py#L57) 通过「两阶段蒸馏演进 + 跨层 `IndexCache` $1/g$ 共享 + 950 片上直连动态剪枝」闭环实现高效稀疏训练：

1. **非负多头打分与教师注意力 KL 蒸馏**：索引器从 `detach()` 后的 Q 潜变量与隐藏状态生成多头索引查询 $q_{th}$（默认 `index_head_dim = 128`）、共享索引键 $k_j$ 以及按 $1/\sqrt{H_I d_I}$ 缩放的头合并权重 $w_{th}$（在 24 或 32 头时默认转 FP32，除非显式传 `--dsa-merge-weight-bf16`），计算相关性得分并聚合 TP 分量、施加因果与文档掩码：

   $$
   I_{tj} = \sum_{h=1}^{H_I} w_{th} \cdot \operatorname{ReLU}\!\left(q_{th}^{\mathsf{T}} k_j\right), \qquad \mathcal{L}_{\text{DSA}} = \operatorname{KL}(P \| Q) = \sum_{j} P_{tj} \log \frac{P_{tj}}{Q_{tj}}
   $$

   其中教师分布 $P$ 由主注意力跨头聚合归一化得到（断开主干梯度），学生分布 $Q = \operatorname{softmax}(I)$，对学生分数的梯度方向简洁为 $Q - P$：
   - **阶段一（稠密预热 `--dsa-dense-warm-up`）**：主干参数冻结、不截断 Top-$k$，按 `dense_warmup_chunk_size = 512` 与 `MBS = 1` 的 `TND` 变长窗口在完整可见因果区间上仅训练索引器（须配置正值 `dsa_loss_coeff`）；
   - **阶段二（Top-2048 稀疏训练）**：索引器在 `TND` 布局与右下因果掩码（`execute_attention` 自动将稀疏请求修正为右下因果）下选出 `index_topk = 2048` 离散位置送入 SFA / SFIA 稀疏注意力；[`SparseLightningIndexerKLLossTrainFunction`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/attention/core_attention/pangu_dsa_core_attention.py#L364) 仅在选中集合内融合计算 KL 损失并一次产出三个索引输入梯度（除以全局辅助 token 数或本地 query 行数；若开启 Top-$k$ 索引换出则在反向前自动恢复）。

2. **`IndexCache` 跨层复用与跨段副本同步**：[`pangu_dsa_indexcache.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/attention/pangu_dsa_indexcache.py#L98) 要求 DSA 层号严格递增、首层必须为 `full`，后续每个 `shared` 层复用最近前序 `full` 层的选块结果；若一组含源层共 $g$ 层，该组各层的 KL 损失系数自动乘以 **`1/g`**（例如层 `1,3,4,6,7` 配为 `full,shared,shared,full,shared` 时，前三层系数乘 $1/3$，后两层乘 $1/2$）。`PP = 1` 时直接共享输出与 Top-$k$ 索引；`PP > 1` 时跨流水段重放源索引器，通过 [`DSAIndexerSyncCallback`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/training/callback/common_plugin/dsa_indexer_sync_callback.py#L9) 在步首同步副本权重，并在步末由 `_allreduce_dsa_indexer_grads` **先合并跨段副本梯度、再执行 DP ReduceScatter**。

3. **昇腾 950 片上直连与动态阈值过滤**：如[主源报告第 18–19 页图 4-4](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=19) 所示（跨代算子对比详见 [7.4 节 Pangu Indexer](04-openpangu-ascend-ops.md)），950 内核令 $Q$ 常驻 `L0A`、$K$ 整块双缓冲，$Q K^{\mathsf{T}}$ 结果经片上通道从 **`L0C` 直达 Vector `UB`**；Vector 在排序前利用 `Compare + Select` 动态下界（先攒满至少 $k$ 个有效候选，再以已见第 $k$ 大分数为门限仅剔除严格更小值，同分保持确定性索引序）提前滤除小值，将**待排序数据量最多降低到 `50%+`，实现算子 `1.35x+` 提速与整网 `3%+` 时间优化**。

```mermaid
flowchart TD
    STAGE{"DSA 两阶段训练模式"} -->|"阶段1: --dsa-dense-warm-up"| WRM["冻结主干, chunk=512 全可见窗口仅训索引器 KL(P||Q)"]
    STAGE -->|"阶段2: 稀疏训练 (Top-2048)"| IDX["950 Indexer: Q驻L0A, K双缓冲, L0C直达UB + Compare/Select动态剪枝50%+排序量"]
    IDX --> CACHE["IndexCache 跨层复用: full源层带 shared从层 (组宽 g 则 KL 系数乘 1/g)"]
    CACHE --> SFA["TND 右下因果 Top-2048 喂入 SFA/SFIA 稀疏注意力 + 融合 KL 反向"]
    SFA --> SYNC["PP>1 跨段重放源索引器: 步首同步参数, 步末先 AllReduce 副本梯度再做 DP RS"]
```

#### 适用场景与边界条件

- **并行与重算禁止项**：当 `CP > 1` 时，DSA **强制要求纯 KV AllGather 模式（`ulysses_cp_size = 1`）**，且显式拒绝 `--use-token-kvcp-balance`（`LL-PANGU-TRAIN-005`）；同一层禁止同时启用 SWA 与 DSA；禁止对 MLA 开启仅 KV 重算，QKV 重算不可叠加 `activation` 粒度重算，整层 `full` 重算时不再叠开 Core 输出、SLIG 或 Top-$k$ 索引换出；显式 `IndexCache` 与稠密预热均要求关闭 `overlap_grad_reduce`、`overlap_1f1b`（`IndexCache` 另禁 `--use-balance-kv`），配 FSDP2 时必须走 Hyper 后端。

#### 在框架与系统中的使用方式

预热期开启 `--dsa-dense-warm-up --dsa-loss-coeff COEFF`（`MBS = 1`）；稀疏训练期配置 DSA 层列表、可选 `IndexCache` 的 `full/shared` 类型序列、`index_topk: 2048` 与 `FA rescale` 或 `OSS Sink`。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-11-DSA-LIGHTNING-INDEXCACHE`（固定 `workload.varlen_layout: "tnd"` 并关闭 `comm.overlap_grad_reduce: false` 以保护跨段副本归约序）、教训 `LL-PANGU-TRAIN-005` 以及 3 项护栏 `guard_pangu_train_dsa_*`。

---

### 4.6 昇腾 950 HCCL 通信域画像与 CCU 硬件引擎配比预算

#### 解决什么问题

在昇腾 950 的 1024 卡超节点（SuperPoD）中，单次训练同时活跃着十余个集合通信域（`EP`、分级 `ep_inner`/`ep_outer`、`TP`、`DP_CP`、专用 `hsdp_shard_rs`、`hsdp_ep_shard_rs` 等）。芯片内置的专用集合通信处理单元（CCU）能够卸载通信调度并降低抖动，但片上硬件 CCU 上下文与底层 `netlayer 0` 缓冲资源是严格受限的：若沿用仓库示例 `config/hccl_sample.yaml` 将 `dp/ep/tp` 全部设为 `AI_CPU`，硬件 CCU 被完全闲置；反之若不分轻重将全部十余个通信域一股脑塞进 CCU，则会耗尽硬件资源触发隐式降级、组间争抢甚至初始化失败（`LL-PANGU-TRAIN-002`）。

#### 核心原理

[主源报告第 19–20 页表 4-2](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=19) 先对 1024 卡超节点（在 `Attention TP = 4, MoE EP = 64` 代表性多域画像下）做通信耗时分解，再按二八定律将稀缺 CCU 精准投放至耗时占比达 **`87.4%`** 的前两大核心域：

1. **按通信时间占比的域级引擎分级配比**：[`parallel_state.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/parallel_state.py#L231) 为配置键 `hccl_op_expansion_mode` 定义了 6 种硬件展开枚举：`AUTO (0)`、`HOST (1)`、`AI_CPU (2)`、`AIV (3)`、`CCU_MS (5)`、`CCU_SCHED (6)`（报告中的 `AICPU_TS` 在代码配置接口中对应 **`AI_CPU`**；组级配置优先级高于全局默认，且 `get_group_comm_mode` 对外会将 `5` 和 `6` 统一折叠显示为 `"CCU"`，核查细分模式须对原始 YAML 与 profiling trace）：

   **表 4-1：昇腾 950 超节点通信域时间画像与硬件展开引擎预算表（报告表 4-2）**

   | 通信域名称 | 承载的主要集合通信原语 | 占总通信时间比例 | 报告展开引擎 | `hccl_op_expansion_mode` 配置值与编码 |
   | :--- | :--- | ---: | :--- | :--- |
   | **`EP` 专家并行域** | `AllToAllV`、`AllGather` | **`63.9%`** | `CCU_SCHED` | **`CCU_SCHED`（编码 `6`）** |
   | **`TP` 张量并行域** | `ReduceScatter`、`AllGather`、`AllReduce`、`Broadcast` | **`23.5%`** | `CCU_MS` | **`CCU_MS`（编码 `5`）** |
   | **`DP_CP` 数据/上下文域** | `ReduceScatter`、`AllGather`、`AllReduce` | **`11.8%`** | `AICPU_TS` | **`AI_CPU`（编码 `2`）** |
   | **其余辅助通信域** | 混合监控、同步与辅助流量 | **`0.8%`** | `AICPU_TS` | **`AI_CPU`（编码 `2`）** |

   把有限 CCU 集中留给 `EP`（`63.9%`）与 `TP`（`23.5%`）后，报告实测**整网端到端吞吐提升 `+3%`**。在 `TP > 1` 且开启序列并行 `SP` 时，系统还可叠加按本地输入形状 `(M, K, N)` 查表调优的 TP MC2 通算融合（[`linear_function.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/tensor_parallel/linear_function.py#L23)，例如 `(2048, 5120, 2048)` 选 `AIV V2`、`(2048, 5120, 8064)` 选 `V1`、小形状 `(128, 512, 3072)` 自动拆回独立 `AG + MM`）。

2. **HCCL 增量资源申请、代表性预热与通信组隔离签名**：在同一 `EP` 域内，HCCL 采用按需增量分配机制——首次 `AllGather` 申请基础资源，首个 `AllToAll` 发现资源不足时触发增量扩容，后续 `AllToAll` 稳定复用（组规模越大、Mesh 相比 NHR 拓扑所需资源越多）。注意框架的 `preload_ccl` 仅触达 communicator 名称，**并不能预分配重型 `AllToAllV` 的增量缓冲**，大规模运行前应对关键域执行代表性形状的 dummy run！此外，[`_plan_groups`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/process_group_collection.py#L348) 仅在有序 rank 列表、后端参数签名、所属集合及原生名称（`<= 127` 字节）完全一致时才复用 communicator，严格保留 `hsdp_shard_rs` 等专用隔离组；若开启分级 EP（内层连续 $I$ 个 rank 为 `ep_inner`、跨距 $I$ 为 `ep_outer`，$I \mid (\text{ETP}\cdot\text{EP})$，外层 `AG/RS` + 内层 `AllToAll`），CCU 配置必须精确绑定到实际发起重通信的子组而非闲置父组。

```mermaid
flowchart LR
    PROF["1024卡超节点多域通信画像 (EP+TP 合计占 87.4% 通信时间)"] --> EP["EP 域 (63.9%: AllToAllV/AG) -> 分配 CCU_SCHED (mode=6)"]
    PROF --> TP["TP 域 (23.5%: RS/AG/AR/Bcast) -> 分配 CCU_MS (mode=5)"]
    PROF --> DP["DP_CP (11.8%) 与其他域 (0.8%) -> 留给 AI_CPU (AICPU_TS, mode=2)"]
    EP --> WRM["关键域代表性 Dummy Run 触发 HCCL AllToAll 增量资源预分配"]
    TP --> WRM
    DP --> ISO["保持 hsdp_shard_rs 与分级 ep_inner/outer 签名隔离 (整网吞吐 +3%)"]
    WRM --> ISO
```

#### 适用场景与边界条件

- **适用条件**：昇腾 950 超节点多维并行训练（存在活跃的 `EP` 和/或 `TP` 进程组，且 CCU 的 `AG/RS` 满足底层 `netlayer 0` 约束）。
- **配置陷阱边界**：仓库默认 `config/hccl.yaml` 仅配了后端与 buffer，`config/hccl_sample.yaml` 则全配为 `AI_CPU`——复现 CCU 收益必须显式按组名覆盖 `ep` 与 `tp`；禁止将全部十余个组均设为 `CCU_*`；开启分级 EP 时须核验 `ep_inner_size` 整除 `ETP * EP`（如 16 卡取 `I=4` 通过，取 `I=3` 被拒）；开启 TP MC2 必须满足 `TP > 1`、开启 `SP` 且与 `COC` 互斥。

#### 在框架与系统中的使用方式

在 HCCL 配置文件中为 `ep`（或活跃分级子组）指定 `hccl_op_expansion_mode: CCU_SCHED`，为 `tp` 指定 `hccl_op_expansion_mode: CCU_MS`，其余 `dp` 等组保持 `AI_CPU`，并在实测中监控回退次数与暴露通信时间。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-12-HCCL-CCU-DOMAIN-BUDGET`（`comm.ep.engine: "AI_CPU" -> "CCU_SCHED", comm.tp.engine: "AI_CPU" -> "CCU_MS"`，双端适配器 `ready`）、教训 `LL-PANGU-TRAIN-002` 以及护栏 `guard_pangu_train_ccu_domain_budget` 与 `guard_pangu_train_ccu_follow_actual_ep_and_tp_groups`。

---

## 5. 万卡集群高可用：Step 级秒级快恢与 Hyper DCP 异步重切分

### 5.1 MindIO TTP Step 级秒级快恢、Muon 正交恢复组与提交分界线

#### 解决什么问题

在千卡至万卡超节点长周期预训练中，单卡高带宽内存不可纠正错误（HBM UCE）是高频常态故障。若每次故障都销毁整个作业并从持久化存储重载 Checkpoint，不仅重启建链与读盘约耗时 **`15 分钟`**，还会白白丢弃最近一次保存点之后已算完的若干训练步（设平均步时 $t$、保存间隔 $I$ 步，均匀故障分布下损失的历史重算期望为 $(I - 1)t / 2$）。然而要在进程内从存活节点做内存级秒级恢复，必须跨越两道生死线（`LL-PANGU-TRAIN-007`）：第一，**存活卡数不等于状态冗余度**——在 HSDP + `FsdpMuon` 去重后，若同分片优化器状态全集群只有唯一一份实例，坏掉一张卡就会永久丢失该片动量；第二，**参数更新不可幂等重放**——一旦故障发生在优化器已经开始改写参数之后，若仍回退重跑当步就会把同一份梯度叠加两次！

#### 核心原理

[`PanGu/high_availability/elastic_training/`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/high_availability/elastic_training/tft_update_manager.py#L25) 联合 MindIO TTP（`--enable-mindio`）构建了「双域真正副本门禁 + 正交 Muon 恢复子组 + 优化器提交前硬分界线」三层容错协议，在[主源报告第 20–21 页图 8-1](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=20) 的**单卡、可原地修复 HBM UCE** 穿刺测试中将恢复耗时压至 **`1 分钟以内（< 1 min）`**，且仅重跑未完成的故障当步：

1. **同分片跨副本冗余门禁与 1024 卡配置反例推导**：系统按 `ATTENTION`、`MOE`、`ENCODER` 注册链式子优化器拓扑，强制要求源与目标修复节点必须处于同一 `inter_replica_ranks`（参数顺序、形状、dtype 与优化器状态槽完全一致）。对显式指定 `S_dense` 的配置，[`_get_distributed_optimizer_replica_count`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/optimizer/__init__.py#L316) 与参数校验等价于筛选门槛：

   $$
   \left\lfloor \frac{\text{DP} \cdot \text{CP}}{\text{EP} \cdot S_{\text{dense}}} \right\rfloor \ge 2
   $$

   **关键反例**：将 1024 卡 4K 基准参数（`DP=1024, CP=1, EP=64, S_dense=16`）代入上式，仅得 $\lfloor 1024 / (64 \times 16) \rfloor = \mathbf{1} < 2$，直接开启 `--enable-mindio` 会被合法拦截！必须将稠密分片数从 `16` 缩减为 **`S_dense = 8`**（保持 `S_expert = 2`），此时门槛升至 **`2`**，Dense 与 Expert 实际跨副本域宽度分别为 `128` 与 `8`（代价是单卡 Dense 常驻主项从 $M_d/16$ 变为 $M_d/8$，须重新核验 HBM 余量）。

2. **与去重组正交的 `FsdpMuon` 恢复子组构造**：本提交在 [`_create_muon_replicate_recovery_groups`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/process_group_collection.py#L1186) 中已支持 FSDP2 Muon 快恢（超越早期设计稿限制），要求显式配置 `--muon-replicate-count N > 1`（默认 `0`），且 $N$ 同时整除 Dense 与 Expert 两个复制域长度 $R$。系统将长度为 $R$ 的同分片复制组按连续块切为 $N$ 个宽度为 $R/N$ 的去重组，再**跨块取相同列偏移的 $N$ 个成员组成恢复组**！
   - **数值示例**：设同片复制组 $G = [0, 8, 16, 24]$、取 $N = 2$，则 `(0, 8)` 与 `(16, 24)` 为两套完整去重组，而正交恢复组为 **`(0, 16)`** 与 **`(8, 24)`**——Rank `0` 故障时精准从持有完全相同主状态槽的 Rank `16` 拉取修复，绝不会误从持有互补半边参数的 Rank `8` 拷贝！

3. **以优化器提交屏障为界的四阶段状态机**：
   - **步首建点（`TftBackup.backup`）**：快照 NPU RNG 与分类全局状态表（`static / copy / tensor / reference / reset / no_restore`），置可恢复标志为真；
   - **提交前单卡可修复 UCE（`< 1 min` 快恢路径）**：依次触发 `PRE_STOP_DEVICE`（打断共享内存等待） -> `PRE_UCE_CHECK`（清理计时器、分片通信、P2P 形状与跨层池） -> `UCE_HIGH_LEVEL`（安全化受损张量缓冲） -> 设备原地重启与 `POST_DEVICE_RESTART`（**先归还仍在主机侧的卸载张量 `restore_offloaded_tensors`**，再重建缓冲、VPP 与预取） -> 临时修复组内由同片健康邻居发送优化器/调度器元数据、FP32 主权重与动量 -> `rollback_callback` 恢复 RNG、全局状态、模型参数及基于 `consumed_train_samples` 的精确数据游标，全员重试当步；
   - **优化器提交分界线（`TFTUpdateManager.tft_update`）**：严格按 **`全域 Barrier -> 立即关闭失效旧恢复点 -> 上报更新开始 -> 执行参数更新 -> 设备同步 -> 上报完成并令步号 +1`** 顺序执行。一旦跨过关闭恢复点屏障后发生异常，或同分片无健康副本存活，系统**严禁回滚重放当步**（且 `load_ckpt_repair` 显式拒绝原地磁盘修复），统一转入任务重调度从持久化 Checkpoint 恢复。

```mermaid
stateDiagram-v2
    [*] --> StepBegin
    state "步首 TftBackup 快照 NPU RNG 与全局状态 (开启可恢复点)" as StepBegin
    state "前向、反向与梯度归约排空阶段" as FwdBwd
    state "全域 Barrier 后立即关闭旧恢复点并上报更新开始" as CommitGate
    state "执行优化器参数写入、设备同步并令步号加1" as OptimWrite
    state "原地清理与重启设备、归还Swap张量、同片邻居P2P内存修复 (小于1分钟)" as PeerRepair
    state "禁止二次更新或原地读盘, 转入作业重调度从持久 Hyper DCP 恢复" as DiskFallback

    StepBegin --> FwdBwd : 进入当步微批循环
    FwdBwd --> PeerRepair : 发生单卡可原地修复 HBM UCE 且同片有健康邻居
    PeerRepair --> StepBegin : 恢复RNG与consumed游标仅重试故障当步
    FwdBwd --> DiskFallback : 同分片所有副本同时损坏
    FwdBwd --> CommitGate : 梯度全部就绪准备提交
    CommitGate --> OptimWrite : 旧恢复点已失效
    OptimWrite --> StepBegin : 更新成功进入下一步
    OptimWrite --> DiskFallback : 更新中途故障杜绝重复应用梯度
```

#### 适用场景与边界条件

- **适用条件与禁止项**：单卡可原地修复的 HBM UCE 场景，满足 DDP 分布式优化器副本数 $\ge 2$ 或 Hyper FSDP 满足上述副本门槛且 Muon 配齐 `--muon-replicate-count N >= 2`（多模态下 `encoder_dp` 与 `audio_encoder_dp` 必须一致，禁用 `reuse_fp32_param` 与 `FP32Optimizer` 整体包装，主机侧随机数据增强需独立核验重放）。注意报告 `< 1 min` 结论不涵盖多卡同时永久损坏的硬件更换时间。
- **区分三种容错动作与启动计时观察点**：`elastic_training_common.py` 的在线弹性扩缩容（scale-in/out）**仅支持调整 `DP` 维度**（拒绝改 `TP`）；灾难恢复的 `recovery_latest_iteration.txt` 支持用 dummy 数据跳过坏步，但跳过会改变真实训练样本分布，必须单独记账而不能视同无损快恢。用 [`StartupTrace`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/high_availability/startup_trace.py#L466) 量测恢复耗时时，必须以同时满足「`train` 模式 + 有本地 loss + 优化器更新成功」的 `first_valid_step` 为准（区分 `attempt` 重试、dummy 步以及可能延后至第 3 步之后的 `first_log`），且注意 `IntervalActionCallback` 默认在相对起始步偏移 `20` 处会触发一次周期动作预检保存（按时间配周期时折算步数为 $b \cdot \lceil \lceil \text{目标秒数}/\text{平均步时} \rceil / b \rceil$，默认 $b = 10$）。

#### 在框架与系统中的使用方式

启动命令传入 `--enable-mindio`（自动展开高可用与 HBM 故障修复开关并保留 NPU 内存缓存），在 1024 卡 EP64 Hyper FSDP 下调整 `sharding_size: 8`、`--muon-replicate-count 2`，并建议配合确定性计算策略（950 下 `--use-deter-comp` 等级 `1` 或 batch-invariant matmul 等级 `3`）。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-15-MINDIO-STEP-RECOVERY-MIRRORS`（`parallel.dp_shard: 16 -> 8, options.npu_deterministic: true`）、教训 `LL-PANGU-TRAIN-007`、3 项护栏 `guard_pangu_train_ha_*` 以及回归集 `REGR-PANGU-TRAIN-007-MIRROR` 与 `REGR-PANGU-TRAIN-007-COMMIT`。

---

### 5.2 Hyper DCP 异步持久化发布屏障与跨拓扑 DTensor 重切分

#### 解决什么问题

505B 模型的 FP32 主权重与优化器状态合计达数 TB，同步写盘会让上千张昇腾 950 停机空等数分钟；但若简单派生后台进程异步写盘并在启动子进程瞬间就更新最新检查点指针，一旦后台子进程写盘失败、超时或遭遇节点掉电，重启作业就会读到半成品损坏目录（`LL-PANGU-TRAIN-008`）。此外，大规模生产中经常需要在续训时调整 `TP`、`EP`、FSDP 分片度甚至增减 MTP 预测头个数，传统按物理 rank 编号绑定的快照在拓扑变更或含融合 SwiGLU / MXFP8 双表示时会直接加载失败或静默错位。

#### 核心原理

[`PanGu/high_availability/checkpointing.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/high_availability/checkpointing.py#L699) 与 [`PanGu/hyper_parallel/core/distributed_checkpoint/`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/hyper_parallel/core/distributed_checkpoint/async_persist.py#L220) 将持久化拆为**严格有序的三类时刻**，并以语义化 `DTensor` 区间交集支撑跨拓扑重切分：

1. **三阶段异步持久化与「落盘后才发布」铁律**：
   - **时刻一（主进程同步主机暂存，耗时 $S$）**：同步优化器参数、写出数据位点、保护 DDP 复用的 BF16 梯度缓冲、将各 VPP 虚拟块合并为统一的 v3.0 模型命名空间（可选 `--dcp-param-check error` 对跨副本参数做逐字节精确一致性核查，解析器默认 `off`），随后 `build_staged_state_dict` 将全部 NPU 与 CPU 张量深拷贝为独立主机内存快照。
   - **时刻二（节点级协调规划与后台 `safetensors` 落盘，耗时 $P$）**：多机非生成任务要求挂载 `SFSTurbo` 等共享存储。每节点 `LOCAL_RANK = 0` 汇总本机各卡 `LOCAL_PLAN` 生成并原子替换分发 `FINAL_PLAN`（布局不变时直接命中含 chunk 几何的计划缓存）；后台子进程各自写出带完成尾标的 `safetensors` 分片，由全局 Rank `0` 汇总生成 `.metadata`。
   - **时刻三（持久化确认后发布与单飞流控）**：结果监听线程 [`resolve_async_persist_result`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/hyper_parallel/core/distributed_checkpoint/async_persist.py#L406) **必须同时收到子进程成功回执并完成 `join()`**，才触发回调由主 Rank 写入 `latest_checkpointed_iteration.txt`！（任何子进程异常或无消息退出均将异常注入 `Future`，绝不推进 tracker）。系统限制最多 **1 份**异步保存在途（下次保存前强制等待上一份完成，`5 s` 告警、`1800 s` 超时上限），且**训练末步（`iteration == train_iters`）强制切换为同步落盘**。设两次保存间的训练计算时间为 $T$、去重后快照总字节为 $B$，稳定期单次保存对训练主循环的暴露开销仅为 $S + \max(0, P - T)$，共享存储持续写带宽应按 $\ge B / T$ 预算。

2. **跨拓扑 `DTensor` 多维区间交集与语义化重切分**：
   - **多维交集与拆分 GLU 视图**：参数导出为携带全局形状、mesh、`ChunkInfo` 及 `StridedShard`（同一轴同时被 FSDP 与 TP/EP 切分）的 `DTensor`；融合门控线性单元通过 [`split_tensor.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/high_availability/dist_checkpointing/split_tensor.py#L166) 按 **`gate` 与 `up` 语义独立定位**（旧版未拆分 fused GLU 在改变 `TP` 或 `EP` 时被硬性禁止加载，即便跳过优化器亦不可绕过）。加载时 [`create_read_items_for_chunk_list`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/hyper_parallel/core/distributed_checkpoint/standard_planner.py#L401) 对每一维的已存区间 $[a, b)$ 与目标切片区间 $[c, d)$ 计算精确交集：

     $$
     l = \max(a, c), \qquad r = \min(b, d)
     $$

     若任一维 $r \le l$ 则无交集跳过，否则以源偏移 $l - a$、目标偏移 $l - c$、长度 $r - l$ 生成无重无漏的读取项（几何一致且原写者仍在同片组时直读原 owner，否则由同片最小 rank 读取后组内广播）。
   - **MXFP8 双表示落盘与高精刷新**：在 `FSDP2 + Hyper DCP + MXFP8` 组合下（唯一豁免 `--save-bf16-model` 的 `fp8_param_gather` 持久化路径），模型键保存 **FP32 主权重**，同时附加仅含**前向方向** `data/scale` 的 `.mxfp8` 辅助项（尺度分块坐标沿量化轴满足 `offset` 与 `size` 整除 `32` 后除以 `32`，例如 $64 \times 96$ 逻辑权重对应行尺度 $64 \times 3$ 或列尺度 $2 \times 96$）。加载恢复时，[`requantize_loaded_weights_to_params`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/checkpoint_adapter.py#L238) 直接从载入的高精 FP32 键重新量化刷新常驻 MXFP8 计算权重。
   - **MTP 预测头弹性迁移**：设副头数 $H = \text{mtp\_num\_total\_tokens} - 1$，在主干层数 $\text{num\_layers} - H$ 不变的前提下，[`mtp_checkpoint.py`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/mtp_checkpoint.py#L53) 支持通过 FQN 重映射增删复制预测头（如副头数 `2 -> 3` 可指定源头映射 `(2, 1, 2)`，通常配合 `--no-load-optim`）。

```mermaid
sequenceDiagram
    participant TRN as 主训练进程NPU与CPU
    participant WRK as 后台异步持久化进程与LOCAL_RANK0
    participant SFS as SFSTurbo共享文件系统
    participant LD as 跨拓扑续训加载规划器
    TRN->>TRN: 同步主机暂存耗时S合并VPP名空间并深拷贝FP32主权与优化器至Host
    TRN->>WRK: 派生单飞后台任务而主进程继续训练且暴露开销仅为S加超出部分
    WRK->>SFS: LOCAL_RANK0汇总FINAL_PLAN且各Rank写safetensors分片与.metadata
    WRK-->>TRN: 子进程写完并成功join确认
    TRN->>SFS: Rank0仅在落盘成功后发布latest_checkpointed_iteration.txt且末步强制同步
    SFS->>LD: 续训按语义gate与up及逐维交集重切分DTensor并重刷MXFP8计算权重
```

#### 适用场景与边界条件

- **优化器跨拓扑限制与多步权重合并边界**：虽然模型权重支持灵活重切分，但 [`_validate_dcp_optimizer_load`](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/high_availability/checkpointing.py#L131) 明确拒绝 DDP + `DistributedOptimizer` 改变 `TP/EP/PP/VPP`、拒绝 FSDP2 的 `EP` 在 `1` 与 `>1` 间切换或专家从 3D 转 2D 时直接恢复优化器状态（此类变拓扑须加 `--no-load-optim`）。此外，离线多步权重平均工具 `tools/merge_ckpt/`（注意其 `linear_decay` 策略对线性累计曲线做差分归一化后，$n$ 份输入的实际权重各约为 $1/n$ 等权！）产出的仅是推理/评估模型模板，**绝不能充当一致的优化器断点续训源**。
- **数据游标联动核查**：多模态 `resume_from_unique_ids.py` 的 JSON 记录在异步持久化完成前写出，且本提交源码中读取函数尚未自动接入消费主链——变更 `DP`、worker 数或数据配比续训时，必须同时校验 tracker、`.metadata`、全部分片以及实际抽出的首个训练 batch 样本 ID，不可仅凭目录存在推断精确续训。

#### 在框架与系统中的使用方式

生产持久化配置 `--save SFS_PATH --save-interval SAVE_INTERVAL --use-hyper-dcp --dcp-async-save`，高可靠性校验附加 `--dcp-param-check error`。在 AutoTango 中对应 `ATOM-PANGU-TRAIN-16-HYPER-DCP-ASYNC-RESHARD`（在 TorchTitan 迁移试验中映射抢占容错位 `options.torchft_preemption: true, options.torchft_last_words: true`，原生开关按上述 DCP 参数核验）、教训 `LL-PANGU-TRAIN-008`、4 项护栏 `guard_pangu_train_dcp_*` 以及回归集 `REGR-PANGU-TRAIN-008-PUBLISH` 与 `REGR-PANGU-TRAIN-008-RESHARD`。

---

## 6. AutoTango FSIR 跨框架映射、可执行护栏与实机验收闭环

为了将 `openPangu-training-system`（固定提交 [`dda5cba74d68`](https://atomgit.com/openpangu/openPangu-training-system/commit/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6)）在 505B 预训练与昇腾 950 超节点上沉淀的工程规律纳入 AutoTango 的自动化检索、变异重写与静态防呆闭环（详见 [4.2 全栈知识库、Atom 与 7-Slot 护栏](../04-rsi-architecture/02-knowledge-base-and-guards.md)），上述 16 项核心机制已被结构化编码为知识库种子资产 `autotango/assets/training/seeds/openpangu/training_atoms.json` 与 `training_lessons.json`：**共 16 条系统层原子（`ATOM-PANGU-TRAIN-01..16`）、8 条已验证防呆教训（`LL-PANGU-TRAIN-001..008`）、33 项 `FSIR` 字段编辑、47 个条件护栏名（`guard_pangu_train_*`）、46 条原子间耦合/互斥边（`requires / binds / shares / excludes`），精确锚定上游 134 个源码与设计文件的 260 处符号行号，并全部通过 22 组「原子 × Profile」`EvoTrain._apply_atom_edits -> FSIR.rebuild -> ConstraintEngine` 往返校验与 17 项 `REGR-PANGU-TRAIN-*` 回归测试。**

```mermaid
flowchart LR
    REPO["openPangu-training-system @ dda5cba74d68 (134个文件260处源码锚点 + 22页昇腾950报告)"] --> SEED["16 条系统原子 ATOM-PANGU-TRAIN-01..16 与 8 条教训 LL-PANGU-TRAIN-001..008"]
    SEED --> EDIT["EvoTrain 施加 33 项编辑并经 FSIR.rebuild 重建进程组、算子图与 step_tokens"]
    EDIT --> ADP["跨框架适配器投影 (MindSpeed / TorchTitan-NPU: 11组 ready, 11组 partial)"]
    SEED --> GRD["47 个可执行护栏 guard_pangu_train_* (拦截错误网格、方向失配与未落盘发布)"]
    GRD --> REGR["17 项函数级回归证据 REGR-PANGU-TRAIN-001..008 与实机三断点演练闭环"]
    ADP --> REGR
```

在跨框架迁移时必须注意两项 `FSIR` 抽象边界：第一，`FSIR.rebuild` 中的 `tune_op` 会依据全局调度信息重算集合通信 dtype，若直接在 IR 上把全部 `AllGather` 强改为 FP8 或把全部 `ReduceScatter` 强改为 FP32，既会在重建时被覆盖，又会污染非权重收集（如文本长度、路由计数或混合角色通信）——因此**双轴 `data + scale` 配对与 FP32 梯度求和归约一律在 `guard_pangu_train_*` 护栏层强约束**；第二，现有 `mindspeed` / `torchtitan_npu` 适配器对 22 组场景的导出回读（`lower -> readback`）有 **11 组 `ready`、11 组 `partial`**（例如 `FSIR v1` 尚未原生建模 `MemFabric` 对称内存池协议或 Hyper DCP 异步子进程字段），表 6-1 完整列出了全部 16 条原子的映射契约与验收回归定位。

**表 6-1：`openPangu-training-system` 16 条系统优化原子、FSIR 编辑、关联教训与护栏全量映射总表**

| 系统原子编号 (`ATOM-PANGU-TRAIN-*`) | 正文章节 | 所属层级 | 核心 `FSIR` 编辑动作 | 适配器回读状态 | 关联教训与代表性护栏 / 回归证据 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `01-LEGO-SCHEDULE-BRIDGE` | `2.1` | `sched` | `micro_tokens: 65536->32768`, `async_save_on_cpu: true` | 双端 `partial` | `LL-001` · `guard_pangu_train_lego_lcm_and_grad_slices` · `REGR-001-LCM/BRIDGE` |
| `02-HYPER-FSDP-HYBRID-PREFETCH` | `2.2` | `parallel` | `pp: 2->1`, `fsdp: hsdp`, `dp_shard: 16`, `expert_shard/rep: 2/8`, 双 `overlap: true` | TT `partial` | `LL-002` · `guard_pangu_train_hsdp_dual_mesh_and_drain` · `REGR-002-MESH/FIFO` |
| `03-MXFP8-SCALE-POLICY-MONITOR` | `3.1` | `kir` | `options.quant_recipe: "mxfp8"` | TT `ready` | `LL-003` · `guard_pangu_train_mxfp8_scope_and_scale` · `REGR-003-POLICY/MONITOR` |
| `04-MXFP8-RESIDENT-DIRECTIONAL-AG` | `3.2` | `comm` | `comm.overlap_param_gather: true`（受 64 行与双轴真值表约束） | TT `partial` | `LL-004` · `guard_pangu_train_mxfp8_axes_and_recompute` · `REGR-004-DIRECTIONS/ALIGN` |
| `05-ROUTED-MXFP4-QAT-ON-MXFP8` | `3.3` | `kir` | `options.quant_recipe: "mxfp8" -> "moe_mxfp4_qat"`（与 `08` 互斥） | TT `ready` | `LL-003` · `guard_pangu_train_mxfp4_routed_standard_gmm` · `REGR-003-QAT` |
| `06-ROUTER-FP32-BIAS-AUTOFUSE` | `3.4` | `graph` | `graph.mode: "compile"`, `graph.backend: "inductor"`（原生 `ascendc`） | TT `ready` | `LL-003` · `guard_pangu_train_router_unbiased_sigmoid_weights` |
| `07-FSDP-MUON-NS-OWNER` | `4.1` | `sched` | `sched.optimizer: "adamw" -> "muon"`（独立算法方案评估） | TT `ready` | `LL-002/007` · `guard_pangu_train_muon_whole_matrix_owner` |
| `08-MEGAMOE-HMC-FUSED-ROUTED` | `4.2` | `comm` | `comm.dispatcher: "hmc"`, `ep_overlap: "off"`, 清空两项冲突 EP pass | TT `ready` | `LL-003` · `guard_pangu_train_megamoe_native_mxfp8_contract` |
| `09-ENGRAM-D1SHARD-OWNER-POOL` | `4.3` | `sched` | `sched.accum: 8 -> 1`（同步放大微批，与 `01`、`16` 互斥） | TT `ready` | `LL-008` · `guard_pangu_train_engram_one_backward_per_table` |
| `10-MHC-PRE-SINKHORN-POST` | `4.4` | `sched` | `recompute: "selective"`, `recompute_policy: "dsv4_mhc"` | 双端 `partial` | `LL-004` · `guard_pangu_train_mhc_branch_join_and_saved_state` |
| `11-DSA-LIGHTNING-INDEXCACHE` | `4.5` | `kir` | `varlen_layout: "tnd"`, `comm.overlap_grad_reduce: false` | 双端 `partial` | `LL-005` · `guard_pangu_train_dsa_causal_topk_and_cache` |
| `12-HCCL-CCU-DOMAIN-BUDGET` | `4.6` | `comm` | `comm.ep.engine: "CCU_SCHED"`, `comm.tp.engine: "CCU_MS"` | 双端 `ready` | `LL-002` · `guard_pangu_train_ccu_domain_budget` |
| `13-LONG-CONTEXT-KVCP-Q-BALANCE` | `2.3` | `parallel` | `parallel.cp: 1 -> 4`, `parallel.cp_algo: "kvallgather"` | 双端 `partial` | `LL-005` · `guard_pangu_train_kvcp_document_scoped_splits` · `REGR-005-PAIR/TOKEN` |
| `14-DP-PACKED-LPT-FASTVIT-REORDER` | `2.4` | `sched` | `sched.micro_tokens: 8192 -> 4096`（文本 4K `MBS: 2 -> 1` 对齐交错步长） | 双端 `ready` | `LL-006` · `guard_pangu_train_dp_sampler_bijection_and_layout` · `REGR-006-TEXT/FASTVIT` |
| `15-MINDIO-STEP-RECOVERY-MIRRORS` | `5.1` | `parallel` | `parallel.dp_shard: 16 -> 8`, `options.npu_deterministic: true` | TT `partial` | `LL-007` · `guard_pangu_train_ha_replica_and_commit_boundary` · `REGR-007-MIRROR/COMMIT` |
| `16-HYPER-DCP-ASYNC-RESHARD` | `5.2` | `sched` | `torchft_preemption: true`, `torchft_last_words: true`（原生配 Hyper DCP） | TT `partial` | `LL-008` · `guard_pangu_train_dcp_publish_after_persist` · `REGR-008-PUBLISH/RESHARD` |

**超节点实机单变量消融与高可用验收标准规程**

1. **锁定确定性基线与训推对齐门禁**：固定软件版本、词表、数据 ID、随机种子与并行网格，按需开启昇腾 950 确定性等级（`ops_device.py` 中 batch-invariant matmul 为等级 `3`、仅 `use_deter_comp` 为等级 `1`），先跑 BF16 基线记录每步有效监督 tokens、全局归一化 Loss、梯度范数与路由分布；训推精度对齐使用 `Pure-Prefill` 模式与 `tools/precision_align/gate.py`（注意 `Pearson >= 0.999` 对正仿射缩放不敏感，必须同时并报 `atol/rtol = 1e-5` 最大绝对误差、`argmax` 一致率与 KL 散度）。
2. **正交单变量叠加测速（隔离监控插桩）**：依次单独切换白名单 MXFP8、权重常驻与双轴方向按需收集、HSDP `4/4` 预取与 FIFO 延迟归约、CCU 域配比与 MegaMoE，**正式测速时关闭 `--enable-low-precision-monitor` 与 MegaMoE 内部 profiling 回调**，按统一 MFU 口径（注明分子是否剔除 Muon NS FLOPs、长序列是否采用 `mask_compress` 实际分段 FLOPs）采集预热后稳定段的步时中位数/P99、峰值 HBM、锁页内存及暴露 `AG / RS / A2A` 耗时；切换到 512K 时必须独立标定 GBS、CP 与文档长度分布，严禁直接外推 4K 比例。
3. **三断点故障注入演练**：在独立测试作业上分别对「优化器提交屏障前（验证同片邻居 `< 1 min` Step 快恢且样本零重零漏）」、「优化器写入中途（验证旧恢复点已失效、绝不二次叠加梯度并安全回退持久 Checkpoint）」以及「Hyper DCP 后台子进程写盘中途（验证子进程异常时绝不提前发布 `latest_checkpointed_iteration.txt`）」做三次穿刺验收，核对恢复后首个有效步（`StartupTrace.first_valid_step`）的样本 ID 与梯度一致性。

**上游权威文档与源码索引（`openPangu-training-system` @ `dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6`）**

- **主源技术报告与全局架构**：
  - [《昇腾 950 超节点 openPangu 高性能低精训练系统》22 页技术报告 PDF](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/%E6%98%87%E8%85%BE950%E8%B6%85%E8%8A%82%E7%82%B9openPangu%E9%AB%98%E6%80%A7%E8%83%BD%E4%BD%8E%E7%B2%BE%E8%AE%AD%E7%BB%83%E7%B3%BB%E7%BB%9F.pdf#page=1) · [系统架构设计说明书（中文）](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/system_architecture_design.md#L64) · [505B-A18B 4K 模型/加速/训练基准 YAML](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/config/llm/moe_505B_A18B/model_moe_505B_A18B_seq_4K.yaml#L18)
- **异构并行、混合分片与长序列数据均衡**：
  - [异构并行（LEGO）特性设计说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/parallel/%E5%BC%82%E6%9E%84%E5%B9%B6%E8%A1%8C%EF%BC%88LEGO%EF%BC%89%E7%89%B9%E6%80%A7%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L33) · [ScheduleBridge 实现 (`bridge.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/data_pipeline/datamanager/bridge.py#L13) · [编码器特征 Swap 说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/memory/LEGO%E6%9E%B6%E6%9E%84%E4%B8%8B%E7%BC%96%E7%A0%81%E5%99%A8%E7%89%B9%E5%BE%81swap%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L31)
  - [Hyper Parallel 版本 FSDP 特性设计说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/parallel/Hyper%20Parallel%E7%89%88%E6%9C%ACFSDP%E7%89%B9%E6%80%A7%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L19) · [反向 ReduceScatter 流水深度可配说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/communication/fsdp2%E5%8F%8D%E5%90%91reduce_scatter%E6%B5%81%E6%B0%B4%E6%B7%B1%E5%BA%A6%E5%8F%AF%E9%85%8D%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L89) · [KV-CP 负载均衡特性说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/parallel/KV-CP%E8%B4%9F%E8%BD%BD%E5%9D%87%E8%A1%A1%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L32) · [Token 级 KV-CP 均衡 (`token_kvcp_balance.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/context_parallel/token_kvcp_balance.py#L28)
  - [文本 DP 均衡重排工具 (`generate_index_map.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/tools/dp_data_balanced_rearrange/generate_index_map.py#L12) · [FastViT 离线均衡重排 (`fastvit_offline_rearrange.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/tools/fastvit_dp_balanced_rearrange/fastvit_offline_rearrange.py#L175) · [全局损失归一化 (`loss_normalization.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/training/loss_normalization.py#L44)
- **微缩放低精度、QAT 与 MoE 路由加速**：
  - [细粒度低精度训练控制说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/model_algorithm/low_precision/%E7%BB%86%E7%B2%92%E5%BA%A6%E4%BD%8E%E7%B2%BE%E5%BA%A6%E8%AE%AD%E7%BB%83%E6%8E%A7%E5%88%B6%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L20) · [Hyper FSDP 支持 MXFP8 设计说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/model_algorithm/low_precision/Hyper%20FSDP%E6%94%AF%E6%8C%81lMXFP8%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L1) · [FSDP 双轴适配器 (`fsdp_adapter.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/low_precision/fsdp_adapter.py#L91) · [低精采样监控 (`low_precision_monitor.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/monitor/low_precision_monitor.py#L56)
  - [量化感知训练（QAT）算法设计说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/model_algorithm/structure/%E9%87%8F%E5%8C%96%E6%84%9F%E7%9F%A5%E8%AE%AD%E7%BB%83%EF%BC%88QAT%EF%BC%89%E7%AE%97%E6%B3%95%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L32) · [DSA KV Cache QAT 特性说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/model_algorithm/low_precision/DSA_KV_Cache_QAT%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L13) · [专家负载均衡特性说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/model_algorithm/moe/%E4%B8%93%E5%AE%B6%E8%B4%9F%E8%BD%BD%E5%9D%87%E8%A1%A1%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L146)
- **昇腾 950 超节点加速与万卡高可用**：
  - [Muon 特性设计说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/model_algorithm/structure/Muon%E7%89%B9%E6%80%A7%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L442) · [`FsdpMuon` 实现 (`muon.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/optimizer/muon.py#L657) · [MegaMoE 特性说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/parallel/MegaMoE%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L31) · [Engram `d1shard` 实现 (`d1_shard_embedding.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/models/transformer/engram/d1_shard_embedding.py#L15)
  - [MHC 融合算子说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/computation/MHC%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L35) · [DSA 算法设计说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/model_algorithm/attention/DSA%E7%AE%97%E6%B3%95%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L20) · [HCCL 展开模式 (`parallel_state.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/distributed/parallel_state.py#L231)
  - [Step 级快速恢复特性说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/availability/step%E7%BA%A7%E5%BF%AB%E9%80%9F%E6%81%A2%E5%A4%8D%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L22) · [`TFTUpdateManager` 提交屏障 (`tft_update_manager.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/high_availability/elastic_training/tft_update_manager.py#L25) · [Hyper DCP 权重保存加载特性说明书](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/docs/zh/design/availability/Hyper_DCP%E6%9D%83%E9%87%8D%E4%BF%9D%E5%AD%98%E5%8A%A0%E8%BD%BD%E7%89%B9%E6%80%A7%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L524) · [异步持久化发布 (`async_persist.py`)](https://atomgit.com/openpangu/openPangu-training-system/blob/dda5cba74d6894c13ed1fa05d88ac8cc218cb4e6/PanGu/hyper_parallel/core/distributed_checkpoint/async_persist.py#L406)
