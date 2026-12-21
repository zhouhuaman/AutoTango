# AutoTango v3.0：昇腾 NPU 语言无关算子自动生成与异构多 Agent 协作统一平台

> **核心架构哲学**：*DSL（`TileLang`、`Triton-Ascend`、`AscendNPU-IR`）只是表层语法投影；底层硬件物理不变量、形式化知识分级治理与 Code-as-Harness 异构多 Agent 协同才是可持续复用的核心资产。*

`AutoTango v3.0` 将单算子 RSI 进化底座（`Core`）、异构多 Agent 协作编排（`Swarm`）与零敏感信息可视化遥测（`Studio`）彻底合而为一，全部采用**纯 Python 3.9+ 标准库实现（零外部第三方依赖）**：
1. **Layer 1 · Core RSI 底座（`Tango-KIR` 350+ 原子 · `L0-L4` 知识成熟度 · `LL-XXX` 教训库 · `E2/E4/E5` 评测公理）**：
   - 将 **16 大昇腾生态开源算子库**与 **60 个昇腾 950DT 算子实战 RSI 经验**编译为跨语言 `Tango-KIR`，引入 `L0_EPISODE → L4_STANDARD` 五级知识成熟度与 7 槽位 `LL-XXX` 失败教训台账；
   - 落地评测公理 **`E2`**（多维不可抵消硬一票否决）、**`E4`**（线上 Hidden 失败自动代谢为本地回归探针与 `LL-XXX`）与 **`E5`**（防记忆污染门禁，拦截无实测证据的自我宣称污染知识库）；
   - `Tango-EGIR` 进化树 + `MetaEvolutionAOS` 元进化 + 虚实双环验证（上板前 EE1017 `>248KB` UB 门禁 / 低精度仿真 / CostModel × 上板后 `msprof` 8-CSV 解析）+ `<=1.2KB` Worker 桥接。
2. **Layer 2 · Swarm 异构多 Agent 协作层（`autotango/swarm/`）**：
   - **声明式 SOP 泳道（`SOP_LANES`）+ `Code-as-Harness` 摩擦账本（`FrictionLedger`）**：同类摩擦复现 `>=2` 次自动升级为代码护栏（附带多算子 ZIP 打包 AST 导入校验 `verify_bundle_imports`）；
   - **结构化跨模型交接包（`StructuredHandoffPackage`）+ 无偏 `FreshContextReviewer`**：在打 ZIP 前以全新无历史上下文状态执行 Hidden 红旗预审（严格定位为 Finding Generator，绝不越权审批）；
   - **异构配额感知路由器（`QuotaAwareSwarmRouter`）**：内置「`3x` 高吞吐快车 + `1x` 深度专家」拓扑与 `82% P1 / 92% P0` 专家配额保护护栏。
3. **Layer 3 · Studio 统一观测驾驶舱（`autotango/studio/`）**：
   - 一键 `python3 -m autotango studio` 启动统一观测台，并对外提供零敏感信息的 `/api/autotango/v3` 遥测接口（可独立运行，也可无缝桥接 TriBody-Ascend 3D 轨道工作台）。

---

## 一、`AutoTango v2.1` 全景数据流架构

```mermaid
flowchart TD
    subgraph ECO["16 大昇腾生态算子库与知识源"]
        E1["CANNbot-knowledge & Skills\n(P1..P160 Playbook + §5.2 证伪表)"]
        E2["DeepSeek 昇腾 950 生产系\n(DeepInfer 34核 / TileKernels / DeepGEMM / FlashMLA / DeepEP)"]
        E3["华为 CANN 官方仓与编译系\n(ops-transformer/nn/math/cv · cann-samples · CATLASS · PyPTO · CANNBot-DSL)"]
        E4["TileLang 950 / Triton / 框架系\n(tile-ai/tilelang · FlashQLA · FlagGems · vLLM-Ascend · MindSpeed)"]
    end

    subgraph P1["支柱一：Tango-KIR 统一知识库 (kb/)"]
        KIR["227+ KnowledgeAtomIR 五元组\n(语义签名 · 瓶颈触发器 · 抽象调度代数 · ⛔证伪禁区 · 三后端投影)"]
        ADP["三后端投影适配器\nTileLang 0.1.15 | Triton-Ascend | AscendNPU-IR (BiShengIR hfusion+hivm)"]
    end

    subgraph P2["支柱二：Tango-EGIR 进化引擎 (evolution/)"]
        EGIR["RSIGenome 分治调度树\n(RouterNode -> Tiny / Mid / Large 子树 + 不可变安全护栏)"]
        AOS["MetaEvolutionAOS 元进化\n(自适应遗传算子信用分配 + BiShengIR Pass 协同进化)"]
    end

    subgraph P3["支柱三：虚实双环验证反馈 (verification/)"]
        PRE["内环：上板前毫秒级预检\n1. 编译与 UB/6KB栈门禁  2. 低精度与20x脏缓冲仿真  3. 解析型物理 CostModel"]
        MSP["外环：MsprofReportParser\n(解析 msprof 8 大 CSV / kernel_details.csv -> 瓶颈归因与 CostModel 校准)"]
    end

    subgraph P4["支柱四：自动长短期记忆与 Worker 桥接 (memory/ & worker_bridge.py)"]
        STM["短期记忆 ShortTermMemory\n(当场禁忌表 SessionTaboo + <=4KB 省流上下文)"]
        LTM["长期记忆 LongTermMemory\n(跨算子演化轨迹 + LearnedAntiPattern)"]
        WB["线上 Worker 调度桥接\n(worker-hint <=1.2KB 前馈注入 / worker-feedback 自动结晶入库)"]
    end

    E1 & E2 & E3 & E4 -->|"编译吸收"| KIR
    KIR --> EGIR
    AOS --> EGIR
    EGIR --> ADP --> PRE
    PRE -->|"筛除劣质候选\n毫秒级驱动内环"| EGIR
    PRE -->|"优胜者上板"| MSP
    MSP -->|"驱动下一轮 KIR 变异"| STM
    STM --> EGIR
    STM -->|"突破自动巩固"| LTM
    WB <--> LTM
    LTM -->|"自动结晶新 KIR-RSI-* 原子\n贝叶斯更新 Beta(α, β)"| KIR
```

---

## 二、快速上手（纯 Python 标准库，零外部依赖）

```bash
git clone https://gitcode.com/zhou_huaman/AutoTango.git
cd AutoTango

# 1. 查看 v2.1 全景看板（硬件规格、三后端、227+ Tango-KIR 生态分布、LTM 记忆、60 算子 1200 算例瓶颈）
python3 -m autotango stats

# 2. 检索指定算子匹配的跨生态 Tango-KIR 知识原子（CANNbot + DeepInfer + TileKernels + CANN + 历史 FA 蒸馏等）
python3 -m autotango query-kir --op MoeReRouting
python3 -m autotango query-kir --op LactTttChunk --bottleneck MULTI_KERNEL_CHAIN
python3 -m autotango query-kir --op FlashAttentionScoreGradEnhance --arch 910B2

# 2.1 重新蒸馏历史昇腾 FlashAttention 方案与代码知识（910A TIK / TiledSelfAttention /
#     TurboAttention / GradTurboAttention / FP8 Attention / AscendNPU-IR 调优开关）
python3 -m autotango ingest-history

# 2.2 重新蒸馏昇腾 950DT / TileLang 0.1.15 / Triton-Ascend 实战硬件不变量与避坑规律（7 大知识组 32 条 KIR）
python3 -m autotango ingest-field-kb

# 3. 执行上板前编译合法性 + 低精度对抗仿真 + 解析型物理 CostModel 毫秒级预检
python3 -m autotango precheck --op MoeReRouting --backend tilelang --arch 950DT
python3 -m autotango precheck --op MhcPostGrad --backend ascend_npu_ir --arch 950DT

# 4. 运行完整自演进 RSI 会话（自动演化 Tango-EGIR -> 内环预检 -> 自动构建短/长期记忆 -> 自动结晶新知识入库！）
python3 -m autotango run-rsi --op MoeReRouting --backend tilelang --rounds 3
python3 -m autotango run-rsi --op MhcPostGrad --backend ascend_npu_ir --rounds 3

# 5. 解析上板实测 msprof 目录（8 大 CSV）或 kernel_details.csv，自动输出下一轮调优处方
python3 -m autotango parse-msprof --input <path_to_OPPROF_dir_or_kernel_details_csv> --op MoeReRouting

# 6. 线上多 Worker 打榜流水线集成（<=1.2KB 极致省流前馈提示注入 + RESULT.md 自动回写结晶）
python3 -m autotango worker-hint --op LactTttChunk --backend tilelang
python3 -m autotango worker-feedback --op RmsNorm --result-file <path_to_RESULT.md>

# 7. v3.0 新增：Fresh-Context Hidden 红旗预审、LL-XXX 教训库、Code-as-Harness 摩擦账本与统一 Studio 遥测
python3 -m autotango fresh-review --file <path_to_candidate.py>
python3 -m autotango lessons --archetype attention
python3 -m autotango friction
python3 -m autotango studio --snapshot

# 8. 运行全套 35+ 项端到端单元测试与 Zero-Secret/Zero-PII 安全审计
python3 -m unittest discover -s autotango/tests -v
```

---

## 三、已吸收的 16 大昇腾生态算子库分布（`kir_knowledge_base.json`）

| 生态血统标签 (`provenance`) | 覆盖开源算子库 / 知识源 | 典型吸收能力 |
|---|---|---|
| `cannbot_knowledge` & `cannbot_skill` (110 条) | `cann/cannbot-knowledge`、`cann/cannbot-skills` | AscendC `P1..P160` 性能优化 Playbook、Triton FA Phase 4 优化与 `§5.2` 证伪死路表、Roofline/Profiling 规范 |
| `deepgemm_flashmla_deepep` (26 条) | `DeepGEMM-Ascend`、`FlashMLA`、`DeepEP-Ascend`、`DeepSelect` | `1C2V` `MMA_M=32` 分形对齐、`MX UE8M0` MTE1→L0 侧信道反量化、`FixPipe` 14 模式出口融合、压紧 TopK、UB Padding |
| `deepinfer_tilelang` (18 条) | `deepseek-ai/DeepInfer` (`tilelang_ops/asc` 34 核) | `T.Persistent(num_stages=4)` + 多版本环、`S.vexpdif`、寄存器 sticky-bit FP4/FP8 量化、单核融合 `RMSNorm+RoPE+Quant+KV` |
| `cann_samples_950_stories` & `cann_ops_*` (21 条) | `cann/cann-samples` (13 专题)、`ops-transformer`、`ops-nn`、`ops-math`、`ops-cv`、`op-plugin` | 950 RegBase & Cube 13 大性能 Story、`arch35` Host 静态切分、`MemLevel::LEVEL_2` L2 常驻语义 |
| `tilelang_950_native` & `deepseek_tilekernels` (13 条) | `tile-ai/tilelang`、`deepseek-ai/TileKernels`、`QwenLM/FlashQLA`、`tilelang-ascend` | KDA/Mamba Chunk-Scan、`vdiv(ftz_true)`、`StridedTensor` RoPE、⛔ A2/A3 `T.alloc_ub` vs 950 方言隔离红线 |
| `cannbot_dsl` / `pypto_catlass` / `triton_flaggems_*` (14 条) | `CANNBot-DSL`、`CATLASS`、`PyPTO`、`Triton-Ascend`、`FlagGems`、`vLLM-Ascend`、`MindSpeed`、`ATB` | `RingBuffer` FIFO 空半区禁跳防死锁、`flag_id<=15` 守卫、`L0C→UB` 直通、原子级代数/Tiling 结构复用准则 |
| `autotriton_v6_kkb` & `rsi_crystallized` (25+ 条) | `AutoTriton_v6` + 60 算子实战 + 在线 Worker 自演进结晶 | 20 条基础基因 + 每次调优实战自动结晶并持续增长的 `KIR-RSI-*` 新生知识原子 |
| `ascend_history_fa` (75 条) | 历史昇腾 FlashAttention 方案/代码蒸馏（910A TIK FA v1/v2、TiledSelfAttention、TurboAttention/Short/Long、GradTurboAttention、Vector→Cube 代数、EXP 精度分层、FP8 FlashAttention 与 AscendNPU-IR 编译器调优） | 11 大知识组：FracNZ/UB 预算 Tiling、Q-Outer UB 常驻、Next-K 预取、Cube 单矩阵行归约、GQA 合轴与分块 Sync、L2 空间换时间、Backward 反读改写/原子累加、FP8 分块反量化与 dS 标量量化、AscendNPU-IR multibuffer/sync_solver/compile_hint 调优表 |
| `ascend_950dt_field_kb` (32 条) | 昇腾 950DT 60 算子实测总结（TileLang 0.1.15 SIMD/VF + Mixed CV Cube + Triton-Ascend + BiShengIR 同步流水 + L2/GM 消融 + 算法核范式 + 评测隔离护栏） | 7 大知识组：SIMD/VF 零拷贝向量化与宽指令、Cube `1C2V` / `T.gemm_v0` / `L1->L0->UB` 与 64x64 硬件分块、Triton-Ascend 950DT 语法/编译约束、Cross-Core `507034` 死锁与 `S.set_flag` 流水、L2/原子/UB 消融证伪、并行扫描/直方图/分治核范式、脏缓存/重复评测/隔离安装验证护栏 |

---

## 四、与 `Tango-ASIR` 一等方言编译器底座协同（AscendNPU-IR / 950DT）

`AutoTango` 与配套编译器仓 [**Tango-ASIR v2 (`v0.2-dialect`)**](https://gitcode.com/zhou_huaman/Tango-ASIR)（基于 `AscendNPU-IR master@09a80f8` 建设的独立一等 MLIR 方言 `Dialect/TangoASIR` 与独立编译分支 `CompileFlow::TangoASIR`，对上游 9 个核心 HIVM 文件 **零侵入**）构成 **CAKE 编译器–Agent 内外双环协同演进** 闭环：

- **前端 `@tango.jit` 显式路由 & 双向 IR 映射（`autotango/evolution/asir.py`）**：
  - 普通 `@triton.jit` 走 100% 原版默认栈（12/12 二进制逐字节一致）；带 `@tango.jit` / `@triton.tango_jit(...)`（或零改动 `--compile-flow=tango-asir`）自动进入 `CompileFlow::TangoASIR`；
  - `TangoASIR`（5-Tuple 强类型调度基因组）↔ `Tango-KIR`（`apply_kir_atom_to_asir()`），已结晶 3 条 950DT 实证原子：`KIR-RSI-ASIR-950DT-STRUCTURAL-SKEW-TCB`、`KIR-RSI-ASIR-950DT-FP8-SCALE-REASSOC-VF-ALLOP` 与 **`KIR-RSI-ASIR-950DT-C310-FIXPIPE-UB-VECV1-ALLOP`**；
  - `to_tango_plan_mlir()` 直接导出 v2 强类型 `tango.plan @main { pipeline = #tango.pipeline<skew>, ... }`，`parse_compiler_schedule_report()` 回流 8-Gate 门禁与 FP8/AVE `TangoCostModel` JSON；
  - `AscendNPUIRAdapter.project_asir()`（`autotango/kb/adapters/ascend_npu_ir_adapter.py`）一键投影 MLIR 调度与编译参数。
- **950DT FP8 FlashAttention 真机验证（45/45 全尺寸精度 PASS，零改动 Triton 源码）**：在 `Ascend950DT_9582`（32 AIC / 64 AIV）上，相比同版默认 Master 2.1（M）实现 **Forward Causal 1.37×（197.4 TFLOPS）/ Forward Non-Causal 1.44×（240.8 TFLOPS，msprof 实测 AIV VF 活跃耗时下降 31.4%）/ Backward 1.81×（297.3 TFLOPS，修复 896B UB 溢出）**；相比原版 Bundled 1.0 达 **1.68×–2.55×**。完整双栈架构图、v2 方言文档与复现脚本见 [**Tango-ASIR**](https://gitcode.com/zhou_huaman/Tango-ASIR)。

详细架构规范请参见 [ARCHITECTURE.md](./ARCHITECTURE.md)。
