# AutoTango v2.1：面向昇腾 NPU 的语言无关算子自动生成与全生态 RSI 自演进底座

> **核心架构哲学**：*DSL（`TileLang`、`Triton-Ascend`、`AscendNPU-IR`）只是表层语法投影；底层硬件物理不变量（Hardware Invariants）与规范化调度变换（Canonical Schedule Transformations）才是可跨语言复用的算子调优本体资产。*

`AutoTango v2.1` 继承自 `AutoTriton_v6 / v6.1-lite`（`CONTRACT`、`M0`、`ROUTES`、`S0→S3` 渐进合成、`F1/F2/F3` 归因），重构升级为**纯 Python 3.9+ 标准库实现（零外部第三方依赖）**的编译器-Agent 协同进化底座：
1. **统一知识中间表示 `Tango-KIR`（内置 `227` 条五元组知识原子）**：将 **16 大昇腾生态开源算子库与知识源**（`CANNbot-knowledge`、`CANNbot-skills`、`DeepInfer`、`deepseek-ai/TileKernels`、`tile-ai/tilelang`、`DeepGEMM-Ascend / FlashMLA / DeepEP / DeepSelect`、华为官方 CANN `ops-transformer / ops-nn / ops-math / ops-cv / cann-samples 13 大性能专题`、`CATLASS`、`PyPTO`、`CANNBot-DSL`、`Triton-Ascend / FlagGems / vLLM-Ascend / MindSpeed / ATB`）与 **60 个昇腾 950DT 算子（1,200 算例）实战 RSI 经验** 统一编译为跨语言形式化知识资产；
2. **专用 RSI 进化基因组 `Tango-EGIR` + 二阶元进化 `MetaEvolutionAOS`**：层次化分治调度语法树支持跨路线区间子树杂交与 `KIR` 定向结构变异，且进化算法本身的变异算子采样权重随实战自适应演化；
3. **虚实双环验证反馈（上板前预检 + CostModel 内环 × 上板后 `msprof` 解析外环）**：上板前毫秒级执行 AST/MLIR 编译资源门禁（UB/L1/6KB 栈/32B 对齐）、IEEE FP16/BF16 精度与 `20x` 脏缓冲仿真、以及标定 **128MB L2 驻留拐点与 HBM 读写争用公式** 的解析型物理 `CostModel`；上板后原生解析 `msprof op` **8 大 CSV** 与 47 列 `kernel_details.csv` 驱动下一轮定向进化；
4. **全自动长短期记忆与知识自结晶闭环（`AutoTangoRSISession` & `worker_bridge`）**：算子生成/调优任务中自动维护短期记忆与禁忌表、自动巩固跨算子长期记忆，并将高增益突破**自动结晶为新 `KIR-RSI-*` 知识原子沉淀回知识库**。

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

# 2. 检索指定算子匹配的跨生态 Tango-KIR 知识原子（CANNbot + DeepInfer + TileKernels + CANN 等）
python3 -m autotango query-kir --op MoeReRouting
python3 -m autotango query-kir --op LactTttChunk --bottleneck MULTI_KERNEL_CHAIN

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

# 7. 运行全套 25 项端到端单元测试与 Zero-Secret/Zero-PII 安全审计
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

详细架构规范请参见 [ARCHITECTURE.md](./ARCHITECTURE.md)。
