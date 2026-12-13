# AutoTango：面向昇腾 NPU 的语言无关算子自动生成与 RSI 自演进底座

> **核心架构哲学**：*DSL（`TileLang`、`Triton-Ascend`、`AscendNPU-IR`）只是表层表达方式；底层硬件物理不变量（Hardware Invariants）与规范化调度变换（Canonical Schedule Transformations）才是可跨语言复用的算子调优本体资产。*

`AutoTango` 是在 `AutoTriton_v6 / v6.1-lite`（`CONTRACT`、`M0`、`ROUTE-SCORE`、`S0→S3` 渐进综合、`EVIDENCE`）基础上演进而来的下一代**语言无关算子自动生成与递归自我进化（Recursive Self-Improvement, RSI）底座**。全库采用**纯 Python 3.9+ 标准库实现（零第三方外部依赖）**，内置从 **60 个昇腾 950DT 实战算子（1,200 个基准算例）** 中萃取的因果瓶颈资产与 **20 条跨语言黄金经验/防坑基因**，原生支持向 **TileLang 0.1.15**、**Triton-Ascend** 与 **AscendNPU-IR（毕昇 BiShengIR `hfusion` + `hivm`）** 三大后端确定性投影与协同进化。

---

## 一、四大核心支柱架构

```mermaid
flowchart TD
    subgraph P3["支柱三：验证反馈与因果显微镜 (verification/)"]
        CP["Contract 契约解析器 (proto.yaml / 原地别名探测)"]
        MC["MsprofCausalMicroscope (20-case us, thw, nk, ps 瓶颈归因)"]
        S3["S0->S3 渐进门禁 & 20x 脏输出缓冲对抗探针"]
    end

    subgraph P1["支柱一：语言无关增强知识库 (kb/)"]
        HW["HardwareSpec (Ascend950DT 32AIC/64AIV | Ascend910B2)"]
        GB["GeneBank (14 条性能基因 G01..G14 + 6 条防坑守卫 AP01..AP06)"]
        AD["三后端投影适配器 (TileLang | Triton | AscendNPU-IR)"]
    end

    subgraph P2["支柱二：进化与编译器协同进化 (evolution/)"]
        SEL["因果瓶颈 Bayesian UCB / Thompson + 早停熔断器"]
        IR["CanonicalScheduleIR (Tiny / Mid / Large 多区间分治)"]
        CO["BiShengIR 调度 IR x PassChromosome 双层协同进化"]
        ME["(ShapeRegime x Bottleneck) MAP-Elites 精英档案"]
    end

    subgraph P4["支柱四：三级省流 RSI 记忆 (memory/)"]
        WM["Working Memory (<= 4096B COMPACT_BRIEF 省流简报)"]
        EM["Episodic Memory (episodic_ledger.jsonl + GenealogyDAG)"]
        SM["Semantic Memory (60 算子资产挖掘 + Beta 贝叶斯蒸馏)"]
    end

    CP --> IR
    MC -->|"F1/F2/F3 因果瓶颈"| SEL
    HW --> SEL
    GB --> SEL
    EM -->|"已证伪死路哈希拦截"| SEL
    SEL --> IR
    IR --> CO
    CO --> AD
    IR --> AD
    SEL --> WM
    MC --> WM
    AD --> S3
    S3 -->|"KEEP / DROP / HIDDEN_FAIL"| EM
    EM --> SM
    SM -->|"贝叶斯后验回写 Beta(α, β)"| GB
    EM --> ME
```

1. **增强知识库（`autotango/kb/`）—— 剥离 DSL 语法的三层知识解耦**
   - **L0 硬件物理规格（`HardwareSpec`）**：内置 `Ascend950DT`（32 AIC / 64 AIV 1:2 核比、248KB UB、512KB L1、128MB L2、`1.05μs` 单波启动地板 vs `6.50μs` 满核启动税、`SimdVF` 6KB 线程栈上限、A5 TLA 流水支持）与 `Ascend910B2`（24 AIC / 48 AIV、192KB UB、192MB L2）。
   - **L1 语言无关基因库（`G01..G14` 性能基因 + `AP01..AP06` 防零分守卫基因）**：包括 `<=64KB` 动态缩核单波零循环（`G01`）、多核链单次启动融合（`G02`）、契约合法原地消除 `2N` 搬运（`G03`）、整尾分离 + 128MB L2 多缓冲（`G04`）、多步迭代状态常驻 UB/寄存器（`G05`）、32-AIC Cube 矩阵卸载 + CV 异步流水（`G06`）、Halo 冗余加载去跨步 Barrier（`G07`）、UB 256-bin 直方图/基数选择（`G08`）、Online Tiled Softmax（`G10`）、CSR/UB 两级分段归约（`G11`），以及 **20 次脏输出缓冲重入核内清零（`AP01`）**、**低精度相减相消 FP32 累加守卫（`AP02`）**、**先夹紧下标防 `Inf*0=NaN`（`AP03`）**、**`SimdVF` `<6KB` 栈溢出守卫（`AP04`）** 等。
   - **L2 三后端投影适配器（`BackendAdapter`）**：同一份 `CanonicalScheduleIR` 一键降维生成 **Pure-SIMD TileLang 0.1.15**、**Triton-Ascend** 或 **AscendNPU-IR（`hfusion` + `hivm` MLIR 方言模块与 `bishengir-compile` 编译选项）**。

2. **进化算法（`autotango/evolution/`）—— 多区间分治与编译器 Pass 协同进化**
   - **`MultiRegimeDispatchPlan`**：原生将算子按负载规模切分为 `Tiny_SubWave`（`<=64KB`）、`Mid_L2_Resident`（`64KB..48MB`）、`Large_Streaming_Cube`（`>48MB`）三档联合变异与交叉拼接。
   - **因果条件化 Bayesian UCB / Thompson 选择器 + 早停熔断器**：同一基因族连续 2 轮增益 `<3%` 自动剪枝并切换正交基因族，避免无效消耗 Token。
   - **面向 `AscendNPU-IR` 的双层协同进化（`BiShengIRCoEvolutionEngine`）**：联合演化上层 IR 分块/流水深度与底层 `bishengir-compile` Pass 染色体（`--enable-auto-multi-buffer`、`--enable-tla-mode`、`--enable-tla-cv-pipelining`、`--fuse-reduction-into-loop`、`--hivm-auto-blockify-loop` 等）。

3. **验证反馈（`autotango/verification/`）—— `S0→S3` 对抗门禁与因果显微镜**
   - **`S0→S3` 四级门禁与 5 大隐藏集对抗探针**：内置本地可执行的 `P01_DIRTY_OUTPUT_20X_REENTRY`（模拟评测性能阶段 20 次不重新分配的脏输出缓冲重入）、`P02` `NaN/±Inf` 越界坐标、`P03` 奇质数非 32B 尾块、`P04` 零长度退化形状、`P05` 低精度灾难性相消探针。
   - **`MsprofCausalMicroscope`**：将 20-case `(us, thw, nk, ps)` 实测画像归因为 6 类物理瓶颈，输出结构化 `F1(编译纯净度)/F2(精度契约)/F3(硬件瓶颈)` 反馈包。

4. **记忆管理（`autotango/memory/`）—— 越调越强的三级省流 RSI 闭环**
   - **Working Memory（`working.py`）**：严格控制在 **`<= 4096 Bytes`** 的高信噪比 `COMPACT_BRIEF` 生成器，相比原始长日志节省 90%+ 上下文 Token。
   - **Episodic Memory（`episodic.py`）**：`episodic_ledger.jsonl` 演化谱系 DAG 与已证伪死路组合哈希拦截。
   - **Semantic Memory（`semantic.py`）**：`feedback` 回写实时触发贝叶斯 `Beta(α, β)` 胜率与平均增益更新，实现经验资产的持续复利沉淀。

---

## 二、快速上手（零外部依赖，开箱即用）

```bash
git clone https://gitcode.com/zhou_huaman/AutoTango.git
cd AutoTango

# 1. 查看底座全景看板（硬件规格、三后端状态、Top UCB 基因排行、60 算子 1200 算例 RSI 资产统计）
python3 -m autotango stats

# 2. 对目标算子执行 20-case 物理瓶颈因果显微镜归因
python3 -m autotango diagnose --op MoeReRouting
python3 -m autotango diagnose --op Unique
python3 -m autotango diagnose --op MhcPostGrad

# 3. 生成无关语言 CanonicalScheduleIR 并分别投影至 TileLang / Triton / AscendNPU-IR
python3 -m autotango plan --op MoeReRouting --backend tilelang --arch 950DT
python3 -m autotango plan --op Unique --backend triton --arch 950DT
python3 -m autotango plan --op MhcPostGrad --backend ascend_npu_ir --arch 950DT

# 4. 生成 <= 4KB 的省流 Agent 派工简报（Working Memory COMPACT_BRIEF）
python3 -m autotango brief --op MoeReRouting --backend tilelang

# 5. 提交调优实测结果，闭合 RSI 贝叶斯记忆更新环
python3 -m autotango feedback \
  --op MoeReRouting \
  --backend tilelang \
  --genes G01_SUBWAVE_DYNAMIC_LOW_GRID,G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER \
  --verdict KEEP \
  --delta-pct 7.1 \
  --std-score 62.62 \
  --hid-score 57.72 \
  --note "Sub-wave low-grid fastpath + L2 exact/tail split"

# 6. 在接入算子打榜工作区（含 ops/*）时一键重挖掘全量 RSI 资产
python3 -m autotango mine

# 7. 运行全量端到端单元测试（含 20x 脏缓冲拦截测试与 Zero-PII/Zero-Secret 脱敏审计）
python3 -m unittest discover -s autotango/tests -v
```

---

## 三、目录结构

```text
AutoTango/
├── README.md                        # 中文总体说明与快速上手指南
├── ARCHITECTURE.md                  # AutoTriton_v6 -> AutoTango 详细架构规范
├── pyproject.toml                   # 标准 Python 包配置（零外部依赖）
├── LICENSE                          # MIT 开源许可证
├── scripts/
│   └── sync_from_workspace.sh       # 从本地打榜工作区一键脱敏同步最新 RSI 资产脚本
└── autotango/
    ├── __init__.py                  # 包入口、写越界硬件隔离门禁与自动脱敏引擎
    ├── __main__.py                  # `python3 -m autotango` 入口
    ├── cli.py                       # 六大核心 CLI 子命令 (mine/diagnose/plan/brief/feedback/stats)
    ├── assets/                      # 已脱敏实战 RSI 资产库
    │   ├── rsi_60ops_assets.json    # 60 算子 (1,200 算例) 因果瓶颈画像与证伪黑名单
    │   ├── gene_bank.json           # 20 条跨语言 RSI 基因与贝叶斯后验权重库
    │   └── episodic_ledger.jsonl    # 进化试验谱系账本
    ├── kb/                          # 支柱一：语言无关增强知识库与三后端适配器
    ├── evolution/                   # 支柱二：多区间进化、因果 UCB 与 BiShengIR Pass 协同进化
    ├── verification/                # 支柱三：契约解析、S0->S3 对抗探针与因果显微镜
    ├── memory/                      # 支柱四：Working (<=4KB) / Episodic / Semantic 三级记忆
    └── tests/                       # 全链路单元测试与 Zero-Secret 安全审计测试
```

详细的模块接口设计与 `AscendNPU-IR`（BiShengIR）协同进化路线请参见 [ARCHITECTURE.md](./ARCHITECTURE.md)。
