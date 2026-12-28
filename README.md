# AutoTango v4.5 · 昇腾全栈亲和 RSI 自动优化平台（LLM 训练 · 推理预埋 · 底层算子 · 910B2 真机校准）

> **核心理念**：*框架配置、补丁与 DSL（`MindSpeed-LLM`、`TorchTitan-NPU`、`TileLang`、`Triton-Ascend`、`AscendNPU-IR`）只是表层投影；统一的五层全栈昇腾亲和 IR（`Tango-FSIR` / `Tango-KIR`）、跨生态形式化知识蒸馏、以及「V1 解析粗筛 → V1.5 无卡全真框架算子拦截 → V2 昇腾真机成对校准」三层验证闭环，才是可复用的核心演进底座。*

---

## 文档中心（强烈推荐从这里开始）

- **[docs/README.md](docs/README.md)** — 全栈全景架构图、版本演进路线图与文档导航
- **[docs/01_SYSTEM_DESIGN.md](docs/01_SYSTEM_DESIGN.md)** — 系统总体设计（5 层 `Tango-FSIR`、四大子系统协作、双运行态边界与防作弊安全护栏，含 6 张架构/类/时序图）
- **[docs/02_KEY_TECHNOLOGIES.md](docs/02_KEY_TECHNOLOGIES.md)** — 核心关键技术详解（6 大跨层 Structural Lowering、GPU 6 生态蒸馏与 `TrainingHGR` 检索、**V1.5 全真算子/通信拦截运行时**、`EvoTrain` 帕累托进化、AscendInfraBench 24 题对齐，含 6 张原理/时序/状态机图）
- **[docs/03_USER_MANUAL.md](docs/03_USER_MANUAL.md)** — 完整使用手册（3 种运行模式、30+ CLI 命令速查、本地无卡跑通真实 `MindSpeed-LLM`/`TorchTitan-NPU` 调优、Perfetto Trace 分析、真机 8 卡 `framework_patch.zip` 部署与 LUT 校准、排障 FAQ）
- **[docs/04_VERIFICATION_AND_CASES.md](docs/04_VERIFICATION_AND_CASES.md)** — 全量验证案例与实验实录（AscendInfraBench 6 题影子榜、V1.5 负例拦截、**真实 36 层 4.02B Qwen3 在 MindSpeed-LLM 与 TorchTitan-NPU 上的 3 代 RSI 进化与全量消融**、双进程分布式校验与安全审计）
- **[docs/v44_pretrain_t01_t06/MASTER_PRETRAIN_T01_T06_REPORT.md](docs/v44_pretrain_t01_t06/MASTER_PRETRAIN_T01_T06_REPORT.md)** — **v4.4：`AscendInfraBench` 预训练 6 题（`T01–T06`）全深度优化总报告与 6 份逐题报告**（V1.5 冻结标尺 6 题几何均值 `1.9543×` / 相对强对照 `+19.95%`）
- **[docs/v44_pretrain_t01_t06/RSI_SELF_IMPROVEMENT_AUDIT.md](docs/v44_pretrain_t01_t06/RSI_SELF_IMPROVEMENT_AUDIT.md)** — **v4.4：做题反哺 RSI 自进化审计报告**（21 项 P0/P1/P2 系统短板诊断 + 15 项已落地改造与回归证明）
- **[docs/v45_real_910b_v2/V45_REAL_910B2_CALIBRATION_AND_BENCH_REPORT.md](docs/v45_real_910b_v2/V45_REAL_910B2_CALIBRATION_AND_BENCH_REPORT.md)** — **v4.5 新增：真实昇腾 `910B2` 全量 Sim2Real 校准（HCCL 误差 `72.13%→10.76%`、22 组训练 MAPE `17.27%→13.38%`）+ `T01–T06` 36L/16L 真机部署实测报告** + 官网 6 题 8 项真机技术知识蒸馏（离线训练库扩充至 83 原子 / 36 教训 / 36 护栏）

---

## 全栈闭环一眼看懂

```mermaid
flowchart LR
    KB["全栈知识库 (TrainingHGR)\n昇腾 16 算子库 + MindSpeed/TorchTitan\n+ GPU 6 生态 52 原子 & 20 教训"]
    EVO["多目标进化引擎 (EvoTrain / UpstreamRSI)\n5 层 Tango-FSIR + 6 大跨层结构变换\nPareto MAP-Elites + 瓶颈反哺"]
    V1["V1 · 毫秒级解析仿真\n扩展 HCCL-VM + Uni3Sim 时间线"]
    V15["V1.5 · 无卡全真算子拦截沙箱\nVirtualNPUShim + FakeTensor + FakeHCCL\nNPUCachingAllocator + Chrome Trace + Tiny 门禁"]
    V2["V2 · 昇腾 910B / 950DT 真机校准\nframework_patch.zip -> torchrun + msprof\n回填校准 HardwareOpLUT"]

    KB --> EVO
    EVO --> V1 -->|"Top-K 晋级"| V15
    V15 -->|"热点/暴露通信/同步回退反哺"| EVO
    V15 -->|"胜出补丁包"| V2
    V2 -->|"Sim2Real & LUT 校准"| V15 & V1
```

---

## 核心能力亮点（v4.3）

1. **真实上游框架直连与全深度虚拟部署（V1.5，无 NPU 零 OOM）**：
   - 真实实例化上游 `mindspeed_llm.fsdp2.models.qwen3.qwen3.Qwen3ForCausalLM` 与 `torchtitan.models.qwen3.model.Qwen3Model`（结合 `torchtitan_npu.override.common` 昇腾融合覆盖），在无物理 NPU 的单机 CPU 环境下跑通 **36 层 4.02B 参数**完整前反向与优化器步，导出 2 万+ 事件的 **Chrome Trace JSON** 及独立真机补丁包 `framework_patch.zip`。
   - **严格冻结底层虚拟标尺**：优化对象始终是 `MindSpeed-LLM` / `TorchTitan-NPU` 框架本身，底层虚拟运行时作为冻结标尺（`ruler.sha256` 校验）客观评估并反馈热点、暴露通信、隐式同步（`.item()`）与融合回退告警。
   - **诚实证据分级（`V1 / V1.5 / V2` 严格隔离）**：所有离线与拦截结果明确标注为 `V1` / `V1.5` 虚拟回放（`V2 = 0`），真机加速倍数必须由昇腾 910B/950DT 物理实测与只读配对回执确认。
2. **GPU 六大主流生态 + 昇腾全栈知识蒸馏与 `TrainingHGR` 图谱检索**：
   - 蒸馏覆盖 Megatron-Core/TE、DeepSeek-V3/V4、TorchTitan、DeepSpeed ZeRO++、verl/OpenRLHF、SGLang/vLLM 共 **52 条知识原子 + 20 条昇腾迁移教训**（离线训练库合计 **75 原子 / 28 教训**，源码模式 **129 原子**），AscendInfraBench **24/24 题号全部通过 Top-1 检索**。
3. **AscendInfraBench 24 题官方对齐影子套件 + `Studio v4` 驾驶舱**：
   - 精确复现官网 24 题（`T01–T06` / `R01–R05` / `S01–S13`）加权几何平均计分；`Studio v4`（`/v4` 与 `/api/autotango/v4/training`）一站式展示 5 层 FSIR、知识库、24 题双轨榜、V1.5 拦截卡片与上游 RSI 轨迹，同时 100% 向后兼容 v3 算子 3D 星图驾驶舱。
4. **v3.0 单算子 RSI 与异构多 Agent Swarm 底座完整保留**：
   - 保留 16 大昇腾开源算子库 350+ `Tango-KIR` 原子、`TileLang / Triton-Ascend / AscendNPU-IR` 三后端投影、上板前 UB 248KB 静态门禁、`msprof` 8-CSV 解析与 `Swarm` 协作护栏。

---

## 快速开始

```bash
git clone https://gitcode.com/zhou_huaman/AutoTango.git
cd AutoTango

# 1. 纯 Python 标准库运行全量离线回归（系统 Python 3.9+ 零外部依赖）
python3 -B -m unittest discover -s autotango/tests -t .

# 2. 构建离线训练知识库并检索昇腾/GPU 生态优化原子
python3 -m autotango train-ingest --offline
python3 -m autotango train-query --query "T03 packed thd overlap" --top-k 5

# 3. 运行 AscendInfraBench 训练 6 题 V1 影子基准与结构补丁导出
python3 -m autotango train-shadow-bench --stage training --seed 42

# 4. （需 PyTorch）无卡运行 V1.5 算子拦截 Profiling 并导出 Chrome Trace JSON
pip install ".[v15]"
python3 -m autotango train-v15-profile --framework mindspeed --task T03 --export-trace traces/T03.json

# 5. （挂载上游仓）在真实上游 MindSpeed-LLM / TorchTitan-NPU 模型上运行 3 代 Profiling 驱动 RSI
# 详见 docs/03_USER_MANUAL.md §1.3
python3 -m autotango train-upstream-rsi --framework both --generations 3 --out-dir ./rsi_out

# 6. （v4.4 新增）统一运行或审计 AscendInfraBench 预训练 6 题（T01–T06）RSI 套件
python3 -m autotango train-pretrain-rsi --help

# 7. 启动 AutoTango Studio v4 统一驾驶舱 (浏览器访问 http://127.0.0.1:8765/v4)
python3 -m autotango studio --host 127.0.0.1 --port 8765
```

---

## 验证与安全基线

- **系统 Python 3.9（无上游依赖）**：`256` 项测试 — **`237 PASS` / `19 SKIP`（上游专项） / `0 FAIL`**
- **Python 3.12（挂载真实 MindSpeed-LLM + TorchTitan-NPU）**：v4.3 + v4.4 专项 **`60/60 PASS`**
- **Zero-Secret / Zero-PII 扫描**：**`0` 命中**；上游连续源码片段扫描：**`0` 匹配**
- **历史里程碑标签**：`v3.0.0-op-rsi`（单算子 RSI 冻结里程碑）、`v4.3.0-upstream-rsi`（真实上游框架 RSI + 完整文档）、`v4.4.0-pretrain-rsi`（预训练 6 题 `T01–T06` 全深度优化 + 15 项 RSI 底座自进化升级）
