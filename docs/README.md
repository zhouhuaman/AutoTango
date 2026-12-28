# AutoTango 文档中心（v4.3 全栈昇腾 RSI 平台）

欢迎来到 **AutoTango** 官方技术文档中心。`AutoTango` 已从面向昇腾 NPU 单算子的自动生成平台（`v3.0.0-op-rsi`），全面演进为覆盖 **大模型分布式训练（MindSpeed / MindSpeed-LLM / TorchTitan-NPU）→ 大模型推理服务预埋（SGLang / vLLM-Ascend）→ 底层核函数与集合通信（TileLang / Triton-Ascend / AscendNPU-IR / HCCL）** 的**昇腾亲和全栈递归自我改进（RSI, Recursive Self-Improvement）系统**。

> **核心工程原则**
> 1. **框架本身是优化对象，底层虚拟层是冻结标尺**：AutoTango 优化的是真实 `MindSpeed-LLM` / `TorchTitan-NPU` 框架补丁、算子融合、通信重叠、显存策略与底层 Kernel；底层虚拟运行时（`VirtualNPUShim + FakeHCCL + VirtualDispatchMode + VirtualAscendProfiler`）作为冻结的测量与诊断沙箱，严禁通过修改计价公式或 LUT 来伪造收益。
> 2. **证据严格分层（V1 / V1.5 / V2 零混标）**：解析仿真（`V1`）、无卡真实 PyTorch 拦截回放（`V1.5`）与昇腾真机成对实测（`V2`）在数据模型、榜单、Studio 界面与文档中严格物理隔离，绝不将虚拟加速比冒充真机实测分。
> 3. **安全与零污染**：仓库保持零硬编码密钥/内网地址/令牌，严禁复制上游框架源码，所有真机交付物均支持在无上游/无虚拟层依赖的独立环境中加载。

---

## 一、全栈全景架构图

```mermaid
flowchart TB
    subgraph L_USER["入口与交互层 (CLI / Studio v4 / Multi-Agent)"]
        CLI["统一 CLI (python3 -m autotango)\ntrain-ingest / train-evolve / train-v15-profile\ntrain-upstream-rsi / train-shadow-bench / studio"]
        STUDIO["AutoTango Studio v4 驾驶舱\n3D 算子星图 · 5层 FSIR · 24题影子榜\nV1.5 拦截 Profiling · 上游 RSI 轨迹"]
        SWARM["异构多 Agent 协作层 (autotango/swarm/)\nSOP 泳道 · 摩擦账本 · Fresh-Context 预审"]
    end

    subgraph L_IR["全栈昇腾亲和中间表示层 (Tango-FSIR + Tango-KIR)"]
        FSIR["5 层 Tango-FSIR (Training / Serving)\nL1 Sched | L2 Parallel | L3 Graph | L4 Comm | L5 KIR"]
        LOWER["Structural Lowering 反映射引擎\n6 大跨层结构变换 -> 真实框架补丁与配方"]
        KIR["Tango-KIR 算子知识原语\nTileLang | Triton-Ascend | AscendNPU-IR"]
    end

    subgraph L_CORE["四大 RSI 核心闭环支柱"]
        KB["全栈知识库 (autotango/kb/)\n昇腾 16 生态算子库 + MindSpeed/TorchTitan\n+ GPU 6 大主流框架蒸馏 + TrainingHGR 图谱检索"]
        EVO["进化引擎 (EvoTrain / Tango-EGIR)\n5 维 Pareto MAP-Elites · 信用分配 AOS\nProfiling 热点反哺变异优先级"]
        MEM["分层记忆与治理 (memory/ & constraints)\nL0-L4 成熟度 · LL-XXX 失败教训 · E2/E4/E5 公理\nOOM / 死锁 / 隐式同步 / 回退一票否决"]
        VER["三层金字塔验证闭环 (V1 -> V1.5 -> V2)"]
    end

    subgraph L_VER["三层验证执行底座 (冻结标尺)"]
        V1["V1 · 毫秒级解析仿真\nVirtualTrainingEnv + 扩展 HCCL-VM\n+ Uni3Sim 共享时间线 (910B2 / 950DT)"]
        V15["V1.5 · 全真框架算子拦截沙箱 (无 NPU)\nVirtualNPUShim + FakeTensorMode + FakeHCCL\n+ NPUCachingAllocator 回放 + Chrome Trace\n+ Tiny CPU FP64 数值等价门禁"]
        V2["V2 · 昇腾真机成对校准 (910B / 950DT)\nAB/BA/AB 配对回执 + msprof 实测\n-> 回填校准 HardwareOpLUT 与 Sim2Real 参数"]
    end

    subgraph L_TARGET["真实优化目标框架 (可部署真机交付物)"]
        MS["MindSpeed / MindSpeed-LLM\nMindSpeedPatchesManager 补丁\nQwen3 / MoE / TND 拼包 / LMHead loss_ctx"]
        TT["TorchTitan + TorchTitan-NPU\noverride.common 融合覆盖\nFSDP2 双流重叠 / 区域编译 / torch_remat"]
        HCCL["HCCL & 底层融合 Kernel\nhccl_tuner_config.json\nTileLang / Triton-Ascend / AscendNPU-IR"]
    end

    CLI & STUDIO & SWARM --> FSIR
    KB -->|"HGR 召回原子与教训"| EVO
    MEM -->|"约束门禁与反模式否决"| EVO
    EVO <-->|"结构变异与帕累托归档"| FSIR
    FSIR --> LOWER
    LOWER --> MS & TT & HCCL
    FSIR --> KIR

    LOWER --> V1
    V1 -->|"Top-K 候选晋级"| V15
    MS & TT -->|"真实 nn.Module 前反向拦截"| V15
    V15 -->|"热点/暴露通信/同步告警反哺"| EVO
    V15 -->|"优胜者打包 framework_patch.zip"| V2
    V2 -->|"真实算子/HCCL 耗时校准 LUT"| V15
    V2 -->|"Sim2Real 校准与经验结晶"| MEM
    MEM -->|"新知识自动巩固"| KB
```

---

## 二、文档导航与阅读路线

| 序号 | 文档 | 核心内容 | 图表数量 | 推荐读者 |
|---:|---|---|---:|---|
| 01 | [系统总体设计（01_SYSTEM_DESIGN.md）](01_SYSTEM_DESIGN.md) | v3 → v4.3 演进脉络、全栈分层架构、5 层 `Tango-FSIR` 数据模型、四大子系统模块边界、双环境隔离与零泄漏安全架构 | 7 张架构/数据流/类图 | 架构师、技术负责人 |
| 02 | [核心关键技术详解（02_KEY_TECHNOLOGIES.md）](02_KEY_TECHNOLOGIES.md) | 5 层 FSIR 与 6 大结构级 Lowering、GPU→昇腾跨生态知识蒸馏与 `TrainingHGR` 检索、**V1/V1.5/V2 三层验证闭环与算子/通信全真拦截原理**、`EvoTrain` 帕累托进化、AscendInfraBench 24 题对齐计分 | 9 张原理/时序/状态机图 | 核心研发、算法与系统工程师 |
| 03 | [完整使用手册与实战指南（03_USER_MANUAL.md）](03_USER_MANUAL.md) | 离线/上游双环境部署、全部 30+ CLI 命令速查、本地无卡跑通真实 `MindSpeed-LLM` / `TorchTitan-NPU` RSI 调优、Perfetto Trace 诊断方法、真机 8 卡 `framework_patch.zip` 落地部署、V2 回执注册与 LUT 校准、排障 FAQ | 5 张操作/排障流程图 | 开发者、调优工程师 |
| 04 | [全量验证案例与实验实录（04_VERIFICATION_AND_CASES.md）](04_VERIFICATION_AND_CASES.md) | 严格证据分级说明、AscendInfraBench 6 题影子优化、V1.5 四组拦截与负例探针、**真实上游 MindSpeed-LLM（36 层 4.02B Qwen3）与 TorchTitan-NPU（36 层 4.02B Qwen3）3 代进化实录与全量消融**、2 进程分布式数值校验、双环境测试与安全审计 | 4 张进化/消融/验证流图 | 评审专家、基准测试人员 |
| 05 | [v4.4 预训练 6 题总报告（v44_pretrain_t01_t06/MASTER_PRETRAIN_T01_T06_REPORT.md）](v44_pretrain_t01_t06/MASTER_PRETRAIN_T01_T06_REPORT.md) | `T01`–`T06` 全深度（36L 4B / 36L 8B / 16L LFM2.5 混合短卷积 / OpenBuild Step31 续训）逐题优化报告与强基线增量对比 | 含 6 份分报告 + 显存水位图 | 基准攻关与训练工程师 |
| 06 | [v4.4 RSI 自进化审计（v44_pretrain_t01_t06/RSI_SELF_IMPROVEMENT_AUDIT.md）](v44_pretrain_t01_t06/RSI_SELF_IMPROVEMENT_AUDIT.md) | 做题反哺 RSI 自身演进：21 项 P0/P1/P2 系统短板诊断、15 项已落地底座修复（卷积/短卷积融合、CPU SDPA 纠偏、6D 拓扑槽位、流式 CE、不可变工作负载锁、2L→4L OOM 外推、Step31/权重转换门禁） | 含决策流图与双标尺复查表 | RSI 平台架构师 |
| 07 | [v4.5 真机 910B2 校准与 T01–T06 实测（v45_real_910b_v2/V45_REAL_910B2_CALIBRATION_AND_BENCH_REPORT.md）](v45_real_910b_v2/V45_REAL_910B2_CALIBRATION_AND_BENCH_REPORT.md) | 86 条真机 910B2 算子/HCCL 采集与 Sim2Real LUT 校准（HCCL MAPE `72.13%→10.76%`、22 组训练 MAPE `17.27%→13.38%`）、T01–T06 36L/16L 真机配对实测、T04 第 2 步 OOM 现场修复与 T06 独立进程 Step31 续训实证 | 含全量实测表与 Sim2Real 误差对照 | 硬件性能与系统工程师 |

---

## 三、版本演进路线图

```mermaid
flowchart LR
    V3["v3.0.0-op-rsi (已冻结标签)\n单算子 Tango-KIR + EGIR\n3 后端投影 + Swarm + Studio v3\n53 项核心测试"]
    V40["v4.0 · 全栈训练底座\n5 层 Tango-FSIR + 扩展 HCCL-VM\nUni3Sim 时间线 + TrainingHGR\nStudio v4 暗色驾驶舱\n138 项测试"]
    V41["v4.1 · 生态蒸馏与结构变换\nGPU 6 大生态 52 原子蒸馏\n6 类跨层 Structural Lowering\nAscendInfraBench 24 题影子套件\n163 项测试"]
    V42["v4.2 · V1.5 算子拦截运行时\nVirtualNPUShim + FakeTensorMode\nFakeHCCL + NPUCachingAllocator\nVirtualAscendProfiler + Tiny 门禁\n196 项测试"]
    V43["v4.3 · 真实上游框架 RSI 闭环\n直连 MindSpeed-LLM Qwen3 (36L 4B)\n直连 TorchTitan-NPU Qwen3 (36L 4B)\nProfiling 驱动 3 代进化 + 真机补丁包\n219 项 (Py3.9) + 23 项 (Py3.12 上游)"]

    V3 --> V40 --> V41 --> V42 --> V43
```

---

## 四、快速索引：核心源码目录对照

- **全栈训练核心**：`autotango/training/`（`fsir.py`, `virtual_env.py`, `hccl_vm_ext.py`, `structural_lowering.py`, `evolution.py`, `archive.py`, `constraints.py`, `ascend_infra_bench.py`, `evidence.py`, `calibration.py`）
- **V1.5 全真拦截与上游桥接**：`autotango/training/virtual_runtime/`（`contracts.py`, `npu_shim.py`, `dispatch_interceptor.py`, `fake_hccl.py`, `allocator_replay.py`, `virtual_profiler.py`, `op_lut.py`, `tiny_numerical_gate.py`, `v15_verifier.py`, `upstream_training.py`, `upstream_mindspeed_llm.py`, `upstream_torchtitan_npu.py`, `upstream_rsi_loop.py`）
- **全栈知识库与检索**：`autotango/kb/`（`kir.py`, `training_ingestor.py`, `gpu_ecosystem_ingestor.py`, `training_hgr.py`, `governance.py`）
- **多 Agent 编排与观测台**：`autotango/swarm/`、`autotango/studio/`（`training_snapshot.py`, `training_router.py`, `web/v4/`）
- **端到端验证测试**：`autotango/tests/`（`test_autotango.py`, `test_v4_*.py`, `test_v41_*.py`, `test_v42_*.py`, `test_v43_*.py`）
