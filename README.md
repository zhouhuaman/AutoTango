# AutoTango v5.2 · 昇腾全栈亲和 RSI 自动优化平台（算子 · 预训练 · 推理 Serving · 在线 RL · openPangu 超节点）

> **核心理念**：框架配置、补丁与 DSL（`MindSpeed-LLM`、`TorchTitan-NPU`、`vLLM-Ascend`、`SGLang-NPU`、`verl-Ascend`、`MindSpeed-RL`、`openPangu-Infra` 六大超节点系统、`TileLang`、`Triton-Ascend`、`AscendNPU-IR`）只是表层投影；统一全栈昇腾亲和 IR（`Tango-KIR` / `FSIR` / `ServingFSIR` / `RLFSIR`）、跨生态形式化知识蒸馏与「V1 解析/事件仿真 → V1.5 无卡全真框架算子拦截 → V2 昇腾真机成对校准」三层验证闭环，才是可复用的演进底座。

![AutoTango v5.2 全栈 RSI 闭环架构](docs/assets/svg/fullstack-rsi-panorama.svg)

---

## 教科书级交互式文档网站（推荐阅读入口）

AutoTango v5.2 将全栈文档扩展为 **8 大篇 45 章开源工程教科书（连同首页共 46 篇标准文档，100% 技术小节配备原理示意图，含 v6.0 元编译器与可学习 AI Infra 演进蓝图，贯通八大基础框架与六大 `openPangu-Infra` 超节点仓库官方文档直链）**，在线公网地址：**https://zhouhuaman.github.io/AutoTango/**

- **本地一键启动交互式网站**（内置双侧 3 层折叠目录、明暗双主题、`Cmd/Ctrl+K` 全文搜索、Mermaid 懒渲染与点击缩放、KaTeX 公式、910B2/950DT 硬件速查抽屉，零构建零外部依赖）：
  ```bash
  python3 -B -m autotango docs-serve
  # 浏览器访问 http://127.0.0.1:8080/
  ```
- **或使用标准 MkDocs Material / GitHub Pages**：仓库已内置 [mkdocs.yml](mkdocs.yml)、[docs/.nojekyll](docs/.nojekyll) 与 [.github/workflows/deploy-docs.yml](.github/workflows/deploy-docs.yml)，推送至 GitHub 并开启 Pages 即可公网访问。
- **仓内原生 Markdown 45 章直读导航**：
  - [docs/index.md](docs/index.md) — 门户首页、三大场景总览、角色阅读路线与 45 章完整课程表
  - **Part 0 硬件与三大场景总览（3 章）**：[0.1 达芬奇微架构与 Roofline](docs/00-foundations/01-ascend-hardware-architecture.md) · [0.2 三大场景全景](docs/00-foundations/02-llm-infra-landscape.md) · [0.3 八大上游框架文档总索引](docs/00-foundations/03-ecosystem-docs-index.md)
  - **Part 1 大模型预训练（9 章）**：[1.1 计算与显存](docs/01-pretraining/01-fundamentals-and-memory.md) · [1.2 重算/卸载/低精度](docs/01-pretraining/02-recompute-offload-and-precision.md) · [1.3 长序列拼包](docs/01-pretraining/03-packed-sequence-and-isolation.md) · [1.4 DP/FSDP2/TP/MC2](docs/01-pretraining/04-dp-fsdp2-and-tp-mc2.md) · [1.5 CP 与流水线](docs/01-pretraining/05-context-and-pipeline-parallel.md) · [1.6 MoE 与 HCCL](docs/01-pretraining/06-moe-ep-and-hccl.md) · [1.7 MindSpeed-LLM](docs/01-pretraining/07-mindspeed-llm-deep-dive.md) · [1.8 TorchTitan-NPU](docs/01-pretraining/08-torchtitan-npu-deep-dive.md) · [1.9 910B2 八大陷阱与文档表](docs/01-pretraining/09-pretraining-pitfalls-and-docs.md)
  - **Part 2 大模型推理 Serving（8 章）**：[2.1 物理与 KV 池](docs/02-serving/01-prefill-decode-and-kv-cache.md) · [2.2 KV 卸载/PD/SLO](docs/02-serving/02-kv-offload-pd-and-slo.md) · [2.3 图捕获与异步重叠](docs/02-serving/03-graph-capture-and-async-sched.md) · [2.4 Radix/投机/量化](docs/02-serving/04-radix-speculative-and-quant.md) · [2.5 vLLM-Ascend 与 SGLang 架构](docs/02-serving/05-vllm-ascend-and-sglang-arch.md) · [2.6 单双卡 Dense 实战](docs/02-serving/06-single-and-dual-card-dense.md) · [2.7 MoE EP 与 EPLB](docs/02-serving/07-moe-ep-and-eplb-serving.md) · [2.8 LFM2.5 与文档表](docs/02-serving/08-hybrid-lfm25-and-serving-docs.md)
  - **Part 3 在线强化学习（7 章）**：[3.1 PPO/GRPO 与潮汐](docs/03-rl/01-grpo-ppo-math-and-lifecycle.md) · [3.2 DAPO/IS/LoRA 演进](docs/03-rl/02-online-rl-algorithms-evolution.md) · [3.3 权重重切分与保图](docs/03-rl/03-weight-resharding-and-graph-stability.md) · [3.4 摆位/卸载/多轮沙箱](docs/03-rl/04-placement-offload-and-multi-turn.md) · [3.5 verl-Ascend](docs/03-rl/05-verl-ascend-deep-dive.md) · [3.6 MindSpeed-RL](docs/03-rl/06-mindspeed-rl-deep-dive.md) · [3.7 LFM2.5 RL 与文档表](docs/03-rl/07-hybrid-lfm25-rl-and-docs.md)
  - **Part 4 AutoTango 全栈 RSI（6 章）**：[4.1 全栈 IR](docs/04-rsi-architecture/01-overview-and-fullstack-ir.md) · [4.2 知识库与护栏](docs/04-rsi-architecture/02-knowledge-base-and-guards.md) · [4.3 Tango-HGR 检索](docs/04-rsi-architecture/03-tango-hgr-retrieval.md) · [4.4 进化与记忆](docs/04-rsi-architecture/04-evolution-and-memory.md) · [4.5 虚拟拦截与校准](docs/04-rsi-architecture/05-virtual-runtime-and-sim2real.md) · [4.6 v6.0 蓝图：元编译器与可学习 AI Infra](docs/04-rsi-architecture/06-v60-meta-compiler-and-learned-infra.md)
  - **Part 5 使用与开发手册（3 章）**：[5.1 CLI 与 Studio](docs/05-guides/01-quickstart-and-cli.md) · [5.2 开发者扩展](docs/05-guides/02-extending-autotango.md) · [5.3 排错与多 Agent 协同](docs/05-guides/03-troubleshooting-and-multi-agent.md)
  - **Part 6 实证基准与 24 题战报（5 章）**：[6.1 算子与 910B2 校准](docs/06-benchmarks/01-operator-rsi-and-910b2-calibration.md) · [6.2 预训练 T01–T06](docs/06-benchmarks/02-pretraining-t01-t06.md) · [6.3 RL R01–R05](docs/06-benchmarks/03-rl-r01-r05.md) · [6.4 Serving S01–S13](docs/06-benchmarks/04-serving-s01-s13.md) · [6.5 24 题全栈总战报](docs/06-benchmarks/05-master-24task-report.md)
  - **Part 7 · openPangu 昇腾超节点全栈实践（4 章）**：[7.1 505B 预训练与 950 超节点低精训练](docs/07-openpangu/01-openpangu-training-system.md) · [7.2 Agentic RL 与十万级异构沙箱平台](docs/07-openpangu/02-openpangu-rl-and-sandbox.md) · [7.3 A3 超节点推理与 GenRec-Infer](docs/07-openpangu/03-openpangu-inference-system.md) · [7.4 openPangu-op 核心算子重写与 KIR 映射](docs/07-openpangu/04-openpangu-ascend-ops.md)

---

## v5.2 核心能力与实证摘要

1. **统一全栈知识库与跨框架无污染检索（`TrainingHGR` + `Tango-KIR`）**
   - 离线全栈训练/Serving/RL/openPangu 知识库包含 **289 条形式化原子**（`48` 基础训练 + `52` GPU2Ascend + `8` Ascend Infra + `70` Serving + `53` RL + `58` **`openPangu-Infra`**；开启 `refs_v4` 上游源码校验与提取共 **343 条**）、**133 条已验证 7-Slot 经验教训**（`103` + `30` `LL-PANGU-*`）、**171 条双目标可执行安全护栏**（`102` + `69` `guard_pangu_*`）与 **7 组硬件画像**，外加底层 **635 条默认 `Tango-KIR` 算子原子**（`624` 库文件 + `3` Ascend Infra + `8` **`openPangu-op`** `KIR-PANGU-OP-001..008`）。
   - 覆盖 `MindSpeed-LLM`、`TorchTitan-NPU`、`HCCL`、`vLLM-Ascend`、`SGLang-NPU`、`verl-Ascend`、`MindSpeed-RL`、六大 `openPangu-Infra` 超节点仓库（`openPangu-training-system`、`openPangu-RL-system`、`openPangu-sandbox-system`、`openPangu-inference-system`、`openPangu-genrec-Infer`、`openPangu-op`）与主流 GPU 生态，三域进化引擎（`EvoTrain` / `evolve_serving` / `evolve_rl`）均已闭环接入 `TrainingHGR` 检索、可执行 `xxIR` Edit 映射、双目标护栏硬否决与严格遵循 `LL-TRAIN-004` 的 V1 后验回写。
2. **三域短闭环虚拟验证 + Ascend 910B2 真实硬件校准**
   - **Pre-Training V1.5**：`VirtualNPUShim` + `FakeTensorMode` + `FakeHCCLContext` + `NPUCachingAllocatorReplay` + `TinyNumericalGate`，在无 NPU 环境下以全 36 层深度拦截追踪上游真实框架。
   - **Serving V1 DES (`autotango/serving/`)**：事件驱动连续合批、Chunked Prefill、RadixTree、MoE 4-Domain 漂移与 `S09` 15 维 `0.95×` 帕累托护栏硬否决。
   - **RL V1 仿真 (`autotango/rl/`)**：五阶段生命周期与 HBM 潮汐、LPT 变长均衡与 GRPO/PPO GAE/KL/版本链/LFM2.5 短卷积重置数值门禁。
   - **910B2 V2 LUT 校准**：86 组真机实测将 HCCL 留出 MAPE 从 `72.13%` 降至 `10.76%`（Spearman `0.9974`），22 组全深训练 MAPE 从 `17.27%` 降至 `13.38%`。
3. **Ascend 910B2 真机 24 题全覆实证（22/24 通过严格门禁 · 2/24 诚实留证）**
   - **预训练 `T01–T06`（6/6 通过）**：覆盖单卡/双卡/四卡 36L 4B/8B 与 16L LFM2.5，`T04` 根治 Step-2 碎片 OOM（`51.34 GiB`），`T03` 跨文档泄漏 `0.0`，`T06` 独立进程 Step 30→31 SHA-256 一致。
   - **强化学习 `R01–R05`（5/5 通过）**：主试验 5/5 击败强基线 `S`（`1.093×–2.052×`），二轮常驻 6 桶再提 `R02 1.801× (854.79 tok/s)` 与 `R03 1.745× (646.07 tok/s)`，72 份回执全过 FP64 GAE/KL 门禁。
   - **推理服务 `S01–S13`（11/13 通过）**：`S09` 同进程 **15/15 护栏全过 (`1.9857×`)**，真实 `vLLM-Ascend 0.30` `S08 2.5258×`、真实 `SGLang 0.5.12` `S07 1.7317×`、`S12 3.7947×`、`S13 1.3698×`；`S10`/`S11` 因跨拓扑首 token 分歧按门禁拒收并留存完整诊断回执。
   - *口径声明：所有真机成绩均为本地 Ascend 910B2 配对实测，不宣称官方线上榜单排名。*

---

## 快速上手

```bash
# 1. 运行全栈单元测试（离线零 NPU 即可执行）
python3 -B -m unittest discover -s autotango/tests -t .

# 2. 一键运行三域离线 RSI CLI
python3 -B -m autotango train-pretrain-rsi
python3 -B -m autotango train-serving-rsi --generations 2 --width 3
python3 -B -m autotango train-rl-rsi --generations 2 --width 3

# 3. 本地启动教科书文档网站 & Studio 驾驶舱
python3 -B -m autotango docs-serve --port 8080
python3 -B -m autotango studio --host 127.0.0.1 --port 8765
```

---

## 版本演进标签

| Tag | 里程碑 |
|---|---|
| `v3.0.0-op-rsi` | 60 算子 TileLang/Triton/BiShengIR 三层算子 RSI 与 627 原子 `Tango-KIR` 底座 |
| `v4.3.0-upstream-rsi` | V1.5 执行拦截虚拟运行时与上游真实 `MindSpeed-LLM` / `TorchTitan-NPU` 36L RSI |
| `v4.4.0-pretrain-rsi` | `AscendInfraBench` 预训练 `T01–T06` V1.5 闭环优化与 15 项引擎自进化 |
| `v4.5.0-910b-v2-calibrated` | 真实 Ascend 910B2 86 样本 LUT 校准与 `T01–T06` 真机成对实测 |
| `v5.0.0-fullstack-rsi` | 推理 Serving + 在线 RL 全栈扩展、155/209 原子知识库、24 题 910B2 实测与 40 章交互式教科书网站 |
| `v5.1.0-fullstack-kb-closedloop` | 三域 xxIR（FSIR/ServingFSIR/RLFSIR）全量补齐至 231/285 原子与 102 双目标护栏、TrainingHGR 阶段隔离与 7 Profile、`EvoTrain`/`evolve_serving`/`evolve_rl` 全闭环 KB 检索与后验回写 |
| **`v5.2.0-openpangu-infra`** | **接入六大 `openPangu-Infra` 超节点仓库（505B/950 低精训练、Agentic RL 与十万级异构沙箱、A3 超节点推理与 950 GenRec-Infer、`openPangu-op` 核心算子重写），知识库升级至 289/343 系统原子 + 635 `Tango-KIR` + 133 教训 + 171 双目标护栏，教科书扩展至 8 大篇 44 章（含 `Part 7 · openPangu 昇腾超节点全栈实践`）** |
