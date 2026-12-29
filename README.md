# AutoTango v5.0 · 昇腾全栈亲和 RSI 自动优化平台（算子 · 预训练 · 推理 Serving · 在线 RL）

> **核心理念**：框架配置、补丁与 DSL（`MindSpeed-LLM`、`TorchTitan-NPU`、`vLLM-Ascend`、`SGLang-NPU`、`verl-Ascend`、`MindSpeed-RL`、`TileLang`、`Triton-Ascend`、`AscendNPU-IR`）只是表层投影；统一全栈昇腾亲和 IR（`Tango-KIR` / `FSIR` / `ServingFSIR` / `RLFSIR`）、跨生态形式化知识蒸馏与「V1 解析/事件仿真 → V1.5 无卡全真框架算子拦截 → V2 昇腾真机成对校准」三层验证闭环，才是可复用的演进底座。

![AutoTango v5.0 全栈 RSI 闭环架构](docs/assets/svg/fullstack-rsi-panorama.svg)

---

## 教科书级交互式文档网站（推荐阅读入口）

AutoTango v5.0 将全栈文档重构为 **7 篇 23 章开源工程教科书**，涵盖昇腾达芬奇硬件微架构、大模型预训练、推理 Serving、在线强化学习（GRPO/PPO）、AutoTango RSI 核心架构、CLI/开发手册与 24 题 910B2 真机战报：

- **本地一键启动交互式网站**（内置明暗双主题、`Cmd/Ctrl+K` 全文搜索、Mermaid/SVG 点击缩放、KaTeX 公式、910B2/950DT 硬件速查抽屉，零构建零外部依赖）：
  ```bash
  python3 -B -m autotango docs-serve
  # 浏览器访问 http://127.0.0.1:8080/
  ```
- **或使用标准 MkDocs Material / GitHub Pages**：仓库已内置 [mkdocs.yml](mkdocs.yml)、[docs/.nojekyll](docs/.nojekyll) 与 [.github/workflows/deploy-docs.yml](.github/workflows/deploy-docs.yml)，推送至 GitHub 并开启 Pages（Source 选择 `GitHub Actions` 或 `main /docs`）即可公网访问。
- **仓内原生 Markdown 直读目录**：
  - [docs/index.md](docs/index.md) — 门户首页、4 条角色阅读路线与 22 章课程地图
  - **Part 0 昇腾硬件与全景导论**：[0.1 达芬奇架构与 Roofline](docs/00-foundations/01-ascend-hardware-architecture.md) · [0.2 LLM 基础设施生态映射](docs/00-foundations/02-llm-infra-landscape.md)
  - **Part 1 预训练原理与优化**：[1.1 数学与显存解剖](docs/01-pretraining/01-fundamentals-and-memory.md) · [1.2 5D 并行与 HCCL](docs/01-pretraining/02-parallelism-and-comm.md) · [1.3 MindSpeed 与 TorchTitan-NPU](docs/01-pretraining/03-frameworks-mindspeed-torchtitan.md)
  - **Part 2 推理 Serving 原理与优化**：[2.1 Prefill/Decode 与 KV 护栏](docs/02-serving/01-prefill-decode-and-kv-cache.md) · [2.2 ACLGraph/Radix/投机解码](docs/02-serving/02-graph-prefix-speculative.md) · [2.3 vLLM-Ascend/SGLang 与 MoE](docs/02-serving/03-frameworks-vllm-sglang-moe.md)
  - **Part 3 在线 RL 原理与优化**：[3.1 GRPO/PPO 数学与 HBM 潮汐](docs/03-rl/01-grpo-ppo-math-and-lifecycle.md) · [3.2 分布式 RL 与常驻引擎](docs/03-rl/02-distributed-rl-architecture.md) · [3.3 verl-Ascend 与 MindSpeed-RL](docs/03-rl/03-frameworks-verl-mindspeed-rl.md)
  - **Part 4 AutoTango 全栈 RSI 设计**：[4.1 全栈 IR 与框架双向映射](docs/04-rsi-architecture/01-overview-and-fullstack-ir.md) · [4.2 知识库与 Tango-HGR](docs/04-rsi-architecture/02-knowledge-base-and-tango-hgr.md) · [4.3 帕累托进化与分层记忆](docs/04-rsi-architecture/03-evolution-and-memory.md) · [4.4 V1/V1.5 虚拟闭环与 Sim2Real](docs/04-rsi-architecture/04-virtual-runtime-and-sim2real.md)
  - **Part 5 使用与开发手册**：[5.1 快速上手与 CLI 手册](docs/05-guides/01-quickstart-and-cli.md) · [5.2 开发者扩展指南](docs/05-guides/02-extending-autotango.md)
  - **Part 6 实证基准与 24 题总战报**：[6.1 算子 RSI 与 910B2 校准](docs/06-benchmarks/01-operator-rsi-and-910b2-calibration.md) · [6.2 预训练 T01–T06](docs/06-benchmarks/02-pretraining-t01-t06.md) · [6.3 RL R01–R05](docs/06-benchmarks/03-rl-r01-r05.md) · [6.4 Serving S01–S13](docs/06-benchmarks/04-serving-s01-s13.md) · [6.5 24 题全栈总战报](docs/06-benchmarks/05-master-24task-report.md)

---

## v5.0 核心能力与实证摘要

1. **统一全栈知识库与跨框架无污染检索（`TrainingHGR` + `Tango-KIR`）**
   - 离线全栈训练/Serving/RL 知识库包含 **155 条形式化原子**（开启上游源码 AST 校验共 **209 条**）、**70 条 7-Slot 经验教训**与 **70 条可执行 FSIR 安全护栏**，外加底层 **627 条 `Tango-KIR` 算子原子**。
   - 覆盖 `MindSpeed-LLM`、`TorchTitan-NPU`、`HCCL`、`vLLM-Ascend`、`SGLang-NPU`、`verl-Ascend`、`MindSpeed-RL` 与主流 GPU 生态，严格执行 `LL-TRAIN-004` 虚拟证据成熟度封顶（`V0/V1 <= L1_PATTERN`）与按 `ctx.profile.capabilities` 的跨框架检索隔离。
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
| **`v5.0.0-fullstack-rsi`** | **推理 Serving + 在线 RL 全栈扩展、155/209 原子知识库、24 题 910B2 实测与 23 章交互式教科书网站** |
