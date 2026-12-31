# 昇腾全栈性能优化手册

[AutoTango v5.2](index.md) 覆盖算子、预训练、在线推理、强化学习与 openPangu 昇腾超节点全栈实践。全书 **8 大篇 45 章（连同首页共 46 篇标准文档，100% 技术小节配备原理示意图）**，从达芬奇核上的一次数据搬运讲起，延伸至 Atlas A3 与昇腾 950 超节点上的 505B 全栈工程体系，并用统一知识库（离线 **289** / 实仓校验 **343** 条系统原子、**635** 条 `Tango-KIR` 算子原子、**133** 条 7-Slot 经验教训与 **171** 条双目标可执行护栏）和 AscendInfraBench 24 道真机任务检验端到端收益。

**为什么要跨层优化？** 以训练中的梯度同步为例。融合算子能缩短反向计算，却也可能推迟第一桶梯度就绪的时间。通信与计算重叠得少了，整步耗时反而可能上升。要判断该保留哪个补丁，需要把算子时间线、分桶策略和整步测量放在一起看。

## 三大场景与逐层展开结构

全书采用自顶向下的渐进结构：先建立昇腾硬件与 **预训练、推理服务、在线强化学习** 三大场景的全局心智模型，再进入每个框架先讲清 **技术点之间的依赖、协同与互斥关系**，随后把每一个具体技术点拆为独立小节（配备原理示意图），统一按 **解决什么问题 → 原理与机制 → 适用场景与边界 → 框架中的使用方式（含官方文档直链）** 四要素展开，进而收束到 AutoTango 全栈 RSI 自动化系统与 24 题 910B2 实证，并在 **Part 7 · openPangu 昇腾超节点全栈实践** 中剖析 505B 低精训练、Agentic RL 异构沙箱、A3 超节点推理 / 950 生成式推荐及核心算子重写。

| 核心场景 | 主流昇腾框架 | 关键物理瓶颈 | 全书展开路径 |
|---|---|---|---|
| **预训练（Pre-Training）** | `MindSpeed-LLM`、`TorchTitan-NPU`、`HCCL`、`openPangu-training-system` | 静态 `16Ψ` 与激活显存、5D 并行通信暴露、流水线气泡、MoE 专家负载不均与超节点低精稳定性 | [1.1–1.3 显存与长序列](01-pretraining/01-fundamentals-and-memory.md) → [1.4–1.6 5D 并行与 HCCL](01-pretraining/04-dp-fsdp2-and-tp-mc2.md) → [1.7–1.9 框架与陷阱](01-pretraining/07-mindspeed-llm-deep-dive.md) → [7.1 505B 与 950 超节点](07-openpangu/01-openpangu-training-system.md) |
| **推理服务（Serving）** | `vLLM-Ascend`、`SGLang-NPU`、`openPangu-inference-system`、`openPangu-genrec-Infer` | Decode 访存带宽墙、Host 发射开销、跨机 KV 池与混合状态重建、多卡路由偏斜与高宽 Beam Search | [2.1–2.2 物理与 KV/PD](02-serving/01-prefill-decode-and-kv-cache.md) → [2.3–2.4 图/前缀/投机](02-serving/03-graph-capture-and-async-sched.md) → [2.5–2.8 框架与 MoE](02-serving/05-vllm-ascend-and-sglang-arch.md) → [7.3 A3 推理与 GenRec](07-openpangu/03-openpangu-inference-system.md) |
| **在线强化学习（RL）** | `verl-Ascend`、`MindSpeed-RL`、`openPangu-RL-system`、`openPangu-sandbox-system` | 五阶段显存潮汐、跨引擎权重同步与图重捕获、多轮长尾轨迹与十万级异构沙箱背压、数值精度漂移 | [3.1–3.2 算法与潮汐](03-rl/01-grpo-ppo-math-and-lifecycle.md) → [3.3–3.4 分布式与续跑](03-rl/03-weight-resharding-and-graph-stability.md) → [3.5–3.7 框架与移植](03-rl/05-verl-ascend-deep-dive.md) → [7.2 Agentic RL 与沙箱](07-openpangu/02-openpangu-rl-and-sandbox.md) |

```mermaid
flowchart LR
    S0["第 1 层: 硬件底座与三大场景总览 (0.1-0.3)"] --> S1["第 2 层: 框架内技术点全景关系 (依赖 · 协同 · 互斥)"]
    S1 --> S2["第 3 层: 一技一节一图四要素 (问题 · 原理 · 场景 · 用法)"]
    S2 --> S3["第 4 层: AutoTango 全栈 RSI 与 24 题实证 (4.1-6.5)"]
    S3 --> S4["第 5 层: openPangu 昇腾超节点全栈实践 (7.1-7.4)"]
```

## 全栈 RSI 如何工作

AutoTango 把框架配置和算子改动写入中间表示（IR），检索相似瓶颈的处理记录，再生成候选方案。每轮先检查数值、显存和延迟约束，再比较可行方案。系统把实测结果写回知识库，用来调整下一轮的检索和成本估计，这就是本手册所说的递归自我改进（RSI）。

![四类工作负载经过统一 IR、Tango-HGR 检索与多目标搜索，在虚拟验证和昇腾实测之间形成校准闭环](assets/svg/fullstack-rsi-panorama.svg)

> **如何解读加速比**　V1 和 V1.5 用于筛选候选。引用加速比时，请核对 V2 的设备、基线和配对回执。校准的目标是降低预测误差，报告性能收益仍需实测。

## 按角色选读

以下时间按通读正文估算，不含环境准备、代码复现和上机测量。初次接触昇腾的读者可先读 0.2 与 0.3，了解训练、推理、强化学习与 openPangu 超节点共用哪些组件。

- **算子开发工程师** · 约 100 分钟。沿数据路径判断瓶颈，对照 A3/950 核心算子重写与实测耗时检查 Roofline 估算。 0.1 → 1.4 → 4.5 → 6.1 → 7.4
- **预训练工程师** · 约 145 分钟。核算显存峰值、5D 并行、505B 950 超节点低精训练与续训一致性。 1.1 → 1.4 → 1.6 → 1.7 → 1.8 → 6.2 → 7.1
- **推理服务工程师** · 约 145 分钟。用请求分布选择 KV、图分桶、MoE 策略及 A3 超节点 / GenRec 方案，再核对尾延迟。 2.1 → 2.3 → 2.4 → 2.5 → 2.7 → 6.4 → 7.3
- **在线 RL 工程师** · 约 135 分钟。跟踪采样、更新、权重刷新与十万级异构沙箱调度，检查策略版本与常驻图地址。 3.1 → 3.3 → 3.5 → 3.6 → 6.3 → 7.2

## 45 章课程表

| 章节 | 主题 | 读完可以回答的问题 |
|---|---|---|
| 0.1 | [达芬奇微架构与 Roofline](00-foundations/01-ascend-hardware-architecture.md) | 如何区分计算、访存和发射瓶颈？ |
| 0.2 | [预训练 · 推理 · RL 三大场景全景](00-foundations/02-llm-infra-landscape.md) | 同一份权重在训练、推理和 RL 中如何流转？ |
| 0.3 | [八大昇腾上游框架文档总索引](00-foundations/03-ecosystem-docs-index.md) | 去哪里直查八大基础框架与六大 openPangu-Infra 仓库官方文档？ |
| 1.1 | [单层计算、显存峰值与词表投影](01-pretraining/01-fundamentals-and-memory.md) | 单层计算与 151K 词表怎样撑爆 64 GiB 显存？ |
| 1.2 | [重算、卸载、优化器与低精度](01-pretraining/02-recompute-offload-and-precision.md) | 重算、卸载、参数复用、Muon 与低精度怎么取舍？ |
| 1.3 | [长序列变长拼包与跨段零泄漏](01-pretraining/03-packed-sequence-and-isolation.md) | 拼包 TND 与短卷积怎样做到跨文档零泄漏？ |
| 1.4 | [数据并行、FSDP2、TP 与 MC2](01-pretraining/04-dp-fsdp2-and-tp-mc2.md) | FSDP2、懒梯度桶与 Ascend MC2 如何消除碎片和暴露通信？ |
| 1.5 | [上下文并行与流水线调度](01-pretraining/05-context-and-pipeline-parallel.md) | Ulysses/KVAllGather 与 VPP/DualPipeV 怎样压低气泡？ |
| 1.6 | [MoE 专家并行与 HCCL 通信](01-pretraining/06-moe-ep-and-hccl.md) | DeepEP、MoonEP、HMC 与 CCU 卸载怎样解决专家偏斜？ |
| 1.7 | [MindSpeed-LLM 深度剖析](01-pretraining/07-mindspeed-llm-deep-dive.md) | MindSpeed 补丁、融合算子与确定性诊断怎样落地？ |
| 1.8 | [TorchTitan-NPU 深度剖析](01-pretraining/08-torchtitan-npu-deep-dive.md) | DTensor、GraphTrainer 重叠与 SDC/TorchFT 如何协作？ |
| 1.9 | [910B2 八大陷阱与官方文档总表](01-pretraining/09-pretraining-pitfalls-and-docs.md) | 哪八个真实工程坑会吞掉整步吞吐，对应哪些官方文档？ |
| 2.1 | [Prefill/Decode 物理与整页 KV 池](02-serving/01-prefill-decode-and-kv-cache.md) | 为什么 Decode 受限于带宽，整页 KV 池如何消除碎片？ |
| 2.2 | [KV 多级卸载、PD 分离与 SLO 调度](02-serving/02-kv-offload-pd-and-slo.md) | 多级 KV 卸载、PD/EPD 分离与短请求优先怎样保住尾延迟？ |
| 2.3 | [图捕获、静态编译与异步重叠](02-serving/03-graph-capture-and-async-sched.md) | ACLGraph、npugraph_ex、Overlap 与 JIT 预热如何消灭 Host 开销？ |
| 2.4 | [Radix 前缀复用、投机解码与量化](02-serving/04-radix-speculative-and-quant.md) | 前缀复用、EAGLE/MTP 投机、量化与批不变性各有何边界？ |
| 2.5 | [vLLM-Ascend 与 SGLang 架构对照](02-serving/05-vllm-ascend-and-sglang-arch.md) | 两大推理框架在请求入口、FIA/MLA 与算子融合上如何取舍？ |
| 2.6 | [单卡 8B 与双卡 14B Dense 实战](02-serving/06-single-and-dual-card-dense.md) | S07/S08 单卡饱和与 S10 双卡 DP2 vs TP2 实测揭示了什么？ |
| 2.7 | [大规模 MoE 专家并行与 EPLB](02-serving/07-moe-ep-and-eplb-serving.md) | 30B-A3B 多域偏斜下 EP2、EPLB 与双路径保图怎样协同？ |
| 2.8 | [LFM2.5 混合推理与官方文档总表](02-serving/08-hybrid-lfm25-and-serving-docs.md) | 混合短卷积状态怎样做块长 8 因果复核，去哪查 Serving 文档？ |
| 3.1 | [PPO/GRPO 数学、GAE/KL 与显存潮汐](03-rl/01-grpo-ppo-math-and-lifecycle.md) | PPO/GRPO 精度守恒与五阶段 64 GiB 显存潮汐如何核算？ |
| 3.2 | [在线 RL 算法演进：DAPO、IS 与 LoRA](03-rl/02-online-rl-algorithms-evolution.md) | DAPO、重要性采样校正、RLOO/OPO 与 LoRA RL 解决什么问题？ |
| 3.3 | [控制器、权重重切分与图地址稳定](03-rl/03-weight-resharding-and-graph-stability.md) | 如何消灭 Ray 序列化税与 FSDP2 触发的重复 ACLGraph 捕获？ |
| 3.4 | [角色摆位、卸载、续跑与多轮沙箱](03-rl/04-placement-offload-and-multi-turn.md) | 4-Role 摆位、多级卸载、Partial Rollout 与工具沙箱怎么配合？ |
| 3.5 | [verl-Ascend 深度剖析](03-rl/05-verl-ascend-deep-dive.md) | verl 的 FSDP2/Megatron 后端、一级休眠、TND 与分块 LogProb 怎么配？ |
| 3.6 | [MindSpeed-RL 深度剖析](03-rl/06-mindspeed-rl-deep-dive.md) | MindSpeed-RL 原生 ACLGraph、EPLB、去填充与 msprobe 怎么用？ |
| 3.7 | [LFM2.5 混合架构 RL 与官方文档总表](03-rl/07-hybrid-lfm25-rl-and-docs.md) | 混合短卷积如何跨轨迹隔离并重切 TP2，去哪查 RL 官方文档？ |
| 4.1 | [总体架构与全栈统一 IR](04-rsi-architecture/01-overview-and-fullstack-ir.md) | 如何用统一 IR 表达算子、训练、推理与 RL 并双向回读？ |
| 4.2 | [全栈知识库、Atom 与 7-Slot 护栏](04-rsi-architecture/02-knowledge-base-and-guards.md) | 289/343 条系统原子、635 条 KIR、133 条教训与 171 条双目标护栏如何入库与验证？ |
| 4.3 | [Tango-HGR 四通道检索与治理](04-rsi-architecture/03-tango-hgr-retrieval.md) | 四路检索、多样性重排与 LL-TRAIN-004 成熟度封顶怎样工作？ |
| 4.4 | [帕累托进化、MAP-Elites 与三层记忆](04-rsi-architecture/04-evolution-and-memory.md) | 多目标搜索、软硬惩罚与三层记忆怎样持续沉淀经验？ |
| 4.5 | [V1/V1.5 虚拟拦截与 Sim2Real 校准](04-rsi-architecture/05-virtual-runtime-and-sim2real.md) | 无卡全真拦截与 86 样本 910B2 LUT 校准如何收窄预测误差？ |
| 4.6 | [v6.0 蓝图：元编译器与可学习 AI Infra](04-rsi-architecture/06-v60-meta-compiler-and-learned-infra.md) | 面向权重空间编程与动态微模型，AutoTango v6.0 与昇腾 Infra 如何重构？ |
| 5.1 | [快速上手、离线 CLI 与 Studio](05-guides/01-quickstart-and-cli.md) | 如何在无卡环境跑通三域离线 CLI、Studio 与文档网站？ |
| 5.2 | [开发者扩展：原子、LUT 与适配器](05-guides/02-extending-autotango.md) | 如何按规范新增知识原子、硬件 LUT 与新框架适配器？ |
| 5.3 | [13 项排错速查与多 Agent 协同](05-guides/03-troubleshooting-and-multi-agent.md) | 常见开发报错怎么排查，多 Agent 上机如何遵守空卡纪律？ |
| 6.1 | [算子 RSI 与 910B2 V2 校准](06-benchmarks/01-operator-rsi-and-910b2-calibration.md) | 86 组真机实测怎样把 HCCL 误差从 72.13% 压到 10.76%？ |
| 6.2 | [预训练 T01–T06 真机实测](06-benchmarks/02-pretraining-t01-t06.md) | 哪些并行与懒桶配置通过了 910B2 显存与续训校验？ |
| 6.3 | [强化学习 R01–R05 真机实测](06-benchmarks/03-rl-r01-r05.md) | 常驻六桶共享为何让 R02/R03 端到端再提 1.75×–1.80×？ |
| 6.4 | [推理服务 S01–S13 真机实测](06-benchmarks/04-serving-s01-s13.md) | S09 如何 15/15 过护栏，S10/S11 首词分歧定位到哪里？ |
| 6.5 | [AscendInfraBench 24 题全栈总战报](06-benchmarks/05-master-24task-report.md) | 24 题全栈真机全景、六条 910B2 定律与科学边界声明。 |
| 7.1 | [505B 预训练与 950 超节点低精训练](07-openpangu/01-openpangu-training-system.md) | 505B 混合架构如何在昇腾 950 超节点落地 MXFP8 低精训练、分层 EP 与秒级容灾？ |
| 7.2 | [Agentic RL 与十万级异构沙箱平台](07-openpangu/02-openpangu-rl-and-sandbox.md) | 多轮长尾轨迹怎样在快慢分池、异步 FlexFetch 与十万级异构沙箱间无损协同？ |
| 7.3 | [A3 超节点推理与 GenRec-Infer](07-openpangu/03-openpangu-inference-system.md) | Atlas A3 跨机 FusionPool/FelixCP/FlexMoE 与 950 生成式推荐如何压低尾延迟？ |
| 7.4 | [openPangu-op 核心算子重写与 KIR 映射](07-openpangu/04-openpangu-ascend-ops.md) | Grouped SFA、Indexer、Mega mHC、双轴 Block MX 与单边 URMA 如何映射为 KIR？ |

## 图解索引

**数据搬运与计算（0.1）**　从 HBM 读入一个分块，分别追踪矩阵核和向量核的写回路径。

![达芬奇 1C2V 微架构、六条异步流水线和两代昇腾芯片的互联对照](assets/svg/ascend-davinci-microarch.svg)

**验证与校准（4.5、6.1）**　对照通信留出集与全深度训练配置的误差，判断校准能支持哪些结论。

![V0 至 V3 的证据要求，以及 910B2 实测查找表校准前后的预测误差](assets/svg/evidence-ladder-sim2real.svg)

## 本地阅读

在仓库根目录任选一种方式启动。前两种方式打开 `http://localhost:8080/`，按 `Ctrl+K` 或 `⌘K` 搜索章节、算子和题号。断网时仍可阅读正文和本地 SVG，Mermaid 与数学公式可回退为源码。

**使用 AutoTango 命令行**

```bash
python3 -B -m autotango docs-serve
```

**只使用 Python 标准库**

```bash
python3 -m http.server -d docs 8080
```

**预览 MkDocs Material 站点**

安装 `mkdocs-material` 后运行下列命令，在 `http://localhost:8000/` 查看预览。

```bash
mkdocs serve
```
