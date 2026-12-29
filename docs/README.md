# 昇腾全栈性能优化手册

[AutoTango v5.0](index.md) 覆盖算子、预训练、在线推理和强化学习。全书 22 章，从达芬奇核上的一次数据搬运讲起，最后用 AscendInfraBench 的 24 道任务检验端到端收益。

**为什么要跨层优化？** 以训练中的梯度同步为例。融合算子能缩短反向计算，却也可能推迟第一桶梯度就绪的时间。通信与计算重叠得少了，整步耗时反而可能上升。要判断该保留哪个补丁，需要把算子时间线、分桶策略和整步测量放在一起看。

## 三大场景与逐层展开结构

全书采用自顶向下的渐进结构：先建立昇腾硬件与 **预训练、推理服务、在线强化学习** 三大场景的全局心智模型，再进入每个框架先讲清 **技术点之间的依赖、协同与互斥关系**，随后把每一个具体技术点拆为独立小节，统一按 **解决什么问题 → 原理与机制 → 适用场景与边界 → 框架中的使用方式（含官方文档直链）** 四要素展开，最后收束到 AutoTango 全栈 RSI 自动化系统与 24 题 910B2 实证。

| 核心场景 | 主流昇腾框架 | 关键物理瓶颈 | 全书展开路径 |
|---|---|---|---|
| **预训练（Pre-Training）** | `MindSpeed-LLM`、`TorchTitan-NPU`、`HCCL` | 静态 `16Ψ` 与激活显存、5D 并行通信暴露、流水线气泡、MoE 专家负载不均 | [1.1 显存与长序列](01-pretraining/01-fundamentals-and-memory.md) → [1.2 5D 并行与通信](01-pretraining/02-parallelism-and-comm.md) → [1.3 框架与实战](01-pretraining/03-frameworks-mindspeed-torchtitan.md) |
| **推理服务（Serving）** | `vLLM-Ascend`、`SGLang-NPU` | Decode 访存带宽墙、Host 发射开销、KV 碎片与尾延迟、多卡路由偏斜 | [2.1 物理机制与 KV](02-serving/01-prefill-decode-and-kv-cache.md) → [2.2 图/前缀/投机](02-serving/02-graph-prefix-speculative.md) → [2.3 框架与多卡 MoE](02-serving/03-frameworks-vllm-sglang-moe.md) |
| **在线强化学习（RL）** | `verl-Ascend`、`MindSpeed-RL` | 五阶段显存潮汐、跨引擎权重同步与图重捕获、长尾轨迹木桶效应、数值精度漂移 | [3.1 算法与潮汐](03-rl/01-grpo-ppo-math-and-lifecycle.md) → [3.2 分布式架构](03-rl/02-distributed-rl-architecture.md) → [3.3 框架与混合架构](03-rl/03-frameworks-verl-mindspeed-rl.md) |

```mermaid
flowchart LR
    S0["第 1 层: 硬件底座与三大场景总览 (0.1-0.2)"] --> S1["第 2 层: 框架内技术点全景关系 (依赖 · 协同 · 互斥)"]
    S1 --> S2["第 3 层: 一技一节四要素展开 (问题 · 原理 · 场景 · 用法)"]
    S2 --> S3["第 4 层: AutoTango 全栈 RSI 与 24 题实证 (4.1-6.5)"]
```

## 全栈 RSI 如何工作

AutoTango 把框架配置和算子改动写入中间表示（IR），检索相似瓶颈的处理记录，再生成候选方案。每轮先检查数值、显存和延迟约束，再比较可行方案。系统把实测结果写回知识库，用来调整下一轮的检索和成本估计，这就是本手册所说的递归自我改进（RSI）。

![四类工作负载经过统一 IR、Tango-HGR 检索与多目标搜索，在虚拟验证和昇腾实测之间形成校准闭环](assets/svg/fullstack-rsi-panorama.svg)

> **如何解读加速比**　V1 和 V1.5 用于筛选候选。引用加速比时，请核对 V2 的设备、基线和配对回执。校准的目标是降低预测误差，报告性能收益仍需实测。

## 按角色选读

以下时间按通读正文估算，不含环境准备、代码复现和上机测量。初次接触昇腾的读者可先读 0.2，了解训练、推理和强化学习共用哪些组件。

- **算子开发工程师** · 约 80 分钟。沿数据路径判断瓶颈，再用实测耗时检查 Roofline 估算。 0.1 → 1.2 → 4.4 → 6.1
- **预训练工程师** · 约 95 分钟。核算第二步显存峰值，选择并行切分，检查续训一致性。 1.1 → 1.2 → 1.3 → 4.1 → 6.2
- **推理服务工程师** · 约 110 分钟。用请求分布选择图分桶和缓存策略，再核对尾延迟。 2.1 → 2.2 → 2.3 → 6.4
- **在线 RL 工程师** · 约 100 分钟。跟踪采样、更新和权重刷新，检查策略版本与峰值显存。 3.1 → 3.2 → 3.3 → 4.3 → 6.3

## 课程表

| 章节 | 主题 | 读完可以回答的问题 |
|---|---|---|
| 0.1 | [达芬奇与 Roofline](00-foundations/01-ascend-hardware-architecture.md) | 如何区分计算、访存和发射瓶颈？ |
| 0.2 | [大模型基础设施](00-foundations/02-llm-infra-landscape.md) | 同一份权重在训练、推理和 RL 中如何流转？ |
| 1.1 | [预训练显存与长序列](01-pretraining/01-fundamentals-and-memory.md) | 为什么第一步成功，第二步却会耗尽显存？ |
| 1.2 | [5D 并行与 HCCL](01-pretraining/02-parallelism-and-comm.md) | 哪部分集合通信会拉长训练步时？ |
| 1.3 | [MindSpeed-LLM 与 TorchTitan-NPU](01-pretraining/03-frameworks-mindspeed-torchtitan.md) | 融合补丁在哪一层生效，如何验证续训？ |
| 2.1 | [Prefill、Decode 与 KV Cache](02-serving/01-prefill-decode-and-kv-cache.md) | 在首字延迟约束下能接纳多少并发请求？ |
| 2.2 | [ACLGraph、前缀复用与投机解码](02-serving/02-graph-prefix-speculative.md) | 怎样衡量分桶、缓存命中和草稿验证的开销？ |
| 2.3 | [vLLM-Ascend 与 SGLang-NPU](02-serving/03-frameworks-vllm-sglang-moe.md) | 专家负载不均如何影响多卡推理？ |
| 3.1 | [GRPO、PPO 与显存生命周期](03-rl/01-grpo-ppo-math-and-lifecycle.md) | 五个阶段中哪些张量必须同时驻留？ |
| 3.2 | [分布式 RL 与权重同步](03-rl/02-distributed-rl-architecture.md) | 怎样检查采样器使用的策略版本？ |
| 3.3 | [verl-Ascend 与 MindSpeed-RL](03-rl/03-frameworks-verl-mindspeed-rl.md) | 拼接轨迹时如何隔离短卷积状态？ |
| 4.1 | [全栈 IR 与框架映射](04-rsi-architecture/01-overview-and-fullstack-ir.md) | 如何从补丁回读并核对优化意图？ |
| 4.2 | [知识库与 Tango-HGR](04-rsi-architecture/02-knowledge-base-and-tango-hgr.md) | 检索截断后，哪些护栏仍须执行？ |
| 4.3 | [帕累托搜索与 MAP-Elites](04-rsi-architecture/03-evolution-and-memory.md) | 如何保留吞吐和显存之间的不同取舍？ |
| 4.4 | [虚拟执行与 Sim2Real](04-rsi-architecture/04-virtual-runtime-and-sim2real.md) | 怎样用留出样本检查校准误差？ |
| 5.1 | [CLI 与 Studio](05-guides/01-quickstart-and-cli.md) | 如何在无卡环境中查看一次候选评估？ |
| 5.2 | [扩展 AutoTango](05-guides/02-extending-autotango.md) | 新增知识原子或硬件查找表需要哪些测试？ |
| 6.1 | [算子与 910B2 校准](06-benchmarks/01-operator-rsi-and-910b2-calibration.md) | 86 组实测如何用于计算与通信建模？ |
| 6.2 | [预训练 T01–T06](06-benchmarks/02-pretraining-t01-t06.md) | 哪些配置通过了显存与续训检查？ |
| 6.3 | [强化学习 R01–R05](06-benchmarks/03-rl-r01-r05.md) | 常驻引擎减少了哪个阶段的等待？ |
| 6.4 | [推理服务 S01–S13](06-benchmarks/04-serving-s01-s13.md) | 吞吐增加时，尾延迟是否仍达标？ |
| 6.5 | [AscendInfraBench 汇总](06-benchmarks/05-master-24task-report.md) | 如何比较 24 题的结果与适用范围？ |

## 图解索引

**数据搬运与计算（0.1）**　从 HBM 读入一个分块，分别追踪矩阵核和向量核的写回路径。

![达芬奇 1C2V 微架构、六条异步流水线和两代昇腾芯片的互联对照](assets/svg/ascend-davinci-microarch.svg)

**验证与校准（4.4、6.1）**　对照通信留出集与全深度训练配置的误差，判断校准能支持哪些结论。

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
