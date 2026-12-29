# 0.3 八大昇腾上游框架文档总索引

本章汇总昇腾大模型全栈生态八大核心上游仓库（MindSpeed、MindSpeed-LLM、TorchTitan-NPU、HCCL、vLLM-Ascend、SGLang、verl、MindSpeed-RL）以及 [Pangu-Infra](https://atomgit.com/collections/openpangu/Pangu-Infra) 六大昇腾超节点全栈实践仓库的官方入口与核心专题文档直链，所有路径均对照仓内只读镜像逐条核验。

## 昇腾框架官方文档索引

### 按状态归属定位框架

**昇腾六大开源框架官方文档总索引**覆盖 MindSpeed-LLM、TorchTitan-NPU、vLLM-Ascend、SGLang、verl 与 MindSpeed-RL。另列 MindSpeed 并行组件和 HCCL 通信库。查一个跨框架问题时，先按状态的所有者选入口。例如训练与生成的专家编号不一致，先查 MindSpeed-RL 的重切分，再查 vLLM-Ascend 的专家映射。只有发送、接收的逻辑区间一致后，通信时延才有可比性。

```mermaid
flowchart TB
    A["训练与生成的专家编号对不上"] --> B["MindSpeed-RL 查发送分片"]
    A --> C["vLLM-Ascend 查接收映射"]
    B --> D{"同一 rank 的专家区间一致？"}
    C --> D
    D -->|"否"| N["先修复重切分或逆置换"]
    D -->|"是"| Y["再到 HCCL 对比同一消息的耗时"]
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d
    class Y good
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class N warn
```

### 仓库分支与特性文档

```mermaid
flowchart TB
    A["例 · 查看 MindSpeed-LLM 特性"] --> B["master 链接指向当前说明"]
    A --> C["表中快照 c3e07aa1"]
    B --> D["核对参数名和适用条件"]
    C --> D
    D --> S["以实验所用提交的源码为准"]
    S --> R["记录提交号和运行环境"]
    E["CANN、torch_npu、引擎版本"] --> R
    classDef keep fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class R keep
```

| 层次 | 官方仓库主页 | 分支与核对快照 | 入门、特性与设计文档 |
|---|---|---|---|
| 并行基础 | [MindSpeed](https://gitcode.com/Ascend/MindSpeed) | `master` · `b2d2e775` | [安装](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/install_guide.md) · [快速开始](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/quickstart.md) · [序列并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/sequence-parallel.md) · [混合上下文并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md) |
| 整模训练 | [MindSpeed-LLM](https://gitcode.com/Ascend/MindSpeed-LLM) | `master` · `c3e07aa1` | [安装](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/install_guide.md) · [预训练](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/quick_start.md) · [FSDP2](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/fsdp2_quick_start.md) · [特性矩阵](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/README.md) |
| 原生分片训练 | [TorchTitan-NPU](https://gitcode.com/cann/torchtitan-npu) | `master` · `c8990d9a` | [安装](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/installation.md) · [快速开始](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/quickstart.md) · [架构](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md) · [上下文并行](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/context_parallel.md) |
| 集合通信 | [HCCL](https://gitcode.com/cann/hccl) | `master` · `3d8f1e57` | [快速开始](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/quick_start.md) · [架构](https://gitcode.com/cann/hccl/blob/master/docs/zh/architecture/architecture-brief.md) · [集合算法](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/README.md) · [AllReduce](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAllReduce.md) |
| 推理引擎 | [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) | `main` · `6aa48276` | [安装](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/installation.md) · [快速开始](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start.md) · [特性矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/support_matrix/feature_matrix.md) · [EPLB设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/model_runner_v2_eplb.md) |
| 推理与调度 | [SGLang](https://github.com/sgl-project/sglang) | `main` · `32ebd074` | [安装](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx) · [快速开始](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/quick_start.mdx) · [特性矩阵](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx) · [调优](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx) |
| RL 控制与执行 | [verl](https://github.com/volcengine/verl) | `main` · `5b337616` | [NPU入门](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/quick_start.rst) · [HybridFlow](https://github.com/volcengine/verl/blob/main/docs/hybrid_flow.rst) · [后端矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md) · [采样校正](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr.md) |
| 昇腾分布式 RL | [MindSpeed-RL](https://gitcode.com/Ascend/MindSpeed-RL) | `master` · `adb494ad` | [安装](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/install_guide.md) · [GRPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/grpo.md) · [PPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/ppo.md) · [特性目录](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/README.md) · [权重重切分](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) |

#### 复现实验的版本记录

表中链接指向各仓主分支，版本会随上游推进。复现实验时把提交号与 CANN、torch_npu、推理引擎版本一起记录。算法口径见[在线更新](../03-rl/01-grpo-ppo-math-and-lifecycle.md)，跨进程交接见[分布式架构](../03-rl/03-weight-resharding-and-graph-stability.md)，配置和故障定位见[两仓专题导航](../03-rl/05-verl-ascend-deep-dive.md)。

## openPangu-Infra 昇腾超节点全栈仓库索引

### Pangu-Infra 六仓全栈协同拓扑

面向 Atlas 900 A3 超节点与昇腾 950 超节点的 505B 混合注意力大模型与生成式推荐系统，[Pangu-Infra 官方开源合集](https://atomgit.com/collections/openpangu/Pangu-Infra)按全栈职责划分为六个相互咬合的上游仓库：大规模低精预训练底座 `openPangu-training-system`、异步多轮强化学习框架 `openPangu-RL-system`、十万级并发五类异构工具环境 `openPangu-sandbox-system`、A3 超节点长上下文分离推理栈 `openPangu-inference-system`、昇腾 950 生成式推荐推理栈 `openPangu-genrec-Infer`，以及跨训推共用的达芬奇微架构核心算子库 `openPangu-op`。全书在 **Part 7 · openPangu 昇腾超节点全栈实践**（第 7.1 至 7.4 章）对其工程机制与 AutoTango 知识原子做了逐层映射。

```mermaid
flowchart TB
    COL["AtomGit 合集: Pangu-Infra (6 大超节点核心仓库)"] --> TR["openPangu-training-system (505B 预训练与 950 超节点低精训练 -> 7.1)"]
    COL --> RL["openPangu-RL-system (异步多轮 Agentic RL 与快慢分池 -> 7.2)"]
    COL --> SB["openPangu-sandbox-system (十万级五类异构沙箱与 NPU 超分池 -> 7.2)"]
    COL --> INF["openPangu-inference-system (Atlas A3 超节点长文推理与 Pangu-Fusion -> 7.3)"]
    COL --> GR["openPangu-genrec-Infer (昇腾 950 生成式推荐与 LiteAttention -> 7.3)"]
    COL --> OP["openPangu-op (Grouped SFA / Indexer / Mega mHC / Block MX / MoonEP -> 7.4)"]
    RL <-->|"Env SDK 工具交互"| SB
    TR -->|"权重流转与格式对齐"| INF
    INF -->|"Multi-PD Rollout 引擎"| RL
    OP -->|"自定义融合算子底座"| TR
    OP -->|"低时延推理与通信算子"| INF
    OP -->|"950 推荐注意力与 TopK"| GR
    classDef pangu fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class COL,OP pangu
```

### 六大 openPangu-Infra 仓库分支与文档直链

查阅 `openPangu-Infra` 各仓设计说明书与技术报告时，需注意不同仓库采用的发布分支命名差异（如 `openPangu_2.1_A5`、`openPangu_2.1_Pro_A3`、`release_1.8.0` 与 `main`）。下表列出六个 AtomGit 仓库的官方主页、AutoTango v5.2 `SourceRef` 核验分支与快照提交号，以及经本地镜像核对的核心技术文档与对应教材章节。

```mermaid
flowchart LR
    A["从 Pangu-Infra 合集定位目标仓库"] --> B["核对发布分支 (A5 / Pro_A3 / release_1.8.0 / main)"]
    B --> C["对照表中快照提交号固定源码锚点"]
    C --> D["查阅仓内技术报告与设计说明书"]
    D --> E["关联 AutoTango 7.1-7.4 章节与 ATOM-PANGU / KIR-PANGU-OP"]
    classDef verified fill:#dcfce7,stroke:#15803d,color:#14532d
    class E verified
```

| 全栈层次 | AtomGit 官方仓库主页 | 分支与核对快照 | 核心技术报告、设计文档与对应章节 |
|---|---|---|---|
| 超节点合集总入口 | [Pangu-Infra 合集](https://atomgit.com/collections/openpangu/Pangu-Infra) | 六仓联动索引 | 汇聚预训练、Agentic RL、异构沙箱、A3 超节点推理、950 生成式推荐与昇腾核心算子六大仓库 |
| 505B 预训练与 950 低精 | [openPangu-training-system](https://atomgit.com/openpangu/openPangu-training-system) | `openPangu_2.1_A5` · `dda5cba7` | [安装指南](https://atomgit.com/openpangu/openPangu-training-system/blob/openPangu_2.1_A5/docs/zh/installation/install_guide.md) · [快速开始](https://atomgit.com/openpangu/openPangu-training-system/blob/openPangu_2.1_A5/docs/zh/user_guide/quickstart.md) · [系统架构](https://atomgit.com/openpangu/openPangu-training-system/blob/openPangu_2.1_A5/docs/zh/system_architecture_design.md) · [950低精技术报告](https://atomgit.com/openpangu/openPangu-training-system/blob/openPangu_2.1_A5/docs/昇腾950超节点openPangu高性能低精训练系统.pdf) · [第 7.1 章](../07-openpangu/01-openpangu-training-system.md) |
| 异步 Agentic RL | [openPangu-RL-system](https://atomgit.com/openpangu/openPangu-RL-system) | `release_1.8.0` · `ae04a991` | [仓库总览](https://atomgit.com/openpangu/openPangu-RL-system/blob/release_1.8.0/README.md) · [超节点RL实践](https://atomgit.com/openpangu/openPangu-RL-system/blob/release_1.8.0/docs/zh-CN/agentic-rl-ascend-supernode-practice.md) · [部署指南](https://atomgit.com/openpangu/openPangu-RL-system/blob/release_1.8.0/docs/zh-CN/deploy.md) · [数据集规范](https://atomgit.com/openpangu/openPangu-RL-system/blob/release_1.8.0/docs/zh-CN/dataset.md) · [第 7.2 章](../07-openpangu/02-openpangu-rl-and-sandbox.md) |
| 十万级异构沙箱 | [openPangu-sandbox-system](https://atomgit.com/openpangu/openPangu-sandbox-system) | `main` · `95ff7d48` | [沙箱平台报告](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/main/docs/openPangu_sandbox_platform.md) · [部署手册](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/main/DEPLOYMENT.md) · [SDK接口参考](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/main/sdk/docs/api-reference.md) · [连接跟踪预算](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/main/sdk/docs/client-conntrack-capacity.md) · [第 7.2 章](../07-openpangu/02-openpangu-rl-and-sandbox.md) |
| A3 超节点长文推理 | [openPangu-inference-system](https://atomgit.com/openpangu/openPangu-inference-system) | `openPangu_2.1_Pro_A3` · `8db52c20` | [A3超节点推理实践](https://atomgit.com/openpangu/openPangu-inference-system/blob/openPangu_2.1_Pro_A3/docs/openPangu%20基于昇腾A3超节点的高性能推理实践.md) · [Pangu-Fusion](https://atomgit.com/openpangu/openPangu-inference-system/blob/openPangu_2.1_Pro_A3/components/Pangu-Fusion/README.md) · [Omni-Proxy](https://atomgit.com/openpangu/openPangu-inference-system/blob/openPangu_2.1_Pro_A3/components/omni-proxy/README.md) · [Omni-Trace](https://atomgit.com/openpangu/openPangu-inference-system/blob/openPangu_2.1_Pro_A3/tools/omni_trace/README.md) · [第 7.3 章](../07-openpangu/03-openpangu-inference-system.md) |
| 950 生成式推荐推理 | [openPangu-genrec-Infer](https://atomgit.com/openpangu/openPangu-genrec-Infer) | `main` · `80cf9416` | [仓库总览](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/main/README.md) · [英文说明](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/main/README_EN.md) · [950生成式推荐报告](https://atomgit.com/openpangu/openPangu-genrec-Infer/blob/main/docs/openPangu-GenRec-Infer昇腾950亲和的生成式推荐推理系统.md) · [第 7.3 章](../07-openpangu/03-openpangu-inference-system.md) |
| 昇腾核心算子库 | [openPangu-op](https://atomgit.com/openpangu/openPangu-op) | `main` · `414a6ae1` | [仓库总览](https://atomgit.com/openpangu/openPangu-op/blob/main/README.md) · [Grouped-SFA](https://atomgit.com/openpangu/openPangu-op/blob/main/docs/Pangu%20Grouped%20SFA/openPangu%20昇腾算子性能优化实践之%20Pangu%20Grouped%20SFA.md) · [Indexer](https://atomgit.com/openpangu/openPangu-op/blob/main/docs/Pangu%20Indexer/openPangu%20昇腾算子性能优化实践之%20Pangu%20Indexer.md) · [mHC](https://atomgit.com/openpangu/openPangu-op/blob/main/docs/Pangu%20mHC/openPangu%20昇腾算子性能优化实践之%20Pangu%20mHC.md) · [第 7.4 章](../07-openpangu/04-openpangu-ascend-ops.md) |
