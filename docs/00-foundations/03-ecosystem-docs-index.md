# 0.3 八大昇腾上游框架文档总索引

本章汇总昇腾大模型全栈生态八大核心上游仓库（MindSpeed、MindSpeed-LLM、TorchTitan-NPU、HCCL、vLLM-Ascend、SGLang、verl、MindSpeed-RL）的官方入口与核心专题文档直链，所有路径均对照仓内只读镜像逐条核验。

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
