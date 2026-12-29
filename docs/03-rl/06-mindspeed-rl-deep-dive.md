# 3.6 MindSpeed-RL 深度剖析

承接 [3.5 verl-Ascend 深度剖析](05-verl-ascend-deep-dive.md)，本章系统剖析华为昇腾原生强化学习框架 MindSpeed-RL：全景关系、原生 ACLGraph / Chunked Prefill / EPLB 采样、静态权重重切分与 TP 对齐去填充，以及确定性与 msprobe 剖析。

## MindSpeed-RL · 技术点全景关系与组合决策

先用 YAML 选算法与角色，再把训练切片交给推理引擎。生成器将分段结果写回经验通道，训练只消费满足条件的行和列。

```mermaid
flowchart TB
    A["Megatron 3D 训练"] --> B["静态重切分到 vLLM TP"] --> C["图与分块 Rollout"] --> D["经验列与部分续跑"] --> E["去填充更新"]
    B -.->|"依赖 requires"| X00["层名与目标区间"]
    B -.->|"协同 synergy"| X01["IntegratedWorker 共置"]
    B -.->|"互斥 excludes"| X02["拓扑改变仍沿用旧表"]
    C -.->|"依赖 requires"| X10["任务参数可更新"]
    C -.->|"协同 synergy"| X11["同版本前缀命中"]
    C -.->|"互斥 excludes"| X12["强制 eager 同时要求回放"]
    D -.->|"依赖 requires"| X20["分段版本与完整组"]
    D -.->|"协同 synergy"| X21["Partial Rollout 减少拖尾"]
    D -.->|"互斥 excludes"| X22["VPP 或强制顺序与多片续跑"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| 静态重切分到 vLLM TP | 层名与目标区间 | IntegratedWorker 共置 | 拓扑改变仍沿用旧表 |
| 图与分块 Rollout | 任务参数可更新 | 同版本前缀命中 | 强制 eager 同时要求回放 |
| 经验列与部分续跑 | 分段版本与完整组 | Partial Rollout 减少拖尾 | VPP 或强制顺序与多片续跑 |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 长提示打断解码 | 先调 token 预算，再查前缀与图 | 以引擎生效配置为准 |
| 训练与生成分片不同 | Static Resharding、分桶、共卡切换 | 唯一行号往返和版本确认 |
| 生成专家偏斜 | 分轮采集 EPLB 并安装映射 | 核对专家副本版本和最大负载 |
| 复现失败 | 固定顺序，关闭多片，分轮采集 | 先查行为 ID，再向前定位首差 |

## MindSpeed-RL 原生采样

### GRPO 与 PPO 配方

#### 解决什么问题

同是 64 个提示，每题 16 条意味着 1024 条打分输入。把提示数当微批行数会低估工作量。

#### 原理与机制

```mermaid
flowchart TB
    D["defaults 选择模型结构"] --> M["megatron_training 训练公共项"]
    M --> A["actor_config 训练拓扑与微批"]
    M --> C["critic_config 价值网络"]
    G["generate_config 推理拓扑与采样"] --> R["rl_config 编排与优势"]
    A --> R
    C -->|"PPO"| R
    R --> B["检查组数、展开行数与资源"]
```

| 字段 | A2 GRPO 原例 | A3 PPO 原例 | 审核动作 |
|---|---|---|---|
| `megatron_training.stage` | `ray_grpo` | `ray_ppo` | 检查训练入口与算法一致 |
| `global_batch_size` × `n_samples_per_prompt` | 64 × 16 | 128 × 8 | 两例都生成 1024 条，组统计范围不同 |
| `actor_config` 的 TP、PP、微批 | 4、4、2 | 8、1、1 | 先算 DP 再核对累积轮数 |
| `rl_config.adv_estimator` | `group_norm` | `gae` | 前者按提示聚合，后者还要旧价值和回报 |
| `rl_config.mini_batch_size` | 64 | 128 | 均按提示计，打分微批按展开后的行计 |
| `generate_config.infer_tensor_parallel_size` | 2 | 8 | 与训练布局分别校验，不能沿用训练 rank 号 |

#### 适用场景与边界

A2 原例的 16 卡 Actor 以 TP4、PP4、CP1 运行，DP 为 1。静态等长且无动态分箱时，1024 条按训练微批 2 切成 512 个微批，打分按 64 和 32 分别切成 16 和 32 个。PPO 示例启用规则奖励，R03 使用冻结 RM，且 $\lambda=0.95$、价值裁剪 0.2、奖励含 KL。迁移时必须逐一复核这些差异。

#### 框架中的使用方式

```yaml
# GRPO 原例的批量与估计器
megatron_training: {stage: ray_grpo, global_batch_size: 64}
actor_config: {tensor_model_parallel_size: 4, pipeline_model_parallel_size: 4, micro_batch_size: 2}
rl_config:
  adv_estimator: group_norm
  mini_batch_size: 64
  n_samples_per_prompt: 16
  actor_forward_micro_batch_size: 64
  ref_forward_micro_batch_size: 32
generate_config: {infer_tensor_parallel_size: 2}
```

```yaml
# PPO 原例的价值与奖励路径
megatron_training: {stage: ray_ppo, global_batch_size: 128}
critic_config: {tensor_model_parallel_size: 8, pipeline_model_parallel_size: 1, micro_batch_size: 1}
rl_config:
  adv_estimator: gae
  mini_batch_size: 128
  n_samples_per_prompt: 8
  gamma: 1.0
  lam: 1.0
  cliprange_value: 0.5
  use_kl_in_reward: false
  rule_reward: true
```

> **官方参考文档**：[GRPO字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/grpo_yaml.md) · [PPO字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/ppo_yaml.md) · [A2原例](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_qwen25_32b_A2.yaml) · [A3原例](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/ppo_qwen25_32b_A3.yaml)

### ACLGraph 推理回放

#### 解决什么问题

32 槽桶只运行 25 条时，超过两成计算位置可能用于填充。

#### 原理与机制

先按版本查整页命中，给未完成提示分配行数，再按本轮实际形状选择回放桶。命中前缀会改变进入图的行数，因此不能只按提示原长推断图命中率。

```mermaid
flowchart TB
    A["按策略版本查询前缀块"] -->|"命中"| B["只计算剩余提示"]
    A -->|"冷请求"| C["完整提示"]
    B --> S["调度器预留 Decode 后分配 Prefill"]
    C --> S
    S -->|"提示未完成"| S
    S -->|"可生成"| G["匹配图桶或走 eager"]
    G --> E["返回首个生成动作"]
```

#### 适用场景与边界

**图回放。** 先以 `enforce_eager: true` 建立同输入基准，再改为 false 并按指南设置 `TASK_QUEUE_ENABLE=1`。这允许引擎选图，仍要统计实际回放。若某图桶为 32，只有 25 个活跃槽，填充占 21.875%。若建图花 240 ms、每拍省 0.4 ms，需要超过 600 拍才能摊平。DeepSeek V3 的 `torchair_graph` 是额外的模型相关选项。

#### 框架中的使用方式

下列 YAML 允许引擎选择 ACLGraph。另以 `export TASK_QUEUE_ENABLE=1` 核对任务队列。

```yaml
generate_config:
  enforce_eager: false
  enable_prefix_caching: true
  max_model_len: 4096
  max_num_batched_tokens: 4096
  max_num_seqs: 32
```

> **官方参考文档**：[ACLGraph](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/acl_graph.md) · [分块预填充](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/chunked_prefill.md) · [前缀缓存](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/vLLM_prefix_cache.md) · [任务下发](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/task_queue.md) · [生成参数注册](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/generate_config.py) · [未知键处理](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/base_config.py) · [verl生成配置](https://github.com/volcengine/verl/blob/main/verl/trainer/config/rollout/rollout.yaml)

### 分块预填充预算

#### 解决什么问题

两个 3072 位置的冷提示加上 32 个解码行，不能同时放入 4096 行预算。

#### 原理与机制

```mermaid
flowchart TB
    subgraph F["首拍 4096 行，解码优先"]
        T["32 行解码"] --> R["剩 4064 行"]
        R --> A["提示甲用 3072 行"]
        A --> B["提示乙用 992 行"]
    end
    A --> G["甲可进入生成"]
    B --> C["保存乙的 KV 与进度"]
    C --> D["后续再补 2080 行"]
    D --> H["乙可进入生成"]
```

**分块预填充。** 假设一拍预算 4096，32 个在途请求各需 1 个 Decode 位置，余下 4064。两个 3072 的冷提示，第一拍最多处理 3072+992，第二条还差 2080 才能进入生成。只有当调度器采用这种优先级时才有该分配。特性页提到 `enable_chunked_prefill`，本快照的 `GenerateConfig` 未注册同名字段，`BaseConfig.update` 会拒绝未知键。这里按引擎实际调度配置核实是否启用，不能把它硬塞进本节 YAML。verl 的 vLLM 封装则公开 `actor_rollout_ref.rollout.enable_chunked_prefill`。

#### 适用场景与边界

分块策略由实际引擎决定。预算变化只能证明允许处理的行数变化，要在时间线看到同一提示跨轮执行。

#### 框架中的使用方式

用 MindSpeed-RL `generate_config: {max_model_len: 4096, max_num_batched_tokens: 4096, max_num_seqs: 32}` 对照 Chunked Prefill 的调度轨迹。

> **官方参考文档**：[分块预填充](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/chunked_prefill.md) · [生成参数注册](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/generate_config.py) · [未知键处理](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/base_config.py) · [verl生成配置](https://github.com/volcengine/verl/blob/main/verl/trainer/config/rollout/rollout.yaml)

### 前缀复用与换版

#### 解决什么问题

同题采样四次时，公共 2048 位置可能重复计算四遍。

#### 原理与机制

```mermaid
flowchart LR
    P["4 × 3072 项"] --> V{"策略同版？"}
    V -->|同版且整块命中| S["共算前缀 2048 项"]
    S --> T["各算 1024 项"]
    T --> Y["理想共算 6144 项"]
    V -->|安装新权重| D["旧 KV 失效"]
    D --> C["冷跑核验旧版零命中"]
```

**前缀复用。** 4 条 3072 token 的提示若共享 2048 个可命中的完整前缀位置，理想 Prefill 从 12288 降到 $2048+4\times1024=6144$。实际收益取决于命中时机、块粒度与淘汰。先比同版冷、热请求，再换版冷跑，确认参数安装后不会错误命中。

#### 适用场景与边界

仅同版本、同附加输入且已发布的完整页可共享。验证换版时用新参数冷跑作对照。

#### 框架中的使用方式

在 MindSpeed-RL 分轮使用 `generate_config: {enable_prefix_caching: true}` 和 false，记录实际 Prefill 行数。

> **官方参考文档**：[前缀缓存](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/vLLM_prefix_cache.md) · [生成参数注册](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/generate_config.py)

### 专家并行分组

#### 解决什么问题

训练 EP8、推理 EP64 时，直接用本地专家下标传权重会把专家装错卡。

#### 原理与机制

```mermaid
flowchart TB
    subgraph T["训练 EP8"]
        R["训练 rank 与本地下标"] --> E["查全局逻辑专家 ID"]
    end
    subgraph I["推理 EP64"]
        E --> M["按目标网格重新定位"]
        M --> A["写入目标卡与本地槽"]
        A --> B["按逻辑 ID 回读核验"]
    end
    B --> C["统计真实路由，再判断热点"]
    R -.->|直接沿用本地下标| F["可能装错专家"]
```

EP 决定专家权重放在哪里，EPLB 用真实路由计数修正热点。MindSpeed-RL 的专家并行指南将一级通信描述为 AllGather，二级为 AllToAll 与通算融合。不要只根据 EP 度猜测实际通信路径。先按训练与推理网格核对逻辑专家 ID，再看设备上最忙的那一组。

#### 适用场景与边界

先核对模型支持与通信组拓扑。EP 解决权重放置，不能消除请求分布随时间变化的热点。

#### 框架中的使用方式

A3 配方中对照 `actor_config: {expert_model_parallel_size: 8}` 与 `generate_config: {enable_expert_parallel: true, infer_expert_parallel_size: 64}`，按逻辑编号回读。

> **官方参考文档**：[推理大EP](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/expert_parallel.md) · [A3专家配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_deepseek_r1_671b_A3_eplb.yaml)

### EPLB 采样专家均衡

#### 解决什么问题

两卡各有一半专家，实际派发仍可能达到 1536 对 512。

#### 原理与机制

```mermaid
flowchart LR
    R["逐层统计 topk_ids"] --> J["汇集各 rank 的直方图"]
    J --> M["生成冗余专家映射表"]
    M --> P["P2P 重排权重"]
    P --> D["按物理专家分发并逆置换"]
    D --> V["验证输出与最慢 rank"]
    V -->|"提示分布漂移"| R
```

一次采样 1024 个位置、Top2 共 2048 次路由。若两卡分别承担 1536、512 次，最忙卡与均值比为 1.5。将 384 次热点访问转给另一张持有等价副本的卡后，负载为 1152、896，比值变成 1.125。仅按最慢卡计算量估算，上界约 1.33 倍。若为此增加 256 MiB 专家副本，还要扣除权重迁移、每轮刷新和挤占 KV 的代价。

#### 适用场景与边界

上游示例为 256 卡 A3，训练 EP8、推理 TP4/EP64。配置中的 `generate_config.eplb_token_collects` 与说明页简写 `generate.token_collects` 不同。特性页注明推理仅支持单实例。更新时同一逻辑专家的每个物理副本必须同版，先用固定路由核对输出，再用另一批提示检查负载是否仍平衡。统计对象是采样阶段，训练反向的专家负载需另测。

#### 框架中的使用方式

MindSpeed-RL EPLB 分采集和应用两轮，生成映射后再加载。

```yaml
# 采集轮，按 A3 EPLB 配方和 GenerateConfig 的字段名
generate_config:
  enable_expert_parallel: true
  infer_expert_parallel_size: 64
  eplb_token_collects: true
  eplb_token_save_path: ./json_file
```

```yaml
# 应用轮，用生成的映射替换收集开关
generate_config:
  enable_expert_parallel: true
  infer_expert_parallel_size: 64
  eplb_token_collects: false
  expert_map_path: mindspeed_rl/workers/eplb/expert_map.json
```

> **官方参考文档**：[推理大EP](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/expert_parallel.md) · [采集与映射](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/EPLB.md) · [A3专家配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_deepseek_r1_671b_A3_eplb.yaml)

## MindSpeed-RL 权重与变长训练

### 分桶映射与对齐

#### 解决什么问题

每个小参数独立配置传输，既提高调用频率，也容易漏掉对齐空洞。

#### 原理与机制

```mermaid
flowchart TB
    T["训练侧并行布局"] --> M["静态分片映射"]
    I["推理侧并行布局"] --> M
    M --> A["模型专用权重转换"]
    A --> B["对齐后的连续缓冲"]
    B --> D["传输并等待完成"]
    D --> V["核对形状与版本"]
```

以两卡 TP2 合并为 TP1 为例，训练侧每卡持有 8 MiB 切片，推理侧每副本需 16 MiB。检查切片次序时先用行号标注权重，检查通信时再切回真实的 BF16 负载。

从 `MegatronShardingManager` 和 `MegatronStyleVllmWeightContainer` 一类组件追踪训练 TP、PP、EP、虚拟流水块到推理 rank 的映射。每一项至少记录全局参数名、源分片区间、目标分片区间、转置或置换规则、类型和版本。静态表在拓扑、模型或精度变化后重建。

模型专用 `WeightAdaptor` 处理交错 QKV、GateUp 和专家编号。若某个映射要求 `infer_ep % train_ep == 0`，只在该路径检验这个条件，其他比例需要独立的拆分或合并实现。先用每行都带唯一编号的小矩阵做往返测试，随机权重的整体范数无法发现通道置换。

`ModelWeightBuffer` 将许多小张量放进连续区间。设上一张量末端为 $o$ 字节，当前对齐要求为 $a$，下一个起点为 $a\lceil o/a\rceil$。对齐值还要兼容目标元素字节数。若单张量大于桶容量，预先划分可独立传输的连续片。接收端完成全部片段后才发布新版本。连续分配减少小块管理开销，重建整块仍可能让旧图地址失效。

例如上一个张量结束于字节 1026，对齐为 512 B，下一个从 1536 起，中间留 510 B。传输头记录实际有效长度与目标偏移，不能把对齐空洞写到下一参数。完整的 TP4 到 TP2 行映射见[静态重切分表](03-weight-resharding-and-graph-stability.md)。

#### 适用场景与边界

模型、拓扑或精度变化后重新生成映射。超桶张量必须按真实长度还原。

#### 框架中的使用方式

以 `actor_config: {tensor_model_parallel_size: 2}` 和 `generate_config: {infer_tensor_parallel_size: 1}` 验证两片合并，记录源偏移和目标有效长度。

> **官方参考文档**：[分桶与格式转换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [经验管理](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md) · [重切分架构](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [恢复与卸载](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md)

### TP 对齐去填充

#### 解决什么问题

轨迹真实偏移为 5，TP4 打包后物理偏移却是 8。

#### 原理与机制

在采用逐段 TP 对齐的 `preprocess_packed_seqs` 路径中，长度 $L_i$ 变成 $L_i'=T\lceil L_i/T\rceil$，其中 $T$ 是 TP 度。每段最多补 $T-1$ 个位置。先用填充后的大小做分箱，再检查每箱总量是否满足 `max_packing_token_size`。

例如真实长度为 5、8、3，TP4 下物理长度为 8、8、4。真实前缀和为 $[0,5,13,16]$，物理前缀和为 $[0,8,16,20]$。第二条的首个 token 在物理位置 8。若把真实偏移 5 直接用于填充后的张量，就会读到上一段的 padding。保留 `cu_seqlens` 和 `cu_seqlens_padded` 的对应关系，按后端接口选择，输出时移除填充并恢复原组序。只要求整批可整除的其他实现可采用不同布局。

```mermaid
flowchart LR
    A["真实长度 5、8、3"] --> B["TP4 物理长度 8、8、4"]
    B --> C["按 token 上限和条数分箱"]
    C --> D["段内重置位置与注意力"]
    D --> E["移除对齐行并按 ID 还原"]
```

#### 适用场景与边界

两个 3072 和一个 1024 位置在打分时可合为 7168 行，训练时需至少两箱，可分为 4096 和 3072。单条大于更新上限时分箱无法解决。上游打包函数按真实长度从每行开头取值，应先确认输入已右填充。仅统计 mask 之和无法自动修复左填充。当前校验器还排除了多模态与该去填充路径的组合。

#### 框架中的使用方式

MindSpeed-RL 的 Remove Padding 先固定三条序列再调整分箱上限。

```yaml
megatron_training:
  no_pad_to_seq_lengths: true
  reset_attention_mask: true
rl_config:
  use_remove_padding: true
  use_dynamic_bsz: true
  actor_max_packing_token_size: 8192
  ref_max_packing_token_size: 8192
  update_max_packing_token_size: 4096
  update_dynamic_max_batch_size: 4
```

> **官方参考文档**：[动态批与长度](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/remove_padding.md) · [打包实现](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/utils/remove_padding.py) · [配置校验](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/validate_config.py)

### CP 与注意力头数

#### 解决什么问题

8 卡训练同时使用 TP、PP 和 CP 时，可用 DP 只剩一份。

#### 原理与机制

Ulysses 在序列分片和注意力头分片之间做全交换。若 TP 已切走一部分头，CP 只能再切本地剩余的头。Ring 则让查询留下，轮转各段历史。

```mermaid
flowchart TB
    A["长上下文"] --> U["Ulysses 交换序列与头"]
    A --> R["Ring 轮转 KV 分块"]
    U --> F["段内因果注意力"]
    R --> F
    F --> P0["物理级 0 层 0 到 3"]
    P0 --> P1["物理级 1 层 4 到 7"]
    P1 --> V0["物理级 0 层 8 到 11"]
    V0 --> V1["物理级 1 层 12 到 15"]
```

#### 适用场景与边界

8 卡下 $DP=8/(2\times2\times2)=1$。Ulysses 要求 Q 头数可被 CP×TP 整除，16 头可以，14 头不行。若改用 `megatron_cp_algo` 和 `causal`，Ring 让局部 Q 依次与各块 KV 计算，合并时需统一行最大值和指数和。结合去填充保留段边界，不能让后一条的 Q 看见前一条的 KV。

#### 框架中的使用方式

先按以下完整拓扑核对 CP，比较流水交错时再单独切换虚拟层块。

```yaml
# 8 卡、16 层模型的拓扑推演
actor_config:
  tensor_model_parallel_size: 2
  pipeline_model_parallel_size: 2
  context_parallel_size: 2
  context_parallel_algo: ulysses_cp_algo
  attention_mask_type: general
  num_layers_per_virtual_pipeline_stage: 4
```

> **官方参考文档**：[Ulysses与Ring](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/context_parallel.md) · [虚拟流水线](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/vpp.md) · [组合限制](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/partial_rollout.md)

### VPP 流水线交错

#### 解决什么问题

两级流水在批首和批尾会出现空闲，单纯增大微批容易触及激活峰值。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as 物理级甲
    participant B as 物理级乙
    A->>A: 微批一执行第 1 至 4 层
    A->>B: 发送第 4 层激活
    par 两级交错
        B->>B: 微批一执行第 5 至 8 层
    and
        A->>A: 微批二执行第 1 至 4 层
    end
    B->>A: 微批一的第 8 层激活回到甲
    A->>A: 微批一执行第 9 至 12 层
    A->>B: 微批一进入第 13 至 16 层
    Note over A,B: 每级两个虚拟块，微批一跨级三次
```

VPP 让同一物理级轮流承载多个不相邻的层块。按前节拓扑，每级有 $16/(2\times4)=2$ 个虚拟块，微批可以交错推进，但阶段间激活传输次数也会上升。要求 PP 至少 2、层块可整分，权重转换和训练使用相同的虚拟层数。先比较每级空闲时间和在途激活，再决定是否保留。按当前指南不与 Partial Rollout 联用。

#### 适用场景与边界

VPP 与多片续跑分轮测试。切分后核验训练与权重转换对相同全局层号的解释。

#### 框架中的使用方式

在前节的 16 层模型上设 `actor_config: {pipeline_model_parallel_size: 2, num_layers_per_virtual_pipeline_stage: 4}`，比较各级空闲占比。

> **官方参考文档**：[虚拟流水线](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/vpp.md) · [组合限制](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/partial_rollout.md)

### 通信组生命周期

#### 解决什么问题

每步都新建通信组，数十步后可能出现内存上升和握手延迟。

#### 原理与机制

```mermaid
stateDiagram-v2
    state "按一致成员列表建组" as Init
    state "通信组可用" as Live
    state "完成本轮权重传输" as Sent
    state "协调退出旧组并确认新成员" as Reset
    [*] --> Init
    Init --> Live: 握手并分配资源
    Live --> Sent: 记录完成事件
    Sent --> Live: 拓扑不变且后端支持复用
    Live --> Reset: 成员变化或设备异常
    Reset --> Init: 一致重建
    Sent --> [*]: 任务结束后释放
```

固定拓扑下，检查 `initialize_model_parallel_for_vllm` 或 HCCL 权重传输引擎是否复用通信组。支持时可比较 `rebuild_group=False` 的路径。每步重建会重复握手并分配通知资源和缓冲。若看到几十步后延迟上升，同时记录存活进程组数和设备预留量。成员变化、设备异常或重启后则应按新成员一致地重建。

#### 适用场景与边界

在 `IntegratedWorker` 的角色切换之外，还可设计分组卸载，用两块锁页主机缓冲交替预取。计算第 $k$ 层时准备第 $k+1$ 层，搬运流记录就绪事件，计算流在首次消费前等待。反方向则等最后一次读取完成才能覆盖。若单层搬运比计算慢，增加缓冲数量只能吸收抖动，不能提高持续链路带宽。

#### 框架中的使用方式

在全共卡配置 `rl_config: {use_integrated_worker: true, blocking: true}` 下跟踪组成员与初始化次数，故障恢复后重新核对。

> **官方参考文档**：[一体化进程](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md)

### 经验列的就绪条件

#### 解决什么问题

同组四条中只收到三条奖励，过早计算组标准差会改变全部优势。

#### 原理与机制

```mermaid
sequenceDiagram
    participant W as 采样与打分
    participant D as TransferDock
    participant G as GRPO
    participant A as 训练端
    W->>D: 按轨迹写入响应和行为概率
    W->>D: 同一提示的前三条奖励到齐
    G->>D: 查版本、轨迹 ID 和奖励列
    D-->>G: 仅三条，暂不发布组统计
    W->>D: 第四条奖励到齐
    D-->>G: 返回同版完整组
    G->>D: 写回四条优势
    D->>A: 所需列全部就绪后交付
    A-->>D: 最后一个消费者确认后方可复用
```

`GRPOTransferDock` 和 `TransferQueueManager` 可以把提示、响应、行为 logprob、参考 logprob、奖励和优势作为分阶段就绪的列。单条响应完成后即可让冻结角色打分。同一提示的四条奖励未齐时，还不能计算该组 GRPO 标准差。每个消费者检查版本、轨迹 ID 和所需列的就绪标记。只有最后一个消费者确认完成后才复用该行。

#### 适用场景与边界

冻结模型可以逐条打分，组优势要等全组完成。取消的行必须明确作废，不能当零奖励。

#### 框架中的使用方式

先用 `rl_config: {data_strategy: td}` 跟踪行状态，再对 `tq` 分片通道重复延迟末条奖励的测试。

> **官方参考文档**：[列式消费](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md) · [一体化进程](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [分片经验通道](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md)

## MindSpeed-RL 确定性与剖析

### 确定性计算顺序

#### 解决什么问题

两个八步复跑可能消费相同的 256 条轨迹，却按不同次序组成更新批。

#### 原理与机制

分别固定数据游标、采样随机流和经验消费顺序。相同种子不会自动让异步返回顺序相同，因此还要关闭会改变样本集合的动态过滤。

```mermaid
flowchart TB
    I["同一检查点和采样种子"] --> U["比对首个不同轨迹 ID"]
    U --> T["比对动作 token 与终止位置"]
    T --> L["比对逐位 logprob 和 KL"]
    L --> A["比对组优势与全局梯度范数"]
    A --> W["比对更新后分片及采样摘要"]
```

#### 适用场景与边界

将这些值合入原有采样配置，保留温度和截断支持。`guarantee_order` 在此用于固定消费顺序，当前校验器禁止它与多片续跑并用。比较两轮各 8 步、每步 32 条时，先按 256 个轨迹 ID 对齐，再定位第一个动作差异。若只在断点恢复后出现差异，检查采样器种子、数据游标和恢复的 Actor/Ref 版本。确定性设置可缩小排查范围，无法消除奖励方差。

#### 框架中的使用方式

```yaml
megatron_training:
  seed: 1
  no_shuffle: true
  full_shuffle_instruction_dataset: false
  npu_deterministic: true
rl_config:
  guarantee_order: true
  shuffle_mini_batch: false
  filter_groups_enable: false
  partial_rollout_max_split: 1
generate_config:
  sampling_config: {seed: 1}
```

> **官方参考文档**：[确定性](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/deterministic_computation.md) · [verl复现](https://github.com/volcengine/verl/blob/main/docs/advance/determinism.md)

### 训练阶段性能采集

#### 解决什么问题

整个更新周期一起采集会混入生成和打分，无法判断是哪段挤占反向。

#### 原理与机制

```mermaid
sequenceDiagram
    participant P as 采集器
    participant A as 卡甲
    participant B as 卡乙
    Note over A,B: 生成和打分在采集窗口外
    loop 第 2 至 3 步的 Actor 更新
        P->>A: 开始采集
        P->>B: 开始采集
        par 两卡对齐事件
            A-->>P: 首个反向核、末个归约、优化器结束
        and
            B-->>P: 首个反向核、末个归约、优化器结束
        end
        P->>P: 比较归约前等待和归约后耗时
    end
    Note over P,B: 关闭采集复跑，单独报告吞吐
```

限定共卡 Actor 更新的第 2 至 3 步，对齐两卡首个反向核、末个归约与优化器结束事件。

#### 适用场景与边界

只在指南覆盖的共卡场景使用。用无采集复跑报告吞吐。

#### 框架中的使用方式

```yaml
# 性能复跑，只采共卡 Actor 更新阶段
profiler_config:
  integrated:
    profile: true
    stage: actor_update
    profile_step_start: 2
    profile_step_end: 3
    profile_level: level1
    profile_with_memory: true
    profile_save_path: ./profiler_data
```

> **官方参考文档**：[采集阶段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/profiler.md) · [日志指标](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md)

### msprobe 精度首差

#### 解决什么问题

一个 2048 位置的全层转储就可能放大到数百 MiB，先确定首个异常位置可减少落盘。

#### 原理与机制

```mermaid
flowchart LR
    I["同版同轨迹"] --> T{"首差动作？"}
    T -->|未发现| A["检查后续概率与更新"]
    T -->|第 7 个| B["只转储位置 6"]
    B --> L{"logits 不同？"}
    L -->|是| F["逐层对照，定位首次偏离"]
    L -->|否| S["核查采样与动作索引"]
```

按版本和轨迹 ID 对齐关键列，先比 token，再比该动作对应的 logits，最后进入首个不同层。

#### 适用场景与边界

两套工具的说明均限定共卡场景，PPO 多进程采集须指定阶段，不能用 `stage: all`。若首个不同位置是生成第 7 个 token，另开小批设置 `actor_infer_dump: true`，将 `token_range_start` 与 `token_range_end` 都设为 6，按零起点检查。以 32 行、2048 隐宽 BF16 为例，单个位置单层张量约 128 KiB，扩展到 2048 个位置便是 256 MiB。只用可公开的合成样本采集，真实提示和完整配置可能随关键数据写出。性能与精度分轮复测，避免混入落盘等待。

#### 框架中的使用方式

按 MindSpeed-RL 的 msprobe 配置单独复跑。

```yaml
# 精度复跑，先采关键列，再按需缩到层输入输出
msprobe_config:
  msprobe: true
  dump_path: ./msprobe_dump
  key_data_dump: true
  configurations_dump: true
  actor_infer_dump: false
  actor_train_dump: false
  step_start: 2
  step_end: 2
```

> **官方参考文档**：[确定性](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/deterministic_computation.md) · [采集阶段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/profiler.md) · [精度定位](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/msprobe.md) · [日志指标](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md) · [verl复现](https://github.com/volcengine/verl/blob/main/docs/advance/determinism.md)
