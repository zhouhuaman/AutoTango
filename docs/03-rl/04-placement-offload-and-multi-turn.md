# 3.4 角色摆位、卸载、续跑与多轮沙箱

承接 [3.3 控制器、权重重切分与图地址稳定](03-weight-resharding-and-graph-stability.md)，本章拆解 4-Role 协同摆位与严格策略版本门禁、共置多级卸载、LPT 与 Partial Rollout 流式续跑，以及多轮 Agentic RL 工具沙箱。

## 角色摆位与发布门禁

### 四角色 PPO 摆位

#### 解决什么问题

四个角色共用两张卡，冻结打分模型也要占用权重与工作区。

#### 原理与机制

双卡共置时，两个 rank 一起训练，也可以各自采样一半请求。角色分离时，训练、采样各有一张卡，避开显存重叠却要传权重。若必须等更新完成再采样，分离还会带来空闲窗口。R03 常驻 Actor、Ref、Critic、RM，共用打包索引，依次打分，两个可训练模块各有自己的主权重和优化器。

```mermaid
sequenceDiagram
    participant R as 采样器
    participant S as 打分与优势
    participant T as 训练器
    participant V as 版本管理
    V->>R: 授予版本 t
    R->>S: 轨迹和行为概率
    S->>T: 完整组与目标
    T->>T: 更新与重分片
    T->>V: 提交就绪事件
    V->>V: 校验各卡安装完成
    V-->>R: 发布下一版本
```

#### 适用场景与边界

训练和采样分离后，严格同步仍要在每轮结束互等。不要把独立 RM 硬塞进下文的全共卡配置。

#### 框架中的使用方式

从 MindSpeed-RL PPO 配方的 `megatron_training: {stage: ray_ppo}` 和 `rl_config: {adv_estimator: gae}` 开始，逐项列出 Actor、Ref、Critic、RM 所属 rank。

> **官方参考文档**：[资源摆位](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst) · [共卡角色](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [一步滞后对照](https://github.com/volcengine/verl/blob/main/docs/advance/one_step_off.md)

### 零滞后版本与防作弊

#### 解决什么问题

一次发布只要少一个 rank 确认，下一轮就可能混用两个版本。

#### 原理与机制

在一次采样对应一次更新的严格协议下，记录 `(actor_before, sampled, actor_after, installed)`，每步应为 $(t,t,t+1,t+1)$。八次采样读取 v0 至 v7，最后安装 v8。可以在步内重叠独立工作，不能在新权重就绪前拿旧策略完成下一步采样。若允许策略滞后，应另定义数据选择和校正方法。

本地报告抽查共享嵌入前 16 行和各层 Down 投影每隔 4096 个元素，比较 Actor、Rollout、跨卡摘要和相邻版本。R01 至 R05 每步最少变化元素分别为 380、805、832、1620、776。它能发现漏写回和部分停更，不能证明全模型逐字节一致。有效更新为零也可能源于奖励饱和。先导实验曾出现 32 条全对，应检查组方差和梯度，不能只给版本号加一。

```mermaid
flowchart TB
    I["双卡共享打包索引"] --> A["Actor 采样和旧概率"]
    A --> F["Ref 冻结前向"]
    F --> M["RM 冻结前向"]
    M --> C["Critic 旧价值"]
    C --> G["GAE 和回报固定"]
    G --> U["Actor 独立优化器"]
    G --> V["Critic 独立优化器"]
    U --> P["各 rank 提交安装事件"]
    V --> P
```

#### 适用场景与边界

上图给出一种合法的 R03 式串行打分顺序，更新分支表示依赖关系，不要求并发执行。定义 `policy_lag = actor_before - sampled`。严格模式同时检查 `policy_lag == 0` 和安装链。若 rank 0 已到 v5 而 rank 1 仍为 v4，应等待或回滚未提交版本，不能先让 TP2 的一半使用 v5。

#### 框架中的使用方式

在所有 Worker 的安装回执到齐后执行下列门禁，另检查参与者集合与预期 rank 完全相同，防止重复回执替代缺失项。

```python
def check_versions(step, records):
    # 一条记录对应一个参与安装的 rank，调用前已等待设备完成事件
    assert records and all(tuple(row) == (step, step, step + 1, step + 1)
                           for row in records)
    return step + 1

assert check_versions(4, [(4, 4, 5, 5)] * 2) == 5
```

> **官方参考文档**：[资源摆位](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst) · [共卡角色](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [一步滞后对照](https://github.com/volcengine/verl/blob/main/docs/advance/one_step_off.md)

### 执行计划与审计

#### 解决什么问题

并行计划满足设备数约束，仍可能出现少采样、漏更新或过期权重。

#### 原理与机制

```mermaid
flowchart LR
    subgraph P["按轨迹 ID 关联五类记录"]
        A["角色与 rank"] --> J["逐步核对"]
        B["刷新版本"] --> J
        C["采样条数与版本"] --> J
        D["实际更新步"] --> J
        E["内存释放事件"] --> J
    end
    J --> V{"交接完整且版本匹配？"}
    V -->|是| Y["计入有效吞吐"]
    V -->|否| N["停计，回查首次缺失的交接"]
```

把角色、刷新、采样、更新与内存释放分开记录。每步按同一轨迹 ID 连接五类记录，发现版本不一致时先停止计分，再定位首次未完成的交接。

| 结构 | 描述 | 应检查的边界 |
|---|---|---|
| RolePlacementIR | 五类角色的 rank 列表 | R03 需要 Critic 与 RM，角色集合不能越界 |
| WeightRefitIR | ray、hybrid3d、hccl、ipc 和刷新间隔 | 仓内 IPC 要求 Actor 与采样 rank 集合一致 |
| RolloutEngineIR | 后端、TP、LPT 和并发槽 | TP 必须整除采样 rank 数 |
| TrainUpdateIR | FSDP2、去填充、优化器、卷积重置 | R04 单独验证跨段隔离 |
| MemoryLifecycleIR | KV 休眠与优化器卸载 | 逐阶段估算峰值，再复核实际分配 |

#### 适用场景与边界

`autotango/rl/contracts.py` 对 R01、R04 锁定基准放置和引擎字段，R05 指定独立解码器。结构能表达某个配置，不等于该配置通过数值或版本检查。筛选时先排除错版、漏算和 OOM，再比较吞吐、峰值显存、慢卡等待及刷新时间。用 IPC 近似同进程共享时，记录这种映射的误差。

#### 框架中的使用方式

读取 verl 的 `actor_rollout_ref.rollout.tensor_model_parallel_size=2` 对照实际通信组，再把版本和采样数与 RLFSIR 逐项比较。

> **官方参考文档**：[角色与资源池](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst) · [内存调度](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md)

## 共置执行与显存卸载

### 一体化进程角色切换

#### 解决什么问题

同卡部署多套独立 Worker 时，模型上下文和缓冲可能同时驻留。

#### 原理与机制

IntegratedWorker 在同一组设备上顺序切换角色。

全共卡部署把同一组设备按时间分给不同角色。`actor_resource` 表示总资源，按全共卡指南不重复配置 Reference、Reward 资源。当前校验器在该模式下拒绝单列的 `reward_resource`，不能直接把 R03 的独立 RM 部署搬入这一配方。即便复用模型配置，参考权重仍要冻结。断点恢复时尤其要确认 `integrated_mode_config.ref_model_load_path` 没有意外指向新 Actor。

```mermaid
stateDiagram-v2
    state "生成与 KV 驻留" as Gen
    state "卸下推理桶" as Drop
    state "按需加载冻结角色打分" as Score
    state "恢复训练分片与优化器" as Train
    state "重切分并等待权重写完" as Publish
    [*] --> Gen
    Gen --> Drop
    Drop --> Score
    Score --> Train
    Train --> Publish
    Publish --> Gen
```

#### 适用场景与边界

双卡 TP1、DP2，每卡 16 条时，Actor 打分走 2 个微批，Ref 走 4 个。若每卡训练状态要换出 10 GiB，25 GB/s 单向链路往返至少约 859 ms。即使训练峰值下降，短响应任务也可能因切换而变慢。用主机锁页量、H2D/D2H 时间和重叠区的峰值一起判断。

#### 框架中的使用方式

```yaml
rl_config:
  use_integrated_worker: true
  blocking: true
  actor_resource: {num_npus: 2}
  actor_forward_micro_batch_size: 8
  ref_forward_micro_batch_size: 4
```

> **官方参考文档**：[全共卡部署](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [梯度、优化器与参数卸载](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md)

### 多级显存卸载

#### 解决什么问题

生成峰值来自 KV，训练峰值可能来自梯度或激活。换出错误的对象无法解决当下 OOM。

#### 原理与机制

```mermaid
flowchart LR
    P["定位峰值事件"] --> O["更新阶段主权重与两矩"]
    O --> S["分片交换或复用存储二选一"]
    P --> A["反向前保存的激活"]
    A --> H["链路有空闲时换出并预取"]
    A --> R["算力有空闲时重算指定子层"]
    P --> K["生成阶段前缀块"]
    K --> Q["跨副本缓存池"]
```

| 峰值来源 | 对应开关与执行边界 | 容量和时延算例 |
|---|---|---|
| AdamW 状态 | `swap_optimizer: true`，分布式优化器配 `optimizer_selection: fused_adamw`。更新时分块搬入、计算、回写 | 12 GiB 以 `swap_optimizer_times: 16` 划分，平均每片 768 MiB。流水并发可能同时持有多片 |
| BF16 与主权重 | `reuse_fp32_param: true` 保留 BF16 值及舍入残差，在更新前复原 FP32 主权重，与上一行互斥，排除 fused EMA AdamW | 一亿参数单独的 BF16 副本约 191 MiB，这是可消除重复量的上界 |
| 注意力激活 | `swap_attention: true` 将保存的激活换出，在反向消费前预取，可配合指定层的全连接重算 | 64 MiB 在 25 GB/s 上单程约 2.68 ms。只有 2 ms 计算可遮盖时仍有等待 |
| 整层或注意力核心 | `recompute_activations` 选择性重算，或 `recompute_granularity: full`。`uniform` 指每组层数，`block` 指前若干层 | 12 层设 `recompute_num_layers: 3`，前者 4 组，后者仅前 3 层全重算 |
| Norm | MCore 配 `recompute_norm: true` 和 `recompute_norm_num_layers` | $4096\times2048$ 的 BF16 输出每份 16 MiB，8 份共 128 MiB |
| 激活函数 | `recompute_activation_function: true` 和 `recompute_activation_function_num_layers` 控制层数 | 同样 4096 行，FFN 宽 8192 时每份 64 MiB。输入仍需保留 |

#### 适用场景与边界

这些名称跨越上层配置与底层训练参数。当前 `MegatronConfig` 已注册 `swap_optimizer`、`reuse_fp32_param`、`swap_attention`、`recompute_activation_function` 等，但未直接注册 `swap_optimizer_times`、`optimizer_selection`、`recompute_norm` 和部分分层计数字段。表中这些项用于核对底层能力，不能全部直接传入顶层 YAML。下文的 YAML 只使用已注册字段。

#### 框架中的使用方式

先在 MindSpeed-RL 的 `generate_config` 分别核实 `offload_train_optimizer: true`、`offload_train_grad: true`、`offload_train_param: true`，再按峰值所在阶段逐项消融。

> **官方参考文档**：[梯度、优化器与参数卸载](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 优化器状态交换

#### 解决什么问题

12 GiB 优化器状态若整批搬入，会与当前更新分片竞争设备内存。

#### 原理与机制

```mermaid
sequenceDiagram
    participant H as 主机状态池
    participant A as 设备缓冲甲
    participant B as 设备缓冲乙
    Note over H,B: 12 GiB 等分成 16 片，每片 768 MiB
    H->>A: 预取第 1 片主权重与矩
    par 更新当前片
        A->>A: 执行 AdamW
    and 预取下一片
        H->>B: 搬入第 2 片
    end
    A->>H: 写回第 1 片新状态
    B->>B: 到齐后更新第 2 片
    H-->>A: 写回完成，缓冲甲可接第 3 片
```

Swap Optimizer 将主权重和矩按分片预取，完成更新后写回主机。16 份等分时平均每份 768 MiB，并行在途数决定真实峰值。

#### 适用场景与边界

需分布式优化器和底层 fused_adamw 路径。不能叠加主权重复用，先确认训练后端实际选择。

#### 框架中的使用方式

在已满足条件的 MindSpeed-RL 训练配方合入 `megatron_training: {use_distributed_optimizer: true, swap_optimizer: true}`，分别记录 H2D、更新和 D2H 暴露时间。

> **官方参考文档**：[优化器交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_optimizer.md) · [主权重复用](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/reuse_fp32_param.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 主权重存储复用

#### 解决什么问题

一亿个参数额外持有一份 BF16 副本约占 191 MiB，数据并行度越低，单卡压力越大。

#### 原理与机制

```mermaid
stateDiagram-v2
    state "同一存储中的 BF16 计算表示与还原信息" as Compute
    state "完成前向和反向，停止读取计算表示" as Drain
    state "还原 FP32 主权重" as Master
    state "优化器写入新主权重" as Update
    [*] --> Compute
    Compute --> Drain
    Drain --> Master: 更新前
    Master --> Update: 使用本轮梯度
    Update --> Compute: 重建下一轮计算表示
```

复用 FP32 主权重的存储，保存计算需要的 BF16 部分与还原所需的信息。更新前恢复主权重，更新后重新建立计算表示。按 DP2 均分，理论节约约 95.4 MiB 每卡。

#### 适用场景与边界

只在 BF16 训练中评估，排除 fused EMA AdamW 与优化器交换。旧版模型再检查参数聚合重叠限制。

#### 框架中的使用方式

在 MindSpeed-RL 的 `megatron_training: {reuse_fp32_param: true, swap_optimizer: false}` 对照轮，比较连续两个更新步的主权重误差与峰值。

> **官方参考文档**：[主权重复用](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/reuse_fp32_param.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 注意力激活交换

#### 解决什么问题

长上下文的反向激活挤占训练显存，整层重算又会延长更新。

#### 原理与机制

```mermaid
sequenceDiagram
    participant N as 设备计算流
    participant D as 交换流
    participant H as 主机
    N->>D: 前向保存注意力激活
    D->>H: 异步换出
    H-->>N: 换出完成后释放设备副本
    par 回传需要 2.68 ms
        H->>D: 预取该层激活
    and 可重叠计算 2 ms
        N->>N: 执行其他层反向
    end
    Note over N,D: 仍需等待至少 0.68 ms
    D-->>N: 激活到齐，继续该层反向
```

Swap Attention 将保存的激活移至主机，反向前取回。若单程需要 2.68 ms 而可遮盖 2 ms，就还需等待至少 0.68 ms。

#### 适用场景与边界

按当前指南排除 LoRA。把交换流与优化器搬运错开，避免两者争用同一通道。

#### 框架中的使用方式

在 MindSpeed-RL 的支持配方中设 `megatron_training: {use_flash_attn: true, swap_attention: true}`，按层比较反向前的等待和峰值。

> **官方参考文档**：[激活交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_attention.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 分层重计算策略

#### 解决什么问题

交换链路已经饱和时，额外换出 64 MiB 可能比重算更慢。

#### 原理与机制

```mermaid
flowchart LR
    L["12 层，相同微批"] --> B["block 选 3 层"]
    L --> U["每 3 层一组全重算"]
    subgraph F["前向保留内容"]
        B --> X["选中层留输入，其余照常"]
        U --> Y["保留 4 组入口"]
    end
    subgraph R["反向重建范围"]
        X --> A["只重算选中的 3 层"]
        Y --> C["逐组重算共 12 层"]
    end
    A & C --> T["比较峰值与耗时"]
```

保留层输入，在反向按需重建中间值。12 层按 block 重算 3 层与每 3 层分组全重算，前向保存量不同。

#### 适用场景与边界

Norm 或激活函数重算与全重算并用时按文档选 `block`，避免把同一层的释放量重复入账。先以未换出版本校验同批梯度，再逐项打开。OOM 若发生在生成阶段，减少反向保存量通常无效。

#### 框架中的使用方式

```yaml
megatron_training:
  use_mcore_models: true
  recompute_granularity: full
  recompute_method: block
  recompute_num_layers: 3
```

> **官方参考文档**：[优化器交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_optimizer.md) · [主权重复用](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/reuse_fp32_param.md) · [激活交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_attention.md) · [重算策略](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/recompute.md) · [Norm重算](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/norm_recompute.md) · [激活函数重算](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/activation_function_recompute.md) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py)

### 采样 KV 外部卸载

#### 解决什么问题

四个采样副本反复处理 4096 位置的相同提示，会重复生成三份历史。

#### 原理与机制

Rollout KV Offload 将可复用的前缀交给外部池。

```mermaid
flowchart LR
    A["副本 0 已算前缀"] --> S["Mooncake Store"]
    S -->|"同版本且块命中"| B["副本 1 读取完整块"]
    S -->|"未命中或换版"| C["重新 Prefill"]
    B --> D["按请求独立追加尾部"]
    C --> D
```

#### 适用场景与边界

同一 4096 token 前缀按每位置 112 KiB 算为 448 MiB。若四个副本原本都需重算，理想命中省去三份前向，但仍可能读回 1344 MiB。按 25 GB/s 串行取回约 56.4 ms，需与本地重算比较。缓存键要隔离策略、适配器、位置和布局。昇腾侧需 NPU 版 Mooncake 传输依赖。此池与手写 `engine_kwargs.vllm.kv_transfer_config` 互斥，当前指南排除 `separate_async`。此处的跨请求复用与训练前释放页池解决不同阶段的问题。

#### 框架中的使用方式

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    enable_prefix_caching: true
    kv_cache_pool: {enabled: true}
```

> **官方参考文档**：[Mooncake配置和模式限制](https://github.com/volcengine/verl/blob/main/docs/perf/rollout_kv_offload.md)

## 变长均衡与流式续跑

### LPT 等槽位分配

#### 解决什么问题

R02 的 32 条轨迹预算为 $(32,30,27,24,22,19,16,14)$，各重复四次。按连续次序划分，前 16 条共 452 个有效 token，后 16 条共 284 个，相差 168。最长预算分别为 32 与 22。固定槽位解码即使屏蔽完成行，也可能做无效计算，因此既要看总长度也要看最长行。

#### 原理与机制

```mermaid
flowchart TB
    O["原始轨迹编号"] --> L["按预算降序"]
    L --> A["分配到较轻的副本"]
    A --> B["按原始编号取随机流"]
    B --> C["汇总奖励"]
    C --> D["逆置换还原提示组"]
```

等槽位 LPT 依次把最长剩余任务放到尚有空槽且总负载最小的卡。这个例子两卡各得每档两条，总计各 368 个 token。本地实现按步生成整批均匀随机数后按原始编号选行。通用实现可用种子、训练步、策略版本、提示编号和响应编号标识随机流，不能按重排后的本地槽号生成。

#### 适用场景与边界

R02、R03、R05 主实验 S 到 B 的平均每步卡间采样时间差分别由 354.26、355.07、391.33 ms 降至 6.24、4.77、4.39 ms。B 同时改动了其他执行路径。更接近单因素对照的是 R04 双 TP1 副本附加实验，时间差从 179.32 降至 35.32 ms，吞吐从 731.73 升至 768.26 tok/s，即 1.050×。主实验是两张卡合成一个 TP2 采样器，不能把附加结果替换进主表。

#### 框架中的使用方式

将下列分配放在生成前，收集后按原 ID 还原，再交给组优势函数。

```python
def lpt_balanced_rank_partition(seq_budgets: list[int], world_size: int) -> tuple[list[list[int]], list[int]]:
    if world_size < 1 or any(n < 0 for n in seq_budgets):
        raise ValueError("invalid rank count or length")
    num_trajs = len(seq_budgets)
    assert num_trajs % world_size == 0
    cap_per_rank = num_trajs // world_size

    rank_bins: list[list[int]] = [[] for _ in range(world_size)]
    rank_loads = [0] * world_size

    # 按预算长度降序扫描，负载相同时按较小 rank 序号稳定决胜
    for traj_idx in sorted(range(num_trajs), key=lambda idx: (-seq_budgets[idx], idx)):
        target_rank = min(
            (r for r in range(world_size) if len(rank_bins[r]) < cap_per_rank),
            key=lambda r: (rank_loads[r], r),
        )
        rank_bins[target_rank].append(traj_idx)
        rank_loads[target_rank] += seq_budgets[traj_idx]

    # flattened[inv_perm[j]] == j
    flattened = [idx for r_list in rank_bins for idx in r_list]
    inv_perm = [0] * num_trajs
    for pos, orig_idx in enumerate(flattened):
        inv_perm[orig_idx] = pos

    return rank_bins, inv_perm
```

> **官方参考文档**：[长度分区](https://github.com/volcengine/verl/blob/main/verl/utils/tensor/seqlen_balancing.py) · [微批均衡](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/remove_padding.md)

### 差分法均衡微批

#### 解决什么问题

令 $s_i$ 为提示加响应的长度。近似代价 $c_i=a s_i+b s_i(s_i+1)/2$ 可用几档前向时间拟合。两组总长度相同也可能计算不均。如 100 与 20 的因果位置对共 5260，两个 60 只有 3660。训练前已经知道完整长度，可以用 Karmarkar–Karp 差分法近似平衡两组计算量。

#### 原理与机制

每次把两个最大负载放在相反侧，把两者的差作为新负载放回堆。一直合并到只剩一组，沿记录还原每条轨迹的去向。

```python
import heapq

def kk_two_way(costs):
    # 最大两个集合分置两侧，记录差值和两侧成员，最后还原。
    heap = [(-c, i, [i], []) for i, c in enumerate(costs)]
    heapq.heapify(heap)
    serial = len(heap)
    while len(heap) > 1:
        x, _, a, b = heapq.heappop(heap)
        y, _, c, d = heapq.heappop(heap)
        heapq.heappush(heap, (x - y, serial, a + d, b + c))
        serial += 1
    return heap[0][2:] if heap else ([], [])
```

```mermaid
flowchart LR
    A["代价 9、8、7、6"] --> B["9 与 8 分侧差 1"]
    A --> C["7 与 6 分侧差 1"]
    B --> D["差值反向合并"]
    C --> D
    D --> E["9 加 6 与 8 加 7 各 15"]
```

#### 适用场景与边界

差分法不保证两组条数相同。若 AllGather 要求等形状，需补齐元数据或选用带容量约束的划分。线上自由生成开始前并不知道结束长度，只能用预算、预测或在途负载动态补位。无论怎样重排，损失都应沿用[全局响应分母](01-grpo-ppo-math-and-lifecycle.md)。

#### 框架中的使用方式

用 verl 的分区函数对照 Karmarkar–Karp 的等容量结果。

```python
from verl.utils.tensor.seqlen_balancing import get_seqlen_balanced_partitions

parts = get_seqlen_balanced_partitions([100, 20, 60, 60], k_partitions=2, equal_size=True)
assert sorted(i for group in parts for i in group) == list(range(4))
```

这里传入原始长度，优化的是长度和。若已拟合计算代价，可将整数化的代价传给分区函数，并独立校验每箱物理 token 上限。100 与 20 分在一箱恰好平衡长度，仍可能让注意力耗时成为长尾。

> **官方参考文档**：[Karmarkar–Karp实现](https://github.com/volcengine/verl/blob/main/verl/utils/tensor/seqlen_balancing.py) · [动态批调优](https://github.com/volcengine/verl/blob/main/docs/perf/perf_tuning.rst)

### 部分生成与流式续跑

#### 解决什么问题

考虑 9 个提示、每组 4 条，目标批量为 8 组。前 8 组在第 256 拍全部完成，第 9 组有一条要生成到第 1024 拍。固定批屏障会让先完成的槽等 768 拍。若只有原始 8 组且不许更换样本，暂停最长轨迹也凑不出完整批。能否提前开始训练取决于**已经完成的整组数**和允许的版本规则。

#### 原理与机制

```mermaid
flowchart LR
    A["先完成的八组"] --> F["冻结角色提前打分"]
    B["第九组仍在生成"] --> P["暂停并保存进度"]
    F --> T["满足目标批量且通过版本检查"]
    P --> R["按续跑优先级补位"]
```

`Partial Rollout` 决定一次生成在哪里暂停，经验通道决定暂停后哪些数据可以交给谁。只有把完成条件从“所有在途请求返回”改为“足够多的指定类型样本就绪”，调度器才可能缩短等待。严格固定样本集合时仍需等最慢的必选样本。

```mermaid
stateDiagram-v2
    state "新提示与续跑队列" as Ready
    state "生成中" as Run
    state "保存未完成前缀" as Pause
    state "完成行进入打分" as Reward
    state "完整提示组达到 GBS" as Train
    Ready --> Run
    Run --> Pause: 到达切分点
    Pause --> Ready: 下轮优先
    Run --> Reward: 真实结束
    Reward --> Ready: 完整组不足
    Reward --> Train: 组数达标
    Train --> Ready: 核验版本并取新批
```

同步引擎在既定切分点成批交回，再从 TransferDock 取续跑项。异步引擎按行返回，达标后可以中断在途长尾。`partial_rollout_max_split` 限制切分轮数，不保证每段等长。下例允许最多四轮。当前特性页明确不与 VPP 同开，校验器也要求关闭 `guarantee_order`。

#### 适用场景与边界

续跑记录至少包含请求 ID、已生成 token、逐段行为概率和版本、随机流进度、剩余预算与终止原因。暂停不写 EOS，也不发终局分数。若下一段换权重，原 KV 需要重算，旧段行为概率仍要保留。允许跨版的实验应逐段统计滞后与拒绝率，按[采样校正](01-grpo-ppo-math-and-lifecycle.md)处理。严格的 R01–R05 协议只允许在同版内续跑并收齐指定轨迹，不能借新题替换慢题。

#### 框架中的使用方式

```yaml
megatron_training: {global_batch_size: 8}
rl_config:
  mini_batch_size: 8
  n_samples_per_prompt: 4
  guarantee_order: false
  partial_rollout_max_split: 4
  data_strategy: td
```

> **官方参考文档**：[部分生成](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/partial_rollout.md) · [数据就绪条件](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md) · [同步与异步续跑](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/partial_rollout.md) · [异步训练](https://github.com/volcengine/verl/blob/main/docs/advance/fully_async.md) · [跨版校正](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr.md)

### 异步水位与版本滞后

#### 解决什么问题

独立采样池快于训练时，128 条在途响应可能跨越多个版本。

#### 原理与机制

```mermaid
flowchart LR
    D["流式数据加载器"] --> R["保持在途提示水位"]
    R --> T["TransferQueue 暂存完整组"]
    T --> G["按版本检查"]
    G -->|"过期整组淘汰"| D
    G -->|"满足训练要求"| A["训练并发布新权重"]
    A --> D
```

`colocate_async` 复用设备池，`separate_async` 让独立采样池持续生成。前者需给切换留时间，后者要防止消费速度低于生产速度。下面是独立池模式的调度片段，资源池与模型另配。

#### 适用场景与边界

每批 8 组、每组 4 条时，两批水位约 16 组，四批未消费上限约 32 组、128 条。`drop` 淘汰过期完整组，`wait` 会等触及阈值的在途组且阈值至少为 2。阈值设为 `null` 会关闭版本管控。对一条使用 v6、v7、在 v9 训练的响应，`trajectory_spans` 为 2，按最新和最旧段计算的滞后分别为 2 和 3。只看最新段会遗漏过旧前缀。此例不满足本地严格同步协议。

#### 框架中的使用方式

```yaml
trainer:
  v1:
    trainer_mode: separate_async
    separate_async: {watermark_batches: 2, max_outstanding_batches: 4}
    sampler:
      max_off_policy_threshold: 8
      max_off_policy_strategy: drop
      poll_interval: 0.1
```

> **官方参考文档**：[V1异步水位](https://github.com/volcengine/verl/blob/main/docs/advance/v1_async_trainer.md) · [异步训练](https://github.com/volcengine/verl/blob/main/docs/advance/fully_async.md) · [TransferQueue](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md)

### 列式经验通道

#### 解决什么问题

32 条只缺一个奖励，若以整批为就绪条件，其余七组也要等待。

#### 原理与机制

```mermaid
sequenceDiagram
    participant R as 生成 Worker
    participant Q as 经验池
    participant F as 冻结角色
    participant T as 更新 Worker
    R->>Q: 写入轨迹 ID 与生成列
    F->>Q: 申请已完成且未领取的行
    Q-->>F: 索引与指定列
    F->>Q: 按原索引补写概率和分数
    Q->>Q: 检查版本和同组四条奖励
    Q-->>T: 发布完整组与优势
    T-->>Q: 确认最后读取后回收
```

MindSpeed-RL 的 `DataStrategy` 在初始化时选择单机内存队列 `rl_config.data_strategy: td` 或分片通道 `tq`。前者便于复查行状态，后者适合多生产者分布式读写。消费者通过 `dispatch_transfer_dock_data` 选行取列，再用 `collect_transfer_dock_data` 原位写回。相同角色的两个 DP 同时申请任意可用行时，索引分配要互斥，已分配的两组数据可以并发搬运。

32 条、每条 2048 个响应位置，行为与参考两列 FP32 共 512 KiB。一个冻结角色只需其中一列时，读取量可降至 256 KiB。若只收到 31 个分数且缺失项属于第八组，最多发布 7 个完整组。重试用版本、组号、样本号、片段序号去重，队列满时暂停领取新请求，优先消化在途组。观察最老未完成组的年龄，比只看队列深度更容易发现丢行。

#### 适用场景与边界

`TASK_QUEUE_ENABLE` 控制设备任务下发。MindSpeed-RL 指南对图模式建议设 1，eager 建议试 2，并提示并发可能抬高显存峰值。它不负责选择 TD 或 TQ。verl 的 TransferQueue 也需核对自身批数据接口，不能照抄另一仓的 `data_strategy`。

#### 框架中的使用方式

在 MindSpeed-RL 中分别用 `rl_config: {data_strategy: td}` 和 `rl_config: {data_strategy: tq}` 验证 TransferDock 与 TransferQueue，比较同组齐备时间和重复领取数。

> **官方参考文档**：[经验通道与批量](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md) · [设备任务队列](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/task_queue.md) · [verl数据通道](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md)

## 多轮智能体与环境隔离

### 多轮动作掩码

#### 解决什么问题

一次工具调用把响应分为模型动作和环境观察。模型生成的调用参数是动作，工具返回的文本只扩充下一轮上下文。若把观察也当作模型生成，就会让策略学习复述工具输出，并为根本没有采样概率的位置计算 IS。

#### 原理与机制

模型调用工具之后，返回文本可被下一轮注意力读取，但对应的策略损失权重为零。记录观察段起止位置，可以保留完整上下文并只抽取模型动作。

```mermaid
sequenceDiagram
    participant L as Agent Loop
    participant G as SGLang 或 vLLM
    participant T as 工具适配器
    participant S as 隔离沙箱
    L->>G: 提示和工具模式
    G-->>L: 动作与行为概率
    L->>T: 校验名称和参数
    T->>S: 在限额内执行
    alt 成功
        S-->>L: 观察结果和执行状态
    else 超时或异常
        S-->>L: 受控错误与终止原因
    end
    L->>G: 追加截断后的观察
    G-->>L: 最终回答
    L->>T: 释放本轨迹资源
```

#### 适用场景与边界

若模型先发 80 个 token，工具返回 400 个、截为 256 个，最后模型再生成 120 个，忽略模板分隔符时上下文追加 456 个，策略分母为 200。32 条相同轨迹的前向要多容纳 8192 个观察位置。多轮 GAE 还要区分注意力可见、模型动作与真实终止三个掩码。可先抽取动作序列再递推，若环境步也折扣则另存时间间隔。直接把观察设成前章单轮 GAE 的无效间隙会切断未来回报。

#### 框架中的使用方式

在 verl Agentic RL 配方指定多轮 Agent 与工具清单，记录每轮返回的动作区间。

```yaml
# verl，工具文件由部署环境提供
actor_rollout_ref:
  rollout:
    name: sglang
    agent: {default_agent_loop: tool_agent}
    multi_turn:
      enable: true
      format: hermes
      tool_config_path: ./tools.yaml
```

> **官方参考文档**：[Agentic-RL](https://github.com/volcengine/verl/blob/main/docs/start/agentic_rl.rst) · [Agent-Loop](https://github.com/volcengine/verl/blob/main/docs/advance/agent_loop.rst) · [多轮工具](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/multiturn.rst)

### 工具沙箱与超时

#### 解决什么问题

工具重试会产生重复观察，输出不截断还会挤掉下一轮的响应预算。

#### 原理与机制

```mermaid
sequenceDiagram
    participant M as 模型
    participant A as 会话管理器
    participant S as 隔离沙箱
    M->>A: 生成工具动作，记录调用 ID 与版本
    A->>S: 限时执行并限制资源
    alt 按时完成
        S-->>A: 返回工具结果
        A->>A: 按调用 ID 去重并截断
        A-->>M: 追加观察，损失掩码置零
    else 超时或取消
        A->>S: 停止任务并释放会话
        A->>A: 单列失败原因，丢弃迟到结果
    end
    opt 正常对话结束
        A->>S: 回收仍存活的会话
    end
```

将工具调用 ID 关联请求和版本。执行结果先去重、截断，再写入观察区，终止或取消都回收会话。

#### 适用场景与边界

verl 先核对数据的 `agent_name` 与注册表，再比对分轮追加和整段重分词得到的 token ID。Sandbox Fusion 指南已注明旧 `SandboxFusionTool` 从仓中移除。需要会话状态时按 `BaseTool` 实现创建、执行与释放，对无状态函数可用 `function_tool`。把执行放在隔离环境中，限制时间、输出、文件访问和网络，按调用 ID 去重。超时和取消也要释放资源，并分别记录工具失败率、模型答错率和等待时间。

#### 框架中的使用方式

以下 MindSpeed-RL 配方限制调用次数和返回长度。进程隔离和权限由工具服务落实。

```yaml
# MindSpeed-RL ReTool，数据预处理模板选 qwen_retool
rl_config:
  verifier_function: [retool_reward]
  async_engine: true
  multi_turn_enable: true
  tool_config_path: ./configs/tools/retool_config.yaml
  max_tool_calls: 1
  max_parallel_calls: 1
  max_total_response_length: 2048
  max_tool_response_length: 256
  tool_response_truncate_side: middle
  tool_parser_format: hermes
```

> **官方参考文档**：[Agentic-RL](https://github.com/volcengine/verl/blob/main/docs/start/agentic_rl.rst) · [Agent-Loop](https://github.com/volcengine/verl/blob/main/docs/advance/agent_loop.rst) · [多轮工具](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/multiturn.rst) · [沙箱接口](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/sandbox_fusion.rst) · [ReTool](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/multi_turn.md) · [A2多轮配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/dapo_qwen25_7b_A2_multi_turn.yaml)

[下一章](05-verl-ascend-deep-dive.md)把角色切换、重分片和轨迹分组落到 verl 与 MindSpeed-RL 的接口上。
