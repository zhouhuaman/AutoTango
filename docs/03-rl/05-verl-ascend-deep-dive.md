# 3.5 verl-Ascend 深度剖析

一个常见的故障是采样结果看起来正常，训练重算出来的 logprob 却和生成记录对不上。[策略损失](01-grpo-ppo-math-and-lifecycle.md)里这个差值要取指数。即便只错了一行，也可能改变整个提示组的更新方向。定位时先固定一条轨迹，逐项检查行为版本、预测位置、有效掩码和分片顺序。

本章用 verl 与 MindSpeed-RL 说明实现路径。类名是查找仓内适配资料和对应源码时的线索，功能与可用配置要以具体版本为准。文中 R01–R05 数据来自[本地 PyTorch、torch_npu 和 HCCL 引擎](../06-benchmarks/03-rl-r01-r05.md)，没有直接运行 verl、vLLM 或 MindSpeed-RL 的端到端基准。

## 技术点全景关系与组合决策

先确认哪个角色持有可写状态。一次更新有两条必须对齐的路径，轨迹从行为策略流向损失，参数从优化器流回生成器。图中的互斥条件只针对标出的执行路径。

```mermaid
flowchart TB
    A["训练后端"] --> B["Rollout 采样"] --> C["打包与打分"] --> D["训练更新"] --> E["分片发布与复测"]
    B -.->|"依赖 requires"| X00["已安装的策略版本"]
    B -.->|"协同 synergy"| X01["同版前缀复用"]
    B -.->|"互斥 excludes"| X02["跨版沿用旧 KV"]
    C -.->|"依赖 requires"| X10["动作索引可逆"]
    C -.->|"协同 synergy"| X11["TND 与分块词表"]
    C -.->|"互斥 excludes"| X12["把补齐行当标签"]
    E -.->|"依赖 requires"| X20["全组安装完成"]
    E -.->|"协同 synergy"| X21["静态切片与分桶"]
    E -.->|"互斥 excludes"| X22["混合版本服务"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| Rollout 采样 | 已安装的策略版本 | 同版前缀复用 | 跨版沿用旧 KV |
| 打包与打分 | 动作索引可逆 | TND 与分块词表 | 把补齐行当标签 |
| 分片发布与复测 | 全组安装完成 | 静态切片与分桶 | 混合版本服务 |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 生成和重算 logprob 不符 | 从预测行、掩码查到精度与行为分布 | 同输入单条与拼包交叉对比 |
| 训练与采样抢内存 | 先选共置方式，再定休眠和卸载 | 比较切换峰值与等待 |
| 同步后才出现首差 | 权重往返、前缀失效、分支隔离 | 逐层、逐行定位，保留失败数据 |

## 框架职责与接口对照

### 两套架构的状态归属

#### 解决什么问题

同一组 32 条轨迹可能跨越四个角色。只按进程号查日志，难以还原谁更新了哪份权重。

#### 原理与机制

```mermaid
flowchart LR
    subgraph V["verl"]
        H["HybridFlow"] --> W["Worker 组更新分片"]
        W --> K["CheckpointEngine 分桶"]
    end
    subgraph M["MindSpeed-RL"]
        C["控制器"] --> I["IntegratedWorker 更新分片"]
        I --> A["ShardingManager 重切分"]
    end
    K & A --> E["写完再发布版本"]
    E --> T["轨迹记录版本"]
```

先标明控制器、设备执行器和存储所有者，再看轨迹和权重如何交接。对每个可写张量只指定一个当前版本，其他读者在完成事件后消费。

| 要追踪的对象 | verl 常见路径 | MindSpeed-RL 常见路径 |
|---|---|---|
| 角色调度 | HybridFlow 控制器和 Worker 组 | 控制器和 IntegratedWorker |
| 训练参数 | FSDP2 的 DTensor 分片，也可接其他训练后端 | Megatron 并行组与分布式优化器 |
| 采样引擎 | 共置或分离的 vLLM-Ascend 实例 | 推理 Worker 和并行状态管理 |
| 权重切换 | 混合引擎或分桶 CheckpointEngine | ShardingManager 与 WeightAdaptor |
| 经验数据 | 按轨迹组织的批数据 | TransferDock 的按行按列消费 |
| 变长计算 | 去填充、TND、响应位置恢复 | SP 对齐、分箱、还原索引 |
| 卸载 | 分组预取和双缓冲 | MegatronOffLoader 等角色切换组件 |

#### 适用场景与边界

先在小规模上记录每个角色的进程、rank、设备、参数版本和张量地址。共置只说明角色共享部分设备，不能据此断定共享进程或物理存储。若两个对象地址相同，也要核对它们是否属于同一地址空间和同一代分配。

#### 框架中的使用方式

下文的 YAML 均为覆盖片段。先选定仓内同一版本的运行配方，再修改指定子树。一个能解析的 YAML 并不能证明 Worker 消费了这些字段。启动日志至少要打印合并后的策略名、模型类、进程组和真正选择的算子。

例如 verl 的 `actor_rollout_ref.rollout.tensor_model_parallel_size=2` 对应 MindSpeed-RL 的 `generate_config: {infer_tensor_parallel_size: 2}`。两者只指定推理 TP。

> **官方参考文档**：[verl执行角色](https://github.com/volcengine/verl/blob/main/docs/workers/engine_workers.rst) · [verl昇腾目录](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/README.md) · [特性目录](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/README.md)

## verl-Ascend · 技术点全景关系与组合决策

HybridFlow 先选训练执行器，再连接采样 Worker。共置时重点追踪页池释放和参数重装，分离时测跨池传输。

```mermaid
flowchart TB
    A["训练网格与 FSDP2"] --> B["vLLM 或 SGLang 采样"] --> C["休眠与唤醒"] --> D["去填充与词表归约"] --> E["更新后重载"]
    B -.->|"依赖 requires"| X00["后端镜像匹配"]
    B -.->|"协同 synergy"| X01["多 P 多 D 交接"]
    B -.->|"互斥 excludes"| X02["将 vLLM 分离键用于 SGLang"]
    C -.->|"依赖 requires"| X10["醒后重置前缀 KV"]
    C -.->|"协同 synergy"| X11["FSDP2 共置"]
    C -.->|"互斥 excludes"| X12["独立常驻引擎照搬休眠"]
    D -.->|"依赖 requires"| X20["有效预测行"]
    D -.->|"协同 synergy"| X21["Ulysses 与分块投影"]
    D -.->|"互斥 excludes"| X22["标签跨段错位"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| vLLM 或 SGLang 采样 | 后端镜像匹配 | 多 P 多 D 交接 | 将 vLLM 分离键用于 SGLang |
| 休眠与唤醒 | 醒后重置前缀 KV | FSDP2 共置 | 独立常驻引擎照搬休眠 |
| 去填充与词表归约 | 有效预测行 | Ulysses 与分块投影 | 标签跨段错位 |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| HF 稠密模型双卡 | 先 FSDP2 再对照 Turbo | 梯度和首轮重载先过关 |
| Rollout 挤占反向空间 | vLLM 一级休眠、醒后复位 | 对比冷跑，旧页不得命中 |
| 长回复打分峰值高 | rmpad、SP、融合 LM-Head | 对照完整词表梯度与峰值 |
| 模型依赖训练拓扑 | Megatron 及分片转换 | 预览脚本与 A2 基线分开验收 |

## verl-Ascend 后端与设备

### 设备与后端核验

#### 解决什么问题

Driver 能看到两张卡，实际 Worker 的包版本和可见卡可能不同。

#### 原理与机制

```mermaid
flowchart TB
    A["确认 SoC 与软件栈"] --> B["模型能否按 HF 结构直接训练"]
    B -->|"能"| F["FSDP2 建立小批基准"]
    F --> X["需要统一 EP 与 CP 网格时评估 FSDP-Turbo"]
    B -->|"需要 MCore 切分"| M["Megatron 与 MindSpeed 适配"]
    M --> L["独立环境验证 Agent Compose 预览"]
    X --> P["首轮更新与权重重载"]
    F --> P
    M --> P
```

| 路径 | 适用条件 | 第一项检查 |
|---|---|---|
| FSDP2 | HF 模型、按模块分片，先验证双卡稠密模型 | 两卡均分 3.205 GiB BF16 参数时静态约 1.60 GiB/卡，聚合和预取另计 |
| FSDP-Turbo | 外部 FSDPTurbo 库，在同一 DeviceMesh 组织 FSDP、EP、CP | Actor 与 Ref 同选 `fsdp_turbo`，规划 `fsdp_config.turbo_config.distributed`。此处 TP 为预留项，保持 1 |
| Megatron | 需要 TP、PP、EP 和模型专用权重转换 | 从 Megatron 训练入口选择 `strategy: megatron`，核对 Bridge 与 MindSpeed 版本。8 卡 TP2、PP2、CP1 时稠密 DP 为 2 |
| Megatron Lite | 文档现名为实验性 Megatron Agent Compose，预览脚本仍有 `mlite` 等旧标识 | 隔离验证模型导入、梯度、首轮同步与重启。不将旧文件名直接当作 910B2 可用的策略键 |

#### 适用场景与边界

分别在 Driver 和实际 Worker 的运行环境执行。若 Driver 看到两卡、单个 Worker 只看到一张，先核对资源隔离是否符合放置方案。若 Worker 看不到任何卡，再核对容器设备、可见性与 CANN 环境。出现 `q_layernorm.weight` 缺键时先检查模型转换与 MindSpeed 版本。遇到单张量大于桶容量时，先算最大张量的 `numel() * element_size()`，确认传输器是否支持拆片。910B2 按 A2 文档选镜像，950PR/950DT 的驱动、算子包和安装矩阵另列。

#### 框架中的使用方式

```python
import torch
import torch_npu
from importlib.metadata import version

assert torch.npu.is_available()
print(torch.npu.device_count(), torch.npu.get_device_name(0))
print({name: version(name) for name in ("torch", "torch-npu", "verl")})
```

> **官方参考文档**：[A2安装](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/install_guidance.rst) · [950安装](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/install_guidance_950.rst) · [NPU排错](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/faq/faq.rst) · [后端矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md) · [FSDP-Turbo](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_turbo_backend.rst) · [Megatron](https://github.com/volcengine/verl/blob/main/docs/advance/megatron_extension.rst) · [Megatron并行参数](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/megatron.yaml) · [Agent-Compose](https://github.com/volcengine/verl/blob/main/docs/advance/megatron_lite_backend.rst)

### FSDP2 稠密分片

#### 解决什么问题

1.7B BF16 权重约 3.205 GiB，复制两份还要附带各自的优化器状态。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as 数据并行卡甲
    participant B as 数据并行卡乙
    Note over A,B: 每卡静态持有约 1.60 GiB 参数分片
    loop 逐模块计算
        A->>B: AllGather 交换甲的分片
        B->>A: 交换乙的分片
        Note over A,B: 当前模块参数齐全，执行前向
    end
    Note over A,B: 反向按需再聚合，计算梯度
    A->>B: ReduceScatter 归约乙负责的梯度
    B->>A: 归约甲负责的梯度
    Note over A,B: 各自更新所属分片
```

按模块在数据并行组切片，前向前聚合，反向按所有权归约。双卡均分后静态持有约 1.60 GiB，计算时可能同时持有下一模块。

#### 适用场景与边界

适合先建 HF 稠密基准。别把静态分片大小当作训练峰值，核对聚合后的地址代次。

#### 框架中的使用方式

```yaml
# 两卡稠密模型的 FSDP2 对照
actor_rollout_ref:
  actor:
    strategy: fsdp2
    fsdp_config: {param_offload: false, optimizer_offload: false}
  ref: {strategy: fsdp2}
  rollout: {name: vllm, tensor_model_parallel_size: 1}
```

> **官方参考文档**：[后端矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md) · [FSDP扩展](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_extension.rst)

### FSDP-Turbo 网格

#### 解决什么问题

模型引入专家和长上下文后，独立选择多个并行组容易发生维度冲突。

#### 原理与机制

```mermaid
flowchart LR
    M["Actor 与 Ref 使用同一网格"] --> G["只拆分片维，大小为 2"]
    M --> U["TP、EP、Ulysses 均为 1"]
    subgraph S["示例参数沿 8 行均分"]
        G --> A["卡甲 4 行，偏移 0"]
        G --> B["卡乙 4 行，偏移 4"]
    end
    A & B --> C["按偏移拼回 8 行"]
    U --> C
    C --> V["核对形状、重叠与缺口"]
```

统一网格表达分片、专家和序列维度。双卡先只拆一维，确认每个参数对应的本地形状与全局偏移。

#### 适用场景与边界

需要外部库并匹配版本。此处 TP 保持 1，Actor 和 Ref 选择相同路径。

#### 框架中的使用方式

```yaml
# 独立的 Turbo 配置，先把 EP 与 Ulysses 固定为 1
actor_rollout_ref:
  actor:
    strategy: fsdp_turbo
    fsdp_config:
      turbo_config:
        distributed:
          fully_shard_parallel_size: 2
          tensor_parallel_size: 1
          expert_parallel_size: 1
          ulysses_parallel_size: 1
  ref: {strategy: fsdp_turbo}
```

> **官方参考文档**：[FSDP-Turbo](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_turbo_backend.rst)

### Megatron 训练后端

#### 解决什么问题

多级流水模型需要用层号和张量切片共同确定参数属主。

#### 原理与机制

```mermaid
flowchart TB
    W["8 卡，TP2 × PP2 × CP1 × DP2"] --> D["两份数据副本各 4 卡"]
    subgraph P["展开一个副本的 28 层"]
        A["流水级甲，第 1 至 14 层"] --> X["卡 0 与卡 1 各持一片"]
        B["流水级乙，第 15 至 28 层"] --> Y["卡 2 与卡 3 各持一片"]
        A -.->|传递激活| B
    end
    D --> A
    X & Y --> K["层号确定流水级，切片确定级内属主"]
```

8 卡用 TP2、PP2、CP1，剩两份数据副本。每层内部先按 TP 取片，层归属再按 PP 固定。

#### 适用场景与边界

此处以 Megatron 配方为底本。MindSpeed 在导入时通过补丁管理器注册替换，`override_transformer_config` 将字段交给底层模型。若 28 层均分两级，每级 14 层，`block` 的 2 指每级前两层重算。调试时先固定拓扑、关闭两个融合开关，逐个恢复并查看实际算子名和首个偏离的输出，避免把重算和融合一起归因。

#### 框架中的使用方式

```yaml
# verl 的 Megatron 训练入口，按 8 卡 TP2、PP2、DP2 推演
actor_rollout_ref:
  actor:
    strategy: megatron
    megatron:
      tensor_model_parallel_size: 2
      pipeline_model_parallel_size: 2
      context_parallel_size: 1
      override_transformer_config:
        use_fused_rotary_pos_emb: true
        use_fused_swiglu: true
        recompute_granularity: full
        recompute_method: block
        recompute_num_layers: 2
```

> **官方参考文档**：[Megatron](https://github.com/volcengine/verl/blob/main/docs/advance/megatron_extension.rst) · [Megatron并行参数](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/megatron.yaml)

### Megatron Lite 预览

#### 解决什么问题

旧版脚本名与新文档名不同，直接把脚本名填进 strategy 可能找不到执行器。

#### 原理与机制

```mermaid
flowchart LR
    S["megatron_lite 脚本"] --> P["预览环境"]
    subgraph R["分别核对两个入口"]
        P --> M["加载 Megatron Agent Compose"]
        P --> O["选择优化器"]
        O --> F["示例 fsdp2"]
    end
    M & F --> C["核对实际后端"]
    S -.->|误填 strategy| E["可能找不到执行器"]
```

当前项目使用 Megatron Agent Compose 名称。示例通过启动脚本加载预览适配，优化器路径单独选择。

#### 适用场景与边界

上游 DeepSeek-V4 脚本默认面向 128 GPU。这里核对入口，不据此认定 910B2 可运行该模型。

#### 框架中的使用方式

在独立预览环境按指南准备模型与依赖。

```bash
MODEL_PATH=/path/to/deepseek-v4 MLITE_ROOT=/path/to/Megatron-LM OPTIMIZER=fsdp2 bash examples/grpo_trainer/run_deepseek_v4_megatron_lite.sh
```

> **官方参考文档**：[Agent-Compose](https://github.com/volcengine/verl/blob/main/docs/advance/megatron_lite_backend.rst) · [预览启动脚本](https://github.com/volcengine/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_megatron_lite.sh)

## verl 采样与训练切换

### 共置角色的释放顺序

#### 解决什么问题

一次采样已返回，训练立刻复用旧存储，可能与未结束的设备拷贝重叠。

#### 原理与机制

生成结束先等最后一个设备读者退出，训练才可借用显存。更新后先装参数，再恢复可写的采样缓存，最后解除请求队列的等待。

```mermaid
sequenceDiagram
    participant C as 控制器
    participant R as 采样器
    participant S as 打分角色
    participant A as 训练器
    C->>R: 核对策略版本与缓存
    R->>S: 轨迹和采样概率
    R-->>C: 最后一个设备读者完成
    S->>A: 交付奖励和参考概率
    A->>A: 算优势并更新分片
    A->>R: 安装新权重
    R-->>C: 旧缓存失效且新版本就绪
```

#### 适用场景与边界

把图中的“就绪”落实到两张卡，至少要有两份安装完成回执和一份共同版本号。若请求已经返回，但某个拷贝流还在读取 KV 页，仍不能把这个页池交给训练分配器。

#### 框架中的使用方式

在 verl 的 `actor_rollout_ref.rollout.free_cache_engine=true` 路径，按最后一个读事件、训练首个写事件和下一版安装回执排序。

> **官方参考文档**：[角色切换](https://github.com/volcengine/verl/blob/main/docs/workers/engine_workers.rst) · [资源池](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst)

### vLLM 一级休眠与唤醒

#### 解决什么问题

当前 verl 的 `vllm_rollout.py` 在 NPU 分支取 `VLLM_SLEEP_LEVEL=1`。这是模块常量，不能靠同名 shell 变量切换。`layered_summon` 分支也会指定一级并提示内存风险。先弄清具体引擎对权重、KV 和图池做的是释放、换出、保留还是仅重置元数据。`free_cache_engine` 控制适配器是否向服务端请求休眠和唤醒。分别在采样结束、休眠后、训练峰值和唤醒后读取设备空闲量及框架分配量。

#### 原理与机制

如果采样池始终常驻，训练也要承担这份容量。若休眠释放 KV 而保留权重，应把重建页表与重新捕获图的时间计入下一次采样。定义 $M_0$ 为不释放的部分，$M_r,M_t$ 为两个阶段各自额外需要的空间，$M_s$ 为切换中同时存在的临时副本，则在三者互斥时

$$
M_{\rm peak}=M_0+\max(M_r,M_t,M_s).
$$

若异步预取让训练激活与采样工作区部分重叠，要对重叠区单独求和。唤醒后校验 BF16 策略版本、图指针和页池代次。旧策略计算的前缀 KV 即使 token 完全相同也可能失效，卷积历史同理。Ref 仍使用冻结权重，不能和已更新的 Actor 混用同一缓存键。

```mermaid
stateDiagram-v2
    state "生成结束并排空请求" as Drain
    state "请求一级休眠" as Sleep
    state "训练及新权重就绪" as Update
    state "唤醒权重并安装" as Weight
    state "恢复 KV 池并废弃旧页" as Cache
    state "首拍核对行为概率" as Probe
    Drain --> Sleep
    Sleep --> Update
    Update --> Weight
    Weight --> Cache
    Cache --> Probe
    Probe --> Drain
```

#### 适用场景与边界

本版 `RolloutConfig.enable_sleep_mode` 默认开启，先确认运行时未覆盖。64 GiB 的 0.5 对应约 32 GiB 的引擎预算，其中还包含模型和运行时开销。假设常驻 18 GiB，生成、训练、切换分别增加 22、34、12 GiB，互斥峰值为 52 GiB。若切换时另有 14 GiB 旧页跨入反向，峰值升至 66 GiB。先用 eager 核对旧页是否释放，再打开图回放，分开记录首次唤醒和稳态成本。

#### 框架中的使用方式

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    free_cache_engine: true
    gpu_memory_utilization: 0.5
    enforce_eager: true
```

核对混合与共置路径的 `wake_up()`。服务端唤醒后调用 `_reset_prefix_cache()`，分阶段恢复在 `resume_kv_cache()` 后检查。外部池另查版本隔离。

> **官方参考文档**：[休眠级别与调用](https://github.com/volcengine/verl/blob/main/verl/workers/rollout/vllm/vllm_rollout.py) · [vLLM昇腾实践](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_vllm_best_practices.rst) · [NPU高级特性](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/npu_advance_features.md) · [唤醒与前缀复位](https://github.com/volcengine/verl/blob/main/verl/workers/rollout/vllm/vllm_async_server.py)

### SGLang 采样进程

#### 解决什么问题

更换生成器后若丢失行为概率，重要性校正就无法恢复旧分布。

#### 原理与机制

```mermaid
sequenceDiagram
    participant A as Agent Loop
    participant W as SGLang Worker
    participant E as 经验批
    A->>W: 提交请求 ID 与采样版本
    W->>W: 用已安装策略生成
    W-->>A: 返回动作 ID、终止原因和行为对数概率
    A->>A: 逐位置对齐响应与概率
    alt 版本一致且概率完整
        A->>E: 按轨迹写入，供后续重要性修正
    else 版本不符或缺概率
        A->>A: 隔离该轨迹，核查采样记录
    end
```

两种布局都要把请求关联到正确的采样版本。SGLang Worker 接收生成请求并将 token ID、终止原因和所需概率交回 Agent Loop。多 P 多 D 则把一个 vLLM 副本拆成多个独立的 Prefill 与 Decode 引擎。外层先选副本，副本内再选择可以接收该请求 KV 的解码端。

#### 适用场景与边界

SGLang 入口存在不代表所有镜像覆盖 A2。此快照的构建指南明确排除 SGLang 1.0.0 镜像在 A2 上使用。切换后端前先核对目标硬件、内核包与模型清单，再做同批 logprob 和更新后首拍复测。

#### 框架中的使用方式

```yaml
# 方案一，使用具备兼容镜像的 SGLang Worker
actor_rollout_ref:
  rollout: {name: sglang, tensor_model_parallel_size: 2, calculate_log_probs: true}
```

> **官方参考文档**：[SGLang-Worker](https://github.com/volcengine/verl/blob/main/docs/workers/sglang_worker.rst) · [昇腾SGLang](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_sglang_best_practices.rst) · [镜像矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/dockerfile_build_guidance.rst)

### Multi-PD 引擎组

#### 解决什么问题

长提示和解码挤在同一引擎时，首字与逐项延迟会互相影响。

#### 原理与机制

一个副本内部维护多套 P 和 D 引擎。请求先选 P，再将同一策略版本的 KV 与请求标识交给 D。外层副本数与副本内阶段数分别预算。

```mermaid
flowchart TB
    A["Agent Loop"] --> S["SGLang Worker"]
    A --> R["vLLM 副本路由"]
    R --> P0["P0"]
    R --> P1["P1"]
    P0 --> H["Mooncake 交接 KV 和请求标识"]
    P1 --> H
    H --> D0["D0"]
    H --> D1["D1"]
    D0 --> T["按原轨迹 ID 回填"]
    D1 --> T
    S --> T
```

#### 适用场景与边界

卡数为 $N_P TP_P+N_D TP_D=8$，组内 P0、P1、D0、D1 分别占 0–1、2–3、4–5、6–7。双卡 910B2 预算只能容纳 1P1D 各 TP1 这样的拆法。按 112 KiB/位置，2048 个位置需交接 224 MiB，25 GB/s 时理想串行下界约 9.4 ms。测首拍、队列等待与传输重叠后再决定是否拆分。昇腾 PD 必须显式使用 Mooncake，整组需同节点。

#### 框架中的使用方式

```yaml
# 方案二，同一节点内 2P2D，每个引擎两卡
actor_rollout_ref:
  rollout:
    name: vllm
    tensor_model_parallel_size: 2
    data_parallel_size: 1
    pipeline_model_parallel_size: 1
    disaggregation:
      enabled: true
      prefill_replicas: 2
      decode_replicas: 2
      decode_tensor_model_parallel_size: 2
      transfer_backend: mooncake
```

> **官方参考文档**：[SGLang-Worker](https://github.com/volcengine/verl/blob/main/docs/workers/sglang_worker.rst) · [昇腾SGLang](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_sglang_best_practices.rst) · [镜像矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/dockerfile_build_guidance.rst) · [多P多D](https://github.com/volcengine/verl/blob/main/docs/advance/vllm_multi_pd.md)

## verl 变长训练与融合

### 一维 TND 去填充

#### 解决什么问题

设一条序列由 3 个提示 token 和 2 个响应 token 组成，位置从 0 开始。位置 2 的 hidden 预测第一个响应，位置 3 预测第二个。若直接按响应所在位置 3、4 取 hidden，两个标签全部错一位。

#### 原理与机制

| 拼接后位置 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 输入 | 提示 A | 提示 B | 提示 C | 响应 X | 响应 Y |
| 被选中的预测目标 | 忽略 | 忽略 | X | Y | 忽略 |

将非填充 token 展平，保存每条轨迹的起点、真实长度和恢复索引。若第 $i$ 条起点为 $c_i$、提示长度为 $p_i$、响应长度为 $r_i$，则预测行是 $c_i+p_i-1+j$，标签行是 $c_i+p_i+j$，其中 $0\le j<r_i$。空提示需先补合法起始符。提示中间行虽然不参加损失计算，仍参与注意力前向。

```mermaid
flowchart LR
    A["去填充 rmpad"] --> B["保存段末与标签映射"]
    B --> C["序列分片和局部 QKV"]
    C --> D["AllToAll 将序列切分变成头切分"]
    D --> E["TND 段内注意力"]
    E --> F["逆交换并恢复预测行"]
```

#### 适用场景与边界

这里传入的是该路径所需的压缩因果掩码。T03 训练示例使用 mode 3。等长段的两个因果三角形可以重合，非等长 Extend 的左上和右下对齐会给出不同的可见键集合。用一个已缓存 3 行、本轮查询 2 行的例子检查第一行能否看到前 4 个键。

R02 的 S 和 B 平均每轮 `ref_rm_ms` 分别为 2089.4 和 297.7 ms。这个计时段还包括打包、归一化与 KL，B 同时更换多个算子。7.02 倍的阶段时间比不能作为 TND 单项加速比。

#### 框架中的使用方式

verl 的 1D rmpad 先设 `actor_rollout_ref.model.use_remove_padding=true`，再用独立参考核对展平位置。

以下示例按本地 `scripts/net.py` 的等长 Q/K 自注意力使用 TND 与 `sparse_mode=2`。`cos`、`sin` 为按段内位置查好的 $[T,1,d_h]$ 张量，Q 与 K 已做头归一化。累计段末不含前导 0。

```python
# TND 自注意力示例
import torch
import torch_npu

def tnd_varlen_flash_attn(q, k, v, cos, sin, cu_seqlens_ends, compressed_causal_mask, num_q_heads, head_dim):
    # q: [N_total, num_q_heads, head_dim], k/v: [N_total, num_kv_heads, head_dim]
    q = torch_npu.npu_rotary_mul(q.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0))[0]
    k = torch_npu.npu_rotary_mul(k.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0))[0]

    # input_layout='TND' 按 actual_seq_qlen / actual_seq_kvlen 精确切分文档边界，零跨文档注意力泄漏
    attn_out = torch_npu.npu_fusion_attention(
        q, k, v,
        head_num=num_q_heads,
        input_layout="TND",
        scale=head_dim ** -0.5,
        atten_mask=compressed_causal_mask,  # [2048, 2048] triu(1) bool 张量
        sparse_mode=2, keep_prob=1.0,
        actual_seq_qlen=cu_seqlens_ends,
        actual_seq_kvlen=cu_seqlens_ends,
    )[0]
    return attn_out.reshape(q.size(0), -1)
```

> **官方参考文档**：[FSDP序列并行](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/fsdp.yaml) · [注意力实现](https://github.com/volcengine/verl/blob/main/docs/advance/attention_implementation.rst) · [昇腾算子调优](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/perf_tuning_on_ascend.rst)

### Ulysses 序列并行

#### 解决什么问题

2784 个位置分两卡后，每卡只持有半段历史，直接局部注意力会丢失另一半上下文。

#### 原理与机制

```mermaid
flowchart LR
    subgraph S["按序列分，每卡全部头"]
        A["甲前 1392 行"] --> X["AllToAll"]
        B["乙后 1392 行"] --> X
    end
    subgraph H["按头分，每卡全序列"]
        X --> C["甲 2784 行，前 8 Q 和 4 KV 头"]
        X --> D["乙 2784 行，后 8 Q 和 4 KV 头"]
        C & D --> T["各算本组头的全长注意力"]
    end
    T --> R["逆交换恢复每卡 1392 行"]
```

以两张 910B2、2784 个有效位置、16 个 Q 头和 8 个 KV 头为例。Ulysses SP2 的简单均分路径交换前每卡 1392 行全部头，交换后每卡 2784 行、8 个 Q 头和 4 个 KV 头。头维 128 时，每卡 Q 的 BF16 有效载荷均为 5.4375 MiB。交换改变所有权，不减少 Q 的总元素数。奇数长度需要补齐，额外行不进损失。GQA 头数不能均分时先核对实现是否有 KV 复制路径。

#### 适用场景与边界

必须满足头数、补齐与掩码约束。短序列先核算两次交换的暴露时间。

#### 框架中的使用方式

```yaml
actor_rollout_ref:
  model: {use_remove_padding: true}
  actor:
    strategy: fsdp2
    fsdp_config: {ulysses_sequence_parallel_size: 2}
  ref:
    strategy: fsdp2
    fsdp_config: {ulysses_sequence_parallel_size: 2}
```

> **官方参考文档**：[FSDP序列并行](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/fsdp.yaml) · [注意力实现](https://github.com/volcengine/verl/blob/main/docs/advance/attention_implementation.rst)

### LM-Head 分块融合

#### 解决什么问题

对 8192 行、151936 列，单份 FP32 logits 需要 $8192\times151936\times4=4978638848$ B，即 4.637 GiB。若只需要已选 token 的 logprob，可先按上表抽取预测行，再每次投影 512 行。单块 FP32 logits 占 296.75 MiB。与全词表硬截断不同，这种切分保留每行完整的归一化分母。

#### 原理与机制

$$
z=Wh/\tau,\qquad \log\pi(y\mid h)=z_y-
\left[m+\log\sum_v\exp(z_v-m)\right],\qquad m=\max_v z_v.
$$

下面假定温度 $\tau>0$、无词表分片、只用温度变换，所有目标下标都在词表内。若采样有 TopP、TopK 或重复惩罚，按实际所需的行为分布和训练分布分别复现处理步骤。不能把温度为零的贪婪选择直接代入除法。

```python
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def _chunk_online_lse_logprob(
    hidden_chunk: torch.Tensor,      # [C, d], BF16
    lm_head_weight: torch.Tensor,    # [V, d], BF16 (可与 embed_tokens 共享权重)
    labels_chunk: torch.Tensor,      # [C], int64 预移位目标 token ID (只移位一次)
    inv_temperature: float,
) -> torch.Tensor:
    # 仅物化当前分块 [C, V] 的局部 logits，立即升至 FP32 减少归约舍入误差
    logits_f32 = F.linear(hidden_chunk, lm_head_weight).float()
    if inv_temperature != 1.0:
        logits_f32 = logits_f32 * inv_temperature
    # 在线稳定 LogSumExp: log ∑ exp(z_v) = m + log ∑ exp(z_v - m)
    lse_f32 = torch.logsumexp(logits_f32, dim=-1)
    target_z_f32 = logits_f32.gather(dim=-1, index=labels_chunk.unsqueeze(-1)).squeeze(-1)
    return target_z_f32 - lse_f32

def selective_chunked_lm_head_logprob(
    packed_hidden: torch.Tensor,       # [N_total, d], 1D TND 主干输出隐藏态
    valid_resp_indices: torch.Tensor,  # [N_resp], 仅抽取有效响应预测位，剥离全部 Prompt 位
    pre_rolled_labels: torch.Tensor,   # [N_resp], 与 valid_resp_indices 对齐的预移位标签
    lm_head_weight: torch.Tensor,      # [V, d]
    temperature: float = 1.0,
    chunk_size: int = 512,
) -> torch.Tensor:
    """分块提取有效响应位置的 FP32 目标 token 对数概率，避免物化 [N_total, V] 巨型张量。"""
    if temperature <= 0 or chunk_size <= 0:
        raise ValueError("positive temperature and chunk size required")
    assert pre_rolled_labels.shape == valid_resp_indices.shape
    if valid_resp_indices.numel() == 0:
        return packed_hidden[:0, 0].float()
    resp_hidden = packed_hidden.index_select(0, valid_resp_indices)
    inv_temp = 1.0 / temperature
    logprob_chunks = []

    for start in range(0, resp_hidden.size(0), chunk_size):
        end = start + chunk_size
        h_sub = resp_hidden[start:end]
        y_sub = pre_rolled_labels[start:end]
        if torch.is_grad_enabled() and (resp_hidden.requires_grad or lm_head_weight.requires_grad):
            # 反传时逐块重算局部 [C, V] 投影，缩短中间张量的生存期
            lp_sub = checkpoint(_chunk_online_lse_logprob, h_sub, lm_head_weight, y_sub, inv_temp, use_reentrant=False)
        else:
            lp_sub = _chunk_online_lse_logprob(h_sub, lm_head_weight, y_sub, inv_temp)
        logprob_chunks.append(lp_sub)

    return torch.cat(logprob_chunks, dim=0)
```

代码沿行分块，块内使用 `logsumexp`。若词表也要分块，则还需维护行最大值 $m$ 与指数和 $s$。读到新块 $z'$ 时更新

$$
m'=\max(m,\max z'),\qquad
s'=e^{m-m'}s+\sum_v e^{z'_v-m'}.
$$

第一个非空块直接初始化。最终用 $m+\log s$，同时保存目标列的值。词表按 TP 分片时可先 AllReduce MAX 得全局最大值，再归约指数和与目标列贡献。训练路径还要保证反向能把梯度传给所有分片。

checkpoint 在反向重算块内投影。296.75 MiB 仅表示一份 FP32 logits，另有 BF16 输出、梯度、工作区和模型状态。测试时比较分块前后的 logprob、hidden 梯度、绑定词表梯度，再看真实峰值。对本地 32 条轨迹，$32\times64+736=2784$ 个输入位置中只需 736 个预测行，按 512 行切成 512 和 224 两块。

```mermaid
flowchart TB
    H["2784 行隐藏态"] --> I["按预测索引取 736 行"]
    I --> C["参考实现分为 512 与 224 行"]
    I --> F["融合 LM-Head 按块投影与归约"]
    C --> L["逐行目标列减 LogSumExp"]
    F --> L
    L --> T["对比 logprob 与反向梯度"]
```

#### 适用场景与边界

上面的 Python 是便于数值核对的分块实现。verl 的融合入口还要匹配模型族、标签形状、温度及词表并行组，返回 `(logprobs, entropy)`。单标签且不做归约时，两项均按预测行排列。昇腾上，`auto` 仅在识别到 950 且 TileLang 可用时选择 TileLang，其余情况回退到 Triton。`entropy_from_logits_chunk_size` 控制从已有 logits 计算熵的分块，不能据此断定投影前已经裁掉提示行。用时间线查最大中间张量是否仍为完整的 $[T,V]$。启用 Liger 或 FSDP-Turbo 时另查 NPU patch 是否应用。

#### 框架中的使用方式

用 verl 的融合 LM-Head 计算 LogProb，和上面的完整归一化对照逐行比较。

```yaml
actor_rollout_ref:
  model:
    use_fused_kernels: true
    fused_kernel_options: {impl_backend: auto}
```

```python
# verl 实际融合入口，单卡完整词表，labels 已按预测行对齐
from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

def fused_response_scores(hidden, weight, labels, temperature=1.0):
    assert hidden.shape[0] == labels.numel() and temperature > 0
    return linear_cross_entropy(hidden, weight, labels, temperature=temperature,
                                reduction="none", impl_backend="auto")
```

> **官方参考文档**：[融合后端](https://github.com/volcengine/verl/blob/main/verl/trainer/config/model/hf_model.yaml) · [LM-Head入口](https://github.com/volcengine/verl/blob/main/verl/workers/engine/fused_lm_head.py) · [融合内核分派](https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/__init__.py)

### 分片优化器范数

#### 解决什么问题

两个 rank 各自裁剪会改变全局更新方向。

#### 原理与机制

```mermaid
flowchart LR
    subgraph G["独立分片，复制项只计一次"]
        A["甲分片范数 3"] --> X["FP32 平方和 9"]
        B["乙分片范数 4"] --> Y["FP32 平方和 16"]
    end
    X & Y --> S["归约后开方得 5"]
    S --> K["阈值 1，共用系数 0.2"]
    K --> U["甲范数变为 0.6"]
    K --> V["乙范数变为 0.8"]
```

FSDP2 的 DTensor 转成本地视图后，区分全局分片与复制参数。把本地梯度提升到 FP32，按真实分片归约平方范数，裁剪后更新本地主权重和两个矩。聚合 BF16 视图时保持原分片顺序。日志中的范数采集应尽量放在已有同步边界。若每个参数都调用 `.item()`，检查时间线上的小间隙是否随参数个数增长。

#### 适用场景与边界

两个独立梯度分片的范数为 3、4，则全局范数为 5，阈值 1 时两边同乘 0.2。若复制参数在两侧都参与平方和，重复部分会让更新系统性缩小。[六桶实现](03-weight-resharding-and-graph-stability.md)给出完整的 FP32 范数归约顺序。

#### 框架中的使用方式

在 `actor_rollout_ref.actor.strategy=fsdp2` 路径先使用 `grad.to_local().float()` 检查 DTensor 本地梯度，按实际分片组核对范数，避免将重复参数算两次。

> **官方参考文档**：[FSDP扩展](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_extension.rst) · [卸载与分片](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/fsdp.yaml)

### 低精度与 950 适配

#### 解决什么问题

训练权重能导出，生成器也可能因缩放块形状不同而在首次同步失败。

#### 原理与机制

```mermaid
flowchart LR
    M["主权重"] --> B["BF16 训练基线"]
    M --> F["低精度 GEMM 与缩放"]
    B --> Q["仅导出时量化"]
    F --> Q
    Q --> S["同时发送值与缩放元数据"]
    S --> R["首轮重载与固定动作重算"]
    R --> K["比较 KL 和 IS 尾部"]
```

仅 Rollout 为 FP8 时，训练仍可用 BF16。端到端低精度还要对齐训练矩阵乘、量化范围、分块边界和推理加载器。FP8_BLOCK 示例权重按 $128\times128$ 缩放，激活按 $1\times128$。MXFP8 以每 32 个 E4M3 值附一个 E8M0 标度为例，4096 个值占 4096+128=4224 B，BF16 为 8192 B。只算载荷减少约 48.4%，若仍保留 BF16 主体及导出副本，峰值可能反增。

#### 适用场景与边界

**适用范围。** 通用 MXFP8 指南描述 Blackwell，昇腾支持表将 Qwen3-30B-A3B 的 MXFP8 示例列在 950PR/950DT。对应启动脚本还记录了特定修订首次同步形状不匹配及已验证基线 `18eb23dd`。复现时先比对量化块的形状、缩放张量、转置与专家映射，再验证连续两次刷新。910B2 本章采用 BF16 与 FP32，以上仅作容量推演和移植检查。

#### 框架中的使用方式

```yaml
# 上游 Megatron + FP8 Rollout 方案的量化子树
actor_rollout_ref:
  rollout:
    quantization: {linear: FP8_BLOCK, moe: FP8_BLOCK, ignore: []}
```

```yaml
# 昇腾 MXFP8 示例脚本中的训练侧覆盖项，独立于上一段
actor_rollout_ref:
  actor:
    megatron:
      override_transformer_config:
        fp8: e4m3
        fp8_format: e4m3
        fp8_recipe: mxfp8
        fp8_reuse_quantized_weight: false
```

> **官方参考文档**：[FP8模式](https://github.com/volcengine/verl/blob/main/docs/low_precision/fp8.md) · [MXFP8格式](https://github.com/volcengine/verl/blob/main/docs/low_precision/mxfp8.md) · [昇腾支持表](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/model_and_algorithm_support.md) · [950脚本与兼容说明](https://github.com/volcengine/verl/blob/main/examples/ascend_extras/low_precision/run_qwen3_30b_mxfp8_megatron.sh)

### verl 性能采集与归因

#### 解决什么问题

一张卡在归约中等了 17 ms，另一张晚到 12 ms。要把慢卡上游工作从通信时间中分开。

#### 原理与机制

沿同一次集合通信对齐多个 rank 的进入与离开时间。归约前的到达差反映上游负载，最后一张卡到达后的区间才用于进一步分析通信本身。

```mermaid
flowchart LR
    A["对齐两步的轨迹数量"] --> B["主机提交有空洞"]
    A --> C["HCCL 等待长"]
    A --> D["生成后切换慢"]
    B --> E["定位标量同步与小核"]
    C --> F["补采另一 rank 的入组时间"]
    D --> G["分离释放、重载与图捕获"]
```

#### 适用场景与边界

先在单 rank 采第 2、4 步，定位到等待后再采两卡同一步。若 rank 0 的归约区间为 17 ms，rank 1 晚 12 ms 入组，且同时结束，优先核查上游负载，不能把 17 ms 全计入链路成本。长响应先约束 `actor.ppo_max_token_len_per_gpu`，另调 `ref.log_prob_max_token_len_per_gpu` 和 `rollout.log_prob_max_token_len_per_gpu`。三个子树均在 `actor_rollout_ref` 下，配合各自动态批开关。最终吞吐在关闭采集后复测。

#### 框架中的使用方式

使用 verl Profiler 限定步号和 rank。

```yaml
global_profiler:
  tool: npu
  steps: [2, 4]
  save_path: ./outputs/profile
actor_rollout_ref:
  actor:
    profiler:
      enable: true
      all_ranks: false
      ranks: [0]
      tool_config:
        npu: {level: level0, discrete: true, contents: [npu, cpu]}
```

> **官方参考文档**：[采集系统](https://github.com/volcengine/verl/blob/main/docs/perf/verl_profiler_system.md) · [吞吐调优](https://github.com/volcengine/verl/blob/main/docs/perf/perf_tuning.rst) · [NPU采集](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_profiling.rst) · [时间线分析](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_performance_analysis_guide.md)
