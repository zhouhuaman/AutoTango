# 4.1 全栈 RSI 架构与中间表示

把一个训练任务的微批调大，单个矩阵乘可能更快，激活峰值也会上升。若全局批量固定，梯度累积次数随之改变，通信桶的就绪时刻也会移动。只保存一个内核或一组启动参数，很难回头判断性能差异来自哪一步。

AutoTango 用中间表示（IR）分别记录工作负载、可修改的执行方案和评估结果。一次 RSI 迭代从已有经验提出改动，在同一负载下验证，再把通过与失败的证据留给下一轮。算子、预训练、推理服务与在线强化学习各有自己的数据结构和验收条件。

![AutoTango 全栈 RSI 闭环架构](../assets/svg/fullstack-rsi-panorama.svg)

## 从算子到全栈 RSI

### v1–v3 算子 RSI 底座

v1 把调度规则从后端代码中分离出来。v2 用 Tango-KIR 保存可复用的知识，用 Tango-EGIR 表达可变异的方案。v3 把算子搜索、协同审查和 Studio 放在同一套工作流中。

### v4.0–v4.5 预训练演进

v4.0–v4.1 把搜索范围扩到整步训练。v4.2 引入 V1.5 拦截，v4.3 接入上游框架，v4.4 用 T01–T06 复核专用配方。到 v4.5，910B2 的 V2 样本可用于对照和校准预测。

### v5.0 全栈统一 RSI

推理服务和在线强化学习沿用固定负载、搜索候选、核验证据的流程。选入口时先看要固定的是形状、训练步、请求流还是策略版本。

#### 四类工作负载与求值入口

| 要回答的问题 | 负载与候选 | 求值入口 | 优先核查 |
|---|---|---|---|
| 同一算子怎样按形状分派 | `CanonicalScheduleIR`、`RSIGenome` | `plan`、`precheck`、`run-rsi` | 后端、形状分支、精度和资源限制 |
| 一步训练的关键路径在哪里 | `Workload`、`FSIR` | `train-sim`、`train-evolve` | 每步 token 数、并行组和依赖 |
| 多个请求如何共享预算 | `ServingWorkloadSpec`、`ServingFSIR` | `simulate_serving`、`evolve_serving` | 吞吐、尾延迟、显存和所有对照项 |
| 采样是否读到最新策略 | `RLWorkloadSpec`、`RLFSIR` | `simulate_rl`、`evolve_rl` | 策略版本、优势与 KL、有效响应吞吐 |

#### 专用适配器与通用搜索

`train-pretrain-rsi` 单独处理 T01–T06 的专用适配器和冻结摘要。通用 `train-evolve` 以画像和拓扑为输入。两条路径的输出格式与分母不同，详见 [快速上手](../05-guides/01-quickstart-and-cli.md)。

## 算子层的调度与知识

### 多形状分派与后端投影

`autotango/evolution/ir.py` 中的 `CanonicalScheduleIR` 用 `dispatch_plan` 描述多种形状区间的分派，另存 `selected_genes`、`guard_genes` 和 `schedule_primitives`。投影目标可选 `tilelang`、`triton` 或 `ascend_npu_ir`。投影结果仍需编译、数值检查和计时。

### Tango-EGIR 分支基因组

`autotango/evolution/egir.py` 中的 `RSIGenome` 保存路由器 `router` 和分支列表 `branches`。分支可以改变拓扑变换、分块、流水同步与后端选项。`genome_id` 的输入包括算子名、类型、架构、路由和分支。代数与父代标识另存，因此同一执行方案可以追踪不同的生成路径。

### Tango-KIR 知识原子

可迁移的规则写成 `autotango/kb/kir.py` 的 `KnowledgeAtomIR`。它记录触发条件、变换、反例边界及后验。训练图的 `KIR` 则表示一次计算所引用的算子、工作量、工作区和内部通信。读代码时可用 `KIR.atoms` 追溯规则，不能把一条知识记录当成一次内核执行。

## 训练层的五层 FSIR

### 冻结负载与框架版本

`autotango/training/contracts.py` 将 `FSIR` 定义为冻结的数据类，`schema` 为 `autotango.fsir.v1`，`phase` 为 `train`。`framework` 取 `mindspeed` 或 `torchtitan_npu`。`revision`、`profile` 和 `topology_id` 决定配方解释所需的环境。`workload` 固定模型、层数、隐藏宽度、头数、专家参数、序列长度、步 token 数和有效 FLOPs。

### 五层字段与复查项

| 字段与类型 | 关键字段 | 改动后需要复查 |
|---|---|---|
| `sched: SchedIR` | `schedule`、`micro_tokens`、`accum`、`recompute`、`pipeline_stages` | 改变微批后能否保持每步工作量，层切分是否完整 |
| `parallel: ParallelIR` | `dp_shard`、`dp_replicate`、`tp`、`pp`、`cp`、`ep`、`etp`、`groups` | rank 覆盖、专家组与设备总数 |
| `graph: GraphIR` | `mode`、`backend`、`passes`、`nodes` | 节点依赖、执行流、按微批或按步重复 |
| `comm: CommIR` | `dispatcher`、`ops` | 组成员、消息字节数、算法、引擎、网络平面与分块 |
| `kir: Tuple[KIR, ...]` | `flops`、`hbm_bytes`、`workspace_bytes`、`internal_comm` | 工作区峰值及融合后通信是否重复计费 |

#### 调度与每步工作量

调整 `SchedIR` 的微批大小后，重新计算累积次数。比较两份配方时，先确认两者每步处理相同数量的 token。

#### 并行组与设备覆盖

用 `ParallelIR.groups` 核对参与者。相同的设备总数可以对应不同的分组，同一条集合通信的代价也会随之改变。

#### 计算图与重复次数

从 `GraphIR.nodes` 找到依赖和执行流，区分按微批执行的前反向与按步执行的更新，避免按累积次数重复计算更新开销。

#### 通信原语与网络平面

在 `CommIR.ops` 中对齐组成员、字节数与平面，再比较不同分块的耗时。多次小消息的启动次数也会随分块改变。

#### 算子工作区与内部通信

核对 `KIR.internal_comm` 与图上的显式通信。融合前后若同一次传输出现在两处，复算前要先确认计费归属。

#### 跨层约束与互斥开关

层间约束由 `edges` 表示，关系包括 `requires`、`excludes`、`binds`、`shares`、`invalidates`、`fuses`。框架开关在 `options` 中。以 MoE 为例，打开 `moe_overlap` 时还要检查 `moe_mc2` 是否已启用。一个布尔开关可以使整个组合失效。

#### 并行网格与专家布局

对常规训练网格，先检查 `dp_shard × dp_replicate × tp × pp × cp = world_size`。EP 与 ETP 还要结合专家布局核对，不能再把两个因子直接乘进总卡数。`autotango/training/fsir.py` 提供 `build_groups`、`normalize_with_planes` 和 `rebuild`，用来构建并行组、结合网络平面规范化方案，以及在变异后重建受影响的部分。

## 框架双向映射与回读

```mermaid
flowchart TB
    A["画像与拓扑"] --> B["规范化 FSIR"]
    B --> C["检查工作量和依赖"]
    C --> D["生成框架补丁"]
    D --> E["回读并比较标识"]
    E --> F["生成通信规则"]
    F --> G["通过后仿真与归档"]
```

### 候选与评估上下文

`TrainingSession.prepare(profile_id, topology_id, seed)` 根据画像的 `framework.*` 能力选择适配器，要求拓扑与画像架构相同。它返回 `Candidate` 和 `RunContext`。前者持有 `fsir` 与 `genome`，后者携带画像、拓扑、校准状态、后端和种子。`fsir_id` 标识方案，`context_id` 标识评估条件。相同方案在不同校准状态下可以有不同预测。

### 工作负载一致性检查

`Runtime.validate` 先核对候选身份，再调用 `ConstraintEngine.check`。即使字段各自合法，若候选改变了基线的工作负载、优化器、精度、框架、画像或拓扑，仍会收到 `WORKLOAD_CHANGED`。专项基准还会限制可调并行轴等条件。

### 双框架补丁往返验证

两个适配器 `MindSpeedAdapter` 与 `TorchTitanNPUAdapter` 都位于 `autotango/training/framework_adapters.py`。下面在内存中完成规范化、下发与回读，检查两份内置画像，不会启动训练或写入运行记录。

```bash
python3 -B - <<'PY'
from pathlib import Path
from autotango import TrainingSession, TrainingStore
from autotango.training.contracts import fsir_id
from autotango.training.session import adapter

for profile in ("ms_v3_moe", "tt_v4_graph"):
    session = TrainingSession(TrainingStore(Path("runs/docs-check")))
    candidate, ctx = session.prepare(profile, "a5_64", 17)
    f = candidate.fsir
    impl = adapter(f.framework)
    patch = impl.lower(f, ctx)
    assert patch.status == "ready"
    assert fsir_id(impl.readback(patch, ctx)) == patch.fsir_id == fsir_id(f)
    print(f.framework, f.parallel.world_size, len(f.kir), len(f.comm.ops))
PY
```

### 三阶段 Read-Back 校验

当前两个画像各得到 64 个 rank、5 条 KIR 和 56 条通信操作。这里检查的是适配器往返一致性。完整运行还会执行以下检查。

#### 1. 下发补丁与调优冲突

`Runtime.lower` 核对补丁的 FSIR 标识、修订和框架。就绪补丁回读不一致时标为 `blocked`，通信调优规则冲突时记为 `tuner_conflict`。

#### 2. 目标画像与迁移阻塞

`TrainingSession.compare` 尝试向目标画像迁移。出现迁移问题或工作负载变化时返回带 `transfer` 原因的阻塞补丁。单框架回读通过不能保证跨框架可迁移。

#### 3. 导出清单与再次回读

`exports.export` 从已提交试验取回配方，要求结果通过、目标补丁就绪、具有 `tuner_id` 且没有不支持项，再次回读。启用结构变换或基准规则时，还要检查 `readback_exact`、`first_hit_verified` 与调优标识。导出清单的 `verified_npu` 为假。

## 服务与强化学习的专用约束

### ServingFSIR 五契约

`autotango/serving/contracts.py` 将请求流与执行策略分开。`ServingWorkloadSpec` 固定题号对应的模型、框架、范围和卡数，按顺序核对每个负载的名称、模式、指标、权重和域。即便一个对照权重为零，也不能删掉它来提高得分。

| `ServingFSIR` 字段 | 类型 | 控制项 |
|---|---|---|
| `sched` | `RequestSchedIR` | 连续调度、分块预填充、批 token 预算和并发上限 |
| `graph` | `BatchGraphIR` | eager、aclgraph、piecewise 和草稿 token |
| `kv` | `KVCacheIR` | 前缀树、卷积状态、缓存条目数 |
| `parallel` | `ParallelMoEIR` | 单卡或双卡布局、专家均衡、域偏斜 |
| `kir` | `ServingKirIR` | `qkv_rmsnorm_rope` 融合开关 |

#### 请求调度与批次预算

先看 `sched` 的并发上限，再看每批可用的 token 数。即使还有空闲请求槽，预算用尽后也要等下一批。

#### 批图与草稿验证

从 `graph` 区分 eager 执行、图回放和分段执行。投机解码还需记录草稿长度，单独统计验证开销与接受率。

#### 前缀与卷积状态

`kv` 约束可复用的状态。命中前缀后，仍要验证同一请求的后续输出，混合模型还要核对短卷积历史。

#### 专家布局与域偏斜

`parallel` 决定卡间布局。比较专家均衡策略时要固定请求域，否则负载分布本身就会改变各卡排队时间。

#### 服务算子融合

`kir` 控制投影后的归一化与旋转编码融合。复测时保持批次和缓存策略不变，分开记录预填充与解码阶段的变化。

### RLFSIR 五契约

`autotango/rl/contracts.py` 的 `RLFSIR.validate(spec)` 允许回填提示和响应长度。非空响应轨迹须有 `batch_size × updates` 个正整数。R01、R04 锁定角色放置、生成 TP、生成后端并要求 FSDP2。R05 要求 `ascend_decoder`。使用 IPC 时 Actor 和 rollout 的 rank 集合必须相同。

| `RLFSIR` 字段 | 类型 | 控制项 |
|---|---|---|
| `placement` | `RolePlacementIR` | Actor、rollout、Ref、Critic、RM 的 rank 集合 |
| `refit` | `WeightRefitIR` | 传输路径与刷新间隔 |
| `rollout` | `RolloutEngineIR` | 解码后端、TP、并行槽数和 LPT |
| `train` | `TrainUpdateIR` | FSDP2、去填充、优势与 KL、优化器、卷积重置 |
| `memory` | `MemoryLifecycleIR` | KV 休眠和优化器卸载 |

#### 角色放置与设备集合

先按 `placement` 列出每个角色的 rank。若计划通过 IPC 共享权重，检查 Actor 和 rollout 的集合是否完全相同。

#### 权重刷新与可见版本

`refit` 决定权重何时传输。检查下一轮采样实际读取的版本，才能确认刷新已生效。

#### 生成引擎与长度调度

`rollout` 同时记录生成 TP 和并行槽数。比较最长任务优先调度时，需固定副本布局与响应长度序列。

#### 参数更新与轨迹隔离

`train` 控制去填充与更新。把两段响应拼接后，扰动前段并复查后段，能发现注意力掩码之外的卷积状态泄漏。

#### 显存休眠与卸载

`memory` 描述哪些状态可暂时释放。核对峰值显存时，还要把唤醒和重新加载计入完整更新的耗时。

## V0–V3 证据等级隔离

### V0、V1 与拦截记录

`training.contracts.Result.level` 只接受 V0、V1、V2、V3。V0 表示静态检查，V1 表示解析或事件仿真。V1.5 的 PyTorch 拦截结果用独立记录关联快照和试验。

### V2、V3 与官方评测

V2、V3 要走独立硬件证据路径。官方榜单是另一套评测协议。继续阅读 [知识检索](02-knowledge-base-and-tango-hgr.md)、[进化与记忆](03-evolution-and-memory.md) 和 [虚拟验证与校准](04-virtual-runtime-and-sim2real.md)。
