# AutoTango v4.0 架构白皮书 · Phase 1 昇腾 LLM 训练 RSI

**状态**　Stage 1 设计裁决，供 Stage 2 编码。第 2–3 节定义核心线协议，第 4、7、8 节补充补丁、知识和展示记录，优先于四份 RFC 中的示意字段。文中的默认阈值、模型和 CLI 都是拟实现的工程策略。没有将估算值当作 NPU 性能结果。

## 1. 系统边界与可复核基线

优化单位为一次完整参数更新。固定模型语义、训练数据分布、有效 token 数、优化器数学定义和精度验收预算，探索调度、并行、图、通信、算子组合。首先在同一工作负载下比较，再验证跨框架迁移。排除丢 token、跳过更新、改小模型换取的“收益”。

|本地证据|可复用能力与边界|
|---|---|
|`oss_release/AutoTango` 标签 `v3.0.0-op-rsi`，提交 `3950ad82580d`|工作区 `autotango/` 的 49 个 Python 文件与标签逐字节一致，原 53 测通过。独立发布包要求 Python ≥3.9。保留 `ARCHITECTURE.md`、旧资产、懒加载和版本响应。|
|`autotango/kb/kir.py:KnowledgeAtomIR`、`evolution/egir.py:RSIGenome`、`evolution/asir.py:TangoASIR`|分别表达知识、算子搜索分支和具体调度。训练图仅按 ID 绑定快照，避免把原子后验当作每步指令。|
|`verification/{preboard,cost_model,msprof_parser}.py`、`memory/auto_memory.py`|复用算子门禁、`predict_case`、`MsprofReportParser.parse` 及短长时记忆模式。新增训练级依赖、链路竞争、校准和证据账本。|
|`refs_v4/MindSpeed` @ `b2d2e775865c`，下称 M|`mindspeed/auto_settings/search_space.py:SearchSpace.build_search_spaces` 提供候选思路。`AutoSettings.search` 有硬件依赖，离线只读源码。|
|`refs_v4/torchtitan-npu` @ `c8990d9ad56f`，下称 T|`README.md` 的配置迁移说明及 `torchtitan_npu_recipes/` 确认 Python recipe 入口。上游 TorchTitan、Megatron 运行时能力须按版本核对。|
|`refs_v4/hccl` @ `3d8f1e57094f`，下称 H|样例声明的 HCCL-VM 交互、Checker 范围和 tuner 实现可核查。本机 PATH 未发现 `hccl-vm`，仓库无对应集群 YAML 模板，桥接依赖外部安装。|
|`refs_v4/collective_comm_nvidia_vs_a5_survey.md` §6–8|作为多平面建模假设与实验设计来源。带宽和优化潜力均需校准，拓扑最终以部署的 rank graph 为准。|

**依赖方向**　CLI → TrainingSession → 领域服务 → 只读契约。静态注入器提取来源与约束 → HGR 给候选与禁忌 → EvoTrain 对 FSIR 做事务变更 → 适配器和 V0 门禁 → V1 预测与可选语义检查 → V2/V3 回执 → 记忆结晶 → 新一轮检索。Studio 只读同一份已提交快照。核心仅 Python 标准库，不导入 torch、CANN 或框架源码，不在控制面执行用户提供的字符串。

## 2. Tango-FSIR v1 数据契约

### 2.1 语法与身份

线协议为 UTF-8 JSON。下文 `id` 为长度 1–128 的 ASCII 字母、数字、点、下划线和连字符组合，拒绝路径段与控制字符。`u` 为非负整数，`p` 为正整数，`f` 为有限实数，`ratio` 在 [0,1]，`[T]` 为数组，`T?` 允许 null。布尔值与整数严格区分。除标明可省的 options 项外字段都必填。拒绝未知字段、重复键和未知枚举，不用空值代表通过。时间用 ns，容量用 B，速率用 B/s，除特别说明外比率不用百分数。

```text
FSIR = {schema:"autotango.fsir.v1", phase:"train", framework:mindspeed|torchtitan_npu,
 revision:id, profile:id, topology_id:id, workload:Workload, sched:SchedIR,
 parallel:ParallelIR, graph:GraphIR, comm:CommIR, kir:[KIR], edges:[Edge], options:Options}
Workload = {model:id,layers:p,hidden:p,heads:p,experts:u,top_k:u,seq_len:p,step_tokens:p,useful_flops:p}
SchedIR = {schedule:serial|1f1b|interleaved|dualpipev,micro_tokens:p,accum:p,
 recompute:none|selective|full,optimizer:adam|adamw|muon,dtype:bf16|fp16|fp32|fp8,
 pipeline_stages:[[u]]}
ParallelIR = {world_size:p,dp_shard:p,dp_replicate:p,tp:p,pp:p,cp:p,ep:p,etp:p,
 fsdp:none|fsdp2|hsdp|custom|simple,mesh:dense|ms_cp_ep|tt_expert|explicit,
 rank_order:[u],groups:[Group]}
Group = {id:id,axis:dp|dp_shard|dp_replicate|tp|pp|cp|ep|etp|expert_dp|world|p2p,ranks:[u]}
GraphIR = {mode:eager|compile|graph_trainer,backend:none|torchair|inductor|npugraph_ex,
 passes:[id],ep_overlap:off|fixed|auto,cp_overlap:bool,nodes:[Node]}
Node = {id:id,phase:forward|backward|recompute|update,stage:u,stream:id,
 ref:id,repeat:micro|step,deps:[id]}
CommIR = {dispatcher:none|alltoall|alltoall_seq|allgather|deepep|moonep|hmc,ops:[Op]}
Op = {id:id,group:id,kind:allreduce|allgather|reduce_scatter|alltoall|alltoallv|p2p,
 dtype:bf16|fp16|fp32|fp8|int32,reduce:sum|max|none,bytes:u,matrix:[[u]],
 algorithm:ring|hd|mesh|hierarchical|direct,engine:AI_CPU|AIV|CCU_SCHED|CCU_MS,
 netlayers:[u],chunks:p}
KIR = {id:id,op:id,atoms:[id],asir:id?,flops:u,hbm_bytes:u,workspace_bytes:u,internal_comm:[id]}
Edge = {src:id,dst:id,kind:requires|excludes|binds|shares|invalidates|fuses,rule:id}
```

1. `profile` 是不可变的模型、硬件与能力清单引用，绑定模型配置摘要、训练数据桶、优化器超参、精度预算、每层形状/参数/激活与梯度字节、设备资源、版本和规则集。`topology_id` 绑定独立不可变拓扑。所有引用由 manifest 校验内容摘要，同 ID 改内容拒绝。`fsdp=simple` 表示 GraphTrainer 的 SimpleFSDP，由专用 profile 校验。`useful_flops` 为基线整个 step 的全局有效 FLOP 数，不含重算与 padding。
2. `pipeline_stages[s]` 列出物理 stage 的有序层号。交错或 V 形时 `options.chunks` 为按执行顺序排列的 `[{stage:u,layers:[u]}]`，展开须与各 stage 清单一致。`micro_tokens` 是切 CP/TP 前每 DP rank 每微批的有效 token。序列打包需 profile 带有效长度直方图及实际 padding，不得直接整除换算样本数。
3. Node 是模板，stage 内的 KIR 在本 stage 的每个 rank 实例化，通信只在绑定的有序 group 上发射。`deps` 指向前驱节点，跨 stage 显式配对。step 节点依赖 micro 节点即等其全部实例，micro 依赖 micro 默认同批。并行通信组各有节点，依赖按本 rank 上适用实例展开。`edges` 只放跨层规则，`src/dst` 指向唯一 ID 或保留根 sched/parallel/graph/comm/kir。`rule` 指向白名单谓词，不执行表达式。shares 产生资源约束，invalidates 标出重算闭包，不参与 DAG 拓扑排序。
4. AR 的 `bytes` 是每 rank 输入，AG 为每 rank 分片，RS 为每 rank 完整输入，等长 A2A 为每 rank 总发送量。变长 A2A 的 `matrix[i][j]` 是按组内有序下标的发送字节，`bytes` 为全矩阵和，p2p 使用有向二元组及单向字节。其余 matrix 为空。reduce 只用于 AR/RS。非均匀收发必须另对照接收清单，不能从发送矩阵自动推断对拍成功。
5. KIR 是 `KnowledgeAtomIR.atom_id` 与可选 ASIR 内容引用的绑定记录。Megakernel 由一个图节点引用一个 KIR，`internal_comm` 指向保留语义的 Op，`fuses` 边标记覆盖，代价分解为内部阶段或整段校准值，两者互斥。所有 Op 恰由一个外部节点或一个融合体持有。知识、调度和执行实例各自独立。
6. `Options` 使用按框架登记的稀疏键，缺省布尔值 false。公共项有 chunks、`quant_recipe:id`、`dispatch_quant:bool`、`routing_bucket:id`、`expert_shard:p`、`expert_replicate:p`（显式专家布局必填）。M 有 `ulysses:p`（默认 1）、`sequence_parallel,grouped_gemm,moe_overlap,moe_mc2,tp_mc2,tp_extend_ep,async_permute,hccl_adaptive,dw_detach`。T 有 `disable_expert_replication,alloc_on_compute,virtual_optimizer,anticipatory,precompiled,enable_passes` 及 `max_rollbacks:u`。除特别标注均为 bool。其余不可调约束由 profile 给出，适配器先展开隐式开关再去除缺省项。新能力先更新清单和编解码测试。

规范化后按 `json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)` 的 UTF-8 字节取完整 SHA-256 小写十六进制，记 H(obj)。`fsir_id=H(FSIR)` 位于外层，不能递归嵌入。列表保留语义与发射顺序，构造器负责稳定输出。`TrainingGenome{genome_id,fsir_id,parent_ids:[id],operator:id,touched:[Layer],seed:u,generation:u}`，`Layer=sched|parallel|graph|comm|kir`，`genome_id` 对除自身外的记录取 H。谱系不同可复用相同 FSIR 的验证。`context_id` 为 profile、拓扑、KIR/ASIR、规则、引擎、校准内容摘要和仿真 seed 的组合摘要。缓存键为 (fsir_id,context_id,level,backend)，实测另按独立 receipt_id 保留。

**运行清单的最小结构**　profile 与拓扑在 V0 解析为以下记录。硬件 ID、栈版本、模型语义和精度预算是实验族的固定边界。模型层同构可共享形状记录，不能省略解析后的层数校验。

```text
Profile = {id:id,arch:id,hardware_id:id,stack_rev:id,model_digest:id,data_bucket:id,
 optimizer_digest:id,precision_policy:id,atol:f,rtol:f,capabilities:[id],rules:[id],
 shapes:[Shape],aic:p,aiv:p,reserve_bytes:u,launch_ns:u,resources:[Resource]}
Shape = {layer:u,params_bytes:u,grads_bytes:u,optimizer_bytes:u,activation_bytes:u,
 saved_bytes:u,local_tokens:p,route_capacity:u}
Resource = {op:id,aic:u,aiv:u,efficiency:ratio,launch_ns:u,buffer_bytes:u}
Topology = {schema:"autotango.topology.v1",topology_id:id,arch:id,world_size:p,hbm_bytes:p,
 peak_flops_s:p,hbm_bytes_s:p,planes:[Plane]}
Plane = {netlayer:u,kind:nd_fullmesh|clos,dims:[p],group_size:p,alpha_ns:u,bytes_s:p,
 sharing:directed_link|leaf_uplink,disabled_pairs:[[u]]}
```

Shape 记录全层未分片状态量和模板微批的激活量，local_tokens 和 route_capacity 对应模板切分。闭包按当前切分、批量与路由重新推导本地视图，未登记的非线性缩放返回 unknown。Resource 按算子或展开模式选取，efficiency>0。可选 disabled_pairs 在解析拓扑时补空数组。`kb/hardware.py:70–90` 中 32 AIC/64 AIV 与调研 §3.1 中 36/72、不同带宽是两个来源，必须分 hardware_id，不能把 v3 常量直接套到调研 profile。检查架构、单位与来源，不匹配时禁用 v3 代价替代。

### 2.2 最小可复算样本

两 rank 合成串行更新，单个绑定不依赖外部知识。用于编解码与 V1 单元测试，不作为真实训练配方。期望 `fsir_id` 为 `94091364eb35922b13ec41a5e52d6e9e8fe8d48a228b55b3040f1f8154dd41f9`。

```json
{
  "schema": "autotango.fsir.v1",
  "phase": "train",
  "framework": "mindspeed",
  "revision": "b2d2e775865c",
  "profile": "synthetic2",
  "topology_id": "pair",
  "workload": {"model":"tiny","layers":1,"hidden":16,"heads":1,"experts":0,"top_k":0,"seq_len":8,"step_tokens":16,"useful_flops":12000},
  "sched": {"schedule":"serial","micro_tokens":8,"accum":1,"recompute":"none","optimizer":"adamw","dtype":"bf16","pipeline_stages":[[0]]},
  "parallel": {"world_size":2,"dp_shard":1,"dp_replicate":2,"tp":1,"pp":1,"cp":1,"ep":1,"etp":1,"fsdp":"none","mesh":"dense","rank_order":[0,1],"groups":[{"id":"dp0","axis":"dp","ranks":[0,1]}]},
  "graph": {"mode":"eager","backend":"none","passes":[],"ep_overlap":"off","cp_overlap":false,"nodes":[{"id":"f","phase":"forward","stage":0,"stream":"compute","ref":"kf","repeat":"step","deps":[]},
    {"id":"b","phase":"backward","stage":0,"stream":"compute","ref":"kb","repeat":"step","deps":["f"]},
    {"id":"r","phase":"backward","stage":0,"stream":"comm","ref":"ar","repeat":"step","deps":["b"]},
    {"id":"u","phase":"update","stage":0,"stream":"compute","ref":"ku","repeat":"step","deps":["r"]}]},
  "comm": {"dispatcher":"none","ops":[{"id":"ar","group":"dp0","kind":"allreduce","dtype":"bf16","reduce":"sum","bytes":100,"matrix":[],"algorithm":"ring","engine":"AI_CPU","netlayers":[0],"chunks":1}]},
  "kir": [{"id":"kf","op":"linear_fwd","atoms":[],"asir":null,"flops":2000,"hbm_bytes":100,"workspace_bytes":0,"internal_comm":[]},
    {"id":"kb","op":"linear_bwd","atoms":[],"asir":null,"flops":4000,"hbm_bytes":100,"workspace_bytes":0,"internal_comm":[]},
    {"id":"ku","op":"adamw","atoms":[],"asir":null,"flops":1000,"hbm_bytes":100,"workspace_bytes":0,"internal_comm":[]}],
  "edges": [{"src":"r","dst":"dp0","kind":"binds","rule":"domain"}],
  "options": {}
}
```

例中 synthetic2 的峰值和有效算力均设为每 rank 每 ns 100 FLOP，HBM 与单向链路均为每 ns 10 B，alpha=5 ns，启动与额外控核开销为零，无竞争和额外常驻量，容量充分。每 rank 计算段为 20、40、10 ns，Ring 两轮各 5+50/10=10 ns。事件区间依次为 [0,20)、[20,60)、[60,80)、[80,90)，MFU=12000/(2×100×90)=2/3，暴露通信比=2/9，PP 空泡为 0。只检验算术与身份，不以这个简化内存模型标定硬件。

### 2.3 约束代数

把合法性写成 `C = C_schema ∧ C_work ∧ C_mesh ∧ C_graph ∧ C_comm ∧ C_hw ∧ C_adapter`。每条规则返回 pass、fail 或 unknown，合取中 fail 优先，unknown 阻止相关能力晋级。`requires(a,b)` 是 a⇒b，`excludes(a,b)` 是 ¬(a∧b)，`binds` 强制引用、形状、域一致，`shares` 要求每时刻资源需求和不超过容量。`fuses` 要求边界张量、路由、规约和梯度等价。`invalidates` 触发最小传递重建。规则注册表带 scope、读写字段、错误码、来源和修复器。约束图可以有环，执行依赖图必须无环。

|规则|门禁和反例|
|---|---|
|work|D=dp_shard×dp_replicate，W=D×TP×PP×CP，step_tokens=micro_tokens×D×accum。各维正整数，rank_order 是 [0,W) 的置换。每层恰分配一次且 stage 数等于 PP。约束 heads、hidden、局部序列及 top_k 的可分性按 profile 检查。dense 无专家时 experts=top_k=0 且 EP=1。|
|mesh|EP、ETP 是专家视图。M `core/parallel_state.py:311–346` 的 `tp-cp-ep-dp-pp` 分支要求 (D×CP) mod EP=0。T 的 `_flash_8p_config` 明设 dp_shard=8、EP=8、W=8。对于本期 T 单 TP、单 CP 专家模板要求 dp_shard mod EP=0。其他布局由显式 mesh 和框架证明，不能套用该公式。均分路由专家要求 experts mod EP=0。|
|domain|同轴每个有效槽（缺省一槽，多槽由 profile 的规则按 group ID 分配）的组不重叠且覆盖所需 rank，组内无重复，维度与成员顺序匹配。允许不同轴复用 rank。每个成员的第 k 次 launch 必须有相同域、序号、种类、dtype、规约和一致的 count 规则。A2AV 逐对校验 send[i,j]=recv[j,i]、对齐与容量。p2p 按方向、批次、序号、大小双射。|
|liveness|将同流 FIFO、数据依赖、跨流 wait、同步边、通信会合加入等待图。先检查依赖环，再检查剩余事件无可执行者且无在途完成事件时的强连通分量和缺席 rank。输出最小见证，区分死锁和外部工具超时。|
|safety|校验峰值 HBM、单算子 UB/L1/L0、路由容量、rank 可达性。对低精度检查输入范围、缩放、累加上界和样本对拍，已证溢出或非有限即否决；只有风险估计且无证明时为 inconclusive，不能声明实测通过。|

**专家视图的求解顺序**

- `parallel.ep` 是配置中的 EP。默认有效 EP 等于它。M `features_manager/moe/tp_extend_ep.py:47` 开启折叠时有效 EP=TP×ep、有效 ETP=1，按有效 EP 检查专家数和 ranks。专家布局满足 W=PP×expert_replicate×expert_shard×有效 EP×有效 ETP。此等式只校验覆盖，不代替框架分组验证。
- M 独立引擎 `fsdp/distributed/parallel_state.py:55–90` 同时建立 (dp,fsdp,cp,ulysses,tp) 和 (edp,efsdp,ep)。用 mesh=explicit，PP=1，FSIR 的 cp 表示原 cp×ulysses，options.ulysses 保存可逆因子。按 options.expert_shard 反解 edp，专家侧不再乘 dense TP。核对 `fsdp/parallel_engine_config.py` 的 ignored_modules 和梯度除数，不假设 TP 模块被 FSDP 覆盖。
- T 在 EP>1 时按 `docs/feature_guides/ep_process_group.md` 区分稀疏 mesh、dispatcher 和 DeepEP 的进程组。`Group.id` 表示逻辑通信域，不能按 ranks 去重。相同 ranks 的不同组分开核算 buffer 和 launch 序。共用实际队列的逻辑域由 profile 绑定同一资源，不允许虚构重叠。`extensions/torchtitan/distributed/fsdp.py:155–170` 在 efsdp_ep_size 超过专家数时可改变矩阵分片，不能与去副本路径的拒绝条件混用。
- 例如 W=64、D=8×8、CP=TP=PP=1、EP=8，T 默认专家视图为 8×1×8，去专家副本为 1×8×8。若专家总数只有 16，去副本路径在 `models/common/fsdp.py` 触发拒绝。

## 3. 所有模块共用的证据与目标

```text
Metrics = {mfu:ratio,step_ns:p,peak_hbm_bytes:u,bubble_ratio:ratio,comm_exposed_ratio:ratio}
Event = {event_id:id,node_id:id,rank:u,stream:id,start_ns:u,end_ns:p,predecessors:[id],
 kind:compute|comm|bubble|other,group_id:id?,netlayer:u?,bytes:u,hbm_bytes:u}
Issue = {code:id,layer:Layer,rule:id,refs:[id],ranks:[u],lesson_id:id?}
Result = {schema:"autotango.result.v1",run_id:id,trial_id:id,genome_id:id,fsir_id:id,context_id:id,
 level:V0|V1|V2|V3,backend:static|python|python_hccl_vm|npu,
 verdict:pass|reject|unsupported|inconclusive,metrics:Metrics?,issues:[Issue],
 trace_id:id?,receipt_id:id?,calibration_id:id?,vm:VM}
VM = {runner:skip|pass|fail|unavailable,checker:skip|pass|fail|unsupported,
 self_check:skip|pass|fail,coverage:[id],profile_id:id?}
Receipt = {receipt_id:id,fsir_id:id,context_id:id,level:V2|V3,baseline_id:id?,
 family_id:id,stack_rev:id,topology_digest:id,independent:bool,numeric_ok:bool,
 effective_patch_id:id,active_hooks:[id],samples:[Metrics],evidence_digest:id}
```

- V0 为 static，V1 为 python 或 python_hccl_vm，V2/V3 只能是 npu。`verified_npu` 是对受信导入器校验过的独立同配置通过回执的派生值，不能由客户端声明。重复回执、版本偏差或只给汇总百分比不能晋级。V0 或非 pass 时 metrics=null，缺目标不入前沿。V1 没有 receipt_id。V0 的 VM 状态全 skip、coverage 为空，V1 未调用 VM 时明确 skip 或 unavailable。通过的 V2/V3 必须可追溯到对应的 V1、校准范围和基线。回执用只读登记的实测目录交叉核验，摘要只提供完整性。
- `trace_id` 指向按序保存的 Event 列表。predecessors 列出已解析的依赖、等待和资源阻塞事件 ID，禁止引用以后的事件。同一 node 的微批、rank、块与通信子流用不同 event_id。计算节点 group_id 与 netlayer 为空，bubble 为派生展示事件，禁止加入资源账。时间线按 [start_ns,end_ns) 计，step_ns 是从公共起点到最晚更新完成的跨度。`mfu=useful_flops/(step_ns×1e−9×Σ各rank同口径峰值)`，大于 1 视为单位、模型或采集错误。`peak_hbm_bytes` 是所有 rank 同步统计中的单 rank 最大水位。
- `bubble_ratio` 为各 stage 因流水线无就绪微批产生的空槽并集长度之和除以 PP×step_ns，通信独占等待及优化器时间排除。`comm_exposed_ratio` 为完成时间关键路径上通信区间扣除相同 rank 同时段有效计算后的并集长度除以 step_ns。资源阻塞也需记录前驱，同长路径按 event_id 确定。实测 trace 缺依赖不补零。气泡、暴露通信和 MFU 不要求相加为 1。
- 统一错误码 `WORLD_SIZE, GROUP_MISMATCH, RANK_ORDER, COUNT_MISMATCH, DEADLOCK, HBM_OOM, PRECISION_OVERFLOW, CAPABILITY, VM_UNAVAILABLE, VM_TIMEOUT, CHECKER_FAILED, STALE_RECEIPT`。拒绝保留结构化见证，禁止使用加权奖励抵消。所有消费者直接引用 Result，只有 UI 可将 ns 转 ms、B 转 GiB。

### 3.1 跨模块一致性断言

|生产端|消费端必须检查的条件|
|---|---|
|适配器和进化器|H(FSIR) = TrainingGenome.fsir_id = Patch.fsir_id。Patch 的 framework、revision 和基线回读一致。迁移后的目标补丁绑定目标 FSIR，跨框架比较通过谱系关联。|
|验证器和记忆|Episode 与 Result 的 run_id、trial_id 相等，genome_id 和 fsir_id 对应同一候选。Receipt 的 level、context_id 和 fsir_id 与实测 Result 相等。baseline_id 引用相同工作负载和证据等级的基线 trial，基线自身为 null。|
|进化器和 Studio|Point 的 trial_id、fsir_id、level 和 metrics 取原 Result，Credit.layer 取 touched 的枚举。Snapshot.result 属选中 trial，Snapshot.fsir 重算摘要后与其一致。过滤、分页和单位换算不改原始值。|
|存储和回放|拒绝悬空引用、相同 ID 不同数据、同一 trial 多次入账和跨 snapshot_id 拼接。无效 JSON 在创建 FSIR 前返回输入错误，不为无法解析的对象编造摘要。|

## 4. 两个框架如何落地

**输入边界**　仅解析受信相对路径下的 Python AST、README 表格及配置字面量。`SourceRef{repo:id,revision:id,path:str,symbol:str,line:p}` 必须能回到源码。动态构造或版本不符记 `unknown`，由能力清单决定能否导出。M 下路径以 `mindspeed/` 为根，T 下以 `torchtitan_npu/` 为根。T 的 `docs/feature_guides/` 与 `torchtitan_npu_recipes/` 从仓库根起算。

|优化意图|M 的具体入口|T 的具体入口|迁移边界|
|---|---|---|---|
|步长、流水线与重算|`features_manager/pipeline_parallel/dualpipev_feature.py:validate_args`、`features_manager/recompute/`，模型和训练步补丁|`training.num_tokens_per_microbatch_per_dp_rank` 与 `num_tokens_per_train_step`，`activation_remat`，`extensions/experiment/anticipatory_routing/config.py:validate_anticipatory_config`|转移有效 token 和重算范围。DualPipeV 与预判路由只在各自能力下启用。|
|5D、分片与通信流|`core/parallel_state.py` 分组。`features_manager/distributed/torch_fully_sharded_data_parallel.py` 的 `--fsdp2-config-path` 依赖 `--use-torch-fsdp2`。另有 `fsdp/mindspeed_parallel_engine.py:MindSpeedParallelEngine`|`config/configs.py:ParallelismConfig`，`models/common/fsdp.py:disable_expert_replication_dims`、`patches/torch/distributed/fsdp/__init__.py`|迁移 mesh 与驻留策略。独立并行引擎、Megatron custom FSDP、Torch FSDP2 分别建 profile。|
|图捕获和重排|`features_manager/megatron_basic/requirements_basic.py:te_adaptation` 将 `torch.compile` 替换为 `dummy_compile`。`op_builder/gmm_builder.py` 有 TorchAir GE converter|`extensions/torchtitan/experiments/graph_trainer/auto_overlap.py` 的 `enable_npu_auto_overlap`、`resolve_cp_overlap_pipeline` 和 `_configure_npu_auto_overlap_passes`|单算子 converter 不能证明全图编译生效。单独核验 backend、pass 顺序与命中记录。|
|融合、精度和 Megakernel|`features_manager/fusions/`，`ops/grouped_matmul_mc2.py`、`ops/npu_mm_all_reduce_add_rms_norm.py`|`override/common/hmc_megamoe.py:MegaMoeRoutedExperts`，`extensions/adaptor/torchao/recipes.py`，`config/configs.py:QuantizationExtensionConfig`|保留输入输出布局、score 位置、累加精度、梯度契约。融合边界重新选择。|
|派发、收集与 HCCL|`moe/gate.py:TopKGate`、`features_manager/moe/moe_alltoall_{mc2,overlap}.py`、`features_manager/hccl_buffer/hccl_buffer_adaptive.py`|`override/common/token_dispatcher.py:AscDeepEPTokenDispatcher/AscMoonEPTokenDispatcher`、`override/common/moonep.py:MoonEPExpertsTransform`|迁移路由矩阵、域和重叠意图。HMC MegaMoE 是融合执行方案，不作为另一个 HCCL 算法名。|

适配器以 profile 选择 M 的 Megatron 轨或独立 FSDP 轨。PP>1 仅走已登记的流水模板，独立轨优先覆盖 TP=PP=1 的 FSDP2。M 的 `features_manager/__init__.py:add_moe_features` 是注册核查点，仅存在 `AscendFlexFeature` 类定义不足以证明能启用。默认不注入运行时热修复。任何额外 hook 必须为当前版本已注册的公开入口。

### 4.1 硬性校验和可观察的降级

- **M**　按 `features_manager/features_manager.py:MindSpeedFeaturesManager` 的参数注册、前后验证及补丁阶段保留顺序，记录目标符号冲突。`--schedules-method dualpipev` 要求 PP>1、层数≥2PP、accum≥2PP−1、输入输出权重解绑定，拒绝 CP>1、VPP、custom FSDP、overlap_grad_reduce、swap_attention 和 TP-2D。不能为通过门禁而改变权重绑定语义。
- **M MoE**　`--moe-alltoall-overlap-comm` 需要 EP>1、grouped GEMM。`alltoall` 禁用 tp_extend_ep，`alltoall_seq` 需要异步置换且 TP>1 时需要 tp_extend_ep。`--moe-alltoall-mc2` 与前述 overlap、`--use-ascend-mc2`、allgather overlap、fb overlap、tp_extend_ep 互斥。其 `alltoall_seq` 要 TP=1，`alltoall` 要 ETP=1 且 dropless。共享专家自动打开的 overlap 必须进入有效配置。另据 `features_manager/tensor_parallel/mc2.py:36–54`，TP MC2 要求 TP>1 且开启 sequence parallel，排斥 CoC、pipe experts 与 nanopipe。
- **T GraphTrainer**　参照 `graph_trainer_ep_overlap.md`、`graph_trainer_auto_overlap.md`、`context_parallel.md` 和 `deepseek_v4_1_graph_trainer.md`。EP 双 chunk 检查局部 token 偶数，Auto 复用 EP 切分并替换固定调度；按 `npu_moe_auto_scheduler.py:_validate_communication_groups` 校验 WORLD 分区与顺序，拒绝 PP stage 子域。在启动前设置 `TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER=1` 和 `TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER=0`。要求 metadata pass 唯一且先于唯一的 EP schedule pass。预编译或缺 pass 可能保留原调度，未命中时禁止归因给 Auto。CP 重排独立，要求 passes 开启、无预编译且 CP pass 未被禁用。原生 EP overlap 或定制 pipeline 使用单 microbatch，V4.1 逐文档 CP 特例可外层累积、图内每次一个。`torch_compile.md` 中 Inductor 分图条件按 dispatcher 与路由类型判断。
- **T 专家**　DeepEP 和 MoonEP 均需 EP>1。DeepEP 检查本地 token 容量与 pre-W2 权重吸收只执行一次。MoonEP 同时绑定 dispatcher 和 experts transform，BF16 专家权重，禁用量化 dispatch/combine。HMC 路径要求 TP=CP=PP=1、EP>1、专家数整除 EP、clamped SwiGLU 和 pre-W2 score，遵循 `torchtitan_npu_recipes/tests/graph_trainer/deepseek_v4.py:179–190` 的 BF16 graph 配方，移除冲突 override 并关闭外部 EP overlap。`ops/ascendc/mega_moe.py` 另行探测，不套用 HMC 约束。
- **T 内存与恢复**　`disable_expert_replication` 限 V4/V4.1 eager、replicate>1、EP>1、TP=CP=PP=1，需显式专家 mesh，合并后的 shard 乘 EP 不超过专家数，排除 DistMuon 副本去重。`TORCHTITAN_NPU_FSDP_ALLOC_ON_COMPUTE_STREAM=1` 在首次导入前设置，预取链单独验证。`override/common/optimizer.py:VirtualOptimizersContainer` 为 Adam/AdamW 交换状态，DCP 快照克隆与主机内存计入模型。预判路由要求 PP=1，有回滚时检查模型、数据、调度器、优化器、训练状态和适用的 EMA 可恢复。

### 4.2 适配器输出

`inspect → normalize → validate → lower → readback`。输出 `Patch{patch_id:id,fsir_id:id,framework:id,revision:id,status:id,argv:[str],env:[Pair],recipe:[Edit],hooks:[id],tuner_id:id?,unsupported:[id],restart:bool}`。`Pair{name:id,value:str}` 只接受登记开关和枚举，`Edit{field:id,before:Literal,after:Literal}`（Literal 为 null、有限标量或其一维数组）为受限字面量替换，禁止任意脚本。`status=ready|partial|blocked`，仅映射完整且静态回读相等的 ready 可导出执行候选，运行命中另需回执。将期望 patch_id 和 hooks 与 Receipt.effective_patch_id、active_hooks 对照。若不符，保留差异并拒绝给原候选记功。基线 revision 或 before 不符即停止，逆序交换 before/after 可回退。`partial` 只供比较，回退为新候选重走门禁。

例如固定序列 4096、每 DP 每微批 8192 token、DP=8、accum=1，M 输出 `--seq-length 4096 --micro-batch-size 2 --global-batch-size 16`，T 写 `training.num_tokens_per_microbatch_per_dp_rank=8192` 及 `training.num_tokens_per_train_step=65536`（若原配方用 −1 表示单批，回读时归一）。T 以 `--module torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4` 加 `--config` 选定实际函数，附 Python recipe 差分，TOML 仅作可选清单。M→T 迁移 alltoall overlap 时重建分组并验证 chunk 和 pass；T→M 遇 MoonEP 专家复制语义无等价实现则 blocked，不静默切成普通 alltoall。

## 5. EvoTrain 搜索与信用

**搜索边界**　Genome 是不可变 FSIR 引用和谱系。用 `evolution/egir.py:kir_guided_mutate` 与 `regime_subtree_crossover` 在 KIR 叶子内探索，`MetaEvolutionAOS` 的统计思想扩展到五层，单独存储。候选先写临时副本，提交必须在闭包修复和 V0 后。禁改 profile 的工作量、数学语义、硬件上限及精度验收标准。

|操作|事务闭包|不能修复时|
|---|---|---|
|microbatch 或 PP 重排|按固定 step_tokens 反解 accum，重切 stage，更新 p2p、激活生命周期和图内批数|非整除或调度不满足则撤回|
|TP/EP/FSDP2 联动|枚举 W 因子，重建 dense 与 expert mesh、dispatcher、bucket、AG/RS 和 buffer|域不一致时拒绝|
|Graph pass 或融合|重建 wait、合法 pass 顺序与命中条件，折叠内部通信|失去数值等价或不可观察则阻止晋级|
|通信与 KIR|按消息桶换 netlayer、分块、引擎、tiling，重算控核、HBM 与精度|未证可达或工作区越限则拒绝|
|交叉或迁移|选闭合子图，按输入形状、dtype、group 和输出梯度匹配切口。迁移时只复制公共意图，再由目标 adapter 重建|跨框架不可映射项进 unsupported，目标产生新谱系|

默认先在固定 KIR 下搜索调度、并行、图和通信，再对前沿热点开放 KIR。允许跨阶段联合变异，但必须有明确依赖边且消融消耗同一回放预算。按规则 ID 稳定遍历 dirty 集，每次重建引用、更新 changed 与 touched。最多 8 轮，发现重复状态或未收敛则回滚。不能自动放松精度、减少 token、禁掉待验证特性来换取通过。

```text
baseline = V0_then_V1(lower(initial))
require baseline.pass and baseline.metrics
for generation in range(budget.generations):
    pool = []
    for slot in range(budget.proposals):
        rng = seeded(seed, generation, slot)
        parent = sample_cell_then_elite(archive, baseline, rng)
        hits = HGR(parent, lessons, memory.snapshot)
        op = AOS.choose(context, hits, rng)
        child = rebuild_closure(apply_copy(op, parent, hits), limit=8)
        gate = validate(child, adapter, topology)
        if gate.failed_or_unknown:
            record_issue_and_feasibility(gate)
            continue
        if new_key(child): pool.append(child)
    for child in select_by_surrogate_and_exploration(pool, budget, rng):
        result = run_V1(child)
        if result.pass: update_pareto_cell_and_global(result)
        account_once(child, result)
        append_episode(child, result)
    import_independent_receipts_if_present()
    freeze_and_commit_generation()
    if exhausted_or_stagnant(): break
```

- **分桶和代理**　相同语义工作负载、W、拓扑、框架版本、硬件配置、目标定义、证据等级和校准版本内比较。基线和候选必须允许优化参数不同。行为格为 `(pp 桶,ep 桶,graph.mode,dispatcher)`，整数桶取 floor(log2 degree)，在 Point.cell 中编码为十进制字符串。冷启动（同域样本少于 12）用计算/链路下界排序。其后用归一化 log 特征（计算量、字节量、消息数、层间切分、偏斜）和类别距离做 5 近邻，估计每个指标的中位数和 MAD。每代至少保留一个未知格或随机可行候选，默认 20% 探索，其余按预计非支配层、距离、ID 排序。只有硬门禁能永久剔除。
- **Pareto MAP-Elites**　最大化 MFU，最小化其余四项。精确比较，全维不差且至少一维更优才支配。同值按 fsir_id 去重。每格最多 8 个非支配点，按归一化拥挤距离淘汰，边界优先，平距按 ID。全局前沿从本桶全部有效回执计算。前沿曲线按 generation 存储，禁止把虚拟候选和实测点放进同一排序。
- **Meta-AOS**　按 (工作负载桶,framework,level,layer,operator) 统计 trials、wins、reward_sum、rejects。选择未试算子优先，再按 mean + c√(ln(1+总次数)/次数) 取最大，默认 c=0.5。通过候选的奖励为本桶固定参考框中的支配体积增量。将耗时和显存除以基线再除以 2，另三维用 1−MFU 和两项比率，各维裁剪到 [0,1]，复用同一 seed 的 4096 个均匀点估计增量。此标量只用于选算子。多层变更优先用同域单层撤销并重跑的非负边际贡献归一分配，撤销非法或全零时在 touched 均分，标记归因方式。五层之和等于一次奖励，拒绝只计可行率。实测和仿真分表，同一 trial 重放不得重复入账。
- **复现**　每代读冻结快照，子流 seed 由 H([seed,generation,slot]) 派生，异步结果按 slot 提交。预算按提案数、有效回放数和代数截断，连续 5 代无前沿或格增长提前停止。保存 parent、规则版本、失败原因、预算消耗及排序依据。可选实机试验仅生成队列，经独立回执导入，不由 Studio 启动作业。

## 6. 扩展 HCCL-VM 与训练级验证

### 6.1 拓扑和事件引擎

H 的 `examples/05_custom_ops_allgather/aiv/op_host/allgather.cc:93–100` 与 `06_custom_ops_reduce_scatter/aiv/op_host/reduce_scatter.cc:69–79` 遍历 `HcclRankGraphGetLayers/GetLinks`。06 的 CCU `op_host/utils.cc` 存在固定 layer 0 的路径。模拟器要分别建模可达性和具体算法的选路能力。下例是 **AutoTango 自定义 YAML 子集**，带宽、时延和容量均为合成测试值。不能原样交给厂商 CLI。

```yaml
schema: autotango.topology.v1
topology_id: demo16
arch: 950DT
world_size: 16
hbm_bytes: 80000000000
peak_flops_s: 100000000000000
hbm_bytes_s: 1000000000000
planes:
  - netlayer: 0
    kind: nd_fullmesh
    dims: [8]
    group_size: 8
    alpha_ns: 500
    bytes_s: 200000000000
    sharing: directed_link
  - netlayer: 1
    kind: clos
    dims: [2, 2]
    group_size: 16
    alpha_ns: 2000
    bytes_s: 100000000000
    sharing: leaf_uplink
```

- JSON 优先，YAML 仅接受示例缩进、标量、整数数组及对象列表，拒绝重复键、锚点、标签、合并、未声明字段、超限大小和深度。每层 group_size 整除 world_size，正容量，netlayer 唯一。以 rank_order 的连续块分组。Mesh 的 dims 乘积等于块大小，按混合进制坐标逐个变化维度，每维内全连。Clos 的 dims=[叶数,脊数]，叶数整除块大小，端点均分，跨叶按稳定流编号选择脊，竞争上行、下行与端点。每平面可选 `disabled_pairs:[[u,u]]` 禁用有向边，检测断路。
- 内置 16（2×8）、64（8×8 或单域 [8,8]）、1024（16×64 或 [4,4,8,8]）和跨域 Clos，后两种划分作为独立情景。拓扑快照记录来源和摘要，层号不决定带宽。HCCL 能力不足以走指定层时拒绝；条带化用整数分片，尾块补余，禁止把共享注入带宽重复相加。
- 从 `pipeline_stages`、microbatch、重算、梯度同步和图依赖展开 rank 事件。非交错 1F1B 按 stage s 预热 min(accum,pp−1−s) 个 forward，再交替 F/B，最后排空；跨 stage 配对激活和梯度收发。DualPipeV 对照 `core/pipeline_parallel/dualpipev/dualpipev_schedules.py:forward_backward_pipelining_with_cutinhalf` 构造双向 chunk、冷却和延迟权重梯度事件。缺少调度模板就返回 unsupported。FSDP2 把预取 AG、使用、reshard、反向 AG/RS 和副本 AR 显式串起来。每个资源按 (ready_ns,rank,stream,event_id) 稳定取最早可执行者，先处理同刻完成与释放，再批量发射。
- 计算以 `ceil(1e9 × max(F/P_eff, B/BW_eff)) + launch_ns` 为下界。AIC、AIV、HBM、通信队列和 DMA 按资源日历预约。通信占用 q 个 AIV 时，纯向量段可用峰值按 (AIV−q)/AIV 折减，q 达到总量则推迟计算，超过总量直接拒绝。并发 HBM 需求按共享资源限速，不能为重叠的两段各分配整机带宽。AIV 通信扣减向量份额，AI_CPU 计主机/设备提交延迟，CCU_SCHED 和 CCU_MS 按相应展开表计费。KIR 引用可用 `AscendAnalyticalCostModel.predict_case` 替换相应计算段，保留模型版本，不能再加一次 Roofline。
- 链路每轮付 alpha，负载为方向字节数乘 beta（1/BW）。Ring AR 对 p 个 rank、每 rank B 字节执行 p−1 轮 RS 和 p−1 轮 AG，单向每 rank 总量 `2(p−1)B/p`。HD 按 XOR 伙伴递归折半再倍增，非二次幂须实现折叠与恢复或显式拒绝。分层算法拆域内规约、跨域转发、域内分发；AllToAllV 按非零格逐对发送，包含自拷贝但不占网络。并发流按经过的最小共享资源均分速率，每逢加入/完成重算剩余字节，整数 ns 向上取整。不可与孤立 alpha-beta 总耗时重复相加。
- HBM 按每 rank 常驻参数、梯度、优化器、激活存活区间、预取、双缓冲、HCCL buffer、工作区、分配器保留量做扫描线。别名按 allocation_id 去重，跨流最后消费者结束才释放。动态 token 数回传产生的 host 同步、重算前 clone 和异步预取各有独立事件。非幂等写入须有保存策略或先函数式化，禁止重放破坏共享缓冲。内存超过预算立即终止，输出峰值事件与分项。资源参数随 profile 固定，未知成本不能默认为零。
- 五条实验轴对应调研 §6：跨 netlayer 分流与中继、EP combine/RS 字节和精度、短消息元数据、MC2 分块与流水、通信控核。每次记录链路最大负载、队列等待、有效载荷和控制资源占用。短消息 decode 只留推理接口；训练试验不外推其收益。

### 6.2 真 CLI 轨道

自动发现本机工具或已配置的受管执行器。`python` 不探测外部运行，`auto` 缺依赖时记录原因并保留纯模拟，`hccl-vm` 严格模式缺依赖即 unsupported。通过版本化 profile 绑定厂商模板摘要、域编码、样例二进制、预期 rank、dtype、大小、算法与 Checker 能力。受限渲染 `topo.yaml` 后回读验证。无匹配模板只生成计划。能力描述只读取已登记的运行时位置，AI_CPU 路径额外检查架构、仿真运行库和自定义 kernel 可用性。进程用 argv、隔离环境和单次受控交互会话，等待提示符，输入只来自固定命令及登记 ID。超时杀整个进程组，始终退出并清理，无原始 stdout 入库。CPU 作业按内存和核数限并发，真机作业由受管执行器独占设备分区，不共享单例 buffer。

```text
# 外层，例见 H/examples/02_collectives/01_allreduce/README.md:89–97
hccl-vm start ascend950_cluster_32_server_normal.yaml --level 1
# 以下处于同一个 hvm 会话
hccl-vm plugin install @runner
hccl-vm mock-comm 118
<已登记的八 rank all_reduce 样例>
hccl-vm plugin run @checker
exit
```

1. `118` 是上述 8 rank 用例的示例编码，05 AICPU 文档另用 `112` 对应 2 rank。禁止直接填 world_size 或按十进制拼接推导。`@insight`、`--estimate` 等调研项须先探测。真实 VM 只为匹配的通信片段背书，不能证明完整训练可收敛。
2. 标准样例需退出码、rank 数、结果自检和 `All Success` 同时满足。05/06 CCU README 明示暂不识别自定义算子，记录 `checker=unsupported` 和独立 self_check。`experimental/ops/all_reduce/example/README.md:362–366` 的双卡 CCU_MS 特例有 CheckerV3 结果，证据限定到同一实现和场景。任何已执行的语义失败压过预测收益，不允许静默回退。
3. `07_tuner_plugin/plugin.cpp:MyCreate/MyUpdateAlgoCostTable` 属独立孵化插件。用 `HCCL_ALG_TUNER_PLUGIN`、`HCCL_ALG_CONFIG_FILE` 指向受管构件，在创建通信域前生效。`hccl_tuner_config.json` 为 `{version:1,op_types:{allreduce:{rules:[{match:{min_ranks,max_ranks,min_bytes,max_bytes,data_type},engine,executor,template,cost}]}}}`。用实际候选表映射 engine 名，不能直接复用展开模式。创建时筛拓扑，运行时区间双端包含，第一条谓词命中即止，即使目标候选缺席。生成器拒绝意外重叠，回读检查 modified 与命中数。规则上限每 op 2000 条、总计 5000 条（plugin.cpp:41–42），超限导出失败。`optimize_config.py:63–71` 处理的是测试工具字节口径。CommIR 的 AG 已按每 rank 发送量建模，不重复除以 p。Tuner 仅调整成本表，Checker 独立执行。

### 6.3 证据阶梯与校准协议

|级别|输入及验收|证据上限|
|---|---|---|
|V0|静态 schema、能力、约束、图与内存下界，适用时调用 v3 preboard 与 ASIR verifier|仅合法性|
|V1|确定性完整 step 回放，按能力追加 VM 子任务，偏斜矩阵、故障注入、不同 seed 重复|预测与片段语义|
|V2|单机 8 卡同环境基线配对，含均匀、7→1 incast、2×4 虚拟掩码，核对损失、梯度与参数增量|本域校准；掩码不能标为物理 Clos|
|V3|16/32+ 卡确认原生多层链路后，重放相同分布与对照，核实吞吐、显存、收敛与跨域负载|仅覆盖已测规模和配置|

调研 §8.3 中的单卡 Plan Kernel 测试作为 V2 前的辅助微基准。变更 world_size 后生成新 FSIR，用同一实验族关联，禁止把 8 卡回执盖到 1024 卡上。每级记录基线、候选、版本、rank 图、数据分布和回执摘要。预设 5 步预热、30 步稳态、3 组交替 A/B，取组内中位 step、最大 HBM 及尾延迟，保存离散程度。检查 loss、梯度范数和更新误差在 profile 的 atol/rtol 内，无非有限值和丢 token。性能胜出要求三组同向且中位加速≥2%，精度及 HBM 全部合格。缺样本标记 inconclusive。

按 (arch,stack_rev,framework,topology_digest,netlayer,kind,engine,algorithm,dtype,size_bin,skew_bin,concurrency) 建桶，仅用相同 FSIR 的实测/未校准预测配对。按独立运行族隔离训练集与留出集。对裸预测非零的组件拟合 `median(measured/predicted)`，以 MAD 记录不确定性，端到端只做残差检查。至少 5 个独立配对且留出 2 个，留出 MAPE≤15% 且不劣于旧版才原子替换，否则沿用旧版并降信。连续两批超阈值冻结并回滚，栈、域或拓扑变更重新建桶。没有实测时显示未校准，禁止借用跨层系数。新校准版本使预测缓存与虚拟前沿失效，实测资产保持不可变。

## 7. 全栈知识检索和记忆

### 7.1 训练知识与 Tango-HGR

```text
Atom = {atom_id:id,layer:Layer,applies:[id],triggers:[id],edits:[Edit],guards:[id],
 negatives:[id],links:[Edge],sources:[SourceRef],kir_ids:[id]}
Posterior = {atom_id:id,scope_id:id,level:V0|V1|V2|V3,trials:u,wins:u,maturity:id,receipt_ids:[id]}
Query = {framework:id,profile:id,layer:Layer?,terms:[id],signals:[id],dead_ends:[id],top_k:p}
Hit = {atom_id:id,layer:Layer,score:f,bm25f:f,hw_cosine:f,ucb:f,coupling:f,
 penalty:ratio,maturity:id,lesson_ids:[id],sources:[SourceRef]}
Retrieval = {query:Query,hits:[Hit],guard_ids:[id],latency_ns:u,diversity:ratio}
Lesson = {lesson_id:id,status:draft|validated|archived,pitfall:str,root_cause:str,
 trigger_condition:str,fix:str,guard:id,source:SourceRef,atom_ids:[id],evidence_ids:[id]}
```

解析 M 的 `add_argument/register_patch/validate_args`、T 的 dataclass、recipe、override 及 H 的示例和 tuner 规则。仅存相对锚点、受限标量、短摘要与派生约束。来源冲突时当前版本可执行检查优先，说明文档次之，调研只提供假说。离线包包含脱敏种子与 revision 清单，重复注入按来源和规则语义幂等，保留历史后验与反例。

1. 先按版本、框架能力、平台、语义、硬约束和 taboo 过滤。KIR 叶子通过 `kb/retriever.py:TangoHGRRetriever.retrieve` 查询，复用 `tokenize_ascend`、BM25F、硬件余弦、UCB、证伪、MMR 和一跳教训机制。v3 现有 RRF 三项权重为 0.48/0.22/0.30。
2. v4 对统一候选按 BM25F、硬件、同证据桶 UCB、跨层耦合四通道分别稳定排序，权重 0.36/0.18/0.26/0.20。耦合得分为一跳命中数加二跳命中数的一半，去重并排除 excludes。缺通道重新归一。`score=penalty×Σ w_i×61/(60+rank_i)`，名次从 1 开始。已证违反边界剔除，软反例乘 0.5。MMR 用 0.72×score−0.28×与已选 edit 集合的最大 Jaccard，平分按 ID。强制守卫独立返回，不被 top_k 截断。
3. `kb/governance.py:LessonCard.validate` 的 v3 正则只接受 LL-数字。建立独立 `LL-TRAIN-[0-9]{3,}` 账本，沿用原因、触发、修复、可执行守卫和来源必填。001 对应 EP 重复计数，002 对应双 chunk 顺序不一致，003 对应把自检当 Checker，004 对应虚拟证据污染。状态升为 validated 需有能失败且修复后通过的回归样例。守卫为注册函数 ID。

### 7.2 记忆写入与晋级

`Episode{trial_id:id,run_id:id,genome:TrainingGenome,result:Result,baseline_id:id?,atom_ids:[id],lesson_ids:[id],reward:f}` 按 trial_id 幂等写入，不同内容复用 ID 时报错。每个验证级别独立 trial。STM 默认保留最近 64 条和当前 run 的 (fsir_id,context_id,rule) 禁忌。LTM 记正向轨迹和带适用域、反事实证据的跨层反模式。没有消融证据只记关联。Sim2RealCalibrationMemory 独立存裸预测、测量对、误差桶和版本，校准不增加成功次数。

`TrainingKnowledgeConsolidator` 读取冻结一代，先按 workload 和来源去重，再抽取相对基线的最小编辑集。保留前置 guard、失效边界、回滚和来源。`FSIR-RSI-` 加语义摘要形成稳定 ID。V1 同桶重复胜出可以形成明确标注的虚拟草案，只在虚拟检索分区可见，不能更新实测 posterior、v3 `KIR-RSI-*` 或校准系数。对已通过的实测回执另开晋级事务。

|沿用 v3 等级名|训练策略（新增）|
|---|---|
|L0_EPISODE|单条有效观察，失败也保留|
|L1_PATTERN|同条件至少 2 个独立试验，不重复计算缓存命中。虚拟草案最高 L1|
|L2_DRAFT|至少 3 个独立实测试验且胜率≥60%，或人工核对的源码种子|
|L3_VALIDATED|仅统计 V2/V3 独立实测，至少 6 次、胜率≥80%、至少 2 个工作负载，作用域限实测布局|
|L4_STANDARD|至少 12 次实测、胜率≥90%、3 个工作负载且包含 V3 跨域复现。跨框架通用标签还需两端独立证据|

沿用的是 `evaluate_atom_maturity` 的数值阶梯。训练侧使用 distinct_workloads，禁止套用 v3 的 verified_npu 默认值。出现相同作用域数值失败立即隔离，撤销可用标记与相关缓存，重算后验并保留历史。跨框架或新拓扑仅迁移先验与守卫，从目标域重新累计证据。

## 8. Studio v4 控制面与持久化

`autotango/studio/server.py:launch_studio_server` 优先委托 `tribody_ascend.server.run_server`，缺包才走内嵌 Handler。两条分支都接入同一只读路由函数，在 HTML 兜底之前精确匹配。保留 `/`、`/v3`、`/api/autotango/studio`、`/api/autotango/v3` 原处理器、响应结构和 v3 版本。`/v4` 仅使用本地 HTML、CSS、原生 JS、SVG/Canvas，启动页保留 v3 入口。无需在线 CDN 或第三方服务器。

### 8.1 公共 API

GET `/api/autotango/v4/training` 返回 `Snapshot`，可选 `run_id` 和 `trial_id`。不指定时取最近完整提交。可选子资源均相对该路径。所有字段由已提交 manifest 投影，不现场跑进化。

```text
Snapshot = {schema:"autotango.studio.training.v1",state:empty|ready|stale,
 snapshot_id:id?,run_id:id?,trial_id:id?,fsir:FSIR?,result:Result?,retrieval:Retrieval?,
 topology:Topology?,timeline:[Event],frontier:[Point],credits:[Credit],
 patches:[Patch],agents:[Agent],memory:MemorySummary,issues:[Issue]}
Point = {trial_id:id,fsir_id:id,level:id,generation:u,cell:[id],metrics:Metrics}
Credit = {layer:Layer,operator:id,level:id,trials:u,wins:u,rejects:u,
 reward_sum:f,method:ablation|equal|single}
Agent = {role:id,model:id,state:queued|running|done|failed|unknown,task_id:id,artifact_id:id?}
MemorySummary = {episodes:u,lessons:u,virtual_drafts:u,maturity:{L0:u,L1:u,L2:u,L3:u,L4:u},
 calibration_id:id?,holdout_mape:f?}
Page = {schema:"autotango.page.v1",snapshot_id:id,items:[T],next_cursor:id?}
Error = {schema:"autotango.error.v1",code:id,request_id:id}
```

|GET 子资源|响应|视图与交互|
|---|---|---|
|`/fsir`、`/retrieval`|FSIR、Retrieval|五层节点按层折叠，点边查看规则、代价失效和来源。选中 Hit 展示四通道、证伪、成熟度与 LL。|
|`/topology`、`/timeline`|第 6 节 Topology、Page<Event>|筛 netlayer、rank、stream、时间区间与通信域，联动甘特。预测与实测按事件身份叠放，残差超阈值时标记。大图先聚合域，再展开 rank，悬停显示 HBM 和瓶颈链路。|
|`/frontier`、`/credits`|Page<Point>、Page<Credit>|自选两维投影，显示其余三维、格与代际轨迹，切换 V1/V2/V3，查看五层贡献。|
|`/patches`、`/patches/{patch_id}`|Page<Patch>、Patch|并排展示 M/T edits、不可迁移原因和重启条件，下载只返回已登记脱敏构件，执行留给 CLI。|
|`/agents`、`/memory`|Page<Agent>、MemorySummary|Astra 与四个 Carbon 角色按任务显示状态、产物、历史失效和校准误差。无事件时显示空态。|

首屏数组最多 100 条，timeline 按 start_ns、rank、event_id 排序。子资源固定 snapshot_id，按 cursor、limit（1–1000）读取，trace 在服务端按 rank、start_ns、end_ns 过滤。空仓返回 200 empty，引用为 null、集合为空、计数为零。未知字段或 ID 格式错误 400，未知资源 404，写方法 405，跨代 cursor 409，无完整可回退快照 503。可回退时 200 stale。静态资源仅开放 `/v4/app.js` 和 `/v4/style.css`，采用同源 CSP、nosniff 和 no-store，错误只返回 Error。无文件路径参数，无远端修改或命令执行。前端只用 textContent 和受控属性绑定。

### 8.2 数据落盘、CLI 和推理预留

- 数据根 `autotango/assets/training/`，只读 seeds、内容寻址 objects、`runs/<run_id>/` 下不可变 generation、单写者暂存与 latest 指针。先递归按白名单抽取、`sanitize_text` 并校验，再用 `ensure_safe_write_path` 限定根，拒绝路径跳转、符号链接、身份、地址、凭据、原始环境和工具日志。写临时文件、flush/fsync、原子 replace，最后提交指针。损坏批次隔离，回退上次完整 manifest。重复提交按 ID 幂等。只读快照不触发 v3 的建账逻辑。
- `python3 -m autotango` 保留原命令，新增 `train-ingest, train-query, train-sim, train-evolve, train-export-patch, train-status, train-calibrate`。与 `studio` 共用只读存储和序列化，参数与退出码见实施计划。运行事件由总装写入 manifest 的 Agent 列表，只取受管状态码和构件 ID，不采集进程命令行、个人会话或凭据。缺 refs 时可从种子离线运行。所有图表以实际 Result 为数据源，禁止填充伪造实测。
- 后续通过 `WorkloadAdapter.normalize/expand/metrics` 和 `ObjectiveSpec` 登记推理。另起 `phase=infer` 的版本化工作负载，SchedIR 增加 prefill/decode、连续批处理和 SLO，ParallelIR 增加 KV 分片，GraphIR 建模动态形状与分页，CommIR 建模短消息和 KV 传输。复用 KIR、拓扑、证据和降级逻辑，TTFT、TPOT、吞吐、KV 峰值和 P99 使用独立指标与前沿。Phase 1 解码器拒绝未知 phase。

## v4.2 训练验证层

- `virtual_runtime/contracts.py` 定义单秩 EventTape。事件 ID 单调递增。流内串行，跨流只等待已记录的依赖。虚拟设备不持有真实参数值。隐式标量读取触发告警并以占位值继续，依赖真实张量值的控制流不具备数值保证。
- `RealFrameworkVirtualRunner` 执行两套本地 PyTorch 适配器。可选 `RuntimeConfig(mindspeed_patch=True)` 在可导入 MindSpeed 时额外验证补丁管理器。独立的 `virtual_runtime.native_ddp.capture_ddp(model_factory, loss_fn)` 使用 PyTorch 原生 DDP reducer 及 FakeStore，要求当前进程没有活动进程组。
- `VirtualAscendProfiler` 用 Host 实际派发时间估算入队开销，保留原始微秒字段。设备耗时使用硬件先验和 HCCL 传输计划。重叠通信按计算与通信区间并集的交集计量，暴露通信取差集。时间按步平均，事件数覆盖全部训练步，融合命中率为融合命中数除以计算事件总数。分配器碎片指标为一减分配峰值与预留峰值之比。
- Tiny 使用两层 CPU FP64 代理，比较损失、梯度与 AdamW 更新。独立扰动第二篇文档的 token 并要求第一篇输出和相应梯度完全不变。该检查只验证代理中实现的变换，无法证明设备内核精度。
- `SearchGate` 对 V1 排名靠前的不同 FSIR 运行门禁。首轮验证基线，新一代优先应用仍适用的瓶颈建议。完整结果单独存入对象库，`virtual/v15/<snapshot>/<trial>` 保存摘要指针。V1 排名指标、原始轨迹和硬件回执分别保存。
- 真机执行器可在只读配对回执的 `evidence` 内加入 `op_measurements` 数组，纳入原有证据摘要。每行包含 `kind`（op 或 hccl）、`name` 和 `measured_ms`。算子行应带 `shapes`、`dtype` 和实际工作量，通信行应带 `nbytes`、`ranks` 与可选 `uncalibrated_ms`。校准使用同类样本的中位比值。无形状和工作量的固定耗时仅匹配同名的无规模查询。通过配对、来源、数值和重复观测校验的 V2 才能回填 `hardware/v15/<arch>.json`。仅含整步耗时的回执沿用原校准通路。LUT 文件本身不授予 V2 身份。
