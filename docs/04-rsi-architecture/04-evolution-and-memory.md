# 4.4 帕累托进化、MAP-Elites 与三层记忆

同一个候选可以保留在拓扑分组里，也可以落在全局前沿之外。前者保留下一代可用的父代，后者回答哪些方案尚未被其他方案全面超过。最终导出哪个试验，还要看会话的选择规则。

## 四条搜索路径与结果

| 范围 | 搜索入口 | 主要反馈 | 结果落点 |
|---|---|---|---|
| 单算子 | `AutoTangoRSISession.run` | 投影、预检、代价和试验反馈 | 短期轨迹、长期经验和 KIR |
| 通用训练 | `TrainingSession.run`、`EvoTrain.run` | 静态约束、步时仿真、可选 PyTorch 拦截 | 按代提交的 `Manifest` |
| Serving | `evolve_serving` | 请求流、方向归一化指标和硬下限 | 返回非支配结果序列 |
| 在线 RL | `evolve_rl` | 版本、数值、吞吐和显存 | 返回非支配结果序列 |

### 会话归档与即时输出

最后两条命令直接生成 JSON，不经过训练会话的代际提交。`train-status` 无法按运行号读回一次 `train-rl-rsi` 的输出。若要比较两次搜索，保留命令、种子资产版本、容量预算和原始输出。

```mermaid
flowchart LR
    A["训练搜索"] --> B["按代提交 Manifest"]
    B --> C["train-status 按运行号读取"]
    D["Serving 搜索"] --> F["直接输出 JSON"]
    E["在线 RL 搜索"] --> F
    F --> G["保留命令、种子版本、预算和结果"]
```

### BiShengIR 算子协同进化

`autotango/evolution/coevolution.py` 中的 `BiShengIRCoEvolutionEngine` 联合搜索调度与编译选项。`CanonicalScheduleIR` 描述分块和流水等选择，`PassChromosome` 可生成编译参数与优化流水线。比较两个个体时要同时保存这两部分，才能复查是哪组调度与编译选项共同生效。

```mermaid
flowchart TB
    A["CanonicalScheduleIR 设定分块与流水"] -->|结合硬件派生| B["PassChromosome 设定编译选项"]
    A & B --> C["组成一个 CoEvoIndividual"]
    C --> D["结合硬件与瓶颈评估协同得分"]
    D --> E["选出高分父代"]
    E -->|例如改变流水深度| F["联动调整自动多缓冲"]
    F -->|保留新调度与新编译选项| C
```

## 训练搜索怎样分配预算

```mermaid
flowchart TB
    A["固定基线与上一代父代"] --> B["检索和变异"]
    B --> C["重建依赖与静态检查"]
    C --> D["选择回放候选"]
    D --> E["仿真与更新档案"]
    E --> F["归并经验并提交快照"]
    F --> G["检查预算和停滞"]
    G --> H["继续下一代"]
    H --> A
    G --> I["停止并读取胜者"]
```

### 代际快照与跨层变异

`autotango/training/evolution.py` 的 `EvoTrain.run` 先评估初始方案。每代从上一代快照取父代，使本代先完成的候选不会立即成为同代父代。调度、并行、图、通信和算子叶节点都可变异。改动多个层时，先重建受影响的依赖，再决定是否值得回放。

```mermaid
flowchart TB
    A["上一代冻结的父代集合"] --> B["提案甲改变微批"]
    A --> C["提案乙改变并行组与通信"]
    B --> D["重算累积次数"]
    C --> E["重建组成员和依赖"]
    D & E --> F["静态检查后按预算回放"]
    F --> G["合并本代结果，提交新快照"]
    G -->|下一代才能选用新父代| A
```

### 提案、回放与消融预算

`Budget(generations, proposals, replays, patience)` 分别控制总代数、每代提案数、每代回放预算和连续停滞上限。CLI 默认值为 5、16、8、5。保留优先候选后，`Surrogate.select` 用剩余额度筛选。还有足够余量时，搜索可逐层撤销联合改动，检查收益来自哪些层。消融也要消耗回放预算。

```mermaid
flowchart TB
    A["每代 16 个提案，先查静态失败与重复"] --> B["8 次回放先留给优先候选，再由代理模型筛选"]
    B --> C["联合改动获益时，检查扣除排队任务后的余量"]
    C -->|足够逐层撤销| D["每次消融也消耗一次回放"]
    C -->|不足| E["本代结算"]
    D --> E
    E --> F["默认最多 5 代，连续停滞上限为 5 代"]
```

#### 搜索停滞的排查顺序

因此提案数、落盘试验数和仿真次数通常不同。排查搜索没有进展时，先看静态拒绝，再看候选是否重复，最后才调整 `--replays`。多给回放次数无法修复始终无法回读的配方。

### 训练五维 Pareto 支配

`autotango/training/archive.py` 的 `dominates(a, b)` 要求 a 的 `mfu` 不小于 b，且 `step_ns`、`peak_hbm_bytes`、`bubble_ratio` 和 `comm_exposed_ratio` 均不大于 b，其中至少一项严格更好。更快但占用更多显存的方案可以同时保留。

```mermaid
flowchart TB
    A["比较同一分区的候选 a 与 b"] --> B["MFU 不低于 b"]
    A --> C["步时和峰值显存不高于 b"]
    A --> D["气泡和暴露通信不高于 b"]
    B & C & D --> E{"五项均不差且至少一项更好"}
    E -->|是| F["a 支配 b，从前沿移除 b"]
    E -->|否| G["a 无法支配 b"]
    G -->|例如 a 更快却更占显存| H["互不支配，可同时保留"]
```

### MAP-Elites 拓扑分组

`ParetoMapElites` 先按 `(level, context_id, calibration_id)` 分区，分区内部再按 `behavior_cell(fsir)` 分组。

| 键的部分 | 计算方法 |
|---|---|
| 固定前缀 | PP 与 EP 分别取以 2 为底的对数下整，再接 `graph.mode` 和 `comm.dispatcher` |
| 可选后缀 | `parallel.tp`、`parallel.dp_shard`、`sched.recompute`。三者为 `1, 1, none` 时省略整个后缀 |

```mermaid
flowchart TB
    A["同一证据分区，固定其他拓扑键"]
    subgraph P["PP = 1"]
        direction TB
        B["EP = 1 · 甲支配乙，留甲"] ~~~ C["EP = 2 · 留丙"]
    end
    subgraph Q["PP = 2"]
        direction TB
        D["EP = 1 · 留丁"] ~~~ E["EP = 2 · 空格"]
    end
    A --> P
    A --> Q
    P & Q --> F["各格先去掉受支配点，再按拥挤距离裁至最多 8 点"]
    F --> G["跨格重算五维前沿"]
    G -->|若甲支配丙| H["丙退出全局前沿，仍可在原格当父代"]
```

#### 局部裁剪与全局超体积

每组默认最多保留 8 个点。局部裁剪结合非支配筛选和拥挤距离，减少前沿边缘方案被挤掉的机会。全局前沿另算，跨组支配不直接删除另一组的局部候选。默认用固定种子生成 4096 个五维采样点估计超体积。该增量衡量覆盖范围变化，没有 tok/s 单位。

#### 重复奖励与停滞判断

同一分区内重复的 FSIR 不会反复获得奖励。每代结束比较全局前沿和各分组的指标集合。两者都未变才累计停滞。相同指标换一个分组不重置计数。

### 归档与导出选择

```mermaid
flowchart TB
    A["通过且有指标的 V1 记录"] --> B["按步时、峰值显存和标识升序"]
    B --> C{"开启 V1.5"}
    C -->|否| D["取首个可行方案"]
    C -->|是| E["按 FSIR 去重，依次复核执行与数值"]
    E -->|找到通过项| F["选首个通过者"]
    E -->|均未通过| G["检查上轮结果"]
    G -->|有| H["保留上轮方案"]
    G -->|无| I["报错，停止选择"]
```

#### V1 最快可行方案

`Runtime.freeze` 在未启用 V1.5 时调用 `_fastest`，只考虑通过且带指标的记录。先按步时，再按显存峰值、FSIR 标识和试验标识升序选择。`train-status` 的 `speedup` 是基线步时除以所选方案步时。

#### V1.5 复核与回退

启用 `--enable-v15` 后，`SearchGate.evaluate` 按相同次序查看通过的 V1 候选，按 FSIR 标识去重，复用本次搜索内的拦截结果。候选须同时通过虚拟执行与微型数值检查。若本轮没有通过项，会尝试保留前一轮选中的方案。两者都没有时抛出错误。选择依据仍从 V1 排序开始，单独保存的 `v15_virtual_runtime` 记录可用于解释筛选结果。

## 服务与强化学习的帕累托前沿

### 父代宽度与前沿大小

`autotango/serving/serving_evo.py` 的 `pareto_evolve` 从初始方案出发，跳过已见方案。评估函数可返回 `None` 淘汰候选。所有轴按越大越好处理，完全相等的后到点会被跳过。每轮按目标元组逆序排列，从首尾之间取最多 `width` 个父代。`width` 限制的是父代数，返回的前沿可以更长。初始方案不可行时，仍可尝试第一次变异。

```mermaid
flowchart TB
    A["示例前沿按目标元组逆序，width = 3"]
    A --> B["第 1 点"]
    A --> C["第 2 点"]
    A --> D["第 3 点"]
    A --> E["第 4 点"]
    A --> F["第 5 点"]
    B --> G["首端父代"]
    C --> H["仅保留"]
    D --> I["中间父代"]
    E --> J["仅保留"]
    F --> K["尾端父代"]
    G & H & I & J & K --> L["5 点留在前沿，本轮只从 3 个父代产生变异"]
```

### Serving 护栏进化

`evolve_serving` 先检查各负载的对照指标，再让通过的候选参与多目标比较。定位一次拒绝时，从失败的目标键查回对应的请求流。

`check_guardrails(task, baseline, candidate)` 接受 `ServingResult` 或按 `Objective.key` 组织的指标映射。传结果对象时还核对工作负载与 OOM。缺失、非数值、非有限或非正指标都会使检查失败。

```mermaid
flowchart TB
    A["S09 同一方案的 11 个计分项与 4 个对照项"] --> B["检查负载、OOM 及指标有效性"]
    B -->|通过| C["吞吐取候选 / 基线"]
    B -->|通过| D["延迟取基线 / 候选"]
    C & D --> E{"逐项过 0.95× 门禁"}
    B -->|失败| F["得分归零并淘汰"]
    E -->|任一失守，包括零权重项| F
    E -->|全部通过| G["比较几何积、最低倍率、负尾延迟和负显存"]
```

#### 吞吐与延迟的方向归一化

吞吐类取候选除以基线，`median_ttft`、`p90_ttft`、`p95_e2e`、`max_long_e2e` 取基线除以候选。标记为 `floor=True` 的目标在比值小于 `math.nextafter(0.95, 0.0)` 时触发否决。S01、S02、S03、S09 的主目标、零权重对照以及混合波次额外检查项都受下限约束。

#### 加权几何积与四个目标

通过时，分数为各目标比值的加权几何积，即 `exp(Σ weight × log(ratio))`。失败时分数为零。搜索按综合得分、最小比值、最差 p95 端到端时延的负值和峰值显存的负值维护前沿。只看综合分会漏掉接近下限的对照。

### RL 等价门禁进化

```mermaid
flowchart TB
    A["候选先排除 OOM"] --> B["取指定回放观测或默认探针"]
    B --> C["核对优势、KL 及 R04 卷积重置"]
    C -->|通过| D["逐步比对版本 (i, i, i+1, i+1)"]
    B -->|指定回放却无观测| E["淘汰"]
    C -->|数值或重置失败| E
    D -->|策略滞后| E
    D -->|一致| F["最大化有效吞吐，最小化显存、拖尾与刷新耗时"]
```

#### 优势、KL 与策略版本

`autotango/rl/rl_evo.py` 的 `check_equivalence(result, observed=None, reference=None, atol=1e-6)` 默认用 `probe` 与内置参考比较优势和 KL，使用绝对容差。R04 另查短卷积和打包重置。第 i 次更新从 0 编号，版本记录必须等于 `PolicyVersion(i, i, i+1, i+1)`。减少权重刷新次数即使省时，也可能触发 `policy_version`。

#### 回放观测与四轴排序

`evolve_rl` 先排除 OOM。传入 `replay(plan, spec)` 时，回调没有返回观测也会淘汰该方案。通过后比较有效响应吞吐、负峰值显存、负拖尾耗时和负刷新耗时。默认数值探针只能检查固定样例。[6.3 的本地回执](../06-benchmarks/03-rl-r01-r05.md) 另行检查了逐步策略摘要和实际采样输入。

## 算子记忆与反馈审查

### 会话轨迹与禁用集合

`autotango/memory/auto_memory.py` 中的 `ShortTermMemory.record_trial` 记录当前试验，`SessionTabooSet` 跟踪本会话应避开的基因组和原子。`LongTermMemory.consolidate_from_stm` 将会话结果整理为可召回轨迹与反例，`KnowledgeConsolidator.consolidate` 负责知识归并。

```mermaid
flowchart TB
    A["本次试验与判定"] --> B["ShortTermMemory 记录轨迹"]
    B --> C["SessionTabooSet 记录应避开的基因组或原子"]
    C -->|本会话选下一候选| D["跳过已知失败组合"]
    B --> E["LongTermMemory 整理轨迹与反例"]
    E --> F["KnowledgeConsolidator 归并知识"]
    F -->|以后会话| G["按问题召回经验"]
```

### 软惩罚与硬负例

训练检索的软负例仍可入选，融合分乘以 0.5。硬负例（Hard Taboo）在兼容性检查时就被排除。排查原子消失时先查禁用集合，排查名次下降时再看折扣。

```mermaid
flowchart LR
    A["候选原子"] --> B{"命中 Hard Taboo"}
    B -->|是| C["兼容性阶段排除"]
    B -->|否| D["示例融合分 0.80"]
    D -->|软负例 × 0.5| E["0.40 仍可入选"]
    D -->|无惩罚 × 1| F["0.80 正常竞争"]
```

### 工作记忆与字节预算

`brief` 输出 `COMPACT_BRIEF`，供当前会话复查。`worker-hint` 面向下一次具体改动。

`WorkingMemoryBriefBuilder` 生成的简报预算为 4096 字节，`WorkerSupervisorBridge.build_worker_hint` 为 1200 字节。二者都按字节控制长度。交接时应保留失败输入、触发规则与原始证据位置，不能用简报替代完整试验记录。

```mermaid
flowchart TB
    A["完整试验记录与证据位置"] --> B["保留失败输入、触发规则和原始出处"]
    B --> C["Working Memory 会话复查"]
    B --> D["下一次改动指引"]
    C --> E["COMPACT_BRIEF 最多 4096 字节"]
    D --> F["worker-hint 最多 1200 字节"]
    E & F -.->|需要复核时回查| A
```

### 算子事件账本与谱系

`autotango/memory/episodic.py` 的 `EpisodicLedger.append_episode` 把算子、后端、基因、判定和收益写入 `episodic_ledger.jsonl`。用 `build_dag(op_name)` 可按算子还原试验谱系。

```mermaid
flowchart TB
    A{"已给出 parent_hash"} -->|是| B["采用指定父代"]
    A -->|否| C["在同算子同后端中找最佳 KEEP"]
    B & C --> D["EpisodicLedger 追加事件"]
    D --> E["build_dag 按父子标识还原谱系"]
    D -->|DROP、HIDDEN_FAIL 或 COMPILE_FAIL| F["判定与基因组合摘要形成失败指纹"]
```

#### 父代选择与失败指纹

未指定 `parent_hash` 时，账本尝试选择同一算子、同一后端的最佳 KEEP 记录。复查分支时要区分自动补入的父代与显式指定的父代。DROP、HIDDEN_FAIL 和 COMPILE_FAIL 会把判定与基因组合摘要写入失败指纹。

### 语义记忆与 E5 自动结晶

```mermaid
flowchart TB
    A["worker-feedback 自报 KEEP"] --> B["核对通过标记和实测指标"]
    B -->|缺失| C["阻止写入成功轨迹和新原子"]
    B -->|齐全| D["保存原始回执供复核"]
    D --> E["从 Episodic 事件提取已入库基因"]
    E --> F["Semantic 层逐个更新胜率与平均收益"]
    F --> G["E5 记录更新前后的后验差异"]
    F -->|更新后的基因库| H["Working 简报选取候选基因"]
    E -.->|排除已知失败组合| H
```

#### 从事件更新基因后验

`SemanticDistiller.distill_episode` 遍历事件中已入库的基因，更新各自的胜率与平均收益。返回的变更记录保留更新前后的数值，可用来解释下一轮基因排名的变化。

#### 长期记忆的证据门禁

算子侧的 `worker-feedback` 对 `KEEP` 调用 `verify_feedback_evidence`，检查结果文本中是否同时有通过标记与实测指标标记。缺少证据的自评不能据此写成成功轨迹或新的 `KIR-RSI-WKR-` 原子。文本检查通过后仍需保留原始回执供复核。

### 独立审查与工程问题账本

```mermaid
flowchart TB
    A["只提交待审文件"] --> B["FreshContextReviewer 独立静态盲审"]
    B --> C["按报告位置构造反例并另验编译与数值"]
    C -->|记录工程问题| D["FrictionLedger 按 friction_key 计数"]
    D -->|首次| E["observed"]
    D -->|同一问题至少两次| F["promote_to_harness"]
    F --> G["实现并测试护栏后才能执行"]
```

#### 无上下文静态审查

`FreshContextReviewer.review_file` 只从待审文件查找静态风险。复核者可按报告位置构造反例，另行验证编译和数值结果。

#### 重复问题的护栏提案

`FrictionLedger.record` 按 `friction_key` 累计出现次数。同一问题达到两次时，状态可从 `observed` 变为 `promote_to_harness`，之后还需实现并测试护栏。

## 训练记忆与快照恢复

### 训练试验账本与作用域

`TrainingSTM` 默认窗口为 64 条。相同试验重复提交同一内容时幂等，复用标识却改变内容会报错。失败项按 FSIR、上下文和规则记录，避免把一个拓扑上的失败无条件推广到其他上下文。

```mermaid
flowchart TB
    A["TrainingSTM 收到试验"] --> B{"trial_id 已记录"}
    B -->|是| C{"内容摘要相同"}
    C -->|是| D["幂等返回"]
    C -->|否| E["拒绝标识冲突"]
    B -->|否| F["写入默认 64 条的滑动窗口"]
    F -->|失败| G["本运行按 FSIR、上下文和规则记录禁用项"]
```

### 长期记忆与实测回执

`TrainingLTM` 区分虚拟和实测轨迹。`TrainingKnowledgeConsolidator.consolidate` 对照基线提取编辑，检查重复证据和数值失败。会话冻结调用时传入空回执集合，只产生虚拟经验。硬件回执由 `TrainingSession.import_receipt` 单独导入。训练后验的等级规则见 [4.2](02-knowledge-base-and-guards.md)。

```mermaid
flowchart TB
    A["会话冻结，传入空回执集合"] --> B["TrainingLTM 虚拟轨迹"]
    C["import_receipt 导入硬件回执"] -->|核验通过| D["TrainingLTM 实测轨迹"]
    B & D --> E["对照基线提取改动，核查重复与数值失败"]
    E -->|虚拟经验| F["后验最高 L1"]
    E -->|有效实测| G["按胜率、覆盖面与证据等级评估成熟度"]
```

### 训练存储的内容寻址

`TrainingStore.put` 先对规范化数据计算 SHA-256，再压缩保存。`commit` 校验清单引用、上一版本、上下文和代数，最后更新运行指针。相同代数不能覆盖为另一份清单。文件替换保持单文件更新的原子性，同一运行仍应由一个写入者提交。

```mermaid
flowchart TB
    A["规范化内容"] --> B["先算 SHA-256 再压缩存储"]
    B --> C["commit 核对对象、前版、上下文与代数"]
    C -->|通过| D["更新运行指针 latest"]
    C -->|同代清单冲突| E["拒绝覆盖"]
    D --> F["读取最新快照"]
    F -->|完整| G["正常恢复"]
    F -->|损坏| H["向前查找完整快照"]
    H -->|找到| I["stale 只读，禁止追加与导出"]
```

#### 损坏快照与只读回退

`read` 会从最新记录向前寻找完整快照。跳过损坏记录后，状态为 `stale`。此时可以检查旧结果，追加和导出会被拒绝。应依据原始清单恢复损坏对象，或在独立目录重新运行，避免手工改写 `latest`。
