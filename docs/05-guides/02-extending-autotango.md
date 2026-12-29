# 5.2 扩展 AutoTango 与排查常见故障

扩展前先选一个能稳定复现的失败输入。若改动影响知识检索，保留查询、画像和命中的原子 ID。若改动影响执行，保留同一工作负载的基线、候选和故意破坏的负例。下面的示例都从仓库根目录运行，只在进程内创建对象。

## 新增原子、教训与护栏

### MoE 互斥护栏的正反例

以 MindSpeed 的 MoE 通信重叠为例。`ATOM-MS-GRAPH-MOE-OVERLAP` 同时修改两个选项，`LL-TRAIN-005` 对应的 `guard_ms_mc2_exclusivity` 检查互斥关系。先验证一组合法输入，再只改一个开关触发拒绝。

```bash
python3 -B - <<'PY'
from dataclasses import replace
from pathlib import Path
from autotango import TrainingSession, TrainingStore
from autotango.kb.training_ingestor import (
    TRAINING_GUARD_REGISTRY, TrainingIngestor, load_lessons,
)

atoms = {a.atom_id: a for a in TrainingIngestor().ingest()}
lessons = {l.lesson_id: l for l in load_lessons()}
atom = atoms["ATOM-MS-GRAPH-MOE-OVERLAP"]
lesson = lessons["LL-TRAIN-005"]
assert lesson.guard in atom.guards
guard = TRAINING_GUARD_REGISTRY[lesson.guard]

session = TrainingSession(TrainingStore(Path("runs/docs-check")))
candidate, ctx = session.prepare("ms_v3_moe", "a5_64", 17)
f = candidate.fsir
opts = replace(f.options, moe_mc2=False, tp_mc2=False,
               moe_overlap=True, grouped_gemm=True)
assert guard(replace(f, options=opts))
assert not guard(replace(f, options=replace(opts, moe_mc2=True)))
print(lesson.guard, [e.field for e in atom.edits])
PY
```

#### 候选身份与谓词边界

这段代码只测试一个谓词。若用修改后的 FSIR 重新评估，必须同步更新候选身份并通过完整约束检查。将新的 FSIR 与旧的 `genome.fsir_id` 放在一起会触发 `candidate identity mismatch`。

### 新规则接入默认库

#### 1. 注册护栏与检查重名

在 `autotango/kb/training_ingestor.py` 或对应扩展模块定义接收训练 `FSIR`、返回布尔值的函数，注册名称。扩展库分别使用 `GPU_GUARDS`、`ASCEND_INFRA_GUARDS`、`SERVING_ECOSYSTEM_GUARDS` 和 `RL_ECOSYSTEM_GUARDS`。检查重名，字典 `update` 会替换同名实现。

#### 2. 新增原子与源码锚点

在 `autotango/assets/training/seeds/` 中选对账本。基础训练种子为 `atoms.json` 和 `lessons.json`。`Atom` 的 `applies` 约束适用域，`triggers` 提供检索词，`Edit(field, before, after)` 描述变更。用 `SourceRef(repo, revision, path, symbol, line)` 记录可定位的依据。不要为提高召回率把框架专属规则标为 `all`。

#### 3. 新增教训与回归证据

按 [七槽定义](../04-rsi-architecture/02-knowledge-base-and-tango-hgr.md) 填写教训。基础账本使用未占用的 `LL-TRAIN-` 编号，扩展账本遵循各自加载器。只有可追溯到回归证据时才标记 `validated`。修改后分别检查单库和默认合并结果。

#### 4. 接入拒绝路径

明确执行位置。`TrainingHGR.retrieve` 返回 `guard_ids`，不会遍历注册表执行所有函数。必须阻止非法训练配方时，把相应检查接入约束或适配器验证路径，并测试拒绝结果。Serving 和 RL 的专用计划要改各自的 `validate` 与评估函数。

例如，知识库的 `guard_rl_lfm25_packed_conv_boundary_reset` 查训练 FSIR 中的 `graph.passes` 和 `options.routing_bucket`。RL 搜索则在 `check_equivalence` 检查 `RLFSIR.train.reset_conv_state`。仅修改前一个函数，不会改变后一个判断。

### 在内存里试验新规则

下面把一条现有原子的范围收窄到一个画像，再加一条只允许单级流水线的试验护栏。这个限制仅用于构造正反例。原子沿用已有编辑和来源，新增教训保持 `draft`，不借用原教训的回归证据。

```bash
python3 -B - <<'PY'
from dataclasses import replace
from pathlib import Path
from autotango import TrainingSession, TrainingStore
from autotango.kb.training_ingestor import (
    TRAINING_GUARD_REGISTRY, TrainingIngestor, load_lessons,
)
from autotango.training.contracts import Atom, Lesson, decode, encode

def single_stage(f):
    return f.parallel.pp == 1

ingestor = TrainingIngestor()
source = next(a for a in ingestor.ingest() if a.atom_id == "ATOM-MS-GRAPH-MOE-OVERLAP")
name = "guard_example_single_stage"
assert name not in TRAINING_GUARD_REGISTRY
assert all(l.lesson_id != "LL-TRAIN-900" for l in load_lessons())
TRAINING_GUARD_REGISTRY[name] = single_stage
try:
    trial = replace(source, atom_id="ATOM-EXAMPLE-OVERLAP", applies=("ms_v3_moe",),
                    guards=source.guards + (name,), links=())
    draft = Lesson(lesson_id="LL-TRAIN-900", status="draft",
                   pitfall="示例配方超出单级流水线测试范围",
                   root_cause="示例适配器未覆盖跨阶段通信",
                   trigger_condition="流水线并行度大于一时启用示例配方",
                   fix="仅在单级流水线启用此示例配方",
                   guard=name, atom_ids=(trial.atom_id,), evidence_ids=(),
                   source=source.sources[0])
    ingestor._validate_atom(trial)
    assert decode(Atom, encode(trial)) == trial
    assert decode(Lesson, encode(draft)) == draft
    session = TrainingSession(TrainingStore(Path("runs/docs-check")))
    c, _ = session.prepare("ms_v3_moe", "a5_64", 17)
    for pp in (1, 2):
        test = replace(c.fsir, parallel=replace(c.fsir.parallel, pp=pp))
        guard = TRAINING_GUARD_REGISTRY[draft.guard]
        assert guard(test) == (pp == 1)
finally:
    del TRAINING_GUARD_REGISTRY[name]
PY
```

#### 语义去重与适用范围

这里仅验证字段和谓词，没有重建并行组。基础加载器的语义签名忽略 `applies` 和 `guards`，把示例追加到原种子文件会被去重。若要收窄同一条规则的适用范围，应修改原记录，并为新护栏补充真实来源和验证证据。

### 最小查询与跨框架负例

```bash
python3 -B - <<'PY'
from dataclasses import replace
from pathlib import Path
from autotango import KIRKnowledgeBase, TrainingSession, TrainingStore
from autotango.kb.training_hgr import TrainingHGR
from autotango.kb.training_ingestor import TrainingIngestor
from autotango.training.contracts import Query

s = TrainingSession(TrainingStore(Path("runs/docs-check")))
c, ctx = s.prepare("ms_v3_moe", "a5_64", 17)
atoms = TrainingIngestor().ingest()
hgr = TrainingHGR(atoms=atoms, kir=KIRKnowledgeBase.load_or_default())
q = Query(c.fsir.framework, ctx.profile.id, None, ("overlap",), ("incast",), (), 1)
r = hgr.retrieve(q, ctx)
assert r.hits[0].atom_id == "ATOM-MS-GRAPH-MOE-OVERLAP"
assert "guard_ms_mc2_exclusivity" in r.guard_ids
source = next(a for a in atoms if a.atom_id == r.hits[0].atom_id)
scope_only = replace(source, applies=(ctx.profile.id,))
isolated = TrainingHGR(atoms=[scope_only], lessons=[])
assert isolated.retrieve(q, ctx).hits
other = replace(q, framework="sglang", profile="S01")
assert not isolated.retrieve(other, ctx).hits
print(len(r.hits), len(r.guard_ids))
PY
```

#### 排除显式画像干扰

负例只让原子匹配上下文画像，刻意排除显式框架和画像的直接命中。若只改 `framework` 却沿用 `q.profile`，查询可以通过显式画像匹配，无法单独测试能力回退。实际接入新框架时要同时构造匹配的 `RunContext`。

## 新增硬件 LUT 与校准

### 先验证样本来源

`HardwareOpLUT` 的拟合接口是 `calibrate_from_real_measurements(measurements, path=None)`。它接受样本序列，或包含 `samples` 或 `measurements` 的映射。明确标为虚拟或 `verified_npu=False` 的输入会被拒绝，但缺少这些字段未必触发错误。采集端应主动验证证据等级、设备、版本、计时单位和原始回执。

#### 算子与通信计时字段

算子记录至少要能解释名称与耗时，还应保留形状、dtype 和工作量。通信记录另需原语、参与卡数和逻辑字节数。单次同步墙钟、Event 计时和整步时间分开记录。若融合核和其内部算子同时计入同一条执行路径，拟合再精细也无法消除重复计费。

### 拒绝虚拟样本的回归测试

下面从仓库读取一条实测输入，构造一个仅用于拒绝测试的虚拟副本。原始资产保持不变。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from autotango.training.virtual_runtime.op_lut import HardwareOpLUT

src = Path("agents/v45_real_910b_v2/results/calibration_inputs.json")
rows = json.loads(src.read_text())
lut = HardwareOpLUT.for_arch("Ascend910B2")
try:
    lut.calibrate_from_real_measurements([dict(rows[0], level="V1", verified_npu=False)])
except ValueError as exc:
    print(exc)
else:
    raise AssertionError("accepted virtual input")
assert lut.to_dict()["calibrated_samples"] == 0
PY
```

#### 标定结果的保存与回读

正例见 [6.1 的全表重建](../06-benchmarks/01-operator-rsi-and-910b2-calibration.md)。独立实验应从新的解析实例开始。对同一实例反复拟合会累计样本数，命中的键按本次样本中位数更新。需要保存时使用 `save(path)` 和 `HardwareOpLUT.load(path)`，在独立目录比较往返后的 `to_dict()`。保存会拒绝符号链接目标，先写同目录临时文件并同步，再替换目标。

### 芯片规格与别名注册

在 `training/virtual_runtime/op_lut.py` 为新芯片定义 `_ArchSpec`，区分实测能力、模型参数和拟合效率。将规范名的大写形式与别名一并加入 `_ARCH_ALIASES`。`resolve_arch_name` 用别名找规范名，构造器还会按规范名再次查表。

#### 命令行与模拟器适配

`for_arch(..., calibrated=True)` 当前只提供 Ascend910B2 的随包资产。若要增加目标，需要同时增加对应资产的选择与架构检查、`train-v15-profile` 的参数选项及 `comparison.py` 的映射。算子硬件画像、训练画像和拓扑也各自有约束。Serving 和 RL 直接依赖 `Calibration910B2`，增加一个训练别名不会自动移植这两个模拟器。

#### 留出验收与容量误判

验收分两步。先按消息大小整组留出，避免同尺寸的其他原语进入拟合。再用未参与拟合的训练配置同时比较 MAPE、候选排序和容量误判。原始测量、默认预测和校准预测分列保存。

## 新增训练框架适配器

### 注册框架与导出目标

以 `autotango/training/framework_adapters.py` 中的两个现有适配器为参照。单独新增类仍无法让 CLI 选择它。先核对 `training/contracts.py` 中 `FSIR.framework` 等枚举、`session.py` 的 `PROFILES` 和 `adapter`、框架适配模块的 `get_adapter` 与目标解析，再补齐画像、启动配置和导出目标。

### 适配器六个接口的测试

| 接口 | 开发时需要覆盖的测试 |
|---|---|
| `inspect(root)` | 从只读源码识别修订和可用能力，检查功能是否真正注册 |
| `normalize(config, ctx)` | 默认配置和显式配置都能生成合法 FSIR，保留工作负载与拓扑身份 |
| `validate(fsir, ctx)` | 为不支持的组合返回可定位的 `Issue`，与通用约束一起检查 |
| `lower(fsir, ctx)` | 输出 `Patch`，无法表达的字段应显式暴露，不能静默丢弃 |
| `readback(patch, ctx)` | 从实际补丁还原配置，比较 `fsir_id`，再改动一个字段验证能发现漂移 |
| `transfer(fsir, target)` | 迁移时核对目标能力及工作量，无法等价映射时保留问题记录 |

#### 结构补丁与精确回读

先跑 [4.1 的双框架往返示例](../04-rsi-architecture/01-overview-and-fullstack-ir.md)。若要支持结构变换，还需验证 `structural_patches` 的精确回读和 HCCL 首条规则命中。若要支持 PyTorch 执行拦截，另接入运行器、算子形状和数值探针。这些检查各自覆盖不同的错误。

### 板侧证人与配对回执

让板侧证人记录实际加载的框架修订、补丁标识、卡数与并行组，并保存基线和候选的逐步计时与数值检查结果。按同一负载核对这些记录和导出的配方。若补丁可回读却没有对应的执行记录，只能确认配置往返通过。

## 替换业务负载并保留负例

### Serving 缺失对照测试

下面只替换 S01 第一档的输入长度。使用修改后的同一份 `spec` 运行基线和候选，再故意删除一个指标，验证评分器是否拒绝缺失对照。

```bash
python3 -B - <<'PY'
from dataclasses import replace
from autotango.serving import ServingWorkloadSpec, simulate_serving, check_guardrails

spec = ServingWorkloadSpec.for_task("S01")
first, *others = spec.profiles
spec = replace(spec, profiles=(replace(first, inputs=512), *others))
base = simulate_serving(spec)
plan = replace(base.plan, graph=replace(base.plan.graph, capture="aclgraph"))
candidate = simulate_serving(spec, plan)
report = check_guardrails(spec, base, candidate)
assert report.passed, report.violations
missing = dict(candidate.values)
key = spec.objectives[0].key
del missing[key]
assert key in check_guardrails(spec, base.values, missing).violations
print(report.score, report.ratios)
PY
```

#### 负载身份与固定到达率

指标键为 `profile.metric`。传入原始字典时没有 `ServingResult` 的负载身份与 OOM 信息，调用者应另外核对。若目标是固定到达率，还要选用原本就是 `fixed` 的负载并提供正的 `rate`。不能通过改写 `mode` 改变题目。

### RL 卷积边界与数值回调

R04 使用带短卷积的混合模型。把变长响应拼起来后，注意力掩码和位置编号正确仍不足以隔离卷积历史。下面用固定长度做最小回归，并关闭一次状态重置以证明负例能被识别。

```bash
python3 -B - <<'PY'
from dataclasses import replace
from autotango.rl import RLFSIR, RLWorkloadSpec, check_equivalence, simulate_rl

spec = RLWorkloadSpec.for_task("R04")
lengths = (16,) * (spec.batch_size * spec.updates)
spec = replace(spec, prompt_tokens=64, response_lengths=lengths)
base = RLFSIR.baseline(spec.code)
good = replace(base, train=replace(base.train, packed_rmpad=True))
bad = replace(good, train=replace(good.train, reset_conv_state=False))
result = simulate_rl(spec, good)
assert result.response_tokens == sum(lengths)
assert check_equivalence(result).passed
assert "conv_reset" in check_equivalence(simulate_rl(spec, bad)).violations
print(result.response_tokens, len(result.timeline), len(result.versions))
PY
```

#### 板侧数值回放与软件探针

`evolve_rl(..., replay=...)` 的回调签名为 `replay(plan, spec)`，返回固定见证输入上的 `NumericalReplay`。若回调返回 `None`，该候选被淘汰。直接使用默认 `probe` 只会产生软件探针结果。`kl_divergence` 使用两个离散概率分布，[6.3](../06-benchmarks/03-rl-r01-r05.md) 的采样回执则按 logprob 差逐 token 复算，不能混用门限或输入格式。

#### 服务与强化学习联合回归

```bash
python3 -B -m unittest autotango.tests.test_v50_serving_rl_core
```

## 13 项开发排错速查

### 按现象查找检查入口

| 现象 | 先查哪里 | 修复或复核 |
|---|---|---|
| LL-TRAIN-004，虚拟胜例无法晋升 L2 | `Posterior.level`、`receipt_ids` 和 `_clamp_posterior_maturity` | 保留 V1 分区，按独立硬件流程提交配对证据。`guard_virtual_evidence_isolation` 本身不判断来源 |
| LL-RL-001 出现两次或合并后内容变化 | GPU 迁移和 RL 两份种子中的同名 ID | 默认合并时后者整条替换前者。检查最终 `atom_ids` 与 `evidence_ids`，不要把重复记录简单相加 |
| 自定义种子漏掉 Serving 和 RL | `TrainingIngestor(seed_path=...)` 与 `load_lessons(seed_path=...)` | 传自定义路径时不自动合并扩展，用默认入口再做集成测试 |
| `TrainingHGR` 混入其他框架的规则 | `query.framework`、`query.profile`、`ctx.profile.capabilities` 和 `applies` | 清理误传的显式画像，检查 `framework.*` 回退条件和 `all`，复跑最小负例 |
| 调小 `top_k` 后护栏数未变 | 层过滤后的候选池与已验证教训 | 护栏在截断前收集。按来源定位多余关联，避免直接截掉尾部护栏 |
| 引用的符号存在却加载失败 | `SourceRef` 的根目录、版本、行号和文件类型 | 核对仓库相对路径与修订。普通赋值和注解赋值在基础 AST 扫描中并不等价 |
| `FakeTensorMode` 下 `.item()` 返回零或出现隐式同步 | `VirtualSyncEvent`、`implicit_syncs` 与 `metadata_reads` | 检查 `aten._local_scalar_dense.default`，将控制流移到真实主机元数据路径，单独验证数据依赖分支 |
| TP 或并行网格合法，补丁仍被阻塞 | `patch.unsupported`、适配器 `readback` 和 `emit_tuner` | 分别检查回读丢字段与调优规则冲突，保留失败配方 |
| 首步通过，第二步 OOM | 优化器状态首次创建、梯度桶生命周期及预留峰值 | 单独记录首步、第二步和稳态，先缩短全量归约输入的存活时间 |
| `frontier_size` 为零却有 `winner_plan` | CLI 的基线回退、`violations` 与容量 | 先确认候选通过检查，再比较性能，避免把基线回退当作优化成功 |
| `policy_version` 或 `conv_reset` | `versions`、`refresh_every`、`reset_conv_state` | 逐步核对采样与安装版本，逐段清空短卷积历史 |
| `stale` 或 `stale writer` | `TrainingStore.read`、清单前驱和并发写入 | 让同一运行只有一个提交者，恢复完整对象或使用独立存储，不手改指针 |
| 校准导入被拒 | 注册目录与会话目录是否独立、文件权限、测量分组和预测标识 | 核对只读原件、回执摘要和同一上下文。短窗口报告不能直接作为注册回执 |

### 知识载入与检索范围

#### 虚拟胜例无法晋级

将同一原子的虚拟试验和实测回执分开计数。先核对证据等级，再追查回执 ID 是否能定位到对应试验。

#### 教训编号重复或被覆盖

在合并前后分别打印同一编号的来源。若正文来自 RL 账本，核对关联原子也已指向预期版本。

#### 自定义种子缺少扩展

用同一查询对照自定义加载器与默认加载器。若只有后者命中，先查扩展是否加载，再调整触发词。

#### 检索混入其他框架

构造一个只匹配旧画像的原子。切换框架和显式画像后再查询，确认旧画像没有通过能力回退混入。

#### 护栏数不随命中数变化

把同一查询的命中上限降到 1，分别比较候选数与护栏集合。若只有前者下降，检查是否符合预期收集顺序。

#### 源码符号校验失败

先在指定修订中核对文件和行号，再看声明形式。仅在文本中搜到符号，仍可能无法通过 AST 检查。

### 虚拟执行与配方下发

#### 标量读取返回零

记录控制流首次偏离的位置。用真实主机元数据重复同一分支，检查占位值是否改变了后续调用序列。

#### 并行合法但补丁阻塞

先排除补丁字段缺失，再单独验证通信规则的首条命中。把两个步骤拆开后，可以区分映射失败和规则冲突。

#### 第二步显存不足

同时记录首次更新前后与下次反向时的活跃分配。若上一桶已完成归约，核查完整输入是否仍被引用。

### 搜索、存储与回执

#### 空前沿仍有胜者

用相同容量重放基线，查看所有候选的拒绝原因。若没有可行候选，报告应标记为回退。

#### 策略版本或卷积重置失败

按更新步检查采样与安装版本，再单独跑一组拼接轨迹，扰动前段并验证后段输出。

#### 快照损坏与写入冲突

读取最后一个完整快照的前驱。若已有其他写入者提交新版本，重新加载当前指针再决定是否续跑。

#### 硬件校准导入被拒

先核对注册目录里的原件与摘要，再对照运行上下文、预测标识及样本分组。修复采集流程后重新生成回执。

## 多 Agent 协同编排

### 分工、交接与独立复查

将运行号、快照标识、画像、拓扑、负载、候选差异、失败输入和复核命令一起交接。并行试验使用独立目录，指定一处归并同一运行的快照。`StructuredHandoffPackage` 可组织交接材料，`FreshContextReviewer.review_file` 只报告静态风险，编译、数值与实测仍需各自的记录。

### 空卡确认与任务隔离

调度前核对设备占用和已有任务分配。只向已分配且空闲的卡提交作业，并记录实际使用的设备与 rank 对应关系。占用变化时暂停派发，结束后核对本次作业的进程和显存是否释放。其他任务占用的卡留给原任务。

### 日志脱敏与回执完整性

写入训练存储前，`safe_payload` 会检查字符串和对象类型。出现 `unsafe text` 时回到输入端清理日志，使用仓库相对路径和可公开的标识。已经计算摘要的回执不能直接改字再继续使用。
