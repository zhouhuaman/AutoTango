# 4.2 知识库、证据成熟度与 Tango-HGR 检索

在默认训练画像下查询 `overlap` 并传入 `incast` 信号，第一条命中的 `score` 可能低于第二条。把 `top_k` 改为 1，返回的护栏也远多于一条。这两个现象分别来自显式命名优先和独立收集护栏。要复现一次检索，需同时固定知识库、运行上下文和查询。

## 知识库的三种计数口径

### 算子与系统资产总表

| 数据源 | 当前数量 | 统计入口 |
|---|---:|---|
| 算子库文件 | 624 | `KIRKnowledgeBase.load` 直接读取 `kir_knowledge_base.json` |
| 算子默认库 | 627 | `KIRKnowledgeBase.load_or_default()` 另按 ID 补入 3 条 Ascend Infra 原子 |
| 系统离线库 | 155 | `TrainingIngestor().ingest(None)` |
| 系统实仓校验 | 209 | `TrainingIngestor().ingest(Path("refs_v4"))`，包括新增的 54 条源码事实 |
| 系统教训 | 70 | `load_lessons()` 按 `lesson_id` 合并后，状态均为 `validated` |
| 已注册可执行护栏 | 70 | 默认扩展库加载完成后的 `TRAINING_GUARD_REGISTRY` |

### 默认库的 627 条 KIR

默认加载时按 ID 补齐 Ascend Infra 原子。复核文件行数时以 624 条为准，复现会话检索时用补齐后的集合。

算子侧另有 27 条 `LessonCard`，由 `LessonsLedger` 管理。训练侧的 `Lesson` 不计入 `stats` 的算子教训数。系统原子可以引用多条 KIR，两个库的行数不能相加当作独立策略数。

### 离线种子的 155 条原子

先合并五组离线来源。实仓提取的事实单列，便于分辨新增项来自哪个步骤。

| 系统原子来源 | 离线 | 实仓校验后 |
|---|---:|---:|
| 基础训练种子 | 23 | 23 |
| GPU 到昇腾迁移 | 52 | 52 |
| Ascend Infra | 8 | 8 |
| Serving | 42 | 42 |
| RL | 30 | 30 |
| `training_sources.extract` 提取的事实 | 0 | 54 |
| 合计 | 155 | 209 |

### 实仓校验后的 209 条原子

按层复查，`sched / parallel / graph / comm / kir` 离线分别为 39 / 25 / 28 / 27 / 36，实仓为 57 / 34 / 37 / 45 / 36。新增事实没有改变算子叶节点数。

### 合并后的 70 条教训

按 `lesson_id` 检查唯一性。当前合并结果中每条记录都带有证据标识，且状态均为 `validated`。

### 注册的 70 个可执行护栏

先加载扩展，再检查每个护栏名称能否解析到可调用对象。教训和护栏数量恰好相等，仍需对比名称集合才能发现漏注册或错绑。

#### 不写索引的复核方式

在仓库根目录执行。若未挂载 `refs_v4`，脚本只核对离线资产。使用完整参考仓时应额外看到 209 条。护栏库在扩展加载时更新，单独导入常量后立即计数会漏项。

```bash
python3 -B - <<'PY'
from collections import Counter
from pathlib import Path
from autotango import ASSETS_DIR, KIRKnowledgeBase
from autotango.kb.training_ingestor import (
    TRAINING_GUARD_REGISTRY, TrainingIngestor, load_lessons,
)

print(len(KIRKnowledgeBase.load(ASSETS_DIR / "kir_knowledge_base.json")),
      len(KIRKnowledgeBase.load_or_default()))
refs = Path("refs_v4")
for root in ([None, refs] if refs.is_dir() else [None]):
    atoms = TrainingIngestor().ingest(root)
    print(root, len(atoms), Counter(a.layer for a in atoms))
lessons = load_lessons()
guards = TRAINING_GUARD_REGISTRY
assert len({l.lesson_id for l in lessons}) == len(lessons)
assert all(l.status == "validated" and l.evidence_ids for l in lessons)
assert {l.guard for l in lessons} == set(guards)
assert all(callable(g) for g in guards.values())
print(len(lessons), len(guards))
PY
```

## Atom 入库与去重

### 原子来源与编辑签名

`autotango/kb/training_ingestor.py` 先把基础种子解码为 `Atom`。每条都要有 `sources`，受版本表管理的来源必须匹配预期版本，`guards` 中的名称必须已注册。基础种子按 ID 或语义签名去重。签名由层名、排序后的来源三元组和按原顺序排列的编辑目标组成。`Edit.before` 不在这个签名里，仅改旧值不一定能生成新条目。

### SourceRef 静态锚点

`SourceRef` 保存 `repo`、`revision`、`path`、`symbol`、`line`。提供参考目录后，基础校验要求 `MindSpeed`、`torchtitan-npu` 和 `hccl` 存在。能读出仓库修订时再与记录比较。Python 文件先查行号范围，再从整棵 AST 查类、函数、异步函数和普通赋值中的名称。C/C++ 的指定扩展名走文本包含检查。符号存在和行号合法是两项检查，不能证明符号恰好始于该行。

#### AST 与扩展仓校验范围

扩展库有各自的参考目录条件。例如 Serving 要同时找到 `vllm-ascend`、`sglang` 和 `ascendinfrabench` 才传入实仓路径，否则使用离线种子。因此 209 是本次完整目录的加载结果，不能解释为 209 次独立 Python AST 验证。

### MoE 重叠与 MC2 互斥

以 `ATOM-MS-GRAPH-MOE-OVERLAP` 为例，它同时把 `options.moe_overlap` 与 `options.grouped_gemm` 从假改为真，关联分组矩阵乘，排斥 MoE MC2。`guard_ms_mc2_exclusivity` 在 `moe_mc2` 与 `moe_overlap`、`tp_mc2` 或 `tp_extend_ep` 同时启用时拒绝。若只开 `tp_mc2`，仍需 TP 大于 1 且启用序列并行。

## Lesson 七槽契约

### 基础账本与编号校验

`Lesson` 用 `lesson_id`、`status` 和 `source` 标识记录，其余七个字段描述失败。基础账本要求 `LL-TRAIN-` 后接至少三位数字，同一文件内重复 ID 会抛出 `ValueError`。

#### 失败、修复与回归证据

| 字段 | 记录内容与约束 |
|---|---|
| `pitfall` | 可观察的失败现象 |
| `root_cause` | 能解释失败的实现原因 |
| `trigger_condition` | 能复现问题的输入或配置组合 |
| `fix` | 具体修复动作。以上四个文本字段去掉首尾空白后各至少 8 个字符 |
| `guard` | 护栏注册名 |
| `evidence_ids` | 回归证据标识，已验证条目必须非空 |
| `atom_ids` | 关联的原子标识，供检索器绑定教训 |

### 扩展账本的覆盖顺序

默认加载器按 GPU 迁移、Ascend Infra、Serving、RL 的顺序并入扩展记录。已有 ID 直接在原位置整条替换，未见 ID 追加。`LL-RL-001` 同时出现在 GPU 迁移和 RL 账本，最终保留 RL 版本。若只统计文件行数，会把同一问题重复计入。

#### 按最终编号统计教训

按最终 ID 前缀统计，LL-TRAIN 有 8 条、LL-GPU2ASCEND 有 12 条、LL-ASCEND-INFRA 有 8 条、LL-SERVING 有 16 条、LL-RL 有 26 条。前缀和来源文件并非一一对应。传入自定义 `seed_path` 会跳过默认扩展合并。

## 从兼容性过滤到排序

```mermaid
flowchart TB
    A["查询与运行上下文"] --> B["框架和能力过滤"]
    B --> C["按层筛选"]
    C --> D["收集护栏"]
    C --> E["稠密任务过滤与四通道评分"]
    E --> F["融合排名与去重选取"]
    F --> G["命中项及关联教训"]
    D --> H["返回检索结果"]
    G --> H
```

### 框架与证据作用域

`autotango/kb/training_hgr.py` 中的 `TrainingHGR._is_compatible` 排除数值失败撤销项、禁用的原子和硬负例。NPU 后端还排除 `partition.virtual`。`applies` 非空时，可由 `all`、显式框架、显式画像或符合条件的上下文画像匹配。

#### 跨框架能力隔离

最后一种回退只在未指定框架，或 `ctx.profile.capabilities` 包含对应框架能力（如 `framework.mindspeed`）时生效。显式 `query.profile` 仍能直接匹配。跨框架测试若把旧画像填进新查询，结果仍可能混入旧框架原子。能力集非空时还会检查开启的 `options.*`、通信分派、调度、图模式与 FSDP 选项。来源仓与查询框架相同且设有 `stack_rev` 时，修订不符也会排除。

### 强制护栏收集与截断顺序

收集护栏发生在层过滤之后、稠密任务过滤和截断之前。除池中原子声明的护栏外，检索器还按教训状态、来源、词项和关联原子补入护栏。

#### 稠密任务的题号过滤

910B2 上显式出现 T01、T02、T03、T04、T06 或 `dense_pretrain` 时，候选池会排除标识中匹配 GRPO 或 MTP 的原子。T05 不在该触发集合里。`hits` 为空时 `guard_ids` 仍可能非空。

### 会话索引与默认算子库

`TrainingHGR()` 没有收到 `kir` 时会建一个空的算子库，若原子引用 `KIR-ASCEND-INFRA-` 前缀的叶节点，再补入对应来源的记录。`training/session.py` 的 `_retriever` 会显式传入 `KIRKnowledgeBase.load_or_default()`，并按运行存储叠加索引和已有经验。要复现 CLI 排名，除了查询词，还要对齐这些输入。

## 四路检索与多样性重排

| 通道 | 初始权重 | 实现 |
|---|---:|---|
| BM25F | 0.36 | 触发、编辑、元数据字段权重依次为 3.8、2.8、1.6，K1 为 1.4，B 为 0.65 |
| 硬件余弦 | 0.18 | 在算子特征后加入网络、资源竞争、显存、专家通信、融合和流水六组特征，再归一化 |
| 分桶 UCB | 0.26 | 胜率加探索项，再乘成熟度权重 |
| 跨层耦合 | 0.20 | 一跳锚点数加二跳锚点数的一半，去重并排除互斥边 |

### BM25F 加权词项通道

同一个词命中触发条件时的权重高于命中元数据。排查漏召回时，先核对查询词是否出现在原子的触发和编辑字段里。

### 18 维硬件余弦通道

`_train_hw_vec` 将 12 维算子特征和 6 维训练特征拼接，再对整个向量归一化。若各维均为零，函数返回等长零向量。

### 证据隔离与分桶 UCB

检索器将 `refresh(atoms, stats)` 的后验按 `(atom_id, scope_id, level)` 保存。NPU 查询按 V3、V2 尝试，其他后端再尝试 V1。每一层先查上下文，再查框架与画像组合、上下文画像、查询画像、框架和全局。没有命中时，有来源的普通种子默认使用 L2 先验，`FSIR-RSI-` 与 `FSIR-SRC-` 前缀走 L0 冷启动。

#### 胜率与探索项的计算

设候选池试验数之和为 N，当前原子的试验数为 n，胜场为 w。n 至少取 1。UCB 的加权前值为 `w/n + 0.5 × sqrt(log(1+N)/n)`。

### KIR 叶节点的两路加分

有 KIR 引用且算子库非空时，检索器最多委托检索 16 条算子记录。BM25F 加入最佳关联叶分的 0.35 倍，若最佳叶节点的硬件分高于原分，硬件分更新为两者的平均值，否则保留原分。

### 跨层耦合图与互斥边

检索器把 `excludes` 单独记为双向冲突。统计一跳和二跳锚点时都要检查互斥关系，避免把冲突原子当作协同依据。

### RRF 加权名次融合

整列没有正值的通道权重置零，其余重新归一化。同分共享名次，从第 1 名开始。每个通道贡献 `权重 × 61 / (60 + 名次)`。四路相加再乘软负例系数，命中为 0.5，否则为 1。所有通道均无正值时退回 UCB 排名。

### 显式命中与 MMR 多样性重排

第一条优先考虑显式题号、纯题号查询的目录锚点、原子名和触发字段。第二条起使用最大边际相关性（MMR），每次取 `0.72 × score - 0.28 × 最大编辑相似度` 最大者。同分按 `atom_id` 排序。相似度取编辑字段以及字段与新值组合构成的集合之间的 Jaccard 系数。

#### 首条得分较低的复现实例

```bash
python3 -B -m autotango train-query --term overlap --signal incast --top-k 2
```

当前离线样本返回 68 个护栏标识。`ATOM-MS-GRAPH-MOE-OVERLAP` 得分 0.916825，`ATOM-COMM-EP-HD-DISPATCH` 得分 0.991562。前者直接匹配名称，因此排第一。`Hit.score` 保存融合后的分数，未改写成 MMR 分数。`guard_ids` 是待核对的名称集合，返回名称不能证明对应函数已经运行。

## 证据成熟度与后验治理

### LL-TRAIN-004 证据隔离

`guard_virtual_evidence_isolation` 接收 FSIR 并直接返回真。仅凭配方无法判断证据来源。实际隔离发生在 `training/memory.py` 的 `TrainingKnowledgeConsolidator` 和 `kb/training_hgr.py` 的 `_clamp_posterior_maturity`。V0、V1 或缺少回执 ID 的高等级后验会被压回 L0 或 L1。只有来源先验的 L2 和由实测积累而来的 L2 应分开解释。

### L0–L4 成熟度与权重

| 等级 | UCB 权重 | 实测归并时的条件，按最高满足等级取值 |
|---|---:|---|
| L0_EPISODE | 0.60 | 隔离、无试验或未达到更高等级 |
| L1_PATTERN | 0.78 | 至少 2 次 |
| L2_DRAFT | 0.90 | 至少 3 次，胜率至少 60% |
| L3_VALIDATED | 1.05 | 至少 6 次，胜率至少 80%，覆盖至少 2 个工作负载 |
| L4_STANDARD | 1.18 | 至少 12 次，胜率至少 90%，覆盖至少 3 个工作负载，且有 V3 胜例 |

#### 训练与算子晋级条件

该表对应训练侧 `_compute_measured_maturity`。算子侧 `evaluate_atom_maturity` 用不同算子数和 `verified_npu` 判定高等级，并允许精选来源以 L2 起步。不要用算子逻辑替代训练侧的回执检查。后续见 [进化搜索与记忆](03-evolution-and-memory.md)。
