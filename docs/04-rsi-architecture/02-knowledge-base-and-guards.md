# 4.2 全栈知识库、Atom 与 7-Slot 护栏

在默认训练画像下查询 `overlap` 并传入 `incast` 信号，第一条命中的 `score` 可能低于第二条。把 `top_k` 改为 1，返回的护栏也远多于一条。这两个现象分别来自显式命名优先和独立收集护栏。要复现一次检索，需同时固定知识库、运行上下文和查询。

## 知识库的三种计数口径

### 算子与系统资产总表

| 数据源 | 当前数量 | 统计入口 |
|---|---:|---|
| 算子库文件 | 624 | `KIRKnowledgeBase.load` 直接读取 `kir_knowledge_base.json` |
| 算子默认库 | 627 | `KIRKnowledgeBase.load_or_default()` 另按 ID 补入 3 条 Ascend Infra 原子 |
| 系统离线库 | 231 | `TrainingIngestor().ingest(None)` |
| 系统实仓校验 | 285 | `TrainingIngestor().ingest(Path("refs_v4"))`，包括新增的 54 条源码事实 |
| 系统教训 | 103 | `load_lessons()` 按 `lesson_id` 合并后，状态均为 `validated` |
| 已注册可执行护栏 | 102 | 默认扩展库加载完成后的 `TRAINING_GUARD_REGISTRY`（Serving/RL 均双目标兼容 `ServingFSIR`/`RLFSIR`/`FSIR`） |

```mermaid
flowchart TB
    A["系统层 Atom"] --> B["离线 231 条"]
    A --> C["实仓校验后 285 条"]
    A -->|引用一个或多个叶节点| D["算子层 KIR 默认 627 条"]
    E["103 条 Lesson"] -->|关联原子| A
    E -->|按 guard 名称查找| F["102 个注册函数"]
```

### 默认库的 627 条 KIR

默认加载时按 ID 补齐 Ascend Infra 原子。复核文件行数时以 624 条为准，复现会话检索时用补齐后的集合。

算子侧另有 27 条 `LessonCard`，由 `LessonsLedger` 管理。训练侧的 `Lesson` 不计入 `stats` 的算子教训数。系统原子可以引用多条 KIR，两个库的行数不能相加当作独立策略数。

```mermaid
flowchart LR
    A["文件 624 条"] --> B["按 atom_id 补缺"]
    C["Ascend Infra 另有 3 条"] --> B
    B --> D["默认 KIR 共 627 条"]
    E["算子教训 27 条"] --> F["LessonsLedger 单独管理"]
```

### 离线种子的 231 条原子

先合并五组离线来源。实仓提取的事实单列，便于分辨新增项来自哪个步骤。

| 系统原子来源 | 离线 | 实仓校验后 |
|---|---:|---:|
| 基础训练种子 | 48 | 48 |
| GPU 到昇腾迁移 | 52 | 52 |
| Ascend Infra | 8 | 8 |
| Serving | 70 | 70 |
| RL | 53 | 53 |
| `training_sources.extract` 提取的事实 | 0 | 54 |
| 合计 | 231 | 285 |

```mermaid
flowchart TB
    A["基础训练 48"] --> F["训练与迁移共 108 条"]
    B["GPU 迁移 52"] --> F
    C["Ascend Infra 8"] --> F
    D["Serving 70"] --> G["服务与 RL 共 123 条"]
    E["RL 53"] --> G
    F & G --> H["离线合计 231 条"]
```

### 实仓校验后的 285 条原子

按层复查，`sched / parallel / graph / comm / kir` 离线分别为 61 / 43 / 38 / 38 / 51，实仓为 79 / 52 / 47 / 56 / 51。新增事实没有改变算子叶节点数。

```mermaid
flowchart LR
    A["离线 231 条"] --> B["sched 61 + 18 = 79"]
    A --> C["parallel 43 + 9 = 52"]
    A --> D["graph 38 + 9 = 47"]
    A --> E["comm 38 + 18 = 56"]
    A --> F["kir 51 + 0 = 51"]
    B & C & D & E & F --> G["实仓 285 条"]
```

### 合并后的 103 条教训

按 `lesson_id` 检查唯一性。当前合并结果中每条记录都带有证据标识，且状态均为 `validated`。

```mermaid
flowchart TB
    A["合并后的教训"] --> B{"lesson_id 是否唯一"}
    B -->|否| C["查重复编号"]
    B -->|是| D{"已验证且有证据 ID"}
    D -->|否| E["定位缺证据或待验证条目"]
    D -->|是| F["本次复核 103 条全部满足"]
```

### 注册的 102 个可执行护栏

先加载扩展，再检查每个护栏名称能否解析到可调用对象。所有 Serving（27 条）与 RL（30 条）护栏均为双目标安全，直接传入 `ServingFSIR`/`RLFSIR` 或 `FSIR` 均可零异常判定。

```mermaid
flowchart TB
    A["教训中的 guard 名称集"] --> C{"全部命中注册表"}
    B["加载扩展后的注册名集合"] --> C
    C -->|否| D["分别列出缺失名和多余名"]
    C -->|是| E{"逐个查找都可调用且双目标安全"}
    E -->|否| F["定位无效绑定"]
    E -->|是| G["102 个名称可解析到函数"]
```

#### 不写索引的复核方式

在仓库根目录执行。若未挂载 `refs_v4`，脚本只核对离线资产。使用完整参考仓时应额外看到 285 条。护栏库在扩展加载时更新，单独导入常量后立即计数会漏项。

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

```mermaid
flowchart TB
    A["Atom 校验来源、版本和护栏"] --> B["layer"]
    A --> C["排序后的 repo / path / symbol"]
    A --> D["按原顺序取 field 与 after"]
    B & C & D --> E["语义签名不含 before"]
    E --> F{"签名或 atom_id 已存在"}
    F -->|是| G["跳过重复项"]
    F -->|否| H["加入基础库"]
```

### SourceRef 静态锚点

`SourceRef` 保存 `repo`、`revision`、`path`、`symbol`、`line`。提供参考目录后，基础校验要求 `MindSpeed`、`torchtitan-npu` 和 `hccl` 存在。能读出仓库修订时再与记录比较。Python 文件先查行号范围，再从整棵 AST 查类、函数、异步函数和普通赋值中的名称。C/C++ 的指定扩展名走文本包含检查。符号存在和行号合法是两项检查，不能证明符号恰好始于该行。

```mermaid
flowchart TB
    A["SourceRef 核对仓库及可读修订"] --> B["检查文件与行号范围"]
    B -->|失败| C["锚点校验失败"]
    B -->|通过| D["按文件类型查 symbol"]
    D -->|Python| E["遍历整棵 AST 查定义和赋值"]
    D -->|指定 C 或 C++ 文件| F["全文查找符号"]
    E & F --> G{"找到名称"}
    G -->|否| C
    G -->|是| H["符号存在，定义行仍待定位"]
```

#### AST 与扩展仓校验范围

扩展库有各自的参考目录条件。例如 Serving 要同时找到 `vllm-ascend`、`sglang` 和 `ascendinfrabench` 才传入实仓路径，否则使用离线种子。因此 285 是本次完整目录的加载结果，不能解释为 285 次独立 Python AST 验证。

### MoE 重叠与 MC2 互斥

以 `ATOM-MS-GRAPH-MOE-OVERLAP` 为例，它同时把 `options.moe_overlap` 与 `options.grouped_gemm` 从假改为真，关联分组矩阵乘，排斥 MoE MC2。`guard_ms_mc2_exclusivity` 在 `moe_mc2` 与 `moe_overlap`、`tp_mc2` 或 `tp_extend_ep` 同时启用时拒绝。若只开 `tp_mc2`，仍需 TP 大于 1 且启用序列并行。

```mermaid
flowchart TB
    A["提案开启 moe_overlap 与 grouped_gemm"] --> B["检查 moe_mc2"]
    B -->|开启| C["与重叠互斥，拒绝"]
    B -->|关闭| D["检查 tp_mc2"]
    D -->|关闭| E["通过本项护栏"]
    D -->|开启| F{"TP 大于 1 且序列并行"}
    F -->|是| E
    F -->|否| G["拒绝 TP 配置"]
```

## Lesson 七槽契约

### 基础账本与编号校验

`Lesson` 用 `lesson_id`、`status` 和 `source` 标识记录，其余七个字段描述失败。基础账本要求 `LL-TRAIN-` 后接至少三位数字，同一文件内重复 ID 会抛出 `ValueError`。

```mermaid
flowchart LR
    A["合法唯一编号"] --> L["Lesson 七槽"]
    L --> B["pitfall 失败现象"]
    L --> C["root_cause 根因"]
    L --> D["trigger_condition 触发条件"]
    L --> E["fix 修复动作"]
    B & C & D & E --> T["去首尾空白后各至少 8 字符"]
    L --> F["guard 注册名"]
    L --> G["evidence_ids 回归证据"]
    L --> H["atom_ids 关联原子"]
```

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

```mermaid
flowchart TB
    A["GPU 迁移写入 LL-RL-001"] --> B["依次合并 Ascend Infra、Serving"]
    B --> C["最后读入 RL 账本"]
    C --> D{"编号已在合并表中"}
    D -->|是| E["原位置整条替换"]
    D -->|否| F["尾部追加新条目"]
    E --> G["LL-RL-001 只保留 RL 版本"]
```

#### 按最终编号统计教训

按最终 ID 前缀统计，LL-TRAIN 有 8 条、LL-GPU2ASCEND 有 12 条、LL-ASCEND-INFRA 有 8 条、LL-SERVING 有 16 条、LL-RL 有 26 条。前缀和来源文件并非一一对应。传入自定义 `seed_path` 会跳过默认扩展合并。
