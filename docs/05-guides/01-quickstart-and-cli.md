# 5.1 快速上手、离线 CLI 与 Studio

在同时包含 `autotango/`、`docs/` 和 `agents/` 的仓库根目录执行本章命令。下面的离线示例在 Python 3.9.6 上验证过。`-B` 禁止写入 Python 字节码缓存，命令本身仍可能保存索引、会话或报告。

## 四种运行模式与依赖

### 标准库离线模式

```mermaid
flowchart LR
    A["仓库根目录"] --> B["python3 -B -m autotango"]
    B -->|"检索"| C["本地知识库"] --> D["命中项与护栏"]
    B -->|"仿真"| E["V1 事件模型"] --> F["步时与显存预测"]
    B -->|"复核"| G["预训练结果目录"] --> H["六题存档摘要"]
```

查询知识、运行 V1 仿真或核对已有摘要时，从仓库根目录启动 CLI。预训练摘要需要单独保留原始结果目录。

### PyTorch 虚拟拦截模式

```mermaid
flowchart LR
    A["当前解释器"] --> B{"能导入 PyTorch？"}
    B -->|"否"| C["检查安装环境"]
    B -->|"是"| D["框架与任务配对"] --> E["train-v15-profile"] --> F["虚拟执行轨迹"]
```

用 `train-v15-profile` 采集虚拟执行轨迹。先确认当前 Python 能导入 PyTorch，再指定框架和任务。

### 上游框架执行模式

```mermaid
flowchart LR
    A["上游源码"] --> B["train-ingest --refs"] --> C["静态索引"]
    D["执行搜索的 Python"] --> E["适配器 available()"]
    E -->|"可用"| F["运行对应上游"]
    E -->|"缺依赖"| G["查 skipped 或复核存档"]
```

需要运行框架源码时，用后文的 `available()` 分别检查两套适配器。静态参考仓和当前解释器可导入的模块要分别核实。

### 真机测量与回执导入模式

```mermaid
sequenceDiagram
    participant B as 板侧测量
    participant R as 回执注册目录
    participant C as 本地校准会话
    B->>B: 固定负载分别跑基线和候选
    B->>R: 登记配对回执与标识
    C->>R: 用 receipt-id 查找原件
    R-->>C: 返回测量记录
    C->>C: train-calibrate 校验后更新
```

在板侧按固定负载采集配对数据，再通过注册标识导入。`train-calibrate` 读取已有回执，不负责启动板侧测量。

## 先跑三条离线命令

```bash
python3 -B -m autotango train-serving-rsi --task S01
python3 -B -m autotango train-rl-rsi --task R01
python3 -B -m autotango train-pretrain-rsi
```

前两条使用随包的 910B2 校准资产做 V1 搜索。第三条读取已归档的 V1.5 结果。都无需连接 NPU，也不需要启动框架服务。若只复制了 Python 包，预训练复核还需要 `agents/v44_pretrain_t01_t06/results/` 中的原始文件。

### JSON 输出字段解读

```mermaid
flowchart LR
    A["verified_npu = false"]
    A -->|"S01"| B["guardrails_passed 为真"] --> C["无违规再看最弱项 1.2017"]
    A -->|"R01"| D["equivalence_passed 为真"] --> E["无违规再读模拟倍率 1.1807"]
    A -->|"预训练"| F["六题 passed 且 V2 = 0"] --> G["V1.5 双分母复核"]
```

| 命令 | 当前资产与默认参数的输出 | 如何判断成功 |
|---|---|---|
| `train-serving-rsi --task S01` | `tasks.S01.score` 为 1.2701，`min_ratio` 为 1.2017 | `guardrails_passed` 为真，`violations` 为空 |
| `train-rl-rsi --task R01` | `baseline_tok_s` 为 1861.68，`best_tok_s` 为 2198.01，`speedup` 为 1.1807 | `tasks.R01.equivalence_passed` 为真，`violations` 为空 |
| `train-pretrain-rsi` | `mode` 为 `audit`，`geomean` 约 1.9543，`strong_geomean` 约 1.1995 | 六题 `passed` 均为真，`level` 为 `V1.5`，`V2` 为 0 |

#### 证据等级与倍率分母

三条命令均返回 `verified_npu: false`。S01 的分数是多指标合成值。R01 的吞吐来自模拟器，默认长度与 [真机 RL 报告](../06-benchmarks/03-rl-r01-r05.md) 不同。预训练两列分别以基线和强对照为分母，见 [各题计分定义](../06-benchmarks/02-pretraining-t01-t06.md)。

## 文档网站与 Studio 驾驶舱

### docs-serve 本地预览

```mermaid
flowchart LR
    A["docs-serve"] --> B{"8080 空闲？"}
    B -->|"是"| C["本机 8080"]
    B -->|"否"| D["改用 --port 8081"]
    C --> E["浏览器预览 docs/"]
    D --> E
    E --> F["Ctrl+C 停服"]
```

```bash
python3 -B -m autotango --help
python3 -B -m autotango docs-serve --help
python3 -B -m autotango docs-serve
```

最后一条用 Python 标准库启动静态 HTTP 服务，无需安装 MkDocs 或其他站点依赖。默认仅监听本机回环接口，端口为 8080，根目录为仓库的 `docs/`。在浏览器打开终端打印的地址，按 Ctrl+C 停止。端口已占用时可加 `--port 8081`。`--dir` 指定另一份文档目录，`--host` 用于选择监听接口。只预览本站时保留默认地址和目录。

#### 静态索引与离线渲染

静态服务不会重建搜索索引。正文通过站点加载，Mermaid 脚本由页面引用外部资源，断网时可能只显示图源码。

### AutoTango Studio

```mermaid
flowchart LR
    A["想查看什么？"]
    A -->|"资产与流程"| B["studio --snapshot"] --> C["JSON 输出后退出"]
    C --> D["layers.core 计数"]
    C --> E["layers.swarm 待办"]
    A -->|"试验胜者"| F["train-status"] --> G["基线与加速比"]
```

单独查看算子资产和试验记忆时，使用 Studio 的快照模式。它输出 JSON 后退出，无需常驻服务。

```bash
python3 -B -m autotango studio --snapshot
```

#### 快照字段与训练状态

`layers.core` 中的 `kir_total_atoms`、`lessons_total` 和 `episodes_total` 分别统计算子原子、算子教训和事件记录。`layers.swarm` 展示流程与待处理问题。训练试验的基线、胜者和加速比应从后文的 `train-status` 读取。

## 算子 RSI 命令组

### 诊断与检索命令速查

```mermaid
flowchart LR
    A["--op GQA --arch 910B2"]
    A --> B["diagnose"] --> C["画像与诊断"]
    A --> D["query-kir --top-k 3"] --> E["知识命中"]
    A --> F["加 --backend tilelang"]
    F --> G["plan 生成计划"]
    F --> H["precheck 检查候选"]
```

```bash
python3 -B -m autotango stats
python3 -B -m autotango diagnose --op GQA --arch 910B2 --json
python3 -B -m autotango query-kir --op GQA --arch 910B2 --top-k 3 --json
python3 -B -m autotango plan --op GQA --backend tilelang --arch 910B2 --json
python3 -B -m autotango precheck --op GQA --backend tilelang --arch 910B2 --json
python3 -B -m autotango bench-retrieval
```

### 算子资产与画像来源

```mermaid
flowchart LR
    A["stats"] --> B["默认库 627 条"]
    A --> C["检查已有画像"]
    D["diagnose"] --> E["读 profile_source"] --> F["区分用例缓存与新采样"]
    G["--error EE1017"] --> H["query-kir"] --> I["默认 hgr 或指定 ucb"]
```

`stats` 显示当前算子库和画像。默认库共 627 条，详见 [知识库计数](../04-rsi-architecture/02-knowledge-base-and-guards.md)。诊断结果先看 `profile_source`，已有用例缓存不等同于刚采集的 profiler 数据。

#### KIR 模式与错误信号

`query-kir` 默认使用 `--mode hgr`，可改为 `ucb`，还可通过 `--error EE1017` 增加错误信号。

### 调度计划与后端选择

```mermaid
flowchart LR
    A["--op 与 --backend"] --> B["plan"]
    C["--arch 选 950DT 或 910B2"] --> B
    B --> D{"--mode"}
    D -->|"ucb"| E["按置信上界选择"]
    D -->|"thompson"| F["按后验采样"]
    E --> G["调度计划"]
    F --> G
```

`plan` 与 `precheck` 都要求 `--op` 和 `--backend`。后端取 `tilelang`、`triton` 或 `ascend_npu_ir`，算子侧 `--arch` 取 `950DT` 或 `910B2`，默认 `950DT`。`plan --mode` 的选项是 `ucb` 和 `thompson`，与检索器不同。

### 候选预检与文件检查

```mermaid
flowchart LR
    A["precheck"] --> B{"传入 --file？"}
    B -->|"否"| C["生成候选"] --> D["编译与精度验证及成本估计"]
    B -->|"是"| E["检查 Python 文件"] --> F["读 passed、errors、warnings"]
    F --> G["上板前另核容量"]
```

`precheck` 不带文件时生成候选，返回 `compile_verification`、`accuracy_verification` 与 `analytical_cost_model`。加 `--file` 后改为检查指定 Python 文件，返回 `passed`、`errors` 和 `warnings`。文件检查未执行内核，TileLang 的容量启发规则也没有按 `--arch` 切换。上板前还需核对目标芯片限制。

### 算子试验与经验回流

```mermaid
sequenceDiagram
    participant K as 经验库
    participant W as 试验者
    participant T as 算子试验
    W->>K: 记下资产版本并查询 brief
    K-->>W: 历史结论与 worker-hint
    W->>T: parse-msprof 定位热点后运行 run-rsi
    T-->>W: 试验编号与候选结果
    W->>K: feedback 登记结果
    K-->>W: 下轮检索与排序
```

#### 资产挖掘与知识导入

`mine` 初始化基因库。各类 `ingest-` 命令会改变检索输入，需要保留原结果作对照时，先记下使用的资产版本。

#### 性能剖析与多轮搜索

用 `parse-msprof` 确认热点属于哪个内核，再用 `run-rsi` 比较候选。登记 `feedback` 时保留试验编号，方便追溯排序变化。

#### 简报、独立审查与反馈

先用 `brief` 查看历史结论，再用 `worker-hint` 选取本轮改动。`fresh-review` 可定位源码风险，`worker-feedback` 则读取结果文件归并反馈。

#### 教训与工程问题账本

`lessons` 查询已有失败经验。需要跟踪重复出现的流程问题时，先检查 `friction` 的记录，再决定是否追加。

#### 算子命令的写入范围

| 其他算子命令 | 用途与写入行为 |
|---|---|
| `mine` | 挖掘算子资产并初始化基因库，会写入资产 |
| `ingest-cannbot`、`ingest-ecosystem`、`ingest-history`、`ingest-field-kb` | 从对应来源构建知识资产，复查现有库无需重建 |
| `parse-msprof` | 用 `--input` 指定 CSV、目录或 JSON，可用 `--kernel` 限定内核 |
| `run-rsi`、`feedback` | 运行多轮试验或登记反馈，会影响后续经验和排序 |
| `brief`、`worker-hint`、`worker-feedback` | 输出简报、生成提示或从 `--result-file` 归并反馈 |
| `fresh-review`、`big-jump-diag` | 按 `--file` 审查源码，或按 `--op` 分析优化方向 |
| `lessons`、`friction` | 查阅教训和工程问题。`friction --record` 会更新账本 |

## 预训练 V1 查询与仿真

### 查询、仿真与任务列表

```mermaid
flowchart LR
    A["overlap 与 incast"] --> B["train-query"]
    B --> C["最多 2 条 hits"]
    B --> D["另列 guard_ids"]
    E["画像与拓扑及种子 17"] --> F["train-sim"] --> G["仿真结果"]
    H["--list"] --> I["train-benchmark"] --> J["通用任务清单"]
```

```bash
python3 -B -m autotango train-query --term overlap --signal incast --top-k 2
python3 -B -m autotango train-sim --profile ms_v3_moe --topology a5_64 --seed 17
python3 -B -m autotango train-benchmark --list
```

#### 画像、信号与分层检索

查询、仿真和通用搜索默认使用 `ms_v3_moe`、`a5_64`、种子 17。它们是通用训练示例，不能解释为 910B2 专项题的配置。`train-query` 可以重复传入 `--term` 与 `--signal`，`--layer` 限定为 `sched`、`parallel`、`graph`、`comm`、`kir` 之一。`--top-k` 只限制 `hits`，不会等量截断 `guard_ids`。

### 单步仿真与时间线

```mermaid
flowchart LR
    A["train-sim"] --> B{"verdict 通过？"}
    B -->|"否"| C["按 level 查 issues"]
    B -->|"是"| D["读步时与峰值"]
    D --> E["events 给出总数"]
    D --> F["默认前 10 项"]
    D --> G["--trace 展开全部"]
```

`train-sim` 先验证再仿真。查看 `result.verdict`、`result.level` 和 `result.issues`，通过后再读 `result.metrics.step_ns` 与 `peak_hbm_bytes`。`events` 是事件总数，`timeline` 默认只返回前 10 项，添加 `--trace` 可查看全部。`--backend` 可选 `python`、`auto`、`hccl-vm`，默认 `python`。仅用 Python 后端时无需外部 HCCL-VM。

#### 通用任务与专项题号

`train-benchmark --list` 列出通用训练评测任务。T、S、R 系列任务由各自的 RSI 命令选择。

## 建索引、提交一代并导出

### 运行目录与命令顺序

```mermaid
sequenceDiagram
    participant C as 训练 CLI
    participant S as 同一个 store
    participant E as 导出目录
    C->>S: train-ingest 写入离线或实仓索引
    C->>S: train-evolve 提交 demo17 第一代
    C->>S: train-status 查询 demo17
    S-->>C: 返回所选试验和补丁状态
    C->>E: train-export-patch 导出就绪补丁
    C->>S: train-benchmark 按运行号评测
```

下面的流程会写入 `runs/docs-training/`。从新目录开始，每条命令都指定同一个 `--store`。省略该参数时，支持它的训练命令默认使用 `autotango/assets/training/`。

```bash
python3 -B -m autotango train-ingest --offline --store runs/docs-training
python3 -B -m autotango train-evolve --run-id demo17 --generations 1 --proposals 4 --replays 2 --store runs/docs-training
python3 -B -m autotango train-status --run-id demo17 --store runs/docs-training
python3 -B -m autotango train-export-patch --run-id demo17 --target mindspeed --store runs/docs-training
python3 -B -m autotango train-benchmark --run-id demo17 --store runs/docs-training
```

#### 离线索引与实仓索引

离线索引输出 `atoms=155` 和 `lessons=70`。若已准备完整参考仓，可在搜索前用下一条替换第一条，输出应为 `atoms=209`。`--refs` 和 `--offline` 互斥。

```bash
python3 -B -m autotango train-ingest --refs refs_v4 --store runs/docs-training
```

### 进化预算与断点复用

```mermaid
flowchart LR
    A{"独立对照？"} -->|"是"| B["换运行号并隔离历史"]
    A -->|"否"| C["沿用 store 与运行号"]
    C --> D{"代数达标？"}
    D -->|"是"| E["复用提交记录"]
    D -->|"否"| F["按预算推进并提交"] --> D
```

`train-evolve` 默认预算为 5 代，每代 16 个提案、8 次回放，`--patience` 为 5。已提交的同一运行若达到目标代数，会复用已有记录。要独立比较两个条件，换运行号，并隔离可能改变检索结果的索引和历史。`train-status` 省略 `--run-id` 时查看存储中最近的运行。

### 导出状态与补丁文件

```mermaid
flowchart LR
    A["核对所选试验和 fsir_id"] --> B{"目标补丁 ready？"}
    B -->|"否"| C["查目标能力与补丁状态"]
    B -->|"是"| D["train-export-patch"]
    D --> E["bundle.json 文件摘要"]
    D --> F["patch.json 补丁"]
    D --> G["recipe.toml 配方"]
    D --> H["launch.json 启动配置"]
```

导出前核对 `state` 为 `ready`、`selected_trial` 及 `fsir_id`。导出目录为 `runs/docs-training/exports/demo17/mindspeed/`，`bundle.json` 列出文件摘要，`patch.json`、`recipe.toml` 与 `launch.json` 分别描述补丁、配方和启动配置。`--target` 只能选 `mindspeed` 或 `torchtitan_npu`，且该试验必须已有对应的就绪补丁。`--select` 目前只接受 `fastest-feasible`。

#### 评测域与缺失指标

`train-benchmark` 可重复指定 `--run-id`。`--domain` 取 `implementation`、`joint`、`model_adaptation` 或 `open_build`，默认 `joint`。未采集的硬件指标可能为 `null`，不能记成通过。

## 执行拦截与预训练复核

### V1.5 轨迹导出

```mermaid
flowchart LR
    A["mindspeed 配 T01 至 T03"] --> C["train-v15-profile"]
    B["torchtitan-npu 配 fsdp2"] --> C
    C --> D["保存候选摘要"]
    C -->|"加 --export-trace"| E["成对导出"]
    E --> F["trace.json"]
    E --> G["trace.baseline.json"]
```

安装兼容的 PyTorch 后可运行下列对照。`train-v15-profile` 会保存候选摘要，增加 `--export-trace` 时还会写出两份轨迹。若候选文件名为 `trace.json`，对照文件名为 `trace.baseline.json`。

```bash
python3 -B -m autotango train-v15-profile --framework mindspeed --task T01 --store runs/docs-training
python3 -B -m autotango train-v15-profile --framework torchtitan-npu --task fsdp2 --store runs/docs-training
```

#### 框架、题号与架构限制

此处 `mindspeed` 只能配 T01、T02、T03，`torchtitan-npu` 只能配 `fsdp2`。此命令的 `--arch` 使用 `Ascend910B2` 或 `Ascend950DT_9582`。通用搜索可加 `--enable-v15`，在 V1 领先候选上做附加验证。

### train-pretrain-rsi

```mermaid
flowchart LR
    A["train-pretrain-rsi 选题"] --> B{"结果来源"}
    B -->|"--results"| C["读取题号子目录"] --> D["复核已有摘要"]
    B -->|"--out-dir"| E["检查上游与新题目录"] --> F["搜索写入 results/"]
```

```bash
python3 -B -m autotango train-pretrain-rsi --task T03 --task T06
python3 -B -m autotango train-pretrain-rsi --results agents/v44_pretrain_t01_t06/replay
python3 -B -m autotango train-upstream-rsi --help
```

#### 存档复核与重新搜索

`train-pretrain-rsi` 允许重复传不同题号。`--results` 指向包含题号子目录的已有结果根目录。若要从头搜索，改用 `--out-dir`，新结果进入该目录的 `results/` 子目录。目标题目录必须尚不存在，且需要对应上游适配器可用。

### 上游组件可用性检查

```mermaid
flowchart LR
    A["当前 Python"]
    A --> B["检查 MindSpeed 补丁与 Qwen3"]
    A --> C["检查 TorchTitan 依赖与覆盖模块"]
    B --> D{"对应 available() 为真？"}
    C --> D
    D -->|"是"| E["可启动该框架搜索"]
    D -->|"否"| F["查 skipped 并保留存档复核"]
```

重新运行上游框架前，先在准备执行搜索的 Python 环境中检查依赖。源码能通过 `train-ingest --refs` 的静态检查，不代表 Python 能导入对应框架。

```bash
python3 -B - <<'PY'
from autotango.training.virtual_runtime import upstream_mindspeed_llm, upstream_torchtitan_npu
print("MindSpeed-LLM", upstream_mindspeed_llm.available())
print("TorchTitan-NPU", upstream_torchtitan_npu.available())
PY
```

MindSpeed-LLM 路径检查 torch、transformers、MindSpeed 补丁模块和 FSDP2 的 Qwen3 实现。TorchTitan-NPU 路径还检查 `spmd_types`、`torch_remat`、Qwen3 源码和 NPU 覆盖模块。返回假时仍可复核已保存的 T01–T06 摘要。

#### 上游搜索与跳过状态

`train-upstream-rsi` 要求 `--out-dir`，`--framework` 可选 `mindspeed-llm`、`torchtitan-npu` 或 `both`。默认 3 代、2 层、序列长 1024、8 个 rank。`--slice-only` 跳过全深度冒烟检查。缺少上游时查看每个框架的 `status`，`skipped` 不能计为执行成功。

## 服务与强化学习批量搜索

### 任务选择与搜索预算

```mermaid
flowchart LR
    A["重复 --task 或省略全选"] --> C["按题搜索"]
    B["设代数、父代宽度和容量"] --> C
    C -->|"Serving"| D["13 题全选"] --> E["默认综合分几何均值 1.5751"]
    C -->|"RL"| F["5 题全选"] --> G["默认倍率几何均值 1.2862"]
```

```bash
python3 -B -m autotango train-serving-rsi --task S06 --task S09 --generations 2 --width 3 --capacity-gib 64
python3 -B -m autotango train-rl-rsi --task R03 --task R04 --generations 2 --width 3 --capacity-gib 64
python3 -B -m autotango train-serving-rsi
python3 -B -m autotango train-rl-rsi
```

不指定题号时分别执行 S01–S13 和 R01–R05。本次默认资产的 `geomean_score` 为 1.5751，`geomean_speedup` 为 1.2862。`--generations` 和 `--width` 要求正整数，`--capacity-gib` 要求有限正数。`width` 限制每轮父代数，和 `frontier_size` 可以不同。

### 前沿为空时的基线回退

```mermaid
flowchart LR
    A["读取 winner_plan"] --> B{"frontier_size = 0？"}
    B -->|"是"| C["退回基线"] --> D["查容量与 violations"]
    B -->|"否"| E["核查可行候选"]
    E --> F["Serving 看 min_ratio"]
    E --> G["RL 查刷新、拖尾与显存"]
```

逐题先看 `frontier_size`。前沿为空时命令会回退到基线，再计算并输出字段。这时即使存在 `winner_plan`，也不能说搜索找到了改进。Serving 接着查 `min_ratio` 和 `violations`，RL 则对照 `weight_refit_ms`、`straggler_ms` 和 `peak_hbm_gib`。这两条命令和 `train-pretrain-rsi` 都不接受 `--store`。

### train-serving-rsi

```mermaid
flowchart LR
    A["S01 基线与候选"] --> B{"护栏通过且无违规？"}
    B -->|"否"| C["按 violations 定位"]
    B -->|"是"| D["核对最弱项 min_ratio"] --> E["读单题 score"] --> F["跨题几何均值"]
```

查看 `tasks.S01.guardrails_passed` 和 `violations`。若综合分提高，仍要核对 `min_ratio` 对应的最弱对照项。汇总字段 `geomean_score` 取各题综合分的几何均值。

### train-rl-rsi

```mermaid
flowchart LR
    A["R01 仿真"] --> B{"等价且无违规？"}
    B -->|"否"| C["查 violations"]
    B -->|"是"| D["2198.01 / 1861.68"] --> E["加速比 1.1807"]
    A -->|"分析耗时"| F["straggler_ms 看拖尾"]
    A --> G["weight_refit_ms 看刷新"]
```

先查 `equivalence_passed` 和 `violations`，再用 `best_tok_s` 与 `baseline_tok_s` 复算 `speedup`。对照 `straggler_ms` 和 `weight_refit_ms` 可以区分采样拖尾与权重刷新开销。

## 影子评测与硬件证据

### 影子搜索与已有摘要

```mermaid
flowchart LR
    A["train-shadow-bench"] --> B{"选择一种模式"}
    B -->|"默认"| C["训练阶段搜索"] --> D["新试验结果"]
    B -->|"--summary"| E["读取 store"] --> F["已有摘要"]
    B -->|"--receipt-id"| G["查询注册目录"] --> H["导入配对记录"]
```

```bash
python3 -B -m autotango train-shadow-bench --summary --store runs/docs-training
python3 -B -m autotango train-calibrate --help
```

`train-shadow-bench` 默认执行训练阶段搜索，`--summary` 只读已有结果。`--receipt-id` 与 `--summary` 互斥，用于导入配对硬件记录。

### 校准回执与注册目录

```mermaid
flowchart LR
    A["train-calibrate --receipt-id"] --> D["查注册原件"]
    C["AUTOTANGO_RECEIPTS"] --> D
    D --> E{"上下文匹配？"}
    E -->|"是"| F["校验配对后更新会话"]
    E -->|"否"| G["核对标识与原件"]
```

`train-calibrate` 则要求 `--receipt-id` 并更新会话的校准信息。两者都依赖独立注册目录 `AUTOTANGO_RECEIPTS`，参数是标识，不接受一篇报告作为凭据。具体条件见 [4.4](../04-rsi-architecture/05-virtual-runtime-and-sim2real.md)。

## 自动化脚本的退出码

### 训练命令退出码速查

```mermaid
flowchart LR
    A["训练 CLI 退出码"]
    A -->|"0"| B["命令完成"] --> C["复查前沿与逐题状态"]
    A -->|"2"| D["输入无效"] --> E["查参数与目录"]
    A -->|"3"| F["验证拒绝"] --> G["查 issues 和评分"]
    A -->|"4"| H["证据或能力不足"] --> I["查存档与目标补丁"]
    A -->|"5"| J["内部异常"] --> K["保留输入复现"]
```

| 退出码 | 训练命令的含义 | 建议检查 |
|---|---|---|
| 0 | 命令已完成 | 仍需读取逐题标志、前沿大小和跳过状态 |
| 2 | 参数解析失败或 `INVALID_INPUT` | 先看子命令帮助，再核对框架与任务组合、目录和运行号 |
| 3 | 命令明确报告拒绝或验证未通过 | 查看 `issues`、基线与候选的 `passed` 或评分门禁 |
| 4 | `EVIDENCE_OR_CAPABILITY_UNAVAILABLE`，或单步仿真未得到通过或拒绝结论 | 查找存档、上游能力与目标补丁 |
| 5 | `INTERNAL_ERROR` | 保留原命令与输入，用对应 SDK 入口定位异常 |

#### 算子预检的返回规则

这张表适用于 `autotango/training/commands.py`。参数解析器可以直接向标准错误输出帮助。算子命令有自己的返回规则，例如 `precheck --file` 检查失败返回 1。
