# 5.1 快速上手与 CLI 参考

在同时包含 `autotango/`、`docs/` 和 `agents/` 的仓库根目录执行本章命令。下面的离线示例在 Python 3.9.6 上验证过。`-B` 禁止写入 Python 字节码缓存，命令本身仍可能保存索引、会话或报告。

## 四种运行模式与依赖

### 标准库离线模式

查询知识、运行 V1 仿真或核对已有摘要时，从仓库根目录启动 CLI。预训练摘要需要单独保留原始结果目录。

### PyTorch 虚拟拦截模式

用 `train-v15-profile` 采集虚拟执行轨迹。先确认当前 Python 能导入 PyTorch，再指定框架和任务。

### 上游框架执行模式

需要运行框架源码时，用后文的 `available()` 分别检查两套适配器。静态参考仓和当前解释器可导入的模块要分别核实。

### 真机测量与回执导入模式

在板侧按固定负载采集配对数据，再通过注册标识导入。`train-calibrate` 读取已有回执，不负责启动板侧测量。

## 先跑三条离线命令

```bash
python3 -B -m autotango train-serving-rsi --task S01
python3 -B -m autotango train-rl-rsi --task R01
python3 -B -m autotango train-pretrain-rsi
```

前两条使用随包的 910B2 校准资产做 V1 搜索。第三条读取已归档的 V1.5 结果。都无需连接 NPU，也不需要启动框架服务。若只复制了 Python 包，预训练复核还需要 `agents/v44_pretrain_t01_t06/results/` 中的原始文件。

### JSON 输出字段解读

| 命令 | 当前资产与默认参数的输出 | 如何判断成功 |
|---|---|---|
| `train-serving-rsi --task S01` | `tasks.S01.score` 为 1.2701，`min_ratio` 为 1.2017 | `guardrails_passed` 为真，`violations` 为空 |
| `train-rl-rsi --task R01` | `baseline_tok_s` 为 1861.68，`best_tok_s` 为 2198.01，`speedup` 为 1.1807 | `tasks.R01.equivalence_passed` 为真，`violations` 为空 |
| `train-pretrain-rsi` | `mode` 为 `audit`，`geomean` 约 1.9543，`strong_geomean` 约 1.1995 | 六题 `passed` 均为真，`level` 为 `V1.5`，`V2` 为 0 |

#### 证据等级与倍率分母

三条命令均返回 `verified_npu: false`。S01 的分数是多指标合成值。R01 的吞吐来自模拟器，默认长度与 [真机 RL 报告](../06-benchmarks/03-rl-r01-r05.md) 不同。预训练两列分别以基线和强对照为分母，见 [各题计分定义](../06-benchmarks/02-pretraining-t01-t06.md)。

## 文档网站与 Studio 驾驶舱

### docs-serve 本地预览

```bash
python3 -B -m autotango --help
python3 -B -m autotango docs-serve --help
python3 -B -m autotango docs-serve
```

最后一条用 Python 标准库启动静态 HTTP 服务，无需安装 MkDocs 或其他站点依赖。默认仅监听本机回环接口，端口为 8080，根目录为仓库的 `docs/`。在浏览器打开终端打印的地址，按 Ctrl+C 停止。端口已占用时可加 `--port 8081`。`--dir` 指定另一份文档目录，`--host` 用于选择监听接口。只预览本站时保留默认地址和目录。

#### 静态索引与离线渲染

静态服务不会重建搜索索引。正文通过站点加载，Mermaid 脚本由页面引用外部资源，断网时可能只显示图源码。

### AutoTango Studio

单独查看算子资产和试验记忆时，使用 Studio 的快照模式。它输出 JSON 后退出，无需常驻服务。

```bash
python3 -B -m autotango studio --snapshot
```

#### 快照字段与训练状态

`layers.core` 中的 `kir_total_atoms`、`lessons_total` 和 `episodes_total` 分别统计算子原子、算子教训和事件记录。`layers.swarm` 展示流程与待处理问题。训练试验的基线、胜者和加速比应从后文的 `train-status` 读取。

## 算子 RSI 命令组

### 诊断与检索命令速查

```bash
python3 -B -m autotango stats
python3 -B -m autotango diagnose --op GQA --arch 910B2 --json
python3 -B -m autotango query-kir --op GQA --arch 910B2 --top-k 3 --json
python3 -B -m autotango plan --op GQA --backend tilelang --arch 910B2 --json
python3 -B -m autotango precheck --op GQA --backend tilelang --arch 910B2 --json
python3 -B -m autotango bench-retrieval
```

### 算子资产与画像来源

`stats` 显示当前算子库和画像。默认库共 627 条，详见 [知识库计数](../04-rsi-architecture/02-knowledge-base-and-tango-hgr.md)。诊断结果先看 `profile_source`，已有用例缓存不等同于刚采集的 profiler 数据。

#### KIR 模式与错误信号

`query-kir` 默认使用 `--mode hgr`，可改为 `ucb`，还可通过 `--error EE1017` 增加错误信号。

### 调度计划与后端选择

`plan` 与 `precheck` 都要求 `--op` 和 `--backend`。后端取 `tilelang`、`triton` 或 `ascend_npu_ir`，算子侧 `--arch` 取 `950DT` 或 `910B2`，默认 `950DT`。`plan --mode` 的选项是 `ucb` 和 `thompson`，与检索器不同。

### 候选预检与文件检查

`precheck` 不带文件时生成候选，返回 `compile_verification`、`accuracy_verification` 与 `analytical_cost_model`。加 `--file` 后改为检查指定 Python 文件，返回 `passed`、`errors` 和 `warnings`。文件检查未执行内核，TileLang 的容量启发规则也没有按 `--arch` 切换。上板前还需核对目标芯片限制。

### 算子试验与经验回流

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

```bash
python3 -B -m autotango train-query --term overlap --signal incast --top-k 2
python3 -B -m autotango train-sim --profile ms_v3_moe --topology a5_64 --seed 17
python3 -B -m autotango train-benchmark --list
```

#### 画像、信号与分层检索

查询、仿真和通用搜索默认使用 `ms_v3_moe`、`a5_64`、种子 17。它们是通用训练示例，不能解释为 910B2 专项题的配置。`train-query` 可以重复传入 `--term` 与 `--signal`，`--layer` 限定为 `sched`、`parallel`、`graph`、`comm`、`kir` 之一。`--top-k` 只限制 `hits`，不会等量截断 `guard_ids`。

### 单步仿真与时间线

`train-sim` 先验证再仿真。查看 `result.verdict`、`result.level` 和 `result.issues`，通过后再读 `result.metrics.step_ns` 与 `peak_hbm_bytes`。`events` 是事件总数，`timeline` 默认只返回前 10 项，添加 `--trace` 可查看全部。`--backend` 可选 `python`、`auto`、`hccl-vm`，默认 `python`。仅用 Python 后端时无需外部 HCCL-VM。

#### 通用任务与专项题号

`train-benchmark --list` 列出通用训练评测任务。T、S、R 系列任务由各自的 RSI 命令选择。

## 建索引、提交一代并导出

### 运行目录与命令顺序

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

`train-evolve` 默认预算为 5 代，每代 16 个提案、8 次回放，`--patience` 为 5。已提交的同一运行若达到目标代数，会复用已有记录。要独立比较两个条件，换运行号，并隔离可能改变检索结果的索引和历史。`train-status` 省略 `--run-id` 时查看存储中最近的运行。

### 导出状态与补丁文件

导出前核对 `state` 为 `ready`、`selected_trial` 及 `fsir_id`。导出目录为 `runs/docs-training/exports/demo17/mindspeed/`，`bundle.json` 列出文件摘要，`patch.json`、`recipe.toml` 与 `launch.json` 分别描述补丁、配方和启动配置。`--target` 只能选 `mindspeed` 或 `torchtitan_npu`，且该试验必须已有对应的就绪补丁。`--select` 目前只接受 `fastest-feasible`。

#### 评测域与缺失指标

`train-benchmark` 可重复指定 `--run-id`。`--domain` 取 `implementation`、`joint`、`model_adaptation` 或 `open_build`，默认 `joint`。未采集的硬件指标可能为 `null`，不能记成通过。

## 执行拦截与预训练复核

### V1.5 轨迹导出

安装兼容的 PyTorch 后可运行下列对照。`train-v15-profile` 会保存候选摘要，增加 `--export-trace` 时还会写出两份轨迹。若候选文件名为 `trace.json`，对照文件名为 `trace.baseline.json`。

```bash
python3 -B -m autotango train-v15-profile --framework mindspeed --task T01 --store runs/docs-training
python3 -B -m autotango train-v15-profile --framework torchtitan-npu --task fsdp2 --store runs/docs-training
```

#### 框架、题号与架构限制

此处 `mindspeed` 只能配 T01、T02、T03，`torchtitan-npu` 只能配 `fsdp2`。此命令的 `--arch` 使用 `Ascend910B2` 或 `Ascend950DT_9582`。通用搜索可加 `--enable-v15`，在 V1 领先候选上做附加验证。

### train-pretrain-rsi

```bash
python3 -B -m autotango train-pretrain-rsi --task T03 --task T06
python3 -B -m autotango train-pretrain-rsi --results agents/v44_pretrain_t01_t06/replay
python3 -B -m autotango train-upstream-rsi --help
```

#### 存档复核与重新搜索

`train-pretrain-rsi` 允许重复传不同题号。`--results` 指向包含题号子目录的已有结果根目录。若要从头搜索，改用 `--out-dir`，新结果进入该目录的 `results/` 子目录。目标题目录必须尚不存在，且需要对应上游适配器可用。

### 上游组件可用性检查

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

```bash
python3 -B -m autotango train-serving-rsi --task S06 --task S09 --generations 2 --width 3 --capacity-gib 64
python3 -B -m autotango train-rl-rsi --task R03 --task R04 --generations 2 --width 3 --capacity-gib 64
python3 -B -m autotango train-serving-rsi
python3 -B -m autotango train-rl-rsi
```

不指定题号时分别执行 S01–S13 和 R01–R05。本次默认资产的 `geomean_score` 为 1.5751，`geomean_speedup` 为 1.2862。`--generations` 和 `--width` 要求正整数，`--capacity-gib` 要求有限正数。`width` 限制每轮父代数，和 `frontier_size` 可以不同。

### 前沿为空时的基线回退

逐题先看 `frontier_size`。前沿为空时命令会回退到基线，再计算并输出字段。这时即使存在 `winner_plan`，也不能说搜索找到了改进。Serving 接着查 `min_ratio` 和 `violations`，RL 则对照 `weight_refit_ms`、`straggler_ms` 和 `peak_hbm_gib`。这两条命令和 `train-pretrain-rsi` 都不接受 `--store`。

### train-serving-rsi

查看 `tasks.S01.guardrails_passed` 和 `violations`。若综合分提高，仍要核对 `min_ratio` 对应的最弱对照项。汇总字段 `geomean_score` 取各题综合分的几何均值。

### train-rl-rsi

先查 `equivalence_passed` 和 `violations`，再用 `best_tok_s` 与 `baseline_tok_s` 复算 `speedup`。对照 `straggler_ms` 和 `weight_refit_ms` 可以区分采样拖尾与权重刷新开销。

## 影子评测与硬件证据

### 影子搜索与已有摘要

```bash
python3 -B -m autotango train-shadow-bench --summary --store runs/docs-training
python3 -B -m autotango train-calibrate --help
```

`train-shadow-bench` 默认执行训练阶段搜索，`--summary` 只读已有结果。`--receipt-id` 与 `--summary` 互斥，用于导入配对硬件记录。

### 校准回执与注册目录

`train-calibrate` 则要求 `--receipt-id` 并更新会话的校准信息。两者都依赖独立注册目录 `AUTOTANGO_RECEIPTS`，参数是标识，不接受一篇报告作为凭据。具体条件见 [4.4](../04-rsi-architecture/04-virtual-runtime-and-sim2real.md)。

## 自动化脚本的退出码

### 训练命令退出码速查

| 退出码 | 训练命令的含义 | 建议检查 |
|---|---|---|
| 0 | 命令已完成 | 仍需读取逐题标志、前沿大小和跳过状态 |
| 2 | 参数解析失败或 `INVALID_INPUT` | 先看子命令帮助，再核对框架与任务组合、目录和运行号 |
| 3 | 命令明确报告拒绝或验证未通过 | 查看 `issues`、基线与候选的 `passed` 或评分门禁 |
| 4 | `EVIDENCE_OR_CAPABILITY_UNAVAILABLE`，或单步仿真未得到通过或拒绝结论 | 查找存档、上游能力与目标补丁 |
| 5 | `INTERNAL_ERROR` | 保留原命令与输入，用对应 SDK 入口定位异常 |

#### 算子预检的返回规则

这张表适用于 `autotango/training/commands.py`。参数解析器可以直接向标准错误输出帮助。算子命令有自己的返回规则，例如 `precheck --file` 检查失败返回 1。
