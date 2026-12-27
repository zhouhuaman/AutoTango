# 03 · AutoTango 完整使用手册与工程实践指南

本文档提供从**零依赖离线安装**到**本地无卡运行真实 `MindSpeed-LLM` / `TorchTitan-NPU` Profiling 驱动 RSI 调优**，再到**导出真机补丁包在 8 卡昇腾 910B/950DT 集群落地与回填 LUT 校准**的端到端操作指南。

---

## 一、环境准备与三种运行模式选择

```mermaid
flowchart TD
    START["克隆 AutoTango 仓库"] --> Q1{"你的使用场景?"}

    Q1 -->|"场景 A: 知识检索 / V1 仿真 /\n24 题影子榜 / Studio / v3 算子"| MODE_A["模式 A · 纯标准库模式\nPython >= 3.9\n零外部第三方依赖!"]

    Q1 -->|"场景 B: V1.5 算子拦截 Profiling /\nChrome Trace / Tiny 数值门禁"| MODE_B["模式 B · PyTorch 虚拟拦截模式\nPython >= 3.9 + PyTorch >= 2.5\npip install '.[v15]' (仅需 CPU 版 PyTorch)"]

    Q1 -->|"场景 C: 直连真实上游 MindSpeed-LLM\n与 TorchTitan-NPU 跑 36 层 4B RSI"| MODE_C["模式 C · 真实上游框架 RSI 模式\n隔离 Python 3.12 venv + PyTorch 2.16\n+ transformers + spmd_types + torch_remat\nPYTHONPATH 挂载 4 个上游只读参考仓"]

    MODE_A & MODE_B & MODE_C -->|"导出 framework_patch.zip"| HW["真机部署 · 昇腾 910B / 950DT\ntorchrun + msprof + V2 回执校准"]
```

### 1.1 模式 A：纯 Python 标准库（5 秒开箱即用）

```bash
git clone https://gitcode.com/zhou_huaman/AutoTango.git
cd AutoTango
python3 -B -m unittest discover -s autotango/tests -t .
```

### 1.2 模式 B：启用 V1.5 算子拦截与虚拟 Profiling

```bash
# 安装可选 CPU 版 PyTorch 依赖（无需任何 NPU 或 GPU）
pip install ".[v15]"

# 运行 MindSpeed T03 (Packed-DP2) 基线 vs 候选全真拦截对照并导出 Chrome Trace
python3 -B -m autotango train-v15-profile \
  --framework mindspeed --task T03 \
  --export-trace traces/T03.json
```

### 1.3 模式 C：搭建隔离环境直连真实 `MindSpeed-LLM` 与 `TorchTitan-NPU`

为了不污染宿主环境并保持仓库零上游代码拷贝，建议在仓库外的参考目录克隆上游仓并使用独立 Python 3.12 虚拟环境：

```bash
# 1. 浅克隆上游框架仓库（置于独立目录，切勿提交到 AutoTango 代码仓）
mkdir -p refs_v4
git clone --depth 1 https://gitcode.com/Ascend/MindSpeed.git refs_v4/MindSpeed
git clone --depth 1 https://gitcode.com/Ascend/MindSpeed-LLM.git refs_v4/MindSpeed-LLM
git clone --depth 1 https://github.com/pytorch/torchtitan.git refs_v4/torchtitan
git clone --depth 1 https://gitcode.com/cann/torchtitan-npu.git refs_v4/torchtitan-npu

# 2. 创建隔离 Python 3.12 虚拟环境并安装最小依赖
python3.12 -m venv refs_v4/.venv_real_rsi
refs_v4/.venv_real_rsi/bin/pip install --upgrade pip
refs_v4/.venv_real_rsi/bin/pip install torch transformers safetensors einops pyyaml tomli-w numpy spmd_types torch_remat

# 3. 挂载上游路径并在无卡环境下启动真实 Qwen3-4B 3 代 RSI 调优！
export PYTHONPATH=".:refs_v4/MindSpeed:refs_v4/MindSpeed-LLM:refs_v4/torchtitan:refs_v4/torchtitan-npu"
refs_v4/.venv_real_rsi/bin/python -B -m autotango train-upstream-rsi \
  --framework both --generations 3 --out-dir ./rsi_runs/upstream_qwen3
```

---

## 二、全栈 CLI 命令速查手册

AutoTango 统一通过 `python3 -m autotango <subcommand>` 调用，涵盖 **v4.x 全栈训练 RSI** 与 **v3.0 单算子 RSI** 两大命令族：

### 2.1 全栈大模型训练 RSI 命令族（v4.0 → v4.3）

| 命令 | 核心功能 | 典型用法 |
|---|---|---|
| `train-ingest` | 构建/刷新全栈训练知识索引（昇腾 + GPU 6 生态 + 24 题） | `python3 -m autotango train-ingest --offline` |
| `train-query` | 使用 `TrainingHGR` 检索知识原子与昇腾反模式教训 | `python3 -m autotango train-query --query "T03 packed thd overlap" --top-k 5` |
| `train-sim` | 对指定 FSIR / 预设任务执行 V1 毫秒级解析仿真 | `python3 -m autotango train-sim --framework mindspeed --preset ms_v3_moe` |
| `train-evolve` | 启动 `EvoTrain` 帕累托多代进化（支持 `--enable-v15`） | `python3 -m autotango train-evolve --framework mindspeed --generations 3 --store ./my_store` |
| `train-status` | 查看指定存储中最近一次进化提交代数与最优预测 | `python3 -m autotango train-status --store ./my_store` |
| `train-export-patch` | 导出经回读校验的框架补丁、配方与 HCCL Tuner JSON | `python3 -m autotango train-export-patch --run-id <id> --out-dir ./exports` |
| `train-shadow-bench` | 运行 `AscendInfraBench` 24 题影子评测（严格分离 V1/V2） | `python3 -m autotango train-shadow-bench --stage training --seed 42 --enable-v15` |
| `train-v15-profile` | 无卡运行 V1.5 拦截 Profiling 对照并导出 Chrome Trace | `python3 -m autotango train-v15-profile --framework torchtitan-npu --task fsdp2 --export-trace traces/fsdp2.json` |
| `train-upstream-rsi` | 在真实上游 `MindSpeed-LLM` / `TorchTitan-NPU` 模型上运行多代 Profiling 驱动 RSI | `python3 -m autotango train-upstream-rsi --framework both --generations 3 --out-dir ./out` |
| `train-calibrate` | 导入外部只读配对真机回执，校验并执行 V1/V1.5 校准 | `AUTOTANGO_RECEIPTS=/readonly/dir python3 -m autotango train-calibrate --receipt-id <id>` |
| `train-benchmark` | 独立输出虚拟预测与真机实测分轨评分对比 | `python3 -m autotango train-benchmark --summary` |
| `studio` | 启动 `AutoTango Studio v4` 本地 Web 驾驶舱或导出 JSON 快照 | `python3 -m autotango studio --host 127.0.0.1 --port 8765` |

### 2.2 单算子 RSI 与 Swarm 协作命令族（v3.0 兼容）

| 命令 | 核心功能 | 典型用法 |
|---|---|---|
| `stats` | 查看硬件画像、三后端（TileLang/Triton/AscendNPU-IR）与 KIR 统计 | `python3 -m autotango stats` |
| `query-kir` | 按算子名/瓶颈/芯片架构检索 `Tango-KIR` 原子 | `python3 -m autotango query-kir --op MoeReRouting --arch 950DT` |
| `precheck` | 上板前静态编译/UB 248KB 门禁 + 低精度仿真 + CostModel 预检 | `python3 -m autotango precheck --op MoeReRouting --backend tilelang --arch 950DT` |
| `run-rsi` | 运行单算子自主多轮 RSI 会话（STM → LTM → KIR 结晶） | `python3 -m autotango run-rsi --op MoeReRouting --backend tilelang --rounds 3` |
| `parse-msprof` | 解析真机 `msprof` 8-CSV 目录或 `kernel_details.csv` 生成处方 | `python3 -m autotango parse-msprof --input ./OPPROF_dir --op MoeReRouting` |
| `fresh-review` | 无历史上下文 Hidden 红旗预审 | `python3 -m autotango fresh-review --file candidate.py` |
| `lessons` / `friction` | 查看 `LL-XXX` 7 槽位教训库与摩擦护栏账本 | `python3 -m autotango lessons --archetype attention` |

---

## 三、端到端实战流程详解

### 3.1 实战一：在本地无卡跑通真实上游框架 Profiling 驱动 RSI

```mermaid
flowchart LR
    S1["1. 启动 train-upstream-rsi\n(--framework both --generations 3)"] --> S2["2. Gen 0 真实基线拦截\n2L Qwen3-4B (590.8M) 前反向\n输出基线热点/暴露通信/峰值"]
    S2 --> S3["3. Gen 1..3 知识召回+多候选进化\nTrainingHGR 检索 -> 挂载真实框架补丁\n重跑 V1.5 Profiling + Tiny FP64 门禁"]
    S3 --> S4["4. 帕累托选优 + 36L (4.02B) 全深度冒烟\n验证完整模型零 OOM 与全深度加速"]
    S4 --> S5["5. 输出完整产物目录\nsummary.json · generations.json\nChrome Trace JSON · framework_patch.zip"]
```

执行后，输出目录（如 `out_dir/mindspeed-llm/` 和 `out_dir/torchtitan-npu/`）会生成以下核心产物：
- `summary.json` & `generations.json`：每一代每个候选的框架补丁、检索命中的知识原子、热点 Top-10、暴露通信时长、分配/预留显存峰值、Tiny 数值门禁结果及拒绝原因；
- `traces/baseline_trace.json`、`traces/best_trace.json`、`traces/full_depth_36_trace.json`：标准 Chrome Trace JSON；
- `mindspeed_patches.json` / `torchtitan_npu_overrides.json`、`hccl_tuner_config.json`、`deployment.json`：结构化配置与部署清单；
- `framework_patch.zip`：**不依赖任何虚拟层**的独立真机部署补丁包。

### 3.2 实战二：使用 Perfetto / Chrome Trace 解读 V1.5 虚拟 Profiling

将导出的 `*.trace.json` 拖入 [Perfetto UI](https://ui.perfetto.dev/) 或 Chrome `chrome://tracing` 后，重点核查 4 条泳道：

```mermaid
flowchart TB
    OPEN["打开 baseline_trace.json 与 best_trace.json"]
    L1["1. Host Dispatch 泳道\n查看真实 Python/PyTorch 派发开销 (true_host_us)\n核查是否存在 Host-Bound 气泡"]
    L2["2. Compute Stream 泳道\n对比 aten.mul/add/div 零散小算子链\n是否成功收缩为 npu_rms_norm / npu_rotary_mul /\nnpu_swiglu / npu_fusion_attention 融合块"]
    L3["3. Comm Stream 泳道\n观察 reduce_scatter_tensor / all_gather_into_tensor\n与 Backward/Optimizer 计算块的重叠区间\n检查 exposed_comm_ms 是否显著下降"]
    L4["4. Sync & Diagnostic 标记\n确认零 implicit_sync (.item/.cpu)\n确认零 silent_eager_fallback 告警"]

    OPEN --> L1 & L2 & L3 & L4
```

### 3.3 实战三：使用 AutoTango Studio v4 驾驶舱

```bash
# 启动本地常驻服务（纯本地零外网 CDN）
python3 -m autotango studio --host 127.0.0.1 --port 8765
```

- 浏览器访问 `http://127.0.0.1:8765/v4` 进入 **AutoTango v4 全栈训练驾驶舱**（访问 `/` 仍保留 v3 3D 算子星图工作台）；
- 程序化拉取 JSON 遥测：
  - `GET http://127.0.0.1:8765/api/autotango/v3`（v3 单算子与 Swarm 遥测）；
  - `GET http://127.0.0.1:8765/api/autotango/v4/training`（v4 全栈 FSIR、GPU 生态知识库、AscendInfraBench 24 题双轨榜、V1.5 拦截摘要与 `upstream_rsi` 上游进化轨迹）。

### 3.4 实战四：将优胜补丁部署到真实昇腾 910B / 950DT 8 卡集群并回填 V2 校准

```mermaid
sequenceDiagram
    autonumber
    participant DEV as 工程师 / 自动化调度器
    participant NPU as 真实昇腾 910B / 950DT 8 卡集群
    participant PROF as msprof / Ascend Profiler
    participant REC as AUTOTANGO_RECEIPTS (外部只读目录)
    participant AT as AutoTango 校准与 LUT 引擎

    DEV->>NPU: 上传并解压 framework_patch.zip 至目标训练环境
    DEV->>NPU: 运行基线冒烟:\ntorchrun --standalone --nproc-per-node=8 -m autotango.training.upstream_launch --bundle . --baseline
    DEV->>NPU: 运行候选补丁:\ntorchrun --standalone --nproc-per-node=8 -m autotango.training.upstream_launch --bundle .
    NPU->>PROF: 按 AB/BA/AB 三组配对 (>=35 步去前 5 步) 采集真实单步、算子与 HCCL 耗时
    PROF->>REC: 可信执行器写入只读 baseline_receipt.json + candidate_receipt.json\n(含 structural_patch_digest + op_measurements + 数值探针)
    DEV->>AT: 执行 AUTOTANGO_RECEIPTS=/path/to/dir python3 -m autotango train-shadow-bench --receipt-id <id>
    AT->>AT: 验签摘要/配对/数值门槛 -> 写入 V2 真机轨 & 回填校准 HardwareOpLUT!
```

> **重要提醒**：`upstream_launch.py` 内置命令用于合成输入快速冒烟与补丁挂载验证；生产级验收请在同一真实数据集、真实权重、相同混合精度与有效 token 数下对比当前生产 DDP/FSDP2 训练脚本，并用 `msprof` 采集稳态吞吐、HBM 峰值与收敛曲线。

---

## 四、常见问题排障 FAQ

```mermaid
flowchart TD
    E1{"遇到什么问题?"}
    E1 -->|"系统 Python 3.9 运行\ntrain-upstream-rsi 提示 skipped"| F1["原因: 未挂载上游仓库或缺少 PyTorch 2.16/transformers\n解决: 使用隔离 Python 3.12 venv 并导出 PYTHONPATH\n指向 MindSpeed / MindSpeed-LLM / torchtitan / torchtitan-npu"]
    E1 -->|"重复运行 train-shadow-bench\n复用旧缓存未重算"| F2["原因: 默认 --store 会复用同种子已完成实验\n解决: 显式传入新的 --store $(mktemp -d) 目录"]
    E1 -->|"导入 V2 回执时报错拒绝"| F3["检查 4 项硬门槛:\n1) AUTOTANGO_RECEIPTS 环境变量已指向只读外部目录\n2) candidate.baseline_id 正确指向配对基线\n3) structural_patch_digest 与 bundle.json 逐字节一致\n4) 3 组 AB/BA/AB 比值均 >1 且中位数 >=1.02"]
    E1 -->|"单测在 macOS 上打印 Gloo\nhostname 警告"| F4["属 PyTorch Gloo 在 macOS 本地回环的正常提示\n不影响 2 进程分布式数值校验与测试通过\n如需静默可设置 GLOO_SOCKET_IFNAME=lo0"]
    E1 -->|"V1.5 报 silent_eager_fallback\n或 implicit_sync 否决"| F5["说明候选框架补丁存在真实缺陷:\n1) 检查是否误传非 BF16/FP16 或非法 layout 给融合核\n2) 检查训练热路径是否出现 .item()/.cpu()/synchronize()"]
```
