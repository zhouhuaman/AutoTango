# AutoTango v4.2 · 昇腾训练 RSI

Python 3.9+，V1 和 Studio 使用标准库。V1.5 与完整测试需要 PyTorch，已在 2.5.1 验证。算子 SDK 的 `__version__` 与 v3 HTTP 响应继续使用 3.0.0。训练侧版本是 `TRAINING_VERSION`，独立的线协议见 [V4_ARCHITECTURE.md](V4_ARCHITECTURE.md)。

## 离线运行

在包含 `autotango/` 的父目录执行。使用新的 run ID 开始新实验。指定 `--store DIR` 可以隔离输出，所有命令须指向同一存储。默认存储为 `autotango/assets/training/`，Studio 读取该目录。打包的种子和实验可脱离框架仓库使用。

```sh
python3 -m autotango train-ingest --offline
python3 -m autotango train-query --profile ms_v3_moe --layer comm --signal incast --top-k 5
python3 -m autotango train-sim --profile ms_v3_moe --topology a5_1024 --backend python --seed 17
python3 -m autotango train-evolve --run-id ms17 --profile ms_v3_moe --topology a5_64 --seed 17 --generations 5 --proposals 16 --replays 8
python3 -m autotango train-evolve --run-id tt23 --profile tt_v4_graph --topology a5_16 --seed 23 --generations 5 --proposals 16 --replays 8
python3 -m autotango train-status --run-id ms17
python3 -m autotango train-export-patch --run-id ms17 --target mindspeed
python3 -m autotango train-export-patch --run-id tt23 --target torchtitan_npu
python3 -m autotango train-benchmark --list
python3 -m autotango train-benchmark --run-id ms17 --run-id tt23
python3 -m autotango studio --host 127.0.0.1 --port 18765
```

打开 [全栈训练视图](http://127.0.0.1:18765/v4) 或 [v3 算子视图](http://127.0.0.1:18765/v3)。只读 API 为 `GET /api/autotango/v4/training?run_id=ms17`。可用返回的 `snapshot_id` 固定子资源版本，如 `/timeline?snapshot_id=…&rank=0&limit=50`。翻页需保留筛选条件与版本。数据根中 `runs` 存不可变代际清单与最新指针，`objects` 存按规范 JSON 摘要查找的 gzip 对象，`exports` 提供可直接检查的 JSON 和 TOML。

## V1.5 虚拟拦截

```sh
python3 -m autotango train-v15-profile --framework mindspeed --task T03 --export-trace traces/t03.json
python3 -m autotango train-v15-profile --framework torchtitan-npu --task fsdp2 --export-trace traces/fsdp2.json
python3 -m autotango train-evolve --run-id ms-v15 --profile ms_v3_moe --topology a5_64 --enable-v15
python3 -m autotango train-shadow-bench --enable-v15
```

MindSpeed 支持 T01、T02 和 T03。一次调用输出两步基线和两步候选的 JSON 报告，示例生成的 `t03.json` 与 `t03.baseline.json` 可在 Chrome Trace 或 Perfetto 中打开。可选 `--arch Ascend950DT_9582`，默认为 `Ascend910B2`。

真实执行范围为单进程第 0 秩的 PyTorch 训练切片，包含 autograd、AdamW、分桶和预取钩子。MindSpeed 与 TorchTitan-NPU 的调度由本地适配器实现。设备计算只推导形状，通信和显存通过事件回放估计。CPU 上的 Tiny 模型另行检查数值。结果保持 V1.5，V2 仍需独立配对回执。

SDK 使用 `TrainingSession(store, enable_v15=True, v15_top_k=2)`。新运行根据门禁和瓶颈反馈选择下一代变异。已有不可变运行可附加验证结果，重新进化请指定新运行 ID。Studio 依据快照与候选读取摘要。运行沙箱会暂时替换进程全局的 PyTorch 接口，请在独立进程使用。

## AscendInfraBench 影子评测

```sh
python3 -m autotango train-ingest --offline
python3 -m autotango train-query --profile ms_v3_moe --term T03 --top-k 3
python3 -m autotango train-shadow-bench --stage training --seed 42
python3 -m autotango train-shadow-bench --summary
```

离线种子覆盖 24 题和 9 组公开基线。当前只执行 T01 至 T06，共 8 个工作负载。R、S 题支持查询与计分。每个训练子例保存基线和候选两套导出，路径见输出的 `export` 和 `baseline_export`。同一存储与种子会复用历史运行。要独立重算，请将以上命令指向同一个新 `--store` 目录。

V1 用 910B2 代理模型预测更新耗时，基线为物化注意力矩阵的 BF16 eager 实现。T03 用等长文档近似两种边界密度，T05 按混合层估算，T06 使用 MindSpeed 代理。启动开销、真实模型权重、数值和恢复连续性需要真机验证。`structural_patch.json` 列出跨层变换、原生配置、Python hook 和 HCCL Tuner 规则。应用前须由宿主提供模型配方、输入、边界掩码和对应运行栈。核对框架的生效日志与版本，跨框架等价字段需要目标框架适配。

V2 只接收独立执行器登记的只读回执。使用 `AUTOTANGO_RECEIPTS` 指定独立登记目录，在运行过影子评测的同一存储执行 `python3 -m autotango train-shadow-bench --receipt-id ID`。每侧文件为 `ID.json`，顶层字段为 `receipt` 与 `evidence`，类型见 `training/contracts.py` 和 `training/evidence.py`。候选通过 `baseline_id` 引用对照。两侧 evidence 含任务、子例、运行与试验 ID，各自 `bundle.json` 中的 `files["structural_patch.json"]` 写入 `structural_patch_digest`。还须提供三组交替配对的更新耗时、数值与状态探针、源码审查和运行时长。T01 至 T05 需三个组各自的端到端耗时组成的 `wall_ns` 数组，T06 需 `fresh_step_31` 恢复证据。摘要将 V1 预测、V2 本地校准和历史官方分数分开列出。该命令不会提交官网。

## 如何解读结果

- 两个内置配置是用于训练栈搜索的 DeepSeek 类 MoE 模板。每次回放固定全局有效工作，比较同一配置族内完整更新的 MFU、step 时间、峰值显存、流水空泡与暴露通信。网络、算力、容量和启动延迟均为建模输入。跨模型、跨卡数的原始耗时不能用于判定框架优劣。
- V0 检查配置，V1 预测同一时间轴上的计算和通信。只有通过独立登记和门禁的硬件回执才有 V2/V3 资格。虚拟草案最高 L1。导出包可检查 FSIR、补丁、启动参数、配方差分、HCCL tuner、谱系、Pareto 前沿及知识后验。受管环境需提供对应框架版本、数据、模型和启动器。TorchTitan-NPU 的实际入口是 Python recipe，TOML 保存可逆差分与启动信息。运行前核对目标版本、原值、注册的 hook 和生效日志。
- 有本地源码时使用 `train-ingest --refs refs_v4` 静态解析三个仓库。无需安装或导入上游框架。缺少工具时 `--backend auto` 记录降级，`--backend hccl-vm` 严格拒绝缺失的能力。内置 YAML 采用 AutoTango 格式，真实 CLI 需要与部署匹配的厂商模板。CLI 验证的通信片段仍为 V1。
- `train-benchmark` 使用本地 AscendInfraBench 对齐任务。虚拟路径提供预测比和配置审计。数值、恢复连续性、成对实测与源码审查均通过才计入真机通过数。可通过 `BenchmarkSuite.register` 挂接 verl、vLLM-Ascend 或 SGLang，适配器实现 `normalize/expand/metrics`，推理 TTFT、TPOT 等指标独立计分。
- 训练命令成功返回 0，参数错误返回 2，门禁拒绝返回 3，证据或能力缺失返回 4，内部错误返回 5。用 `python3 -B -m unittest discover -s autotango/tests -t . -v` 执行回归。

### 应用配方

`patch.json` 保留归一化语义与原值，`launch.json` 和 `recipe.toml` 给出启动器字段。MindSpeed 的 AdamW 在 Megatron 参数中对应 `--optimizer adam`。启用孵化版 HCCL Tuner 须设置 `HCCL_ALG_TUNER_PLUGIN` 指向部署方的插件并从导出目录解析配置，检查命中日志。TorchTitan-NPU 需要在 Python 配方返回后应用覆盖，再进入训练。默认 DeepSeek-V4 上游配方是 8 卡、43 层、16 专家、块 FP8 的延期样例。覆盖会修改并行度、批量和图设置，模型和量化配置仍由原配方负责。真实训练需重新核验模型规格、精度、数据与基线。

```python
from pathlib import Path
from autotango.training.contracts import FSIR, Patch, decode, loads
from autotango.training.launch import overlay_graph_trainer

def configure(config, directory, installed_revision):
    root = Path(directory)
    f = decode(FSIR, loads((root / "fsir.json").read_bytes()))
    patch = decode(Patch, loads((root / "patch.json").read_bytes()))
    return overlay_graph_trainer(config, f, patch, revision=installed_revision)
```

### 接入受管 HCCL-VM

在 PATH 提供 `hccl-vm`。本地执行从 `AUTOTANGO_HCCL_ROOT`（缺省为工具目录）查找与 `hccl_vm_plan.json` 一致的样例二进制与厂商 YAML。由部署方在该目录登记 `autotango_vm.json`，以模板 ID 为键，值包含 `yaml_sha256`、`binary_sha256` 和 `topology_digest` 三个字段。前两项是实际文件的 SHA-256，末项用 `training.contracts.digest` 对解析后的拓扑计算。仅在核对实际场景后登记。缺失、文件被替换或拓扑摘要失配时禁止本地执行。启动时在隔离工作目录创建 topo.yaml 和 tuner 文件。

也可在 PATH 提供 `hccl-vm-remote --stdin`，通过标准输入接收含 schema、plan、topology、tuner 的 JSON 请求，输出受管运行器的 Checker 与自检记录。远端的模板校验和认证由部署方负责。只有覆盖到的通信样例具备对应证据，样例通过不能证明整次训练数值正确。严格模式在缺少能力时返回退出码 4。


## 导入硬件回执

受信执行器把只读 `<receipt_id>.json` 放在独立的 `AUTOTANGO_RECEIPTS` 目录。通过 `train-calibrate --receipt-id ID` 导入候选和关联基线。目录的所有权和写权限由部署方保证，摘要用于检查完整性。禁止把未核实的用户提交挂载为生产登记目录。

文件含 `receipt` 和 `evidence` 两个对象。前者遵循白皮书 §3，`evidence_digest` 为后者的规范摘要。后者含 run_id、trial_id、physical_planes、pair_order、groups、source_review、elapsed_s、probes。三组交替 AB/BA，每组至少 5 步预热和 30 步稳态，groups 按组记录 step_ns，顺序与 samples 一致。probes 对照 loss、gradient_norm、update_norm 序列、checkpoint、optimizer、rng_state 摘要、document_leaks 与 step_tokens。测试中的临时回执仅验证协议，不能作为设备成绩。

---

# AutoTango v2.1 (`autotango/`)

**Next-Generation Language-Agnostic Ascend NPU Operator Generation, Full-Ecosystem Knowledge & Autonomous Recursive Self-Improvement (RSI) Foundation**

> **Core Ontological Principle**: *A surface DSL (`TileLang`, `Triton-Ascend`, or `AscendNPU-IR` / BiShengIR) is merely a syntactic projection; hardware physical invariants, formal `Tango-KIR` knowledge atoms (225+ atoms across 16 Ascend ecosystem libraries), and evolvable `Tango-EGIR` schedule trees are the transferable ontological intelligence.*

`AutoTango v2.1` unifies **60-operator (1,200-case) Ascend 950DT battle assets**, **`CANNbot-knowledge` + 16 Ascend open-source operator libraries (`225+` `Tango-KIR` atoms)**, **dual-loop verification** (pre-board static compile + IEEE FP16/BF16 S3 simulator + calibrated `AscendAnalyticalCostModel`, paired with raw on-board `msprof` 8-CSV / `kernel_details.csv` parsing), **autonomous Short-Term -> Long-Term -> `Tango-KIR` knowledge crystallization**, and a **`<=1200B` live `worker_supervisor` closed-loop bridge** in 100% pure Python 3.9+ standard library (zero external dependencies).

---

## Quick Start (Zero External Dependencies)

```bash
# 1. Mine 60-operator RSI battle assets & compile 225+ Tango-KIR ecosystem atoms
python3 -m autotango mine
python3 -m autotango ingest-cannbot --limit 110
python3 -m autotango ingest-ecosystem

# 2. Live Worker Supervisor Closed-Loop Bridge (<=1200B ultra-low-token hint & RESULT.md feedback)
python3 -m autotango worker-hint --op LactTttChunk --backend tilelang
python3 -m autotango worker-hint --op SwiGlu --backend tilelang
python3 -m autotango worker-hint --op MoeReRouting --backend tilelang
python3 -m autotango worker-feedback --op RmsNorm --result-file ops/RmsNorm/RESULT.md --backend tilelang

# 3. Query unified Tango-KIR atoms (CANNbot + 16 Ecosystem Libs + KKB + RSI crystals)
python3 -m autotango query-kir --op FlashAttentionScoreGradEnhance --top-k 6

# 4. Pre-Board Inner-Loop Verification (Static UB/L1/6KB-Stack + 20x Dirty S3 Sim + CostModel)
python3 -m autotango precheck --op MhcPostGrad --backend ascend_npu_ir --arch 950DT

# 5. Autonomous Multi-Round RSI Session (STM -> LTM -> Tango-KIR Knowledge Crystallization)
python3 -m autotango run-rsi --op MoeReRouting --backend tilelang --rounds 3
python3 -m autotango run-rsi --op MhcPostGrad --backend ascend_npu_ir --rounds 3

# 6. Parse raw on-board `msprof op` 8-CSV directory or `kernel_details.csv` -> KIR prescriptions
python3 -m autotango parse-msprof --input <path_to_msprof_dir_or_csv> --op MoeReRouting

# 7. Foundation Overview & Full Unit Test Suite (incl. Standalone & Zero-PII/Secret Audit)
python3 -m autotango stats
python3 -B -m unittest discover -s autotango/tests -t . -v
```

---

## Ascend Open-Source Ecosystem Coverage Matrix (`225+` `Tango-KIR` Atoms)

| Provenance Family | Upstream Ecosystem Sources Covered | Core Extracted Mechanisms & Guards |
|---|---|---|
| `deepinfer_tilelang` (18) | **DeepInfer** (34 prod 950 TileLang ops) | `T.Persistent(num_stages=4)` + `annotate_buffer_versions`, `S.vexpdif`, sticky-bit FP4/FP8/INT8 quant, single-launch `RMSNorm+RoPE+quant+KV_cache`, lane-count dispatch |
| `deepseek_tilekernels` (6) | **deepseek-ai/TileKernels** (`_asc.py`) | `StridedTensor` packed BF16 RoPE, `group_size=num_hidden_tiles` row-major locality, `vcvt/UNPK/PK4`, fused SwiGLU+quant, small-k register tree |
| `tilelang_950_native` (7) | **tile-ai/tilelang** (`examples/ascend`), **QwenLM/FlashQLA**, **tilelang-ascend** | **`KIR-GUARD-TL-DIALECT`** (forbid 910 `T.alloc_ub` on 950), KDA/Mamba Chunk-Scan -> Cube GEMM, `vdiv(precision='ftz_true')` (2.6-3.4x), output `NORMAL_FV`, `PK4_B32` int8 store, FP16 `>65504` split guard |
| `deepgemm_flashmla_deepep` (26) | **DeepGEMM-Ascend**, **FlashMLA**, **DeepEP-Ascend**, **DeepSelect** | All 26 950DT hardware mechanisms: `1C2V` (`MMA_M=32` L0C fractal), `MX` `UE8M0` MTE1 side-channel `asc_mmad_mx`, `FixPipe` 14-mode `128B/cycle` fusion, `DeepSelect` squeeze TopK, `gather2`, UB bank padding, `Jetty` |
| `cann_samples_950_stories` (13) | **cann-samples** (`2_Performance/*_story`) | `matmul_story`, `grouped_matmul_story`, `rms_norm_quant_story`, `softmax_regbase_story`, `simt_scatter_story`, `kimi_delta_attn_lite_story`, `moe_init_routing_story`, `simd_vf_story` |
| `cann_ops_transformer_nn_math_cv` (8) | **ops-transformer**, **ops-nn**, **ops-math**, **ops-cv**, **op-plugin** | Official `arch35` `experimental/mhc` D-tiled guard, `moe/gmm`, `attention`, `math/gcd` (`MemLevel::LEVEL_2`), `image/objdetect`, forbid `aclnn` fallback |
| `cannbot_dsl` (6) | **CANNBot-DSL** (`0.8.x`) | Cross-core `RingBuffer` FIFO empty-half deadlock guard, `flag_id<=15` 4-bit wrap guard, `L0C->UB` split-M direct pipe, 4-stage `PipelineMetadataRing` lag-tap, 7 tail paradigms |
| `pypto_catlass` (4) | **PyPTO**, **CATLASS** | Declarative tile lifetime overlay, Cube-Vector credit deadlock audit, `ub_stats_packing` 32B burst, IEEE BF16 RNE downcast |
| `triton_flaggems_vllm_mindspeed_atb` (4) | **Triton-Ascend**, **FlagGems**, **vLLM-Ascend**, **SGLang-NPU**, **MindSpeed**, **ATB** | `Triton->TL` DMA-floor decision gate, width-adaptive 1-pass vs 2-pass reduction, destination-order MoE permute, atomic schedule reuse boundary |
| `cannbot_knowledge` & `cannbot_skill` (110) | **CANNbot-knowledge** (`P1..P160`, FA Phase 4 `§5.2/§5.4`) & **Claude Skills** | 98 structured runbooks/optimizations + 12 specialized Ascend profiling, roofline & tiling skills |
| `autotriton_v6_kkb` & `rsi_crystallized` (24+) | **AutoTriton v6 / 60-Op Battle Priors** & **Autonomous RSI Crystals** | 14 ExperienceGenes (`G01..G14`) + 6 GuardGenes (`AP01..AP06`) + live self-crystallized `KIR-RSI-*` / `KIR-RSI-WKR-*` atoms |

---

## Directory Layout (`v2.1`)

```text
autotango/
├── __init__.py                  # v2.1 SDK exports, write isolation guard & Zero-PII sanitizer
├── __main__.py                  # `python3 -m autotango` entrypoint
├── cli.py                       # 14 CLI subcommands (`ingest-ecosystem`, `worker-hint`, `worker-feedback`, ...)
├── worker_bridge.py             # Live `<=1200B` worker hint & read-only `RESULT.md` RSI feedback bridge
├── assets/                      # Sanitized, standalone-ready RSI & Full-Ecosystem KIR assets
│   ├── rsi_60ops_assets.json    # 60-op (1,200-case) causal bottleneck & dead-end database
│   ├── gene_bank.json           # 20 cross-DSL seed genes with Bayesian posteriors
│   ├── kir_cannbot_corpus.json  # 110 compiled CANNbot & Ascend Skill Tango-KIR atoms
│   ├── kir_ecosystem_corpus.json# 92 compiled Full-Ecosystem (16 libraries) Tango-KIR atoms
│   ├── kir_knowledge_base.json  # Unified 225+ Tango-KIR DB (KKB + CANNbot + Ecosystem + `KIR-RSI-*`)
│   ├── long_term_memory.json    # Generalized cross-op ProvenTrajectories & LearnedAntiPatterns
│   ├── meta_evolution_policy.json # Second-order MetaEvolutionAOS operator credit weights
│   └── episodic_ledger.jsonl    # Append-only evolutionary lineage & dead-end hash ledger
├── kb/                          # Pillar 1: Hardware, Genes, Tango-KIR, CANNbot & Ecosystem Ingestors, 3 Adapters
├── evolution/                   # Pillar 2: CanonicalScheduleIR, Tango-EGIR, MetaEvolutionAOS & Co-Evolution
├── verification/                # Pillar 3: Contract S0->S3, PreBoard Compile/Sim, CostModel & msprof Parser
├── memory/                      # Pillar 4: Working, Episodic, Semantic & Autonomous STM->LTM->KIR Session
└── tests/
    └── test_autotango.py        # 25+ end-to-end unit tests incl. standalone & Zero-PII/Secret audit
```
