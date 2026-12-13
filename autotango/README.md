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
python3 -m unittest discover -s autotango/tests -v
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
