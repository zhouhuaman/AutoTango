# AutoTango v3.0 Unified Platform Architecture Specification

## 1. Architectural Evolution: `AutoTriton_v6` -> `AutoTango v1.0` -> `v2.1` -> `v3.0 Unified`

- **`v1.0`**: Separated hardware scheduling invariants (`CanonicalScheduleIR` and 20 battle-tested RSI genes) from surface DSL projections (`TileLang`, `Triton-Ascend`, `AscendNPU-IR` / BiShengIR), mining 60 operators (1,200 benchmark cases).
- **`v2.0`**: Introduced formal 5-tuple `Tango-KIR` (`KnowledgeAtomIR`), hierarchical evolvable `Tango-EGIR` (`RSIGenome` + `MetaEvolutionAOS`), dual-loop verification (`PreBoardCompileVerifier` + `PreBoardAccuracyVerifier` + calibrated `AscendAnalyticalCostModel` + raw 8-CSV/47-col `MsprofReportParser`), and autonomous `ShortTermMemory -> LongTermMemory -> KnowledgeConsolidator` crystallization.
- **`v2.1`**: Expanded `Tango-KIR` across the **entire 16-library Ascend open-source operator ecosystem (`350+` atoms)** via `AscendEcosystemIngestor` and added **`WorkerSupervisorBridge` (`worker_bridge.py`)** providing `<= 1200B` (~250-token) zero-bloat prescription injection and automatic `RESULT.md` self-crystallizing feedback for live multi-worker scheduling.
- **`v3.0` (Unified 3-Layer Platform)**: Unifies single-operator RSI Harness (`core`), heterogeneous multi-agent collaboration (`swarm`), and zero-secret visual telemetry (`studio`) into ONE repository while absorbing industrial multi-agent engineering disciplines:
  - **Layer 1 · Core RSI Harness (`kb/`, `evolution/`, `verification/`, `memory/`, `worker_bridge.py`)**: adds 5-level `L0-L4` Knowledge Maturity Ladder, 7-slot `LL-XXX` failure-oriented `LessonsLedger`, and Eval Axioms `E2` (non-commensurable multi-dim veto), `E4` (platform failure metabolism into probes), and `E5` (anti-pollution gate blocking unverified `KEEP` claims).
  - **Layer 2 · Multi-Agent Swarm (`autotango/swarm/`)**: adds declarative `SOP_LANES`, `Code-as-Harness` `FrictionLedger` (`>=2` recurring frictions auto-promote to harness guardrails), `StructuredHandoffPackage`, stateless `FreshContextReviewer` (Hidden Red-Flag Finding Generator, never an approver), reusable bundle AST `verify_bundle_imports`, and `QuotaAwareSwarmRouter` (`3x Fast Fleet + 1x Specialist` with `82%/92%` quota guardrails).
  - **Layer 3 · Unified Studio (`autotango/studio/`)**: adds `autotango studio` CLI & `/api/autotango/v3` unified telemetry endpoint bridging seamlessly to TriBody-Ascend or running standalone with zero third-party dependencies.

---

## 2. Full-Ecosystem & Live Worker Closed-Loop Dataflow (`v2.1`)

```mermaid
flowchart TD
    subgraph ECO["Pillar 1: 16-Library Ascend Ecosystem -> Tango-KIR (225+ Atoms)"]
        S1["DeepInfer (34 Ops) & TileKernels & tilelang 950 / FlashQLA"]
        S2["DeepGEMM / FlashMLA / DeepEP / DeepSelect (26 950DT HW Rules)"]
        S3["CANN ops-{transformer,nn,math,cv} & 13 Official 950 Stories"]
        S4["CANNBot-DSL, PyPTO, CATLASS, FlagGems, vLLM, MindSpeed, ATB"]
        S5["CANNbot-Knowledge (P1..P160, FA §5.2/§5.4) & Claude Skills"]
        KIR["Unified KIRKnowledgeBase (kir_knowledge_base.json)"]
        S1 & S2 & S3 & S4 & S5 --> KIR
    end

    subgraph BRIDGE["Live Worker Supervisor Bridge (worker_bridge.py)"]
        WH["worker-hint (<= 1200 Bytes / 4-Line High-Density Prescription)"]
        WKR["Live Worker Execution (S0 -> S3 Gates & Same-Window ABBA)"]
        WF["worker-feedback (Read-Only RESULT.md Sanitized Parser)"]
        WH --> WKR --> WF
    end

    subgraph CORE["Dual-Loop Verification & Tango-EGIR Evolution"]
        EGIR["RSIGenome Tree + MetaEvolutionAOS"]
        PRE["PreBoard Compile/UB/6KB-Stack + IEEE Low-P S3 + Analytical CostModel"]
        MSP["MsprofReportParser (8-CSV msprof op & 47-col kernel_details.csv)"]
        EGIR --> PRE
        MSP --> EGIR
    end

    subgraph MEM["Autonomous Memory Consolidation"]
        STM["ShortTermMemory (SessionTabooSet + <=4KB Prompt)"]
        LTM["LongTermMemory (long_term_memory.json + episodic_ledger.jsonl)"]
        CON["KnowledgeConsolidator (Beta Update + KIR-RSI-* / KIR-RSI-WKR-* Crystal)"]
        STM --> LTM --> CON
    end

    KIR --> WH
    KIR --> EGIR
    PRE --> STM
    WF --> LTM
    CON -->|"Grow Knowledge Base"| KIR
```

---

## 3. Core `v2.1` Subsystems

### 3.1 Full-Ecosystem Knowledge Compiler (`autotango/kb/ecosystem_ingestor.py`)
`AscendEcosystemIngestor` distills structural schedule algebra, hardware constraints, L2/UB/FixPipe rules, and anti-pattern guards (without copying upstream business code) across nine ecosystem provenance families:
1. **`deepinfer_tilelang`**: 4-stage `T.Persistent` + `T.annotate_buffer_versions`, `S.vexpdif`, sticky-bit register quantization, lane-domain dispatch, and fused `RMSNorm+RoPE+quant+KV_cache`.
2. **`deepseek_tilekernels`**: `StridedTensor` packed BF16 RoPE, `group_size=num_hidden_tiles` row-major DMA locality, `vcvt/UNPK/PK4`, fused SwiGLU+quant, and small-k register selection trees.
3. **`tilelang_950_native`**: **`KIR-GUARD-TL-DIALECT`** (forbidding A2/A3 `T.alloc_ub` on 950), KDA/Mamba Chunk-Scan -> intra-chunk Cube GEMM (`LactTttChunk`/`Kimi`/`SelectiveScan`), `T.simd.vdiv(precision='ftz_true')` (`2.6-3.4x` over default 20-instruction `0ULP` wrapper), output `l2_cache_ctrl='NORMAL_FV'`, `PK4_B32` int8 store, and FP16 `>65504` `(hi, lo)` split dynamic exponent guard.
4. **`deepgemm_flashmla_deepep`**: All 26 Ascend 950DT hardware optimizations (`1C2V` `MMA_M=32` L0C fractal height alignment, `MX` `UE8M0` MTE1 side-channel `asc_mmad_mx`, `FixPipe` 14-mode `128B/cycle` exit fusion + `nz2nd` + dual-subblock UB, `DeepSelect` squeeze TopK, `gather2`, UB 1-row bank padding, `Jetty`, ICache loop compactness).
5. **`cann_samples_950_stories` & `cann_ops_transformer_nn_math_cv`**: 13 official 950 performance stories and `arch35` operator reference topologies (`experimental/mhc`, `moe/gmm`, `attention`, `math/gcd`, `cv`).
6. **`cannbot_dsl`, `pypto_catlass` & `triton_flaggems_vllm_mindspeed_atb`**: Cross-core `RingBuffer` FIFO empty-half handshake deadlock guard, `flag_id <= 15` 4-bit wraparound guard, `L0C->UB` split-M direct pipe, 4-stage `PipelineMetadataRing` lag-tap, CATLASS CV credit audit & `ub_stats_packing`, `Triton->TileLang` DMA-floor migration gate, and atomic schedule reuse boundaries.

### 3.1.1 Historical Ascend FlashAttention Knowledge Compiler (`autotango/kb/history_ingestor.py`)
`AscendHistoryIngestor` distills historically validated FlashAttention operator designs, tuning algebra and kernel-code structure into 75 sanitized Tango-KIR atoms under the `ascend_history_fa` provenance family (corpus `autotango/assets/kir_history_corpus.json`, schema `autotango.kir_history_corpus.v1`; CLI `ingest-history`; re-ingestion by CANNbot/Ecosystem ingestors preserves the family). Eleven knowledge groups:
1. **`910a_fa` (10)**: FracNZ I/O + UB-budget Br/Bc selection; Q-outer loop with UB-resident `(m, l, O)` and single final normalization; next-K prefetch + QK^T overlap; cube ones-matrix row-sum; FP32 Newton-refined reciprocal; contiguous flat task partition on 32 cores; partial vector masks + 32B-aligned burst tail handling; on-chip layout helpers (KN->K1NK0, transpose, cube broadcast, log2-doubling); sparse-window weighted balance; FP32 L0C with inline F32->F16 cast.
2. **`v2c` (6)**: Vector->Cube algebra (reduction as ones-GEMV, scalar/row-wise mul as resident diagonal), measured cost thresholds (cols >= 128 / rows >= 64), UB->L0 non-existence guard, worked FA 32xRowSum -> 46.8% end-to-end reduction.
3. **`exp` (3)**: `exp_m8_v2` fp32 (~1.10x equal accuracy) vs fp16 (~1.45-1.52x only with FP32 row-sum), `exp_fast` forbidden, FP32 row-sum invariant (before FP8 PV cast).
4. **`tsa` (12)**: 910B TiledSelfAttention — L2-cached score segments, 3-stage cube->vector->cube, independent tile shapes, NFNB hoisted pipeline, SeqSplit BN/BNS balance, on-chip L0C/DMA-atomic output update, scalar-queue awareness, cross-AIC stagger, split-architecture facts, GQA/unequal-seq/in-kernel mask, forward KV-segment partial-O merge, vector bisection-reduce/vbrcb micro-ops.
5. **`decode` (4)**: KV-seqlen split groups + atomic O merge, memory-bound GM->L1 streaming guard, batched GQA heads, 910C long-context first-token evidence.
6. **`bwd` (7)**: space-for-time N-block L2 buffering (N=32 -> 16x fewer fixp writes), delayed cross-core sync M <= N, read-for-write KV-outer/Q-inner swap with atomic dQ, forward LSE reuse, delta preprocess, persistent 3D block task mapping, atomic dV/dK single-write + FFTS flag map/global init barrier.
7. **`short` (5)**: B*N axis merge with GQA head-group M stacking, one-way flow-controlled ring sync (depth 15), 4-head ping/pong stacking, strided 2D ND->NZ head-slice DMA, full-row softmax UB capacity guard (~9K tokens).
8. **`long` (3)**: contiguous per-core KV-slice partition, exact segmented-softmax weighted merge of partial `(m, l, O)`, workspace/batch-chunk sizing `ws_item_num = min(batch, 2)`.
9. **`sync` (5)**: FFTS flag-id/counter <= 15 hang guard, cross-core sync cost budget (0.5-2us), sanitizer/simulator race validation, attention numeric guard (`-1e4`, fp32 LSE, `propagate_nan`), shape/stride alignment contract.
10. **`fp8` (14)**: per-128-token block dequant scales, FP8 P with FP32 softmax row-sum, forward STAGE 1/2/3 + causal `sparse_start_idx` balance, Triton-Ascend launch hints (`multibuffer`, `sync_solver`, `enable_auto_bind_sub_block`, `set_workspace_multibuffer=2`, `no-l0c` backward), scalar-quantized dS backward ratios, atomic dQ + register dK/dV, V dequant pre-pass, persistent grid stride, golden tolerance gate, LSE output contract, scale block-pointer shapes, block-diagonal mask, GQA head flatten, FP8 range guard (448/57344, clamp 1e-12).
11. **`npuir` (6)**: AscendNPU-IR/bishengir-compile tuning knobs for Triton-Ascend attention — per-level `multibuffer_mode` platform defaults and overflow fallback, GraphSyncSolver/CrossCoreGSS + debug inject paths, `tl.extra.cann.extension` hints (`hivm.tile_mix_cube_num`, `enable_fast_tf32_mul`, `multibuffer`, `scope`, `sync_block_*`, `bind_sub_block`), MIX 1:2 sub-block binding + CV pipeline modes, FP8 legalization + PlanMemory strategy knobs (A2/A3 MemBase vs A5 RegBase MmadMx), launch-kwarg -> flag mapping and deprecated-flag replacements.

The 7-slot lessons ledger adds `LL-009`..`LL-017` covering FFTS flag overflow hangs, fp16 softmax row-sum/exp_fast rejection, finite mask NaN guard, ~9K-token full-row UB bound, Vector->Cube staging cost gate, FP8 dS scale saturation, L0C scalar-mul impossibility / space-for-time budgeting, attention alignment contract, and AscendNPU-IR multibuffer silent fallback / tile-mix L1 OOB.

### 3.2 Live Worker Closed-Loop Bridge (`autotango/worker_bridge.py`)
- **`worker-hint` (`<= 1200 Bytes`)**: Deterministically packs four lines for `.goal`/`.task` injection:
  1. `[AutoTango CostModel & 显微镜处方]` (Tiny/Mid/Large bottlenecks, `<=64KB` `grid=1..8` & `<256MB` `NORMAL_FV` L2 thresholds, recoverable Std/Hid points);
  2. `[Tango-KIR 匹配调优基因]` (Top-3 Causal UCB atoms with concrete target-DSL primitives);
  3. `[昇腾生态算子库对标借鉴]` (Top matched open-source ecosystem references for the target operator);
  4. `[S0->S3 防零分护栏 & 已知禁忌]` (`AP01..AP04` + `KIR-GUARD-TL-DIALECT` + operator-specific falsified dead-ends).
- **`worker-feedback`**: Parses read-only `ops/<Op>/RESULT.md` (`KEEP`/`DROP`, `AB Δ` points, percentage speedups, matched techniques, and `消融否证` ablations), applies `sanitize_text()` Zero-PII scrubbing, updates `EpisodicLedger`, `GeneBank`, `MetaEvolutionAOS`, and `LongTermMemory`, and crystallizes high-gain `KEEP` breakthroughs into `KIR-RSI-WKR-*` atoms inside `autotango/assets/kir_knowledge_base.json`.
