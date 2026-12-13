# AutoTango Architecture Specification

## 1. Evolution Lineage: From `AutoTriton_v6` to `AutoTango`

`AutoTriton_v6` established multi-route exploration (`ROUTES`), kernel knowledge bases (`KKB`), and NPU profiling. `AutoTriton_v6.1-lite` introduced five lightweight file-level gates (`CONTRACT`, `M0`, `ROUTES.json`, `S0->S3` progressive synthesis, and independent `EVIDENCE`).

Across 60 real Ascend 950DT operator sprints, three deeper architectural requirements emerged:

| Structural Limitation in v6 / v6.1-lite | AutoTango Architectural Upgrade |
|---|---|
| **DSL Lock-In**: optimization insights written for Triton had to be rediscovered from scratch when migrating to Pure-SIMD TileLang 0.1.15 or BiShengIR (`AscendNPU-IR`). | **Language-Agnostic Schedule Ontology**: hardware physics + `CanonicalScheduleIR` + 20 `ExperienceGene` / `GuardGene` priors project deterministically onto `tilelang`, `triton`, and `ascend_npu_ir`. |
| **Static Linear Route Scoring**: `0.5*pass_prob + 0.3*gain + 0.2/cost` lacked causal hardware conditioning and memory of dead-end trials. | **Causal Bayesian UCB + Thompson Sampling + MAP-Elites + Circuit Breaker**: conditioned on `MsprofCausalMicroscope` bottlenecks, pruning stagnant families after 2 consecutive `<3%` trials. |
| **Hidden-Set Catastrophic Zeros (78/80 -> 0)** & **Context Bloat**: un-zeroed 20x performance output buffers, `Inf * 0 = NaN` masks, and 100KB+ historical logs. | **`S0->S3` Adversarial Harness** (mandatory 20x dirty-buffer re-entry probe) + **Three-Tier Memory** (`<= 4096B` deterministic `COMPACT_BRIEF` Working Memory, `GenealogyDAG` Episodic Ledger, and Bayesian Semantic GeneBank). |

---

## 2. Four-Pillar Closed-Loop RSI Dataflow

```mermaid
flowchart TD
    subgraph P3["Pillar 3: Verification & Causal Microscope"]
        CP["Contract Parser (proto.yaml / CONTRACT.md)"]
        MC["MsprofCausalMicroscope (20-case us, thw, nk, ps)"]
        S3["S0->S3 Gates & 20x Dirty-Buffer Adversarial Probes"]
    end

    subgraph P1["Pillar 1: Language-Agnostic Knowledge Base"]
        HW["HardwareSpec (Ascend950DT / Ascend910B2)"]
        GB["GeneBank (G01..G14 Opt + AP01..AP06 Guards)"]
        AD["3 Backend Adapters (TileLang | Triton | AscendNPU-IR)"]
    end

    subgraph P2["Pillar 2: Schedule & Compiler Co-Evolution"]
        SEL["Causal Bayesian UCB / Thompson + Circuit Breaker"]
        IR["CanonicalScheduleIR (Tiny / Mid / Large Regimes)"]
        CO["BiShengIR Schedule x Pass Chromosome Co-Evolution"]
        ME["(ShapeRegime x Bottleneck) MAP-Elites Archive"]
    end

    subgraph P4["Pillar 4: Three-Tier RSI Memory"]
        WM["Working Memory (<= 4096B COMPACT_BRIEF)"]
        EM["Episodic Memory (episodic_ledger.jsonl + GenealogyDAG)"]
        SM["Semantic Memory (60-Op Asset Miner + Beta Distiller)"]
    end

    CP --> IR
    MC -->|"F1/F2/F3 Bottlenecks"| SEL
    HW --> SEL
    GB --> SEL
    EM -->|"Dead-End Hash Intercept"| SEL
    SEL --> IR
    IR --> CO
    CO --> AD
    IR --> AD
    SEL --> WM
    MC --> WM
    AD --> S3
    S3 -->|"KEEP / DROP / HIDDEN_FAIL"| EM
    EM --> SM
    SM -->|"Update Beta(alpha, beta) & Mean Gain"| GB
    EM --> ME
```

---

## 3. Deep Dive into the Four Pillars

### 3.1 Pillar 1: Language-Agnostic Enhanced Knowledge Base (`autotango/kb/`)
- **`HardwareSpec` (`hardware.py`)**: Encodes physical invariants of `Ascend950DT` (`Ascend950DT_9582`: 32 AIC / 64 AIV, 1:2 core ratio, 248KB UB, 512KB L1, 128MB L2, 32B DMA alignment, `1.05us` single-wave launch floor vs `6.50us` full-grid launch tax, `6.0KB` `SimdVF` thread stack cap, A5 TLA regbase & CV async pipelining) and `Ascend910B2` (24 AIC / 48 AIV, 192KB UB, 192MB L2).
- **`ExperienceGene` & `GuardGene` (`genes.py`, `seed_genes.py`)**:
  - **14 Optimization Genes (`G01..G14`)**: Sub-wave dynamic low-grid launch piercing (`G01`), multi-kernel single-launch fusion (`G02`), contract-legal in-place `2N` elision (`G03`), branchless main-loop + single masked tail split + L2 double-buffer (`G04`), multi-iteration UB/register persistence (`G05`), 32-AIC Cube GEMM offload + CV async ring pipeline (`G06`), halo zero-barrier decoupled SIMD (`G07`), UB 256-bin histogram/radix select (`G08`), 32B-coalesced 2D tile UB transpose (`G09`), single-pass online tiled Softmax/LogSumExp (`G10`), CSR/UB privatized two-stage segment reduction (`G11`), algebraic strength reduction & branchless bitwise SIMD (`G12`), odd-prime unaligned stride zero-double-read (`G13`), and 128MB L2 residency vs XL streaming threshold dispatch (`G14`).
  - **6 Anti-Zero Guard Genes (`AP01..AP06`)**: 20x dirty output buffer in-kernel zero-init (`AP01`), BF16/FP16 catastrophic cancellation FP32 accumulation + Cauchy-Schwarz norm clamp (`AP02`), clamped index before load forbidding `val * mask` `Inf*0=NaN` (`AP03`), `SimdVF` `<6KB` thread stack & `<=220KB` UB cap (`AP04`), unconditional `PIPE_ALL` phase split preventing `[ThreadSync] Hoisting sync out of an if` shared-UB races (`AP05`), and zero-length degenerate shape host early exit (`AP06`).

### 3.2 Pillar 2: Evolution & Compiler Co-Evolution (`autotango/evolution/`)
- **`CanonicalScheduleIR` (`ir.py`)**: Organizes execution into a `MultiRegimeDispatchPlan` spanning `Tiny_SubWave` (`<=64KB`), `Mid_L2_Resident` (`64KB..48MB`), and `Large_Streaming_Cube` (`>48MB`), equipped with five genetic operators (`mutate_grid_wave`, `mutate_ub_tiling_ratio`, `mutate_pipeline_depth`, `mutate_engine_aiv_to_aic`, `splice_multi_regime_dispatch`) and deterministic SHA-256 schedule hashing.
- **`CausalBayesianGeneSelector` (`selector.py`)**: Combines empirical `Beta(alpha, beta)` win-rate posteriors, normalized percentage speedup gains, UCB uncertainty bonuses, and causal bottleneck affinity weights. Includes `(ShapeRegime x Bottleneck)` `MAPElitesArchive` and `EarlyStopCircuitBreaker`.
- **`BiShengIRCoEvolutionEngine` (`coevolution.py`)**: Jointly evolves `CanonicalScheduleIR` alongside a `PassChromosome` encoding real `bishengir-compile` / `bishengir-opt` knobs, explicitly modeling hardware legality (e.g., forbidding `A5_ONLY` `--enable-tla-mode` on `910B2`) and UB multi-buffer explosion (`IR stages >= 3` colliding with `--enable-auto-multi-buffer=true`).

### 3.3 Pillar 3: Verification Feedback (`autotango/verification/`)
- **`OperatorContract` & `S0->S3` Adversarial Gates (`contract.py`)**: Parses `proto.yaml` / `CONTRACT.md` / operator briefs into legal dtypes, tolerances, and five mandatory `S3` stress probes (`P01..P05`), executable locally via `run_local_s3_adversarial_harness`.
- **`MsprofCausalMicroscope` (`microscope.py`)**: Classifies all 20 benchmark cases into six physical bottleneck categories (`LAUNCH_TAX_BOUND`, `MULTI_KERNEL_CHAIN`, `HBM_BW_OR_TAIL_SPLIT`, `CUBE_OFFLOAD_CANDIDATE`, `UB_SPILL_OR_SYNC_STALL`, `SATURATED_NEAR_TOP1`), computes recoverable standard points vs `#1 Clowder-RSI`, and emits structured `F1/F2/F3` feedback packets.

### 3.4 Pillar 4: Three-Tier RSI Memory (`autotango/memory/`)
- **Working Memory (`working.py`)**: Deterministically packs contract guardrails, Top-6 point-loss cases, Top-3 target-DSL projected RSI genes, falsified dead-ends, and `S0->S3` gates into `<= 4096` UTF-8 bytes.
- **Episodic Memory (`episodic.py`)**: Append-only `episodic_ledger.jsonl` + `GenealogyDAG` reconstructing schedule ancestry and intercepting previously falsified `(op, backend, gene_combo)` dead-end hashes.
- **Semantic Memory (`semantic.py`)**: Mines all 60 operator histories into `rsi_60ops_assets.json` (with full Zero-PII sanitization) and updates `gene_bank.json` Bayesian posteriors after every `feedback` invocation.

---

## 4. `AscendNPU-IR` (BiShengIR) Deep Co-Design Roadmap

1. **White-Box Compiler Feedback Integration**: Parse `bishengir-compile --enable-memory-display` UB/L1 allocation reports and `HIVMGraphSyncSolver` barrier counts directly into `MsprofCausalMicroscope` `F1` compile packets to close an offline sub-second Schedule-Pass fitness loop without NPU execution.
2. **Direct `hfusion` / `hivm` Transform Dialect Injection**: Emit MLIR Transform Dialect schedules matching `PassChromosome` tiling decisions (`--inject-ir-from-file`), allowing fine-grained per-loop `hivm.loop_multi_buffer` and `#hivm.core_ratio<1, 2>` CV split control.
3. **Cross-DSL Schedule Transfer**: Promote top `KEEP` schedules discovered in TileLang/Triton into `CanonicalScheduleIR` elites in `MAPElitesArchive`, then project them straight into `AscendNPU-IR` MLIR kernels for zero-overhead C++/CANN packaging.
