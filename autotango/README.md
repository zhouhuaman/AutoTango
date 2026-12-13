# AutoTango (`autotango/`)

**Next-Generation Language-Agnostic Ascend NPU Operator Generation & Recursive Self-Improvement (RSI) Foundation**

> **Core Ontological Principle**: *A DSL (`TileLang`, `Triton-Ascend`, or `AscendNPU-IR`) is merely a surface projection; hardware physical invariants and canonical schedule transformations are the transferable ontological knowledge.*

`AutoTango` evolves `AutoTriton_v6 / v6.1-lite` (`CONTRACT`, `M0`, `ROUTE-SCORE`, `S0->S3` Progressive Synthesis, `EVIDENCE`) into a zero-dependency, pure-Python 3.9+ compiler-agent co-evolutionary foundation backed by battle-tested tuning evidence mined across **60 Ascend 950DT operators (1,200 benchmark cases)**.

---

## Quick Start (Zero External Dependencies)

All commands run locally on CPU in milliseconds using Python 3 standard library only:

```bash
# 1. Mine 60-operator RSI battle assets & initialize Bayesian posterior GeneBank
python3 -m autotango mine

# 2. View foundation overview, hardware targets, 3 backends & Top UCB RSI genes
python3 -m autotango stats

# 3. Causal 20-case physical bottleneck attribution (MsprofCausalMicroscope)
python3 -m autotango diagnose --op MoeReRouting
python3 -m autotango diagnose --op Unique
python3 -m autotango diagnose --op MhcPostGrad

# 4. Synthesize CanonicalScheduleIR + Multi-Regime Dispatch + 3-Backend Projections
python3 -m autotango plan --op MoeReRouting --backend tilelang --arch 950DT
python3 -m autotango plan --op Unique --backend triton --arch 950DT
python3 -m autotango plan --op MhcPostGrad --backend ascend_npu_ir --arch 950DT

# 5. Generate token-efficient <= 4096-byte Working Memory COMPACT_BRIEF
python3 -m autotango brief --op MoeReRouting --backend tilelang

# 6. Close the RSI loop: record trial outcome & update Bayesian Beta/Empirical posteriors
python3 -m autotango feedback \
  --op MoeReRouting \
  --backend tilelang \
  --genes G01_SUBWAVE_DYNAMIC_LOW_GRID,G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER \
  --verdict KEEP \
  --delta-pct 7.1 \
  --std-score 62.62 \
  --hid-score 57.72 \
  --note "Target-order single MTE3 + odd-H zero double-read"

# 7. Run full unit & integration test suite (including Zero-PII/Zero-Secret audit)
python3 -m unittest discover -s autotango/tests -v
```

---

## Directory Layout

```text
autotango/
├── __init__.py                  # Package root, isolation guard & Zero-PII sanitizer
├── __main__.py                  # `python3 -m autotango` entrypoint
├── cli.py                       # Unified CLI (`mine`, `diagnose`, `plan`, `brief`, `feedback`, `stats`)
├── README.md                    # Usage & directory overview
├── ARCHITECTURE.md              # Evolution from AutoTriton_v6, Four Pillars & BiShengIR roadmap
├── assets/                      # Sanitized RSI knowledge assets
│   ├── rsi_60ops_assets.json    # Mined 60-op (1,200-case) causal bottlenecks & dead-ends
│   ├── gene_bank.json           # 20 cross-DSL RSI genes with Bayesian Beta/Empirical posteriors
│   └── episodic_ledger.jsonl    # Append-only evolutionary lineage & dead-end hash ledger
├── kb/                          # Pillar 1: Language-Agnostic Enhanced Knowledge Base
│   ├── hardware.py              # Ascend950DT (32 AIC/64 AIV, 248KB UB, TLA) & Ascend910B2 specs
│   ├── genes.py                 # ExperienceGene, GuardGene & Bayesian GeneBank
│   ├── seed_genes.py            # 20 battle-tested genes (G01..G14 + AP01..AP06) w/ 3 projections
│   └── adapters/                # Surface DSL/IR Projectors
│       ├── base.py              # BackendAdapter ABC & ProjectedArtifact
│       ├── tilelang_adapter.py  # Pure-SIMD TileLang 0.1.15 (`@T.prim_func`, `T.SimdVF`, `T.MixedKernel`)
│       ├── triton_adapter.py    # Triton-Ascend (`@triton.jit`, 32B block_ptr, multibuffer)
│       └── ascend_npu_ir_adapter.py # BiShengIR (`hfusion` + `hivm` MLIR + Pass Chromosome)
├── evolution/                   # Pillar 2: Schedule Evolution & Compiler Co-Evolution
│   ├── ir.py                    # CanonicalScheduleIR, MultiRegimeDispatchPlan & 5 genetic mutators
│   ├── selector.py              # Causal Bayesian UCB + Thompson + MAP-Elites + EarlyStopCircuitBreaker
│   └── coevolution.py           # BiShengIR Schedule IR x Compiler Pass Two-Level Co-Evolution
├── verification/                # Pillar 3: Contract Compilation & Causal Microscope
│   ├── contract.py              # Contract parser + S0->S3 gates + 20x dirty-buffer adversarial probes
│   └── microscope.py            # MsprofCausalMicroscope -> F1/F2/F3 structured feedback packets
├── memory/                      # Pillar 4: Three-Tier RSI Memory Hierarchy
│   ├── working.py               # Deterministic <= 4096-byte COMPACT_BRIEF builder
│   ├── episodic.py              # EpisodicLedger (`episodic_ledger.jsonl`) + GenealogyDAG
│   └── semantic.py              # 60-op RSIAssetMiner + Bayesian SemanticDistiller
└── tests/
    └── test_autotango.py        # End-to-end tests across all 4 pillars, 3 backends & Zero-PII audit
```

---

## Strict Isolation & Zero-PII Guarantees

1. **Read-Only Reference Discipline**: `autotango` reads `ops/*` and `agents/state/*` strictly in read-only mode and enforces `ensure_safe_write_path()` so writes outside `autotango/` raise `PermissionError`.
2. **Offline CPU Execution**: Zero NPU SSH calls or interference with live evaluation workers.
3. **Zero-Secret / Zero-PII Sanitization**: Built-in `sanitize_text()` and `to_rel_posix_path()` scrub local host paths, IPv4/node identifiers (`<NPU_NODE>`), and API tokens (`<REDACTED_TOKEN>`) before any asset is persisted.
