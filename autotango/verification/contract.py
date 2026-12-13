"""Operator Contract Parser & S0->S3 Progressive Adversarial Verification Gate Generator."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from autotango import REPO_ROOT, sanitize_text, to_rel_posix_path


def infer_operator_archetype(op_name: str, hint_text: str = "") -> str:
    """Classify an operator into a language-agnostic computational archetype."""
    low = op_name.lower()
    hint_low = hint_text.lower()

    if any(
        k in low
        for k in (
            "attention",
            "rotary",
            "rope",
            "mla",
            "gqa",
            "lact",
            "ttt",
            "kimi",
            "kda",
            "selectivescan",
            "lstm",
            "kvcache",
        )
    ):
        return "attention"
    if any(k in low for k in ("matmul", "conv2d", "conv3d", "depthwiseconv", "fftconv", "gemm", "wq")):
        return "matmul_conv"
    if "mhcpostgrad" in low or "mixedkernel" in hint_low or "mix_cv" in hint_low:
        return "matmul_conv"
    if any(
        k in low
        for k in (
            "routing",
            "gating",
            "gather",
            "scatter",
            "embedding",
            "aggregatehidden",
            "index",
            "engram",
            "slice",
        )
    ):
        return "routing_scatter"
    if any(k in low for k in ("unique", "topk", "argmax", "argmin", "sort", "median", "nms")):
        return "sort_select"
    if any(k in low for k in ("norm", "quant", "dequant", "sinkhorn", "mhc")):
        return "norm_quant"
    if any(
        k in low
        for k in ("softmax", "crossentropy", "logsumexp", "cummin", "cumsum", "unsorted", "reduce", "loss")
    ):
        return "reduction"
    if any(
        k in low
        for k in ("vm", "dilation", "resize", "roialign", "pool", "causalconv1d", "gridsample", "stencil")
    ):
        return "stencil_vm"
    return "elementwise"


def _parse_minimal_proto_yaml(yaml_text: str) -> Dict[str, Any]:
    """Zero-dependency pure-Python parser for simple operator `proto.yaml` files."""
    result: Dict[str, Any] = {"inputs": [], "outputs": [], "dtypes": [], "inplace": False}
    section: Optional[str] = None
    for raw_line in yaml_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("inputs:"):
            section = "inputs"
            continue
        if line.startswith("outputs:"):
            section = "outputs"
            continue
        if line.startswith("dtypes:"):
            section = "dtypes"
            inline = line.split(":", 1)[1].strip().strip("[]")
            if inline:
                result["dtypes"] = [x.strip().strip("'\"") for x in inline.split(",") if x.strip()]
            continue
        if line.startswith("inplace:") or line.startswith("allow_inplace:"):
            val = line.split(":", 1)[1].strip().lower()
            result["inplace"] = val in ("true", "yes", "1")
            section = None
            continue
        if line.startswith("- ") and section in ("inputs", "outputs"):
            item_txt = line[2:].strip()
            parts = [p.strip() for p in item_txt.split(":")]
            name = parts[0].strip("'\"")
            dtype = parts[1].strip("'\"") if len(parts) > 1 else "tensor"
            result[section].append({"name": name, "dtype": dtype})
        elif line.startswith("- ") and section == "dtypes":
            result["dtypes"].append(line[2:].strip().strip("'\""))
    return result


@dataclass
class OperatorContract:
    """Formalized Legal-Input Space, In-Place Alias Rules & Numerical Tolerances."""

    op_name: str
    archetype: str
    inputs: List[Dict[str, str]]
    outputs: List[Dict[str, str]]
    dtypes: List[str]
    allow_inplace: bool
    inplace_notes: str
    tolerances: Dict[str, Tuple[float, float]]
    hidden_risks: List[str]
    mandatory_guards: List[str]
    source_files: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["tolerances"] = {k: list(v) for k, v in self.tolerances.items()}
        return payload


def parse_operator_contract(op_name: str, repo_root: Path = REPO_ROOT) -> OperatorContract:
    """Auto-discover and parse operator contract from `ops/<op>/` (`proto.yaml`, `CONTRACT.md`, etc.)."""
    op_dir = repo_root / "ops" / op_name
    sources: List[str] = []
    combined_chunks: List[str] = []

    proto_data: Dict[str, Any] = {}
    if op_dir.is_dir():
        for proto_name in ("proto.yaml", "proto.yml"):
            p_file = op_dir / proto_name
            if p_file.is_file():
                sources.append(to_rel_posix_path(p_file, repo_root))
                txt = p_file.read_text(encoding="utf-8", errors="replace")
                proto_data = _parse_minimal_proto_yaml(txt)
                combined_chunks.append(txt[:3000])

        for doc_name in ("CONTRACT.md", "COMPACT_BRIEF.md", "RESULT.md", "STATE.md", "M0.md"):
            d_file = op_dir / doc_name
            if d_file.is_file():
                sources.append(to_rel_posix_path(d_file, repo_root))
                combined_chunks.append(d_file.read_text(encoding="utf-8", errors="replace")[:4000])

    full_text = sanitize_text("\n".join(combined_chunks), repo_root=repo_root)
    archetype = infer_operator_archetype(op_name, full_text)

    # Extract supported dtypes from proto or doc mentions
    dtypes = list(proto_data.get("dtypes", []))
    if not dtypes:
        dtype_patterns = [
            ("float16", r"\b(?:fp16|float16|f16)\b"),
            ("bfloat16", r"\b(?:bf16|bfloat16)\b"),
            ("float32", r"\b(?:fp32|float32|f32)\b"),
            ("int32", r"\b(?:int32|i32)\b"),
            ("int64", r"\b(?:int64|i64)\b"),
            ("int8", r"\b(?:int8|i8)\b"),
        ]
        for canonical_dt, pat in dtype_patterns:
            if re.search(pat, full_text, flags=re.IGNORECASE):
                dtypes.append(canonical_dt)
    if not dtypes:
        dtypes = ["float16", "bfloat16", "float32"]

    inputs = list(proto_data.get("inputs", [])) or [
        {"name": "x", "dtype": dtypes[0]},
    ]
    outputs = list(proto_data.get("outputs", [])) or [
        {"name": "out", "dtype": dtypes[0]},
    ]

    allow_inplace = bool(proto_data.get("inplace", False)) or bool(
        re.search(r"\bin[-_ ]?place\b|原地更新|原地写", full_text, flags=re.IGNORECASE)
    )
    if re.search(r"forbid\s+in[-_ ]?place|禁止原地|--perf-restore-inputs", full_text, flags=re.IGNORECASE):
        inplace_notes = (
            "Evaluator runs `--perf-restore-inputs` across 20+ invocations: never mutate read-only "
            "inputs unless explicitly declared mutable; elide untouched output slices only if initialized."
        )
    else:
        inplace_notes = (
            "Verify input immutability before aliasing; output buffer is reused dirty across 20x perf runs."
        )

    hidden_risks = [
        "Dirty output buffer reuse across 20 consecutive performance invocations (`--perf-restore-inputs`)",
        "Non-32B aligned odd/prime dimensions (e.g. H=511, 1021, D%16!=0) causing MTE pad overwrite",
        "Zero-length degenerate tensors (N=0, A=0, H=0) causing grid=0 launch or division by zero",
        "Out-of-bounds NaN / +-Inf values poisoned by arithmetic `val * mask` (`Inf * 0 = NaN`)",
    ]
    if any(dt in dtypes for dt in ("float16", "bfloat16")):
        hidden_risks.append(
            "BF16/FP16 catastrophic cancellation on long reductions / 3-term subtractions (require FP32 accum)"
        )

    mandatory_guards = [
        "AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS",
        "AP02_BF16_FP16_CANCELLATION_FP32_ACCUM",
        "AP03_IEEE_NAN_INF_OOB_INDEX_BEFORE_LOAD",
        "AP04_SIMDVF_6KB_THREAD_STACK_CAP",
        "AP06_ZERO_LENGTH_DEGENERATE_SHAPE_EARLY_EXIT",
    ]
    if archetype in ("sort_select", "routing_scatter", "reduction"):
        mandatory_guards.append("AP05_CONDITIONAL_THREADSYNC_HOIST_RACE")

    tolerances = {
        "float32": (1e-4, 1e-4),
        "float16": (1e-3, 1e-3),
        "bfloat16": (4e-3, 4e-3),
        "int_exact": (0.0, 0.0),
    }

    return OperatorContract(
        op_name=op_name,
        archetype=archetype,
        inputs=inputs,
        outputs=outputs,
        dtypes=dtypes,
        allow_inplace=allow_inplace,
        inplace_notes=inplace_notes,
        tolerances=tolerances,
        hidden_risks=hidden_risks,
        mandatory_guards=mandatory_guards,
        source_files=sources,
    )


@dataclass
class StageGateSpec:
    """Single stage in AutoTango's KDAgent/AutoTriton_v6.1 S0->S3 progressive synthesis gate."""

    stage_id: str  # "S0" | "S1" | "S2" | "S3"
    title: str
    shape_count_desc: str
    pass_criterion: str
    rollback_rule: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


@dataclass
class AdversarialProbe:
    """Hidden-set stress probe targeting catastrophic 78/80 -> 0 leaderboard traps."""

    probe_id: str
    name: str
    guarded_by_gene: str
    invocations: int
    stimulus_spec: str
    expected_invariant: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationSuite:
    """Complete S0->S3 Progressive Verification & Adversarial Hidden Probe Suite."""

    op_name: str
    contract: OperatorContract
    stages: List[StageGateSpec]
    adversarial_probes: List[AdversarialProbe]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_name": self.op_name,
            "contract": self.contract.to_dict(),
            "stages": [s.to_dict() for s in self.stages],
            "adversarial_probes": [p.to_dict() for p in self.adversarial_probes],
        }


def build_verification_suite(contract: OperatorContract) -> VerificationSuite:
    """Compile an OperatorContract into S0->S3 progressive gates + 5 mandatory S3 adversarial probes."""
    stages = [
        StageGateSpec(
            stage_id="S0",
            title="Single Canonical Shape & Purity Gate",
            shape_count_desc="1 aligned representative shape",
            pass_criterion="Bit/tolerance exact vs FP32 CPU golden + backend purity (`TL-only` / compile OK)",
            rollback_rule="Abort full-shape codegen until S0 compiles cleanly and passes golden check.",
        ),
        StageGateSpec(
            stage_id="S1",
            title="Multi-Regime Trio Gate",
            shape_count_desc="3 shapes spanning Tiny_SubWave (<=64KB), Mid_L2_Resident, Large_Streaming",
            pass_criterion="3/3 PASS + Tiny latency < 2.0us (sub-wave grid active)",
            rollback_rule="Rollback to S0 if dispatch boundary or UB capacity regresses.",
        ),
        StageGateSpec(
            stage_id="S2",
            title="Public 20-Case Same-Window ABBA Gate",
            shape_count_desc="All 20 public benchmark cases",
            pass_criterion="20/20 PASS + interleaved ABBA score delta > 0 vs incumbent reference",
            rollback_rule="Record DROP in EpisodicLedger if 20/20 fails or ABBA score regresses.",
        ),
        StageGateSpec(
            stage_id="S3",
            title="Hidden-Set Adversarial Stress & 20x Dirty-Buffer Gate",
            shape_count_desc="80+ hidden-like stress shapes & 5 mandatory adversarial probes",
            pass_criterion="100% PASS across 20x dirty-buffer re-entry, NaN/Inf OOB, prime tails & 0-extents",
            rollback_rule="Block candidate promotion (`HIDDEN_FAIL`) on even a single 79/80 failure.",
        ),
    ]

    probes = [
        AdversarialProbe(
            probe_id="P01_DIRTY_OUTPUT_20X_REENTRY",
            name="20x Consecutive Un-Zeroed Dirty Output Buffer Re-Invocation",
            guarded_by_gene="AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS",
            invocations=20,
            stimulus_spec=(
                "Pre-poison output buffer with NaN (0x7FC00000) and +-1e4, then invoke kernel "
                "20 consecutive times on the SAME output buffer without host zeroing."
            ),
            expected_invariant="All 20 invocations produce identical golden output (`max_drift == 0.0`).",
        ),
        AdversarialProbe(
            probe_id="P02_IEEE_NAN_INF_OOB_COORDS",
            name="Out-of-Bounds NaN / +-Inf Tail Padding & Index Clamping Probe",
            guarded_by_gene="AP03_IEEE_NAN_INF_OOB_INDEX_BEFORE_LOAD",
            invocations=3,
            stimulus_spec=(
                "Place +Inf, -Inf, and quiet NaN in padded memory immediately past valid length N, "
                "testing tail masks for forbidden `val * mask` (`Inf * 0 = NaN`)."
            ),
            expected_invariant="Zero NaN/Inf leakage into valid output elements `[0 : N)`.",
        ),
        AdversarialProbe(
            probe_id="P03_NON_32B_ODD_PRIME_TAILS",
            name="Non-32B Aligned Odd/Prime Extents & UB Capacity Stress",
            guarded_by_gene="AP04_SIMDVF_6KB_THREAD_STACK_CAP",
            invocations=5,
            stimulus_spec=(
                "Test prime unaligned dimensions H in {1, 3, 17, 511, 1021, 4095, 6545} and "
                "non-power-of-two grids (7x11, 17x23) stressing 32B MTE alignment & 220KB UB cap."
            ),
            expected_invariant="Zero MTE pad overwrite (`NONFINITE == 0`) and zero UB capacity overflow.",
        ),
        AdversarialProbe(
            probe_id="P04_ZERO_LEN_DEGENERATE_SHAPES",
            name="Zero-Extent & Singleton Degenerate Shape Early-Exit Probe",
            guarded_by_gene="AP06_ZERO_LENGTH_DEGENERATE_SHAPE_EARLY_EXIT",
            invocations=4,
            stimulus_spec="Invoke dispatcher with N=0, (0, 512), (1024, 0), and (1, 1) tensors.",
            expected_invariant="Clean O(1) return with valid empty/zero output and zero divide-by-zero crash.",
        ),
        AdversarialProbe(
            probe_id="P05_CATASTROPHIC_CANCELLATION_BF16_FP16",
            name="BF16/FP16 Catastrophic Cancellation & Long-K Reduction Probe",
            guarded_by_gene="AP02_BF16_FP16_CANCELLATION_FP32_ACCUM",
            invocations=4,
            stimulus_spec=(
                "Feed near-cancelling high-magnitude vectors `[1024.0, 0.125, -1024.0]` and "
                "D=6544 low-precision inner-products quantized to BF16/FP16."
            ),
            expected_invariant="MARE <= 1.2e-3 against FP64 reference via internal FP32 accumulation.",
        ),
    ]

    return VerificationSuite(
        op_name=contract.op_name,
        contract=contract,
        stages=stages,
        adversarial_probes=probes,
    )


def run_local_s3_adversarial_harness(
    kernel_fn: Callable[[Sequence[float], List[float], int], List[float]],
    reference_fn: Callable[[Sequence[float], int], List[float]],
    tol: float = 1e-3,
) -> Dict[str, Any]:
    """Execute S3 adversarial probes locally on CPU (including 20x dirty output buffer re-entry!).

    `kernel_fn(src_buffer_with_oob_pad, dirty_out_buffer, valid_n) -> out_buffer`
    `reference_fn(valid_inputs, valid_n) -> expected_list`
    """
    failures: List[str] = []
    probe_results: Dict[str, bool] = {}

    # 1. P01: 20x Consecutive Dirty Output Buffer Re-Entry
    valid_n = 19
    src_p01 = [float((i % 7) - 3) * 0.5 for i in range(valid_n)] + [0.0] * 13
    golden_p01 = reference_fn(src_p01[:valid_n], valid_n)
    dirty_out = [float("nan") if i % 2 == 0 else 9999.0 for i in range(32)]
    p01_ok = True
    for inv in range(20):
        # Do NOT zero dirty_out between the 20 measured invocations!
        res = kernel_fn(src_p01, dirty_out, valid_n)
        for idx in range(valid_n):
            v = res[idx]
            g = golden_p01[idx]
            if math.isnan(v) or math.isinf(v) or abs(v - g) > tol:
                p01_ok = False
                failures.append(
                    f"P01_DIRTY_OUTPUT_20X_REENTRY failed at invocation {inv + 1}, index {idx}: "
                    f"got {v}, expected {g}"
                )
                break
        if not p01_ok:
            break
    probe_results["P01_DIRTY_OUTPUT_20X_REENTRY"] = p01_ok

    # 2. P02: IEEE NaN / +-Inf in OOB tail lanes (catches `val * mask` -> `Inf * 0 = NaN`)
    n_p02 = 17
    src_p02 = [1.25 * (i + 1) for i in range(n_p02)] + [
        float("inf"),
        float("-inf"),
        float("nan"),
    ] * 5
    golden_p02 = reference_fn(src_p02[:n_p02], n_p02)
    out_p02 = [0.0] * 32
    res_p02 = kernel_fn(src_p02, out_p02, n_p02)
    p02_ok = all(
        (not math.isnan(res_p02[i]))
        and (not math.isinf(res_p02[i]))
        and abs(res_p02[i] - golden_p02[i]) <= tol
        for i in range(n_p02)
    )
    if not p02_ok:
        failures.append("P02_IEEE_NAN_INF_OOB_COORDS failed: OOB Inf/NaN leaked into valid lanes")
    probe_results["P02_IEEE_NAN_INF_OOB_COORDS"] = p02_ok

    # 3. P03: Non-32B Prime Tail Length (N = 31, 53)
    p03_ok = True
    for prime_n in (3, 17, 31):
        src_p03 = [float(i * 0.25 - 1.0) for i in range(prime_n)] + [777.0] * 16
        golden_p03 = reference_fn(src_p03[:prime_n], prime_n)
        out_p03 = [-123.0] * (prime_n + 16)
        res_p03 = kernel_fn(src_p03, out_p03, prime_n)
        if any(abs(res_p03[i] - golden_p03[i]) > tol for i in range(prime_n)):
            p03_ok = False
            failures.append(f"P03_NON_32B_ODD_PRIME_TAILS failed on prime N={prime_n}")
            break
    probe_results["P03_NON_32B_ODD_PRIME_TAILS"] = p03_ok

    # 4. P04: Zero-Length Degenerate Shape (N = 0)
    try:
        out_p04: List[float] = []
        res_p04 = kernel_fn([], out_p04, 0)
        p04_ok = isinstance(res_p04, list)
    except Exception as exc:  # noqa: BLE001
        p04_ok = False
        failures.append(f"P04_ZERO_LEN_DEGENERATE_SHAPES crashed on N=0: {exc}")
    probe_results["P04_ZERO_LEN_DEGENERATE_SHAPES"] = p04_ok

    # 5. P05: Catastrophic Cancellation Vector
    src_p05 = [1024.0, 0.125, -1024.0, 2048.0, -2048.0, 0.25] + [0.0] * 10
    golden_p05 = reference_fn(src_p05[:6], 6)
    out_p05 = [0.0] * 16
    res_p05 = kernel_fn(src_p05, out_p05, 6)
    p05_ok = all(abs(res_p05[i] - golden_p05[i]) <= tol for i in range(6))
    if not p05_ok:
        failures.append("P05_CATASTROPHIC_CANCELLATION_BF16_FP16 exceeded FP32 tolerance")
    probe_results["P05_CATASTROPHIC_CANCELLATION_BF16_FP16"] = p05_ok

    return {
        "passed": len(failures) == 0,
        "probes": probe_results,
        "failures": failures,
    }
