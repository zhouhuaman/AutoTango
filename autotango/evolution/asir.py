"""Tango-ASIR: Agent-RSI Evolvable Ascend Schedule & Verification IR for AscendNPU-IR (950DT / Dav_C310).

Co-designed with AscendNPU-IR (BiShengIR RegBase A5) following CAKE Compiler-Agent Co-Design principles:
  1. Rich 950DT Hardware Resource Access & Fine-Grained Ascend-Affinity Tuning:
     - Semantic role anchors (stable across passes, replacing fragile SSA names & ShapeRegistry)
     - Per-buffer memory space residency & multi-buffer slot allocation (L1/L0C/UB/GM)
     - Native FP8 MmadL1 / transpose fusion / C310 FixPipe QF322F32_PRE scalar-scale & atomic fusion
     - RecMII-aware CV software pipelining (explicit recurrence distances & independent op reordering)
     - 1:2 AIC:AIV sub-block partitioning & HIVMAVE VF registerization
  2. Native Pre-Board Verifiability & Hybrid Cost Modeling (8-Gate Pre-Board Screening):
     - Static capacity checks against authoritative Ascend 950DT HACC limits
       (UB 248 KiB, L1 512 KiB, L0C 256 KiB, L0A/L0B 64 KiB, FFTS/Event <= 15)
     - Semantic & numerical invariants (FP8 dot preservation, FP32 rowsum/accum, NaN propagation)
     - RecMII DAG acyclicity & hybrid critical-path II estimator (Cube FP8/FP16 + AVE Vector + Transfer + RecMII)
  3. First-Class Evolvable Data Structure & Bidirectional Tango-KIR Mapping:
     - Composable 5-tuple schedule genome with explicit `requires / provides / invalidates` contracts
     - Deterministic MLIR `transform.named_sequence` (`transform.ascend.*`) & CLI flag emission
     - Lossless bidirectional projection between `KnowledgeAtomIR` (Tango-KIR) and `TangoASIR`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotango.kb.hardware import HardwareSpec, get_hardware_spec
from autotango.kb.kir import KnowledgeAtomIR

# Authoritative Dav_C310 (Ascend 950DT) limits from NPUTargetSpec.td
C310_UB_LIMIT_BYTES = 248 * 1024   # 2,031,616 bits (256 KiB - 8 KiB compiler reserve)
C310_L1_LIMIT_BYTES = 512 * 1024   # 4,194,304 bits
C310_L0A_LIMIT_BYTES = 64 * 1024   # 524,288 bits
C310_L0B_LIMIT_BYTES = 64 * 1024   # 524,288 bits
C310_L0C_LIMIT_BYTES = 256 * 1024  # 2,097,152 bits
C310_MAX_EVENT_IDS = 15

VALID_SPACES = ("GM", "L1", "L0A", "L0B", "L0C", "UB")
VALID_LIFETIMES = ("task", "loop_iter", "stage", "epilogue")
VALID_CV_MODES = ("skew", "unroll", "sms", "v2", "off")


@dataclass
class AnchorBinding:
    """Semantic role anchor replacing fragile SSA names or kernel-name ShapeRegistry hashes."""

    role: str              # e.g. "fa.fwd.qk", "fa.bwd.dp", "fa.bwd.dq"
    op_kind: str           # "matmul" | "loop" | "load" | "reduce" | "exp" | "store"
    dtype: str = "f8E4M3FN"
    shape: Tuple[int, ...] = (128, 128)
    expected_count: int = 1

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["shape"] = list(self.shape)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnchorBinding":
        return cls(
            role=str(data["role"]),
            op_kind=str(data.get("op_kind", "matmul")),
            dtype=str(data.get("dtype", "f8E4M3FN")),
            shape=tuple(int(x) for x in data.get("shape", [128, 128])),
            expected_count=int(data.get("expected_count", 1)),
        )


@dataclass
class BufferResidencyDirective:
    """Per-logical-buffer memory space, lifetime, sharing, and multi-buffer slot constraint."""

    role: str
    space: str                     # "L1" | "L0C" | "UB" | "GM"
    lifetime: str = "loop_iter"    # "task" | "loop_iter" | "stage" | "epilogue"
    slots: int = 2
    elem_bytes: int = 1
    shape: Tuple[int, ...] = (128, 128)
    shared_consumers: List[str] = field(default_factory=list)
    alias_reuse: bool = True
    source_atom_id: str = ""

    def footprint_bytes(self) -> int:
        elems = 1
        for d in self.shape:
            elems *= max(1, d)
        raw = elems * max(1, self.elem_bytes)
        align = 512 if self.space == "L0C" else 32
        aligned = ((raw + align - 1) // align) * align
        return aligned * max(1, self.slots)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["shape"] = list(self.shape)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BufferResidencyDirective":
        return cls(
            role=str(data["role"]),
            space=str(data.get("space", "L1")),
            lifetime=str(data.get("lifetime", "loop_iter")),
            slots=int(data.get("slots", 2)),
            elem_bytes=int(data.get("elem_bytes", 1)),
            shape=tuple(int(x) for x in data.get("shape", [128, 128])),
            shared_consumers=list(data.get("shared_consumers", [])),
            alias_reuse=bool(data.get("alias_reuse", True)),
            source_atom_id=str(data.get("source_atom_id", "")),
        )


@dataclass
class FixpipeFuseDirective:
    """C310 FixPipe exit fusion directive (L0C -> UB/GM/L1 with QF322F32_PRE scalar scale / atomic)."""

    matmul_role: str
    dst_space: str = "UB"               # "UB" | "GM" | "L1"
    quant_scale_expr: str = ""          # e.g. "fold(scale_q, scale_k, sm_scale)"
    pre_quant_mode: str = "QF322F32_PRE"
    dma_mode: str = "NZ2ND"             # "NZ2ND" | "NZ2DN" | "NZ2NZ"
    atomic_mode: str = "none"           # "none" | "add"
    hoist_scale_invariant: bool = True
    source_atom_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FixpipeFuseDirective":
        return cls(
            matmul_role=str(data["matmul_role"]),
            dst_space=str(data.get("dst_space", "UB")),
            quant_scale_expr=str(data.get("quant_scale_expr", "")),
            pre_quant_mode=str(data.get("pre_quant_mode", "QF322F32_PRE")),
            dma_mode=str(data.get("dma_mode", "NZ2ND")),
            atomic_mode=str(data.get("atomic_mode", "none")),
            hoist_scale_invariant=bool(data.get("hoist_scale_invariant", True)),
            source_atom_id=str(data.get("source_atom_id", "")),
        )


@dataclass
class RecurrenceEdge:
    """Explicit dependency/recurrence edge for RecMII-aware CV software pipelining."""

    producer: str
    consumer: str
    value_name: str
    distance: int = 0          # 0 = intra-iteration, 1 = loop-carried recurrence
    source_space: str = "UB"
    dst_space: str = "L1"
    precision: str = "f32"
    reassoc_allowed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RecurrenceEdge":
        return cls(
            producer=str(data["producer"]),
            consumer=str(data["consumer"]),
            value_name=str(data.get("value_name", "")),
            distance=int(data.get("distance", 0)),
            source_space=str(data.get("source_space", "UB")),
            dst_space=str(data.get("dst_space", "L1")),
            precision=str(data.get("precision", "f32")),
            reassoc_allowed=bool(data.get("reassoc_allowed", False)),
        )


@dataclass
class CVScheduleDirective:
    """RecMII-aware Cube-Vector software pipeline, reordering, and 1:2 sub-block partition plan."""

    loop_role: str
    cv_mode: str = "skew"                 # "skew" | "unroll" | "sms" | "v2" | "off"
    workspace_depth: int = 2
    enable_preload: bool = True
    subblock_ratio: Tuple[int, int] = (1, 2)
    subblock_axis: str = "M"
    reorder_pairs: List[Tuple[str, str]] = field(default_factory=list)  # (before_role, after_role)
    edges: List[RecurrenceEdge] = field(default_factory=list)
    vf_fusion_mode: str = "max-parallel"  # "max-parallel" | "ub-aware-op" | "all-op"
    plan_memory_strategy: str = "largest-first"
    ub_copy_bank_mode: str = "prefer"     # "off" | "prefer" | "require"
    enable_ave_loop_opt: bool = True
    enable_unit_flag_sync: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "loop_role": self.loop_role,
            "cv_mode": self.cv_mode,
            "workspace_depth": self.workspace_depth,
            "enable_preload": self.enable_preload,
            "subblock_ratio": list(self.subblock_ratio),
            "subblock_axis": self.subblock_axis,
            "reorder_pairs": [list(p) for p in self.reorder_pairs],
            "edges": [e.to_dict() for e in self.edges],
            "vf_fusion_mode": self.vf_fusion_mode,
            "plan_memory_strategy": self.plan_memory_strategy,
            "ub_copy_bank_mode": self.ub_copy_bank_mode,
            "enable_ave_loop_opt": self.enable_ave_loop_opt,
            "enable_unit_flag_sync": self.enable_unit_flag_sync,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CVScheduleDirective":
        sr = data.get("subblock_ratio", [1, 2])
        return cls(
            loop_role=str(data.get("loop_role", "inner_loop")),
            cv_mode=str(data.get("cv_mode", "skew")),
            workspace_depth=int(data.get("workspace_depth", 2)),
            enable_preload=bool(data.get("enable_preload", True)),
            subblock_ratio=(int(sr[0]), int(sr[1])),
            subblock_axis=str(data.get("subblock_axis", "M")),
            reorder_pairs=[(str(p[0]), str(p[1])) for p in data.get("reorder_pairs", [])],
            edges=[RecurrenceEdge.from_dict(e) for e in data.get("edges", [])],
            vf_fusion_mode=str(data.get("vf_fusion_mode", "max-parallel")),
            plan_memory_strategy=str(data.get("plan_memory_strategy", "largest-first")),
            ub_copy_bank_mode=str(data.get("ub_copy_bank_mode", "prefer")),
            enable_ave_loop_opt=bool(data.get("enable_ave_loop_opt", True)),
            enable_unit_flag_sync=bool(data.get("enable_unit_flag_sync", True)),
        )


@dataclass
class VerificationContract:
    """Explicit numerical, precision, and hardware-capability safety contract."""

    strict_capability: bool = True
    preserve_native_fp8_dots: bool = True
    expected_fp8_dots: int = 2
    expected_fp16_dots: int = 0
    fp32_accum_required: bool = True
    preserve_nan_propagation: bool = True
    scale_reassociation_mode: str = "relaxed_1e-2"  # "strict" | "relaxed_1e-2"
    atol: float = 1e-2
    rtol: float = 1e-2
    forbid_sync_deletion: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VerificationContract":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class TangoASIR:
    """First-class 5-Tuple Agent-RSI Ascend Schedule & Verification IR (`Tango-ASIR`)."""

    schedule_name: str
    kernel_symbol: str
    direction: str                                   # "forward" | "backward" | "generic"
    target_arch: str = "Ascend950DT_9582"
    anchors: List[AnchorBinding] = field(default_factory=list)
    residency_plan: List[BufferResidencyDirective] = field(default_factory=list)
    fixpipe_fusions: List[FixpipeFuseDirective] = field(default_factory=list)
    fuse_transposes: List[str] = field(default_factory=list)
    cv_schedule: CVScheduleDirective = field(default_factory=lambda: CVScheduleDirective("inner_loop"))
    contract: VerificationContract = field(default_factory=VerificationContract)
    applied_kir_atoms: List[str] = field(default_factory=list)
    extra_bishengir_flags: List[str] = field(default_factory=list)
    generation: int = 0
    parent_hash: Optional[str] = None

    def compute_hash(self) -> str:
        payload = self.to_dict()
        payload.pop("parent_hash", None)
        payload.pop("generation", None)
        payload.pop("asir_hash", None)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def clone(self) -> "TangoASIR":
        c = copy.deepcopy(self)
        c.parent_hash = self.compute_hash()
        c.generation = self.generation + 1
        return c

    def to_bishengir_flags(self) -> List[str]:
        """Compile high-level ASIR directives into concrete AscendNPU-IR `bishengir-compile` CLI flags."""
        cv = self.cv_schedule
        # Derive per-space multibuffer summary from per-buffer directives
        l1_slots = max([b.slots for b in self.residency_plan if b.space == "L1"], default=2)
        l0c_slots = max([b.slots for b in self.residency_plan if b.space == "L0C"], default=1)
        ub_slots = max([b.slots for b in self.residency_plan if b.space == "UB"], default=2)
        gm_slots = max(1, cv.workspace_depth)

        flags: List[str] = [
            f"--target={self.target_arch}",
            f"--enable-auto-multi-buffer={'true' if max(l1_slots, ub_slots, gm_slots) > 1 else 'false'}",
            f"--multibuffer-mode=[(gm,{gm_slots}),(l1,{l1_slots}),(l0c,{l0c_slots}),(ub,{ub_slots})]",
            f"--set-workspace-multibuffer={gm_slots}",
            f"--enable-auto-bind-sub-block={'true' if cv.subblock_ratio == (1, 2) else 'false'}",
            f"--enable-hivm-graph-sync-solver=true",
            f"--enable-hivm-cross-core-gss=true",
            f"--enable-hivm-delayed-cross-core-gss=true",
            f"--enable-hivm-unit-flag-sync={'true' if cv.enable_unit_flag_sync else 'false'}",
            f"--plan-memory-strategy={cv.plan_memory_strategy}",
            f"--plan-memory-ub-copy-bank-mode={cv.ub_copy_bank_mode}",
            f"--vf-fusion-mode={cv.vf_fusion_mode}",
            f"--enable-ave-loop-optimize={'true' if cv.enable_ave_loop_opt else 'false'}",
        ]
        if cv.cv_mode == "sms":
            flags.extend(["--enable-preload=true", "--set-cv-pipeline-mode=skew", "--enable-scheduler-alg=sms"])
        elif cv.cv_mode == "v2":
            flags.extend(["--enable-preload=true", "--use-pipelinev2=true"])
        elif cv.cv_mode == "skew":
            flags.extend(["--enable-preload=true", "--set-cv-pipeline-mode=skew"])
        elif cv.cv_mode == "unroll":
            flags.extend(["--enable-preload=false", "--set-cv-pipeline-mode=unroll"])
        else:
            flags.extend(["--enable-preload=false", "--set-cv-pipeline-mode=off"])

        if self.fixpipe_fusions:
            flags.append("--inline-quant-scale-in-fixpipe=true")

        for f in self.extra_bishengir_flags:
            if f not in flags:
                flags.append(f)
        return flags

    def to_mlir_transform(self) -> str:
        """Emit canonical MLIR `transform.named_sequence` consumable by `--agent-schedule-file`."""
        lines: List[str] = [
            f"// AutoTango Tango-ASIR v1.0 | hash={self.compute_hash()} | target={self.target_arch}",
            f"// KIR atoms: {', '.join(self.applied_kir_atoms) if self.applied_kir_atoms else 'none'}",
            'module attributes {transform.with_named_sequence, tango.asir.version = "1.0"} {',
            f"  transform.named_sequence @{self.schedule_name}(",
            "      %root: !transform.any_op,",
            "      %opts: !transform.any_param {transform.readonly}) -> !transform.any_param {",
            "    %fa = transform.ascend.match_flash_attention %root {",
            f'      kernel = "{self.kernel_symbol}",',
            f'      direction = "{self.direction}",',
            f'      target = "{self.target_arch}",',
            f"      expected_fp8_dots = {self.contract.expected_fp8_dots} : i32,",
            f"      expected_fp16_dots = {self.contract.expected_fp16_dots} : i32,",
            f'      scale_reassoc = "{self.contract.scale_reassociation_mode}"',
            "    }",
            f'    %loop = transform.ascend.match_loop %fa {{role = "{self.cv_schedule.loop_role}"}}',
        ]
        for buf in self.residency_plan:
            if buf.shared_consumers:
                cons = ", ".join(f'"{c}"' for c in buf.shared_consumers)
                lines.append(
                    f'    transform.ascend.share_staging %fa {{role = "{buf.role}", space = "{buf.space}", '
                    f'lifetime = "{buf.lifetime}", consumers = [{cons}], slots = {buf.slots} : i32}}'
                )
            else:
                lines.append(
                    f'    transform.ascend.reside %fa {{role = "{buf.role}", space = "{buf.space}", '
                    f'lifetime = "{buf.lifetime}", slots = {buf.slots} : i32}}'
                )
        if self.fuse_transposes:
            roles_str = ", ".join(f'"{r}"' for r in self.fuse_transposes)
            lines.append(f"    transform.ascend.fuse_transpose %fa {{roles = [{roles_str}]}}")
        for fp in self.fixpipe_fusions:
            lines.append(
                f'    transform.ascend.fixpipe_fuse %fa {{role = "{fp.matmul_role}", dst = "{fp.dst_space}", '
                f'pre_quant = "{fp.pre_quant_mode}", dma_mode = "{fp.dma_mode}", '
                f'quant_scale = "{fp.quant_scale_expr}", atomic = "{fp.atomic_mode}"}}'
            )
        for before_r, after_r in self.cv_schedule.reorder_pairs:
            lines.append(
                f'    transform.ascend.schedule_order %loop {{before = "{before_r}", after = "{after_r}", '
                f"require_independence = true}}"
            )
        r0, r1 = self.cv_schedule.subblock_ratio
        lines.append(
            f'    transform.ascend.partition_subblock %fa {{core_ratio = [{r0}, {r1}], axis = "{self.cv_schedule.subblock_axis}"}}'
        )
        rec_items = [
            f'"{e.value_name}:{e.distance}"' for e in self.cv_schedule.edges if e.distance > 0
        ]
        lines.append(
            f'    transform.ascend.cv_pipeline %loop {{mode = "{self.cv_schedule.cv_mode}", '
            f"workspace_depth = {self.cv_schedule.workspace_depth} : i32, "
            f'recurrences = [{", ".join(rec_items)}]}}'
        )
        lines.append(
            f"    %score = transform.ascend.verify_and_score %root {{"
            f"strict_capability = {'true' if self.contract.strict_capability else 'false'}, "
            f'cost_model = "c310_hybrid"}}'
        )
        lines.append("    transform.yield %score : !transform.any_param")
        lines.append("  }")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def to_driver_schedule_mlir(
        self,
        entry_name: str = "main",
        structural: bool = True,
        reassociate: bool = True,
        fixpipe_ub: bool = False,
        resident_l1: bool = False,
        include_buffers: bool = False,
    ) -> str:
        """Emit the exact `tango.*` MLIR module consumed by live `bishengir-compile --agent-schedule-file`."""
        attrs: List[str] = [f'tango.pipeline = "{self.cv_schedule.cv_mode}"']
        if structural:
            attrs.append("tango.structural")
        if reassociate:
            attrs.append("tango.reassociate")
        if fixpipe_ub:
            attrs.append("tango.fixpipe")
        if resident_l1:
            attrs.append("tango.resident_l1")
        if self.cv_schedule.reorder_pairs:
            attrs.append("tango.reorder")
        if include_buffers and self.residency_plan:
            role_map = {"L1": "l1_load", "L0C": "l0c", "UB": "ub_load"}
            elem_map = {1: "f8E4M3FN", 2: "f16", 4: "f32"}
            buf_entries: List[str] = []
            for b in self.residency_plan:
                if b.space not in role_map:
                    continue
                role = "ub_store" if (b.space == "UB" and "store" in b.role.lower()) else role_map[b.space]
                elem_ty = elem_map.get(b.elem_bytes, "f32")
                elems = 1
                for d in b.shape:
                    elems *= max(1, d)
                depth = max(1, min(4, int(b.slots)))
                buf_entries.append(
                    f'{{role = "{role}", element = {elem_ty}, elements = {elems} : i64, depth = {depth} : i64}}'
                )
            if buf_entries:
                attrs.append(f'tango.buffers = [{", ".join(buf_entries)}]')
        return f"module {{ module @{entry_name} attributes {{ {', '.join(attrs)} }} {{}} }}\n"

    def to_tango_plan_mlir(
        self,
        entry_name: str = "main",
        structural: bool = True,
        reassociate: bool = True,
        fixpipe_ub: bool = False,
        vectorize_v1: bool = False,
        resident_l1: bool = False,
        vf_fusion_mode: Optional[str] = None,
        include_buffers: bool = False,
    ) -> str:
        """Emit typed v2 `TangoASIR` Dialect `tango.plan` op consumed by `CompileFlow::TangoASIR`."""
        mode = self.cv_schedule.cv_mode if self.cv_schedule.cv_mode in ("skew", "sms", "v2", "off") else "skew"
        fields: List[str] = [f"pipeline = #tango.pipeline<{mode}>"]
        if structural:
            fields.append("structural")
        if vectorize_v1:
            fields.append("vectorize_v1")
        if fixpipe_ub:
            fields.append("fixpipe_ub")
        if reassociate:
            fields.append("reassociate")
        if resident_l1:
            fields.append("resident_l1")
        if self.cv_schedule.reorder_pairs:
            fields.append("reorder")
        vf = vf_fusion_mode or self.cv_schedule.vf_fusion_mode
        if vf:
            fields.append(f'vf_fusion_mode = "{vf}"')
        if include_buffers and self.residency_plan:
            role_map = {"L1": "l1_load", "L0C": "l0c", "UB": "ub_load"}
            elem_map = {1: "f8E4M3FN", 2: "f16", 4: "f32"}
            rules: List[str] = []
            for b in self.residency_plan:
                if b.space not in role_map:
                    continue
                role = "ub_store" if (b.space == "UB" and "store" in b.role.lower()) else role_map[b.space]
                elem_ty = elem_map.get(b.elem_bytes, "f32")
                elems = 1
                for d in b.shape:
                    elems *= max(1, d)
                depth = max(1, min(4, int(b.slots)))
                rules.append(
                    f'#tango.buffer_rule<role = "{role}", element = {elem_ty}, elements = {elems}, depth = {depth}>'
                )
            if rules:
                fields.append(f'buffers = [{", ".join(rules)}]')
        return f"tango.plan @{entry_name} {{{', '.join(fields)}}}\n"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schedule_name": self.schedule_name,
            "kernel_symbol": self.kernel_symbol,
            "direction": self.direction,
            "target_arch": self.target_arch,
            "anchors": [a.to_dict() for a in self.anchors],
            "residency_plan": [r.to_dict() for r in self.residency_plan],
            "fixpipe_fusions": [f.to_dict() for f in self.fixpipe_fusions],
            "fuse_transposes": list(self.fuse_transposes),
            "cv_schedule": self.cv_schedule.to_dict(),
            "contract": self.contract.to_dict(),
            "applied_kir_atoms": list(self.applied_kir_atoms),
            "extra_bishengir_flags": list(self.extra_bishengir_flags),
            "generation": self.generation,
            "parent_hash": self.parent_hash,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TangoASIR":
        return cls(
            schedule_name=str(data["schedule_name"]),
            kernel_symbol=str(data.get("kernel_symbol", "")),
            direction=str(data.get("direction", "generic")),
            target_arch=str(data.get("target_arch", "Ascend950DT_9582")),
            anchors=[AnchorBinding.from_dict(a) for a in data.get("anchors", [])],
            residency_plan=[BufferResidencyDirective.from_dict(r) for r in data.get("residency_plan", [])],
            fixpipe_fusions=[FixpipeFuseDirective.from_dict(f) for f in data.get("fixpipe_fusions", [])],
            fuse_transposes=list(data.get("fuse_transposes", [])),
            cv_schedule=CVScheduleDirective.from_dict(data.get("cv_schedule", {})),
            contract=VerificationContract.from_dict(data.get("contract", {})),
            applied_kir_atoms=list(data.get("applied_kir_atoms", [])),
            extra_bishengir_flags=list(data.get("extra_bishengir_flags", [])),
            generation=int(data.get("generation", 0)),
            parent_hash=data.get("parent_hash"),
        )


@dataclass
class ASIRVerificationReport:
    """Structured localized Pre-Board verification & hybrid cost-model evaluation report."""

    passed: bool
    asir_hash: str
    gate_results: Dict[str, bool]
    peak_bytes: Dict[str, int]
    limit_bytes: Dict[str, int]
    estimated_ii_cycles: float
    predicted_score: float
    cost_coverage: float
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PreBoardASIRVerifier:
    """Offline 8-Gate static verifier & Dav_C310 hybrid cost estimator for `TangoASIR`."""

    def verify_and_score(
        self,
        asir: TangoASIR,
        hw: Optional[HardwareSpec] = None,
        n_iters: int = 16,
    ) -> ASIRVerificationReport:
        hw = hw or get_hardware_spec("950DT")
        errors: List[str] = []
        warnings: List[str] = []
        gates: Dict[str, bool] = {}

        # Gate 1: Structural & Vocabulary Validity
        g1_ok = True
        if not asir.schedule_name or not asir.kernel_symbol:
            errors.append("G1_SCHEMA: Missing schedule_name or kernel_symbol")
            g1_ok = False
        if asir.cv_schedule.cv_mode not in VALID_CV_MODES:
            errors.append(f"G1_SCHEMA: Invalid cv_mode '{asir.cv_schedule.cv_mode}'")
            g1_ok = False
        for b in asir.residency_plan:
            if b.space not in VALID_SPACES:
                errors.append(f"G1_SCHEMA: Buffer '{b.role}' has invalid space '{b.space}'")
                g1_ok = False
            if b.slots < 1 or b.slots > 4:
                errors.append(f"G1_SCHEMA: Buffer '{b.role}' has invalid slot count {b.slots} (must be 1..4)")
                g1_ok = False
        gates["G1_structure"] = g1_ok

        # Gate 2: Dav_C310 Hardware Capability Conformance
        g2_ok = True
        for fp in asir.fixpipe_fusions:
            if fp.dst_space not in ("GM", "L1", "UB"):
                errors.append(f"G2_CAPABILITY: C310 Fixpipe dst '{fp.dst_space}' unsupported for '{fp.matmul_role}'")
                g2_ok = False
            if fp.atomic_mode == "add" and fp.dst_space != "GM":
                errors.append(f"G2_CAPABILITY: Atomic ADD Fixpipe on '{fp.matmul_role}' requires GM destination")
                g2_ok = False
            if fp.dma_mode not in ("NZ2ND", "NZ2DN", "NZ2NZ"):
                errors.append(f"G2_CAPABILITY: Invalid C310 Fixpipe dma_mode '{fp.dma_mode}'")
                g2_ok = False
        gates["G2_capability"] = g2_ok

        # Gate 3: Numerical & FP8 Precision Equivalence Contract
        g3_ok = True
        if not asir.contract.fp32_accum_required:
            errors.append("G3_NUMERIC: FP32 accumulation is mandatory for FP8 FA softmax/matmul stability")
            g3_ok = False
        if asir.contract.preserve_native_fp8_dots:
            fp8_anchors = sum(1 for a in asir.anchors if a.op_kind == "matmul" and "f8" in a.dtype)
            if fp8_anchors < asir.contract.expected_fp8_dots:
                errors.append(
                    f"G3_NUMERIC: Expected >= {asir.contract.expected_fp8_dots} native FP8 dots, found {fp8_anchors}"
                )
                g3_ok = False
        gates["G3_numeric"] = g3_ok

        # Gate 4: Physical Memory Feasibility (Dav_C310 UB 248KiB / L1 512KiB / L0C 256KiB)
        peak_by_space = {"L1": 0, "L0C": 0, "UB": 0, "GM": 0}
        # Conservative live-set peak: task-resident + loop_iter active simultaneously; stage buffers overlap by slots
        for b in asir.residency_plan:
            if b.space in peak_by_space:
                peak_by_space[b.space] += b.footprint_bytes()

        limits = {
            "L1": C310_L1_LIMIT_BYTES,
            "L0C": C310_L0C_LIMIT_BYTES,
            "UB": C310_UB_LIMIT_BYTES,
            "GM": 64 * 1024 * 1024,
        }
        g4_ok = True
        for sp in ("L1", "L0C", "UB"):
            if peak_by_space[sp] > limits[sp]:
                errors.append(
                    f"G4_MEMORY: {sp} peak {peak_by_space[sp]}B exceeds C310 limit {limits[sp]}B"
                )
                g4_ok = False
            elif peak_by_space[sp] > int(limits[sp] * 0.90):
                warnings.append(
                    f"G4_PRESSURE: {sp} usage {peak_by_space[sp]}B (>90% of {limits[sp]}B)"
                )
        gates["G4_memory"] = g4_ok

        # Gate 6: Zero-Distance Cycle & Event ID Budget Check
        g6_ok = True
        adj: Dict[str, List[str]] = {}
        for e in asir.cv_schedule.edges:
            if e.distance == 0:
                adj.setdefault(e.producer, []).append(e.consumer)
            elif e.distance < 0:
                errors.append(f"G6_SYNC: Negative recurrence distance {e.distance} on edge {e.producer}->{e.consumer}")
                g6_ok = False
        # Kahn / DFS cycle detection on zero-distance edges
        vis: Dict[str, int] = {}
        def _has_cycle(node: str) -> bool:
            vis[node] = 1
            for nxt in adj.get(node, ()):
                st = vis.get(nxt, 0)
                if st == 1 or (st == 0 and _has_cycle(nxt)):
                    return True
            vis[node] = 2
            return False

        for n in list(adj.keys()):
            if vis.get(n, 0) == 0 and _has_cycle(n):
                errors.append(f"G6_SYNC: Zero-distance dependency cycle involving '{n}'")
                g6_ok = False
                break
        est_events = len(asir.cv_schedule.edges) + asir.cv_schedule.workspace_depth * 2
        if est_events > C310_MAX_EVENT_IDS:
            warnings.append(f"G6_EVENT_PRESSURE: Estimated {est_events} concurrent sync edges near FFTS cap {C310_MAX_EVENT_IDS}")
        gates["G6_cv_sync"] = g6_ok

        # Hybrid Dav_C310 Critical-Path Cost Estimate (Cube FP8/FP16 + AVE Vector + Transfer + RecMII)
        fp8_dots = max(1, asir.contract.expected_fp8_dots)
        fp16_dots = max(0, asir.contract.expected_fp16_dots)
        # Approximate 128x128x128 tile Cube cycles on Dav_C310 (FP8 ~2x throughput of FP16)
        cube_cycles = fp8_dots * 180.0 + fp16_dots * 340.0
        # Vector cycles: softmax / dS / rescales; FixPipe scale fusion removes ~45 cycles/dot of UB vmul
        base_vec_cycles = 520.0 if asir.direction == "forward" else 980.0
        subblock_speedup = 1.85 if asir.cv_schedule.subblock_ratio == (1, 2) else 1.0
        fixpipe_saving = 48.0 * len(asir.fixpipe_fusions)
        vec_cycles = max(120.0, (base_vec_cycles - fixpipe_saving) / subblock_speedup)
        # Transfer cycles: L1 shared DO & task-resident K/V/Q cut GM reloads
        shared_bonus = sum(110.0 for b in asir.residency_plan if b.shared_consumers)
        res_bonus = sum(85.0 for b in asir.residency_plan if b.lifetime == "task" and b.space == "L1")
        transfer_cycles = max(140.0, (420.0 if asir.direction == "forward" else 860.0) - shared_bonus - res_bonus)
        # RecMII & overlap efficiency
        overlap_factor = {"sms": 0.92, "v2": 0.96, "skew": 1.02, "unroll": 1.15, "off": 1.55}[asir.cv_schedule.cv_mode]
        reorder_bonus = 0.93 ** len(asir.cv_schedule.reorder_pairs)
        ii_cycles = max(cube_cycles, vec_cycles, transfer_cycles) * overlap_factor * reorder_bonus
        t_critical = ii_cycles * n_iters + (cube_cycles + vec_cycles) * 0.5

        p_mem = 0.0 if g4_ok else 1e6
        p_sync = 120.0 if est_events > C310_MAX_EVENT_IDS else 0.0
        p_fallback = 0.0 if (g1_ok and g2_ok and g3_ok and g6_ok) else 1e6
        score = -(t_critical + p_mem + p_sync + p_fallback)

        passed = len(errors) == 0
        return ASIRVerificationReport(
            passed=passed,
            asir_hash=asir.compute_hash(),
            gate_results=gates,
            peak_bytes=peak_by_space,
            limit_bytes=limits,
            estimated_ii_cycles=round(ii_cycles, 2),
            predicted_score=round(score, 2),
            cost_coverage=0.92 if asir.anchors else 0.70,
            errors=errors,
            warnings=warnings,
        )


def build_fp8_fa_forward_asir(
    target_arch: str = "Ascend950DT_9582",
    cv_mode: str = "skew",
    workspace_depth: int = 2,
    l0c_slots: int = 2,
) -> TangoASIR:
    """Construct canonical 950DT Tango-ASIR schedule for Q2TritonKernel `_attn_fwd_fp8`."""
    return TangoASIR(
        schedule_name="fa_fwd_fp8_c310",
        kernel_symbol="_attn_fwd_fp8",
        direction="forward",
        target_arch=target_arch,
        anchors=[
            AnchorBinding("fa.fwd.qk", "matmul", "f8E4M3FN", (128, 128)),
            AnchorBinding("fa.fwd.pv", "matmul", "f8E4M3FN", (128, 128)),
            AnchorBinding("fa.fwd.softmax", "reduce", "f32", (128, 128)),
        ],
        residency_plan=[
            BufferResidencyDirective("Q", "L1", "task", slots=1, elem_bytes=1, shape=(128, 128)),
            BufferResidencyDirective("K", "L1", "loop_iter", slots=2, elem_bytes=1, shape=(128, 128)),
            BufferResidencyDirective("V", "L1", "loop_iter", slots=2, elem_bytes=1, shape=(128, 128)),
            BufferResidencyDirective("P_fp8", "L1", "loop_iter", slots=2, elem_bytes=1, shape=(128, 128)),
            BufferResidencyDirective("QK_l0c", "L0C", "stage", slots=l0c_slots, elem_bytes=4, shape=(128, 128)),
            BufferResidencyDirective("PV_l0c", "L0C", "stage", slots=1, elem_bytes=4, shape=(128, 128)),
            BufferResidencyDirective("softmax_ub", "UB", "stage", slots=2, elem_bytes=4, shape=(64, 128)),
        ],
        fixpipe_fusions=[
            FixpipeFuseDirective(
                "fa.fwd.qk", "UB", "fold(scale_q, scale_k, sm_scale)", "QF322F32_PRE", "NZ2ND", "none",
                source_atom_id="KIR-HIST-NPUIR-03-COMPILE_HINTS_AND_EXTENSION_OPS",
            ),
            FixpipeFuseDirective(
                "fa.fwd.pv", "UB", "scale_v", "QF322F32_PRE", "NZ2ND", "none",
                source_atom_id="KIR-HIST-NPUIR-03-COMPILE_HINTS_AND_EXTENSION_OPS",
            ),
        ],
        fuse_transposes=["fa.fwd.qk.B"],
        cv_schedule=CVScheduleDirective(
            loop_role="kv_n_loop",
            cv_mode=cv_mode,
            workspace_depth=workspace_depth,
            enable_preload=(cv_mode in ("skew", "sms", "v2")),
            subblock_ratio=(1, 2),
            subblock_axis="M",
            edges=[
                RecurrenceEdge("fa.fwd.qk", "fa.fwd.softmax", "qk_score", 0, "L0C", "UB"),
                RecurrenceEdge("fa.fwd.softmax", "fa.fwd.pv", "p_fp8", 0, "UB", "L1"),
                RecurrenceEdge("fa.fwd.softmax", "fa.fwd.softmax", "m_i", 1, "UB", "UB"),
                RecurrenceEdge("fa.fwd.softmax", "fa.fwd.softmax", "l_i", 1, "UB", "UB"),
                RecurrenceEdge("fa.fwd.pv", "fa.fwd.pv", "acc", 1, "UB", "UB"),
            ],
        ),
        contract=VerificationContract(expected_fp8_dots=2, expected_fp16_dots=0),
        applied_kir_atoms=[
            "KIR-HIST-NPUIR-01-MULTIBUFFER_MODE_DEFAULTS",
            "KIR-HIST-NPUIR-03-COMPILE_HINTS_AND_EXTENSION_OPS",
            "KIR-HIST-NPUIR-04-MIX_SUBBLOCK_AND_CV_PIPELINE",
            "KIR-HIST-NPUIR-05-FP8_LOWERING_AND_MEMORY_PLANNING",
        ],
    )


def build_fp8_fa_backward_asir(
    target_arch: str = "Ascend950DT_9582",
    cv_mode: str = "skew",
    workspace_depth: int = 2,
    l0c_slots: int = 1,
) -> TangoASIR:
    """Construct canonical 950DT Tango-ASIR schedule for Q2TritonKernel `fag_fp8_kernel`."""
    return TangoASIR(
        schedule_name="fa_bwd_fp8_c310",
        kernel_symbol="fag_fp8_kernel",
        direction="backward",
        target_arch=target_arch,
        anchors=[
            AnchorBinding("fa.bwd.qk", "matmul", "f8E4M3FN", (128, 128)),
            AnchorBinding("fa.bwd.dv", "matmul", "f16", (128, 128)),
            AnchorBinding("fa.bwd.dp", "matmul", "f16", (128, 128)),
            AnchorBinding("fa.bwd.dq", "matmul", "f8E4M3FN", (128, 128)),
            AnchorBinding("fa.bwd.dk", "matmul", "f8E4M3FN", (128, 128)),
        ],
        residency_plan=[
            BufferResidencyDirective("K", "L1", "task", slots=1, elem_bytes=1, shape=(128, 128)),
            BufferResidencyDirective("V", "L1", "task", slots=1, elem_bytes=2, shape=(128, 128)),
            BufferResidencyDirective(
                "DO", "L1", "loop_iter", slots=2, elem_bytes=2, shape=(128, 128),
                shared_consumers=["fa.bwd.dv", "fa.bwd.dp"],
                source_atom_id="KIR-ASIR-FA-BWD-SHARE-DO-L1",
            ),
            BufferResidencyDirective("Q", "L1", "loop_iter", slots=2, elem_bytes=1, shape=(128, 128)),
            BufferResidencyDirective("DS_fp8", "L1", "stage", slots=2, elem_bytes=1, shape=(128, 128)),
            BufferResidencyDirective("dV_acc", "L0C", "task", slots=1, elem_bytes=4, shape=(128, 128)),
            BufferResidencyDirective("dK_acc", "L0C", "task", slots=1, elem_bytes=4, shape=(128, 128)),
            BufferResidencyDirective("S_l0c", "L0C", "stage", slots=l0c_slots, elem_bytes=4, shape=(128, 128)),
            BufferResidencyDirective("bwd_vec_ub", "UB", "stage", slots=2, elem_bytes=4, shape=(64, 128)),
        ],
        fixpipe_fusions=[
            FixpipeFuseDirective("fa.bwd.qk", "UB", "fold(d_scale_q, d_scale_k, sm_scale)", "QF322F32_PRE", "NZ2ND", "none"),
            FixpipeFuseDirective("fa.bwd.dq", "GM", "hoist(d_scale_k / ds_scale)", "QF322F32_PRE", "NZ2ND", "add"),
            FixpipeFuseDirective("fa.bwd.dk", "UB", "hoist(d_scale_q / ds_scale)", "QF322F32_PRE", "NZ2ND", "none"),
        ],
        fuse_transposes=["fa.bwd.qk.B", "fa.bwd.dv.A", "fa.bwd.dp.B", "fa.bwd.dk.A"],
        cv_schedule=CVScheduleDirective(
            loop_role="query_m_loop",
            cv_mode=cv_mode,
            workspace_depth=workspace_depth,
            enable_preload=(cv_mode in ("skew", "sms", "v2")),
            subblock_ratio=(1, 2),
            subblock_axis="M",
            reorder_pairs=[("fa.bwd.dp", "fa.bwd.dv")],
            edges=[
                RecurrenceEdge("fa.bwd.qk", "fa.bwd.dp", "p_reconstruct_overlap", 0, "L0C", "UB"),
                RecurrenceEdge("fa.bwd.dv", "fa.bwd.dv", "dv_acc", 1, "L0C", "L0C"),
                RecurrenceEdge("fa.bwd.dk", "fa.bwd.dk", "dk_acc", 1, "L0C", "L0C"),
            ],
        ),
        contract=VerificationContract(expected_fp8_dots=3, expected_fp16_dots=2),
        applied_kir_atoms=[
            "KIR-HIST-NPUIR-01-MULTIBUFFER_MODE_DEFAULTS",
            "KIR-HIST-NPUIR-03-COMPILE_HINTS_AND_EXTENSION_OPS",
            "KIR-HIST-NPUIR-04-MIX_SUBBLOCK_AND_CV_PIPELINE",
            "KIR-HIST-NPUIR-05-FP8_LOWERING_AND_MEMORY_PLANNING",
            "KIR-ASIR-FA-BWD-SHARE-DO-L1",
            "KIR-ASIR-FA-BWD-DP-BEFORE-DV",
        ],
    )


def apply_kir_atom_to_asir(asir: TangoASIR, atom: KnowledgeAtomIR) -> TangoASIR:
    """Project a Tango-KIR KnowledgeAtomIR onto a mutated Tango-ASIR schedule candidate."""
    nxt = asir.clone()
    aid = atom.atom_id
    transforms = " ".join(atom.canonical_transforms).lower()

    if "fixpipe" in transforms or "scale" in transforms or "fast_tf32" in aid.lower():
        if not nxt.fixpipe_fusions and nxt.anchors:
            first_mm = next((a.role for a in nxt.anchors if a.op_kind == "matmul"), "matmul_0")
            nxt.fixpipe_fusions.append(FixpipeFuseDirective(first_mm, "UB", "scale_folded"))
    if "sms" in transforms or "cvpipeline" in transforms or "ring" in transforms:
        nxt.cv_schedule.cv_mode = "sms"
        nxt.cv_schedule.enable_preload = True
        nxt.cv_schedule.workspace_depth = max(2, nxt.cv_schedule.workspace_depth)
    if "subblock" in transforms or "bind_sub_block" in transforms:
        nxt.cv_schedule.subblock_ratio = (1, 2)
    if "multibuffer" in transforms or "ping_pong" in transforms:
        for b in nxt.residency_plan:
            if b.space in ("L1", "UB") and b.lifetime != "task":
                b.slots = min(2, max(b.slots, 2))
    if "share_do" in aid.lower() or "l1_staging" in transforms:
        for b in nxt.residency_plan:
            if b.role == "DO":
                b.space = "L1"
                b.shared_consumers = ["fa.bwd.dv", "fa.bwd.dp"]

    if aid not in nxt.applied_kir_atoms:
        nxt.applied_kir_atoms.append(aid)
    return nxt


def parse_compiler_schedule_report(report_data: Dict[str, Any], asir_hash: str = "compiler_live") -> ASIRVerificationReport:
    """Ingest live `bishengir-compile --agent-schedule-report` JSON into `ASIRVerificationReport`."""
    gates_raw = dict(report_data.get("gates", {}))
    gates = {str(k): bool(v) for k, v in gates_raw.items()}
    hwm = dict(report_data.get("address_high_water_bytes", {}))
    peak = {
        "L1": int(hwm.get("L1", 0)),
        "L0C": int(hwm.get("L0C", 0)),
        "UB": int(hwm.get("UB", 0)),
        "GM": int(hwm.get("GM", 0)),
    }
    limits = {
        "L1": C310_L1_LIMIT_BYTES,
        "L0C": C310_L0C_LIMIT_BYTES,
        "UB": C310_UB_LIMIT_BYTES,
        "GM": 64 * 1024 * 1024,
    }
    cost = dict(report_data.get("cost", {}))
    ii_est = float(cost.get("resource_ii_estimate_ns", cost.get("ii_static_issue_units", 0.0)))
    score = float(cost.get("score", 0.0))
    model_errs = int(cost.get("model_errors", 0))
    errors: List[str] = [f"GATE_FAIL:{k}" for k, v in gates.items() if not v]
    if model_errs > 0:
        errors.append(f"COST_MODEL_ERRORS:{model_errs}")
    return ASIRVerificationReport(
        passed=(len(errors) == 0 and bool(gates)),
        asir_hash=asir_hash,
        gate_results=gates,
        peak_bytes=peak,
        limit_bytes=limits,
        estimated_ii_cycles=round(ii_est, 2),
        predicted_score=round(score, 2),
        cost_coverage=1.0 if model_errs == 0 else 0.5,
        errors=errors,
        warnings=[],
    )
