"""V1.5 in-process virtual runtime verifier and evolutionary feedback hint generator.

Bridges Tango-FSIR + ``structural_lowering.structural_patches`` bundles (or explicit
``RuntimeConfig`` records) into a bounded 2-layer representative rank-0 virtual
execution, profiles the resulting ``EventTape`` through ``VirtualAscendProfiler`` and
``HardwareOpLUT``, optionally runs ``TinyNumericalGate``, and emits prioritized
``STRUCTURAL_OPERATORS`` hints driven by compute hotspots, exposed HCCL collectives,
implicit host-device syncs, silent eager fallbacks, and HBM fragmentation/OOM.

Evidence isolation: results are strictly tagged ``level="V1.5"`` and
``verified_npu=False`` and are never promoted to ``V2`` hardware evidence.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Set, Tuple

from autotango.training.contracts import FSIR, Patch, fsir_id
from autotango.training.fsir import effective_ep_etp
from autotango.training.ports import RunContext
from autotango.training.shadow_workloads import case_for
from autotango.training.storage import safe_payload
from autotango.training.structural_lowering import (
    STRUCTURAL_OPERATORS,
    active_transforms,
)

from .contracts import (
    EvolutionFeedbackHints,
    Runner,
    RuntimeConfig,
    TinyNumericalReport,
    V15VerificationResult,
    VirtualProfileReport,
)
from .contracts import (
    HardwareOpLUT as HardwareOpLUTProtocol,
)
from .op_lut import HardwareOpLUT, resolve_arch_name

_TASK_CODE_RE = re.compile(r"^(?:T0[1-6]|R0[1-5]|S(?:0[1-9]|1[0-3]))$")
_SEG_TOKEN_RE = re.compile(r"(?:seg|segments)[_=-]?(\d+)", re.IGNORECASE)

_ATTN_KEYWORDS = (
    "attention",
    "sdpa",
    "softmax",
    "bmm",
)
_FUSIBLE_HOTSPOT_KEYWORDS = (
    "rms_norm",
    "rmsnorm",
    "layer_norm",
    "rotary",
    "rope",
    "swiglu",
    "silu",
    "gelu",
    "softmax",
    "pow",
    "rsqrt",
    "mean",
    "mul",
    "add",
    "cat",
    "attention",
    "sdpa",
    "grouped_matmul",
)


def _clamp_pow2(val: int, max_pow2: int) -> int:
    if val <= 1:
        return 1
    capped = min(val, max_pow2)
    p = 1
    while (p << 1) <= capped:
        p <<= 1
    return p


def _extract_patch_signals(patch: Optional[Any]) -> Dict[str, Any]:
    """Normalize a ``structural_patches`` dict or native ``Patch`` into feature flags."""
    info: Dict[str, Any] = {
        "framework": None,
        "transforms": [],
        "target_benchmarks": [],
        "ms_cli": set(),
        "ms_hooks": [],
        "ms_features": [],
        "tt_train": {},
        "tt_par": {},
        "tt_comp": {},
        "tt_mem": {},
        "tt_rl": {},
        "tt_hooks": [],
        "five_layer": {},
    }
    if patch is None:
        return info

    if isinstance(patch, Patch):
        info["framework"] = patch.framework
        info["ms_cli"] = {str(x) for x in patch.argv}
        info["ms_hooks"] = [str(h) for h in patch.hooks]
        return info

    if not isinstance(patch, Mapping):
        raise TypeError("patch must be a structural_patches mapping, Patch, or None")

    info["framework"] = patch.get("framework")
    info["transforms"] = [
        str(op) for op in patch.get("active_transforms", ()) if str(op) in STRUCTURAL_OPERATORS
    ]
    info["target_benchmarks"] = [str(b) for b in patch.get("target_benchmarks", ())]
    info["five_layer"] = dict(patch.get("five_layer_summary") or {})

    ms = patch.get("mindspeed")
    if isinstance(ms, Mapping):
        info["ms_cli"] = {str(x) for x in ms.get("cli_args", ())}
        info["ms_hooks"] = list(ms.get("python_hooks", ()))
        info["ms_features"] = [str(f) for f in ms.get("features", ())]

    tt = patch.get("torchtitan_npu")
    if isinstance(tt, Mapping):
        ov = tt.get("recipe_overrides")
        if isinstance(ov, Mapping):
            info["tt_train"] = dict(ov.get("training") or {})
            info["tt_par"] = dict(ov.get("parallelism") or {})
            info["tt_comp"] = dict(ov.get("compile") or {})
            info["tt_mem"] = dict(ov.get("memory_and_optimizer") or {})
            info["tt_rl"] = dict(ov.get("rl_disaggregation") or {})
        info["tt_hooks"] = [str(h) for h in tt.get("python_hooks", ())]

    return info


class V15VirtualRuntimeVerifier:
    """Execute bounded 2-layer rank-0 virtual framework steps and emit V1.5 feedback."""

    def __init__(
        self,
        lut: Optional[HardwareOpLUTProtocol] = None,
        *,
        runner: Optional[Runner] = None,
        profiler_cls: Optional[Any] = None,
        tiny_gate: Optional[Any] = None,
    ) -> None:
        self.lut = lut
        self._runner = runner
        self._profiler_cls = profiler_cls
        self._tiny_gate = tiny_gate

    def _resolve_arch(self, ctx: Optional[RunContext]) -> str:
        if self.lut is not None and getattr(self.lut, "arch", None):
            return resolve_arch_name(str(self.lut.arch))
        if ctx is not None:
            for cand in (ctx.profile.arch, ctx.topology.arch):
                if cand:
                    try:
                        return resolve_arch_name(cand)
                    except ValueError:
                        continue
        return "Ascend910B2"

    def build_runtime_config(
        self,
        fsir: Optional[FSIR] = None,
        patch: Optional[Any] = None,
        *,
        ctx: Optional[RunContext] = None,
    ) -> RuntimeConfig:
        """Lower ``(fsir, patch, ctx)`` into a bounded 2-layer ``RuntimeConfig`` slice."""
        if fsir is None and patch is None:
            raise ValueError("Either config or fsir/patch must be supplied to verify()")

        if fsir is not None and patch is not None:
            identity = patch.get("fsir_id") if isinstance(patch, Mapping) else getattr(patch, "fsir_id", None)
            if identity is not None and identity != fsir_id(fsir):
                raise ValueError("patch is bound to a different FSIR")
        p_info = _extract_patch_signals(patch)
        transform_set: Set[str] = set(p_info["transforms"])
        if fsir is not None:
            transform_set.update(active_transforms(fsir))
        transforms: Tuple[str, ...] = tuple(op for op in STRUCTURAL_OPERATORS if op in transform_set)

        framework = (
            fsir.framework
            if fsir is not None
            else (str(p_info["framework"]) if p_info["framework"] else "mindspeed")
        )
        if framework not in ("mindspeed", "torchtitan_npu"):
            raise ValueError(f"Unsupported framework {framework!r}")

        ms_cli: Set[str] = p_info["ms_cli"]
        tt_train = p_info["tt_train"]
        tt_par = p_info["tt_par"]
        tt_comp = p_info["tt_comp"]
        tt_mem = p_info["tt_mem"]
        tt_rl = p_info["tt_rl"]

        # Resolve benchmark task and document segments from ctx.profile.data_bucket / FSIR / patch.
        case = case_for(ctx.profile) if ctx is not None else None
        bucket_str = (ctx.profile.data_bucket.strip() if (ctx is not None and ctx.profile.data_bucket) else "")
        bucket_prefix = bucket_str.split(".", 1)[0] if bucket_str else ""

        segments = 4
        if case is not None:
            task = case.code
            if case.segments > 1:
                segments = case.segments
        elif _TASK_CODE_RE.fullmatch(bucket_prefix):
            task = bucket_prefix
        elif "enable_rl_actor_rollout_disagg" in transform_set or bool(tt_rl.get("enabled")):
            task = "R02"
        elif "enable_varlen_thd_packing" in transform_set or bool(tt_train.get("varlen_thd_packing")):
            task = "T03"
        elif p_info["target_benchmarks"]:
            task = str(p_info["target_benchmarks"][0])
        elif fsir is not None:
            if fsir.workload.experts > 0:
                task = "T02"
            elif fsir.parallel.pp > 1:
                task = "T04"
            else:
                task = "T01"
        else:
            task = "T01"

        if fsir is not None and fsir.options.routing_bucket:
            m = _SEG_TOKEN_RE.search(fsir.options.routing_bucket)
            if m is not None:
                segments = max(2, min(32, int(m.group(1))))

        # Extract raw geometry and parallelism from FSIR or structural_patches summary.
        if fsir is not None:
            raw_layers = int(fsir.workload.layers)
            raw_hidden = int(fsir.workload.hidden)
            raw_heads = int(fsir.workload.heads)
            raw_seq = int(fsir.workload.seq_len)
            raw_experts = int(fsir.workload.experts)
            eff_ep, _ = effective_ep_etp(fsir)
            raw_ws = int(fsir.parallel.world_size)
            raw_tp = int(fsir.parallel.tp)
            raw_pp = int(fsir.parallel.pp)
            raw_cp = int(fsir.parallel.cp)
            raw_dp = int(fsir.parallel.dp_shard) * int(fsir.parallel.dp_replicate)
        else:
            par_s = dict(p_info["five_layer"].get("parallel") or {})
            sch_s = dict(p_info["five_layer"].get("sched") or {})
            raw_layers = max(1, int(sch_s.get("stages", 2)))
            raw_hidden = 512
            raw_heads = 8
            raw_seq = max(256, min(512, int(sch_s.get("micro_tokens", 512))))
            raw_ws = max(1, int(par_s.get("world_size", 2)))
            raw_tp = max(1, int(par_s.get("tp", 1)))
            raw_pp = max(1, int(par_s.get("pp", 1)))
            raw_cp = max(1, int(par_s.get("cp", 1)))
            eff_ep = max(1, int(par_s.get("ep", 1)))
            raw_experts = 8 if eff_ep > 1 else 0
            raw_dp = max(1, int(par_s.get("dp_shard", 1)) * int(par_s.get("dp_replicate", 1)))

        moe = bool(
            raw_experts > 0
            or eff_ep > 1
            or "--moe-grouped-gemm" in ms_cli
            or "--moe-alltoall-overlap-comm" in ms_cli
            or "--moe-fb-overlap" in ms_cli
        )

        # Representative 2-layer bounded slice preserving active parallel axes without huge execution.
        tp = _clamp_pow2(raw_tp, 4)
        pp = 2 if raw_pp > 1 else 1
        cp = 2 if raw_cp > 1 else 1
        ep = _clamp_pow2(eff_ep, 4) if (moe and eff_ep > 1) else 1
        layers = 2 if (raw_layers >= 2 or pp > 1) else 1

        if raw_ws <= 16 and raw_tp == tp and raw_pp == pp and raw_cp == cp and (not moe or eff_ep == ep):
            world_size = max(1, raw_ws)
        else:
            dp_slice = 2 if raw_dp > 1 else 1
            world_size = max(dp_slice * tp * pp * cp, ep * pp)
            if raw_ws > 1 and world_size < 2:
                world_size = 2

        # Bound hidden/heads/seq_len while preserving exact head/TP/RoPE/segment divisibility.
        target_heads = min(max(raw_heads, tp), 8)
        if target_heads % tp != 0:
            target_heads = ((target_heads + tp - 1) // tp) * tp
        raw_head_dim = max(2, raw_hidden // max(1, raw_heads))
        head_dim = min(raw_head_dim, 64)
        if head_dim % 2 != 0:
            head_dim += 1
        hidden = target_heads * head_dim
        if hidden > 512:
            head_dim = max(16, (512 // target_heads // 2) * 2)
            hidden = target_heads * head_dim

        seq_unit = max(1, segments * tp * cp * 2)
        capped_seq = min(max(raw_seq, seq_unit), max(512, seq_unit))
        seq_len = max(seq_unit, (capped_seq // seq_unit) * seq_unit)

        # Map structural transforms, FSIR options, and framework patch overrides to RuntimeConfig flags.
        fused = bool(
            "enable_fused_ascend_kernels" in transform_set
            or "--use-flash-attn" in ms_cli
            or "--use-fused-rmsnorm" in ms_cli
            or "--use-fused-swiglu" in ms_cli
            or tt_comp.get("fused_rmsnorm_rope_swiglu_fa")
            or (fsir is not None and fsir.options.grouped_gemm)
        )
        overlap = bool(
            "enable_dist_opt_overlap" in transform_set
            or "enable_graph_auto_ep_overlap" in transform_set
            or "enable_rl_actor_rollout_disagg" in transform_set
            or "--overlap-grad-reduce" in ms_cli
            or "--overlap-param-gather" in ms_cli
            or "--moe-alltoall-overlap-comm" in ms_cli
            or "--moe-fb-overlap" in ms_cli
            or tt_par.get("async_grad_rs_ag_overlap")
            or tt_comp.get("ep_overlap") == "auto"
            or (
                fsir is not None
                and (fsir.graph.ep_overlap != "off" or fsir.graph.cp_overlap or fsir.options.moe_overlap)
            )
        )
        packed = bool(
            "enable_varlen_thd_packing" in transform_set
            or "--reset-attention-mask" in ms_cli
            or tt_train.get("varlen_thd_packing")
        )
        mc2 = bool(
            tp > 1
            and (
                "--use-ascend-mc2" in ms_cli
                or (fsir is not None and (fsir.options.tp_mc2 or fsir.options.moe_mc2))
                or ("enable_graph_auto_ep_overlap" in transform_set and framework == "mindspeed" and not moe)
            )
        )
        sequence_parallel = bool(
            tp > 1
            and (
                mc2
                or "--sequence-parallel" in ms_cli
                or (fsir is not None and fsir.options.sequence_parallel)
            )
        )
        recompute = bool(
            "enable_selective_recompute_and_vopt" in transform_set
            or "--recompute-granularity" in ms_cli
            or "--virtual-optimizer" in ms_cli
            or tt_mem.get("activation_remat") not in (None, "none")
            or tt_mem.get("virtual_optimizer")
            or (fsir is not None and (fsir.sched.recompute != "none" or fsir.options.virtual_optimizer))
        )
        graph = bool(
            (fsir is not None and fsir.graph.mode in ("compile", "graph_trainer"))
            or (
                framework == "torchtitan_npu"
                and (
                    "enable_graph_auto_ep_overlap" in transform_set
                    or (tt_comp.get("mode") == "graph_trainer" and bool(transform_set))
                )
            )
        )
        mindspeed_patch = bool(
            framework == "mindspeed"
            and (bool(transform_set) or bool(ms_cli) or bool(p_info["ms_hooks"]) or bool(p_info["ms_features"]))
        )

        seed = int(ctx.seed) if ctx is not None else 17
        arch = self._resolve_arch(ctx)
        capacity_bytes = (
            int(ctx.topology.hbm_bytes)
            if (ctx is not None and ctx.topology.hbm_bytes > 0)
            else (64 << 30)
        )

        return RuntimeConfig(
            framework=framework,
            task=task,
            world_size=world_size,
            tp=tp,
            pp=pp,
            ep=ep,
            cp=cp,
            hidden=hidden,
            heads=target_heads,
            seq_len=seq_len,
            layers=layers,
            segments=segments,
            fused=fused,
            overlap=overlap,
            packed=packed,
            mc2=mc2,
            sequence_parallel=sequence_parallel,
            recompute=recompute,
            moe=moe,
            graph=graph,
            inject_sync=False,
            inject_fallback=False,
            mindspeed_patch=mindspeed_patch,
            seed=seed,
            arch=arch,
            capacity_bytes=capacity_bytes,
        )

    def derive_hints(
        self,
        profile: VirtualProfileReport,
        config: RuntimeConfig,
        tiny: Optional[TinyNumericalReport] = None,
    ) -> EvolutionFeedbackHints:
        """Synthesize prioritized ``STRUCTURAL_OPERATORS`` from V1.5 runtime bottlenecks."""
        scores: Dict[str, float] = {op: 0.0 for op in STRUCTURAL_OPERATORS}
        reasons: List[str] = []

        step_ms = max(1e-6, float(profile.step_time_ms))
        comp_ms = max(0.0, float(profile.compute_ms))
        exposed_ms = max(0.0, float(profile.exposed_comm_ms))
        mem = profile.memory
        bn = profile.bottlenecks
        cap = max(1, int(config.capacity_bytes))
        hbm_util = float(mem.peak_reserved_bytes) / float(cap)

        # 1. Memory capacity, OOM, and caching-allocator fragmentation.
        if mem.oom:
            scores["enable_selective_recompute_and_vopt"] += 130.0
            reasons.append(
                f"HBM OOM at peak_reserved={mem.peak_reserved_bytes}B (capacity={cap}B); "
                "prioritize enable_selective_recompute_and_vopt."
            )
        elif hbm_util >= 0.65 or (mem.fragmentation_ratio >= 0.25 and hbm_util >= 0.15):
            scores["enable_selective_recompute_and_vopt"] += (
                40.0 + 65.0 * max(mem.fragmentation_ratio, hbm_util - 0.35)
            )
            reasons.append(
                f"High memory pressure/fragmentation (fragmentation_ratio={mem.fragmentation_ratio:.3f}, "
                f"reserved_util={hbm_util:.3f}); recommend selective recompute and VirtualOptimizer."
            )

        # 2. Silent eager fallbacks.
        if bn.silent_fallbacks:
            fb_preview = ", ".join(bn.silent_fallbacks[:3])
            scores["enable_fused_ascend_kernels"] += 95.0
            scores["enable_graph_auto_ep_overlap"] += 35.0
            reasons.append(
                f"Silent eager fallback detected on [{fb_preview}]; "
                "restore Ascend fused kernel path via enable_fused_ascend_kernels."
            )

        # 3. Implicit host-device synchronizations (.item(), stream blocking) and host-bound stalls.
        host_share = max(0.0, float(profile.host_bound_ms)) / step_ms
        if bn.implicit_syncs or host_share >= 0.12:
            sync_preview = ", ".join(bn.implicit_syncs[:3]) if bn.implicit_syncs else "host_dispatch_bound"
            scores["enable_graph_auto_ep_overlap"] += 85.0 if bn.implicit_syncs else 40.0 * host_share
            scores["enable_fused_ascend_kernels"] += 40.0 if bn.implicit_syncs else 20.0 * host_share
            reasons.append(
                f"Implicit sync / host stall [{sync_preview}] (host_bound_ms={profile.host_bound_ms:.3f}); "
                "capture static graph overlap and consolidate kernel launches."
            )

        # 4. Exposed HCCL communication segments.
        exposed_share = exposed_ms / step_ms
        if exposed_ms > 0.0 or bn.exposed_segments:
            seg_names = [name.lower() for name, _ in bn.exposed_segments]
            seg_preview = ", ".join(f"{n}:{ms:.3f}ms" for n, ms in bn.exposed_segments[:3]) or f"{exposed_ms:.3f}ms"
            has_ep_or_a2a = config.moe or config.ep > 1 or any(
                "all_to_all" in n or "alltoall" in n for n in seg_names
            )
            has_tp_comm = config.tp > 1 and not config.mc2
            has_dp_comm = (config.world_size > config.tp * config.pp) or any(
                k in n for n in seg_names for k in ("reduce_scatter", "all_gather", "all_reduce", "allreduce")
            )

            if has_ep_or_a2a or has_tp_comm:
                scores["enable_graph_auto_ep_overlap"] += 32.0 + 80.0 * exposed_share
            if has_dp_comm:
                scores["enable_dist_opt_overlap"] += 30.0 + 78.0 * exposed_share
            if not (has_ep_or_a2a or has_tp_comm or has_dp_comm):
                scores["enable_dist_opt_overlap"] += 25.0 + 60.0 * exposed_share

            reasons.append(
                f"Exposed HCCL collectives [{seg_preview}] (exposed_comm_ms={exposed_ms:.3f}, "
                f"overlap_ratio={profile.comm_overlap_ratio:.3f}); overlap comm with compute."
            )

        # 5. Operator compute hotspots & fusion hit rate.
        hot_total = sum(max(0.0, ms) for _, ms in bn.hot_ops) or max(1e-6, comp_ms)
        fusible_hot_ms = sum(
            max(0.0, ms)
            for name, ms in bn.hot_ops
            if any(k in name.lower() for k in _FUSIBLE_HOTSPOT_KEYWORDS)
        )
        attn_hot_ms = sum(
            max(0.0, ms)
            for name, ms in bn.hot_ops
            if any(k in name.lower() for k in _ATTN_KEYWORDS)
        )
        fusible_share = min(1.0, fusible_hot_ms / hot_total)
        attn_share = min(1.0, attn_hot_ms / hot_total)

        if profile.fusion_hit_rate < 0.75 or fusible_share >= 0.20:
            top_hot = ", ".join(f"{n}:{ms:.3f}ms" for n, ms in bn.hot_ops[:3])
            scores["enable_fused_ascend_kernels"] += (
                42.0 * (1.0 - min(1.0, max(0.0, profile.fusion_hit_rate))) + 28.0 * fusible_share
            )
            if top_hot:
                reasons.append(
                    f"Compute hotspots [{top_hot}] with fusion_hit_rate={profile.fusion_hit_rate:.3f}; "
                    "fuse RMSNorm/RoPE/SwiGLU/FA/GroupedGEMM kernels."
                )

        if not config.packed and (config.task == "T03" or attn_share >= 0.22):
            scores["enable_varlen_thd_packing"] += (72.0 if config.task == "T03" else 20.0) + 45.0 * attn_share
            reasons.append(
                f"Attention/sequence padding share={attn_share:.3f} on task={config.task}; "
                "pack variable-length documents into THD layout."
            )

        # 6. Pipeline bubble / RL actor-rollout disaggregation.
        bubble_share = max(0.0, float(profile.bubble_ms)) / step_ms
        if config.task.startswith("R") or bubble_share >= 0.12:
            scores["enable_rl_actor_rollout_disagg"] += (
                (75.0 if config.task.startswith("R") else 18.0) + 45.0 * bubble_share
            )
            reasons.append(
                f"Stage/RL bubble_ms={profile.bubble_ms:.3f} on task={config.task}; "
                "consider async actor-rollout pipeline disaggregation."
            )

        if tiny is not None and not tiny.passed:
            reasons.append(
                f"TinyNumericalGate failed (loss_diff={tiny.loss_diff:.3e}, "
                f"doc_output_diff={tiny.doc_output_diff:.3e}, detail={tiny.detail or 'mismatch'})."
            )

        # Attenuate already-active transforms unless their target pathology remains unresolved.
        if config.fused and not bn.silent_fallbacks:
            scores["enable_fused_ascend_kernels"] *= 0.10
        if config.packed:
            scores["enable_varlen_thd_packing"] *= 0.10
        if config.recompute and not mem.oom and mem.fragmentation_ratio < 0.25:
            scores["enable_selective_recompute_and_vopt"] *= 0.12
        if config.overlap and exposed_share < 0.20:
            scores["enable_dist_opt_overlap"] *= 0.15
        if (config.graph or config.mc2) and not bn.implicit_syncs and exposed_share < 0.20:
            scores["enable_graph_auto_ep_overlap"] *= 0.15

        # Order active positive recommendations strictly from STRUCTURAL_OPERATORS.
        canonical_idx = {op: idx for idx, op in enumerate(STRUCTURAL_OPERATORS)}
        ranked = [
            op
            for op, sc in sorted(
                scores.items(),
                key=lambda item: (-round(item[1], 6), canonical_idx[item[0]]),
            )
            if sc > 0.0
        ]
        if not ranked:
            ranked = [STRUCTURAL_OPERATORS[2]]  # default fallback: enable_fused_ascend_kernels
            reasons.append("Step execution clean; keep Ascend fused kernel path prioritized.")

        hints = EvolutionFeedbackHints(
            priorities=tuple(ranked),
            reasons=tuple(reasons),
        )
        safe_payload(hints)
        return hints

    def verify(
        self,
        fsir: Optional[FSIR] = None,
        patch: Optional[Any] = None,
        *,
        config: Optional[RuntimeConfig] = None,
        ctx: Optional[RunContext] = None,
        steps: int = 2,
        tiny: bool = True,
        export_trace: Optional[Any] = None,
    ) -> V15VerificationResult:
        """Run real rank-0 virtual PyTorch pattern execution, profiling, and numerical gate."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")

        if config is not None:
            if not isinstance(config, RuntimeConfig):
                raise TypeError("config must be a RuntimeConfig instance")
            runtime_cfg = config
        else:
            runtime_cfg = self.build_runtime_config(fsir=fsir, patch=patch, ctx=ctx)

        active_lut: HardwareOpLUTProtocol = (
            self.lut if self.lut is not None else HardwareOpLUT(runtime_cfg.arch)
        )

        if self._runner is not None:
            runner = self._runner
        else:
            from . import RealFrameworkVirtualRunner

            runner = RealFrameworkVirtualRunner()

        if self._profiler_cls is not None:
            profiler = self._profiler_cls(lut=active_lut, capacity_bytes=runtime_cfg.capacity_bytes)
        else:
            from . import VirtualAscendProfiler

            profiler = VirtualAscendProfiler(
                lut=active_lut,
                capacity_bytes=runtime_cfg.capacity_bytes,
            )

        tape = runner.run(runtime_cfg, steps=steps)
        profile_report = profiler.profile(tape, export_trace=export_trace)

        tiny_report: Optional[TinyNumericalReport] = None
        if tiny:
            if self._tiny_gate is not None:
                gate = self._tiny_gate
            else:
                from . import TinyNumericalGate

                gate = TinyNumericalGate()
            tiny_report = gate.check(runtime_cfg)

        hints = self.derive_hints(profile_report, runtime_cfg, tiny_report)
        passed = bool(
            not profile_report.memory.oom
            and profile_report.op_count > 0
            and math.isfinite(profile_report.step_time_ms)
            and profile_report.step_time_ms > 0.0
            and (tiny_report is None or tiny_report.passed)
        )

        return V15VerificationResult(
            passed=passed,
            profile=profile_report,
            tiny=tiny_report,
            hints=hints,
            level="V1.5",
            verified_npu=False,
        )


__all__ = [
    "V15VirtualRuntimeVerifier",
]
