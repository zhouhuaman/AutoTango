"""Zero-Dependency CANNbot-Knowledge & Ascend Skill Compiler -> Tango-KIR Atoms.

Parses YAML frontmatter, structured optimization tables, exclusion rules, and `§5.2`
falsification tables across `refs/cannbot-knowledge` and `.claude/skills`, compiling
high-value domain knowledge into sanitized, cross-DSL `KnowledgeAtomIR` entries.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotango import (
    ASSETS_DIR,
    AUTOTANGO_ROOT,
    REPO_ROOT,
    ensure_safe_write_path,
    sanitize_text,
)
from autotango.kb.genes import BackendProjection, GeneBank
from autotango.kb.kir import (
    AtomPosterior,
    BottleneckTrigger,
    KIRKnowledgeBase,
    KnowledgeAtomIR,
    SemanticSignature,
    gene_to_kir_atom,
)
from autotango.kb.seed_genes import build_seed_gene_bank

# High-priority AscendC Playbooks explicitly highlighted across 60-op & CANNbot battles
PRIORITY_PLAYBOOK_STEMS = (
    "p1_double_buffering",
    "p10_vectorized_copy",
    "p11_tail_block_handling",
    "p18_l1_7buf_resident_partition",
    "p22",
    "p29_crosscore_aic_aiv_sync",
    "p50_swiglu_fusion",
    "p61_l2_cache_optimization",
    "p69_ub_fused_vector_chain",
    "p71_matmul_ibshare_l1",
    "p100_gathermask_replacement",
    "p102_scalar_matmul_to_cv_fusion_rewrite",
    "p104_matmul_multi_core_tiling_expansion",
    "p105_matmul_l2_cache_tile_sizing",
    "p106_matmul_batch_merge_to_m",
    "p107_matmul_serpentine_traversal",
    "p109_reduction_multi_axis_tiling",
    "p110_reduction_ub_accumulator_reuse",
    "p111_sort_two_level_merge_tiling",
    "p112_elementwise_vectorized_tile_sizing",
    "p113_broadcast_aligned_tiling",
    "p114_transpose_nd_tiling_with_alignment",
    "p116_gqa_grouped_m_head_merge",
    "p137_sparse_topk_compact_gather_to_cube",
    "p140_mla_large_m_tile",
    "p143_attention_host_launch_merge",
    "a1_fp32_intermediate",
    "a2_welford_algorithm",
    "a4_pipeline_barrier",
    "a5_softmax_stability",
    "a7_index_boundary",
    "a8_quant_precision",
    "d1_mixed_precision",
    "d3_tilingkey_dispatch",
    "d5_bf16_special_handling",
)

# Algebraic transform mapping rules driven by title / tag / content cues
_TRANSFORM_INFERENCE_RULES: List[Tuple[str, str, Tuple[str, str, str]]] = [
    (
        r"double_buffer|双缓冲|pingpong|ping[-_ ]?pong|multibuffer|pipelined",
        "PipeDoubleBuffer(MTE2,VEC,MTE3)",
        (
            "T.Pipelined(num_stages=2)",
            "tl.range(..., num_stages=2)",
            "scf.for {...} {hivm.loop_multi_buffer = 2 : i32} + --enable-auto-multi-buffer=true",
        ),
    ),
    (
        r"batch_merge_to_m|grouped_m|head_merge|dimension_merge|tile_merge|折叠进\s*M",
        "AxisFold(BatchOrGroup->M)",
        (
            "T.reshape / fold G*M into contiguous M rows for T.gemm_v0",
            "Fold (B, G, Sq, D) -> (B*G*Sq, D) before tl.dot",
            "tensor.collapse_shape [[0, 1], [2]] before hivm.hir.mmadL1",
        ),
    ),
    (
        r"ibshare|l1_7buf|l1_half|l1.*resident|preload|matmul_memory",
        "L1IBShareResidentPreload",
        (
            "T.alloc_L1 persistent stationary operand across N/M loop",
            "eviction_policy='evict_last' + persistent L1 block reuse",
            "hivm.hir.load {hivm.tcore_type = #hivm.tcore_type<CUBE>} stationary L1 reuse",
        ),
    ),
    (
        r"crosscore|cv_fusion|mixed_cube_vector|scalar_matmul_to_cv|aic_aiv",
        "AsyncCVRingPipeline(1:2)",
        (
            "with T.MixedKernel(32, is_npu=True): T.gemm_v0 + SimdVF epilogue",
            "Fused tl.dot + FP32 vector epilogue in singleMIX_AIC launch",
            "#hivm.module_core_type<MIX>, #hivm.core_ratio<1, 2> + --enable-tla-cv-pipelining=true",
        ),
    ),
    (
        r"l2_cache|serpentine|swizzle|bandwidth_template",
        "L2TileSwizzleResidency",
        (
            "Swizzled group_m block order + L2 NORMAL_FV (<=128MB) / NOTALLOC (>=256MB)",
            "tl.swizzle2d / grouped PID ordering for L2 B-matrix reuse",
            "hivm.hir.load L2 residency hint + grouped block scheduling",
        ),
    ),
    (
        r"ub_fused|ub_accumulator|pass_merge|ub_stats|multi_kernel_to_single|host_launch_merge",
        "UBResidentSingleLaunchChain",
        (
            "Fuse multi-pass vector chain in single T.alloc_ub scope (1-Launch)",
            "Single-launch persistent @triton.jit keeping intermediate state in registers",
            "--hfusion-max-horizontal-fusion-size=8 --fuse-reduction-into-loop",
        ),
    ),
    (
        r"transpose|permute|nd_tiling_with_alignment|discrete_memory|load_order",
        "Coalesced2DTileTranspose(32B)",
        (
            "32B-aligned 2D T.copy -> T.transpose in UB -> contiguous MTE3 store",
            "tl.make_block_ptr(order=(1,0)) + in-register tl.trans(tile)",
            "hivm.hir.vtranspose + --enable-layout-optimization=true",
        ),
    ),
    (
        r"flash_attention|fa_phase4|attention_pipelines|online|softmax_stability|mla",
        "OnlineRescaleCausalPrune",
        (
            "Causal/window KV loop bound shrink + FP32 running (m_i, l_i) rescale in UB",
            "Shrink [kv_lo, kv_hi) causal bounds + paired BLOCK_N amplification + tl.dot",
            "scf.for [kv_lo..kv_hi] online rescaled hfusion.elemwise_unary<exp> + mmadL1",
        ),
    ),
    (
        r"sparse_topk|compact_gather_to_cube|histogram|sort_two_level",
        "CompactGatherOrUBRadixBucket",
        (
            "On-chip UB 256-bin SIMD.dhistv2 / compact selected tokens -> dense T.gemm_v0",
            "tl.histogram / block-local index compaction before dense tl.dot",
            "UB index compaction -> dense memref for hivm.hir.mmadL1",
        ),
    ),
    (
        r"grid_dispatch|grid_overflow|tilingkey_dispatch|small|makespan|load_balancing",
        "MultiRegimeWaveBalancedDispatch",
        (
            "Dynamic TilingKey / sub-wave grid=min(8, blocks) for tiny shapes, wave-aligned for large",
            "Regime-specialized grid=lambda m: (min(phys_cores, cdiv(N, BLOCK)),)",
            "Host multi-regime --block-dim specialization (sub-wave 1..8 vs full wave)",
        ),
    ),
    (
        r"tail_block|tail_corruption|index_boundary|redundant_boundary|alignment",
        "ExactMainPeelClampedTail",
        (
            "Peel aligned main loop + single clamped T.min(N, base+BLK) tail block",
            "Branchless aligned main loop + clamped safe_offs + tl.where tail",
            "Exact aligned scf.for + predicated hivm.hir.vsel tail epilogue",
        ),
    ),
    (
        r"fp32_intermediate|welford|mixed_precision|bf16|quant_precision|rounding",
        "FP32AccumWelfordGuard",
        (
            "Upcast BF16/FP16 -> FP32 T.alloc_ub accumulator + Welford/TwoSum norm guard",
            "x.to(tl.float32) + tl.zeros(..., dtype=tl.float32) accumulator",
            "arith.extf bf16/f16 -> f32 + --enable-deterministic-computing=true",
        ),
    ),
    (
        r"atomic_residue|pipeline_barrier|deadlock|dirty",
        "InKernelZeroInitAndBarrierAudit",
        (
            "Explicit T.fill(acc_ub, 0.0) in kernel + balanced PIPE_ALL / cross-core flags",
            "Zero-init output tiles before atomic_add / balanced barrier placement",
            "hivm.hir.load init_out_buffer = true + --enable-hivm-graph-sync-solver=true",
        ),
    ),
    (
        r"scalar_to_vector|avoid_scalar|vectorized_copy|swiglu",
        "ScalarEliminationSIMDVectorize",
        (
            "Eliminate device scalar loops; fuse SwiGLU/activation in T.SimdVF",
            "Replace Python/scalar indexing with vectorized tl.arange SIMD expressions",
            "--enable-vf-unroll-and-forward=true --enable-loop-invariant-promotion=true",
        ),
    ),
]


def parse_frontmatter_and_body(md_text: str) -> Tuple[Dict[str, Any], str]:
    """Zero-dependency YAML frontmatter parser + markdown body splitter."""
    meta: Dict[str, Any] = {}
    body = md_text
    if md_text.startswith("---\n"):
        end_idx = md_text.find("\n---\n", 4)
        if end_idx != -1:
            fm_raw = md_text[4:end_idx]
            body = md_text[end_idx + 5 :]
            cur_list_key: Optional[str] = None
            for raw_ln in fm_raw.splitlines():
                ln = raw_ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                if ln.startswith("- ") and cur_list_key:
                    val = ln[2:].strip().strip("'\"")
                    if not val.startswith("resource:") and not val.startswith("role:"):
                        meta.setdefault(cur_list_key, []).append(val)
                    continue
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    if not v:
                        cur_list_key = k
                        meta.setdefault(k, [])
                    elif v.startswith("[") and v.endswith("]"):
                        items = [
                            x.strip().strip("'\"")
                            for x in v[1:-1].split(",")
                            if x.strip()
                        ]
                        meta[k] = items
                        cur_list_key = None
                    else:
                        meta[k] = v.strip("'\"")
                        cur_list_key = None
    return meta, body


class CANNbotKnowledgeIngestor:
    """Compiles local read-only `refs/cannbot-knowledge` & `.claude/skills` into Tango-KIR."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        assets_dir: Path = ASSETS_DIR,
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.repo_root = repo_root
        self.assets_dir = assets_dir
        self.allowed_root = allowed_root

    def _category_label(self, file_path: Path, source_family: str) -> str:
        """Convert file path into a clean, relative taxonomy category path (zero host PII)."""
        try:
            rel = file_path.resolve().relative_to(self.repo_root.resolve()).as_posix()
        except ValueError:
            rel = file_path.name
        rel = rel.replace("refs_ops/cannbot-knowledge/knowledge/", "cannbot/")
        rel = rel.replace("refs/cannbot-knowledge/knowledge/", "cannbot/")
        rel = rel.replace(".claude/skills/", "skills/")
        return sanitize_text(rel, repo_root=self.repo_root)

    def _discover_candidate_markdown_files(self, limit: int = 110) -> List[Tuple[Path, str]]:
        """Collect high-signal markdown files in deterministic priority order."""
        collected: List[Tuple[Path, str]] = []
        seen: set = set()

        def _add(p: Path, fam: str) -> None:
            if not p.is_file() or p.name.lower() in ("index.md", "readme.md"):
                return
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                collected.append((p, fam))

        # 1. Claude Ascend Skills (`autotriton-sekd`, `tilelang-perf-optimization`, `triton-latency-optimizer`, etc.)
        skills_root = self.repo_root / ".claude" / "skills"
        if skills_root.is_dir():
            target_skills = (
                "autotriton-sekd/SKILL.md",
                "tilelang-perf-optimization/Ascend950/references/tiling-and-cases.md",
                "tilelang-perf-optimization/Ascend950/references/evidence-and-diagnosis.md",
                "tilelang-perf-optimization/Ascend910/references/performance-antipatterns.md",
                "tilelang-perf-optimization/Ascend910/references/best-practices/cube_optimization_path.md",
                "tilelang-perf-optimization/Ascend910/references/best-practices/flash_attn_optimize.md",
                "tilelang-perf-optimization/Ascend910/references/vector-practices/vector_reduce_pass_fusion.md",
                "triton-latency-optimizer/references/operators/grouped-matmul-tile-merge.md",
                "triton-latency-optimizer/references/operators/mla-paged-attention-optimization.md",
                "triton-latency-optimizer/references/operators/lightning-indexer.md",
                "tilelang-op-profiling/Ascend950/references/optimization_quickref.md",
                "ops-theoretical-performance-estimation/SKILL.md",
            )
            for rel_sk in target_skills:
                _add(skills_root / rel_sk, "cannbot_skill")

        cb_root = self.repo_root / "refs_ops" / "cannbot-knowledge" / "knowledge"
        if not cb_root.is_dir():
            cb_root = self.repo_root / "refs" / "cannbot-knowledge" / "knowledge"
        if cb_root.is_dir():
            # 2. Priority AscendC performance/accuracy/dispatch playbooks
            perf_dir = cb_root / "contrib" / "ascendc" / "runbooks" / "performance"
            if perf_dir.is_dir():
                all_pb = sorted(perf_dir.glob("*.md"))
                for stem_pref in PRIORITY_PLAYBOOK_STEMS:
                    for p in all_pb:
                        if p.stem == stem_pref or p.stem.startswith(stem_pref + "_"):
                            _add(p, "cannbot_knowledge")

            # 3. Triton operator optimizations & performance runbooks
            triton_opt = cb_root / "ops" / "triton" / "optimizations" / "operator_optimization"
            if triton_opt.is_dir():
                for p in sorted(triton_opt.glob("*.md")):
                    _add(p, "cannbot_knowledge")
            triton_rb = cb_root / "ops" / "triton" / "runbooks" / "performance"
            if triton_rb.is_dir():
                for p in sorted(triton_rb.glob("*.md"))[:10]:
                    _add(p, "cannbot_knowledge")

            # 4. Catlass-DSL optimizations, patterns & runtime diagnostics
            cat_dir = cb_root / "ops" / "catlass-dsl"
            if cat_dir.is_dir():
                for sub in ("optimizations", "guides/implementation_patterns", "runbooks/runtime"):
                    sd = cat_dir / sub
                    if sd.is_dir():
                        for p in sorted(sd.glob("*.md"))[:12]:
                            _add(p, "cannbot_knowledge")

            # 5. TileLang / AscendC / Triton-Ascend 950 / MoE / Shared guides & runbooks in cannbot-knowledge
            for sub_glob in (
                "ops/tilelang/guides/**/*.md",
                "ops/tilelang/optimizations/**/*.md",
                "ops/triton/runbooks/performance/*.md",
                "ops/triton/guides/operator_playbooks/*.md",
                "ops/triton/guides/constraints/*moe*.md",
                "ops/triton/optimizations/techniques/*.md",
                "ops/triton/guides/triton_ascend/simt_compile_mode_950.md",
                "ops/ascendc/optimizations/**/*.md",
                "ops/shared/guides/*.md",
            ):
                for p in sorted(cb_root.glob(sub_glob))[:12]:
                    _add(p, "cannbot_knowledge")

            # 6. Fill remaining quota with additional AscendC P-playbooks
            if perf_dir.is_dir():
                for p in sorted(perf_dir.glob("*.md")):
                    if len(collected) >= limit:
                        break
                    if p.stem.startswith(("p", "a", "d")):
                        _add(p, "cannbot_knowledge")

        return collected[:limit]

    def _infer_archetypes(self, blob: str) -> List[str]:
        low = blob.lower()
        archs: List[str] = []
        if any(k in low for k in ("attention", "fa_", "flash", "mla", "gqa", "rope", "rotary")):
            archs.append("attention")
        if any(k in low for k in ("matmul", "gemm", "cube", "mmad", "conv", "ibshare", "l0c")):
            archs.append("matmul_conv")
        if any(k in low for k in ("norm", "quant", "welford", "rms", "layernorm", "bf16")):
            archs.append("norm_quant")
        if any(k in low for k in ("reduce", "reduction", "softmax", "amin", "amax", "sum", "mean")):
            archs.append("reduction")
        if any(k in low for k in ("gather", "scatter", "moe", "routing", "index", "embedding")):
            archs.append("routing_scatter")
        if any(k in low for k in ("sort", "topk", "histogram", "radix")):
            archs.append("sort_select")
        if any(k in low for k in ("pool", "interpolate", "stencil", "dilation")):
            archs.append("stencil_vm")
        if any(k in low for k in ("elementwise", "elemwise", "swiglu", "broadcast", "vectorized_copy")):
            archs.append("elementwise")
        return archs or ["any"]

    def _extract_falsification_boundaries(self, body: str) -> List[str]:
        """Extract `⛔` falsification directions, exclusion rules, and failure traps."""
        rules: List[str] = []
        lines = body.splitlines()
        in_false_sec = False
        for raw in lines:
            ln = raw.strip()
            if re.search(
                r"证伪方向|排除规则|失效边界|不触发场景|下列情况不改|antipattern|陷阱|不要重跑",
                ln,
                flags=re.IGNORECASE,
            ):
                in_false_sec = True
                continue
            if in_false_sec:
                if ln.startswith("## ") and not re.search(r"证伪|失效|排除", ln):
                    in_false_sec = False
                    continue
                if ln.startswith(("- ", "* ")):
                    item = re.sub(r"^[-*]\s*", "", ln)
                    if len(item) >= 8:
                        rules.append(sanitize_text(item[:160]))
                elif ln.startswith("|") and not ln.startswith("|---") and "方向" not in ln:
                    cols = [c.strip() for c in ln.strip("|").split("|")]
                    if len(cols) >= 2 and cols[0] and cols[1]:
                        rules.append(sanitize_text(f"{cols[0]} -> {cols[1]}"[:160]))
            if len(rules) >= 5:
                break

        # Fallback: look for explicit UB / constraint lines (excluding playbook workflow boilerplate)
        if not rules:
            for raw in lines:
                ln = raw.strip()
                if "禁止跳步" in ln or "强制流程" in ln or "NOTE_FILE" in ln:
                    continue
                if re.search(r"约束[：:]|禁止|放弃|回归|溢出|<= UB_TOTAL|不适用|不改", ln):
                    clean_ln = re.sub(r"^[>*#-]+\s*", "", ln)
                    if len(clean_ln) >= 10:
                        rules.append(sanitize_text(clean_ln[:150]))
                    if len(rules) >= 2:
                        break
        return rules or ["Falsified if S2 interleaved ABBA latency regresses or UB > 85% capacity."]

    def _extract_shape_and_bottleneck_predicates(
        self,
        stem: str,
        blob: str,
        archs: Sequence[str],
    ) -> Tuple[List[str], List[str], List[str]]:
        shape_preds: List[str] = []
        cm_preds: List[str] = []
        micro_b: List[str] = []
        low = blob.lower()

        # Shape predicates
        for pat, pred in (
            (r"batchb\s*==\s*1", "batchB == 1 && !transA"),
            (r"gqa|grouped_m|head_merge", "G > 1 && Sq <= 16"),
            (r"small|小\s*shape|tiny", "ws_bytes <= 65536"),
            (r"large|大\s*shape|large_m", "ws_bytes >= 16777216"),
            (r"l2_cache|128\s*mb", "ws_bytes <= 134217728"),
            (r"32\s*b|alignment|对齐", "row_bytes % 32 != 0 || tail_elems > 0"),
            (r"causal|window", "has_causal_mask || sliding_window > 0"),
        ):
            if re.search(pat, low):
                shape_preds.append(pred)

        # CostModel / msprof bottleneck triggers
        if any(k in low for k in ("mte2", "double_buffer", "双缓冲", "bandwidth", "copy", "l2")):
            cm_preds.append("mte2_ratio > 0.50 || mte3_ratio > 0.45")
            micro_b.append("HBM_BW_OR_TAIL_SPLIT")
        if any(k in low for k in ("aic_mac_ratio", "tl.dot", "cube", "matmul", "gemm", "ibshare", "l1")):
            cm_preds.append("aic_mac_ratio < 0.25 || mte1_wait_ratio > 0.20")
            micro_b.append("CUBE_OFFLOAD_CANDIDATE")
        if any(k in low for k in ("single_kernel", "launch_merge", "pass_merge", "ub_fused", "多核")):
            cm_preds.append("nk > 1 || launch_overhead_ratio > 0.30")
            micro_b.append("MULTI_KERNEL_CHAIN")
        if any(k in low for k in ("small", "grid_dispatch", "小 case", "启动")):
            cm_preds.append("task_duration_us <= 12.0 && block_dim > 16")
            if "LAUNCH_TAX_BOUND" not in micro_b:
                micro_b.append("LAUNCH_TAX_BOUND")
        if any(k in low for k in ("bank", "conflict", "sync", "crosscore", "deadlock", "load_balancing", "scalar")):
            cm_preds.append("aiv_vec_total_cflt_ratio > 0.05 || core_imbalance_ratio > 0.15")
            micro_b.append("UB_SPILL_OR_SYNC_STALL")

        if not micro_b:
            micro_b.append("CUBE_OFFLOAD_CANDIDATE" if "matmul_conv" in archs else "HBM_BW_OR_TAIL_SPLIT")
        if not cm_preds:
            cm_preds.append("measured_us > 1.5 * theoretical_floor_us")
        return shape_preds, cm_preds, micro_b

    def _compile_markdown_to_atom(
        self,
        file_path: Path,
        source_family: str,
        seq_idx: int,
    ) -> Optional[KnowledgeAtomIR]:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")[:10000]
        meta, body = parse_frontmatter_and_body(raw_text)

        stem = file_path.stem
        cat_path = self._category_label(file_path, source_family)

        # Title extraction
        title = str(meta.get("title", "")).strip()
        if not title:
            for ln in body.splitlines():
                if ln.strip().startswith("# "):
                    title = ln.strip()[2:].strip()
                    break
        if not title:
            title = stem.replace("_", " ").title()

        desc = str(meta.get("description", "")).strip()
        if not desc:
            for ln in body.splitlines():
                s = ln.strip()
                if s and not s.startswith(("#", ">", "|", "-", "```", "---")):
                    desc = s[:200]
                    break
        if not desc:
            desc = f"Structured Ascend operator optimization pattern distilled from {stem}."

        platforms_raw = meta.get("platforms", ["a2", "a3", "950"])
        if isinstance(platforms_raw, str):
            platforms = [platforms_raw]
        else:
            platforms = [str(p).lower() for p in platforms_raw if p]
        if "950" not in platforms and ("950" in cat_path.lower() or "a2" in platforms):
            # Algebraic schedule transforms from A2/A3 generalize to 950 with UB/TLA adaptation
            platforms = sorted(set(platforms + ["950"]))

        blob = f"{stem}\n{title}\n{desc}\n{' '.join(meta.get('tags', []))}\n{body[:2500]}"
        archetypes = self._infer_archetypes(blob)
        shape_preds, cm_preds, micro_b = self._extract_shape_and_bottleneck_predicates(
            stem, blob, archetypes
        )
        falsifications = self._extract_falsification_boundaries(body)

        # Infer algebraic transforms & 3-backend projections
        transforms: List[str] = []
        tl_hints: List[str] = []
        tr_hints: List[str] = []
        ir_hints: List[str] = []

        match_blob = f"{stem} {title} {' '.join(meta.get('tags', []))} {desc}"
        for pat, alg_name, (tl_h, tr_h, ir_h) in _TRANSFORM_INFERENCE_RULES:
            if re.search(pat, match_blob, flags=re.IGNORECASE):
                if alg_name not in transforms:
                    transforms.append(alg_name)
                    tl_hints.append(tl_h)
                    tr_hints.append(tr_h)
                    ir_hints.append(ir_h)

        if not transforms:
            transforms.append("TiledVectorPipelineOpt")
            tl_hints.append("T.Pipelined(num_stages=2) + aligned T.alloc_ub")
            tr_hints.append("@triton.autotune aligned BLOCK_SIZE + num_stages=2")
            ir_hints.append("--enable-auto-multi-buffer=true --hivm-auto-blockify-loop")

        # Estimate expected gain range from empirical % or x mentions in doc
        pct_matches = [
            float(m.group(1))
            for m in re.finditer(r"\+([0-9]+(?:\.[0-9]+)?)%", body[:3500])
            if 1.0 <= float(m.group(1)) <= 250.0
        ]
        mult_matches = [
            (float(m.group(1)) - 1.0) * 100.0
            for m in re.finditer(r"([1-9]\.[0-9]+)x", body[:3500])
            if 1.05 <= float(m.group(1)) <= 10.0
        ]
        gains = pct_matches + mult_matches
        if gains:
            g_lo = round(max(2.0, min(gains)), 1)
            g_hi = round(min(150.0, max(gains)), 1)
            if g_hi <= g_lo:
                g_hi = round(g_lo + 8.0, 1)
        else:
            g_lo, g_hi = (5.0, 22.0)

        is_guard = stem.startswith("a") and re.match(r"^a\d+_", stem) is not None
        if any(k in stem for k in ("deadlock", "corruption", "residue", "exception", "antipattern")):
            is_guard = True
        kind = "guard" if is_guard else "optimization"

        prefix = "KIR-SK" if source_family == "cannbot_skill" else "KIR-CB"
        clean_slug = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").upper()[:28]
        atom_id = f"{prefix}-{seq_idx:03d}-{clean_slug}"

        projections = {
            "tilelang": BackendProjection(
                backend="tilelang",
                primitives=transforms[:3],
                code_snippet=" | ".join(tl_hints[:2]),
                compiler_flags=["TL-only", "T.SimdVF"],
            ),
            "triton": BackendProjection(
                backend="triton",
                primitives=transforms[:3],
                code_snippet=" | ".join(tr_hints[:2]),
                compiler_flags=["multibuffer=True"],
            ),
            "ascend_npu_ir": BackendProjection(
                backend="ascend_npu_ir",
                primitives=transforms[:3],
                code_snippet=" | ".join(ir_hints[:2]),
                compiler_flags=["--enable-auto-multi-buffer=true", "--enable-hivm-graph-sync-solver=true"],
            ),
        }

        return KnowledgeAtomIR(
            atom_id=atom_id,
            title=sanitize_text(title, repo_root=self.repo_root),
            kind=kind,
            provenance={
                "source_family": source_family,
                "category_path": cat_path,
                "doc_type": str(meta.get("type", "Guide")),
                "aliases": list(meta.get("aliases", [])) if isinstance(meta.get("aliases"), list) else [],
            },
            semantic_signature=SemanticSignature(
                compute_archetypes=archetypes,
                shape_predicates=shape_preds,
                platforms=platforms,
            ),
            bottleneck_trigger=BottleneckTrigger(
                cost_model_predicates=cm_preds,
                microscope_bottlenecks=micro_b,
            ),
            canonical_transforms=transforms,
            falsification_boundary=falsifications,
            principle_summary=sanitize_text(desc, repo_root=self.repo_root),
            projections=projections,
            posterior=AtomPosterior(
                alpha=3.5,
                beta=1.0,
                wins=3,
                trials=3,
                expected_gain_range_pct=(0.0, 0.0) if kind == "guard" else (g_lo, g_hi),
                evidence_ops=[],
            ),
        )

    def ingest(self, limit: int = 110) -> Tuple[List[KnowledgeAtomIR], KIRKnowledgeBase]:
        """Ingest CANNbot & Skills markdowns -> `kir_cannbot_corpus.json` & `kir_knowledge_base.json`.

        Gracefully falls back to existing `kir_cannbot_corpus.json` when `refs/` is absent.
        """
        candidates = self._discover_candidate_markdown_files(limit=limit)
        corpus_path = self.assets_dir / "kir_cannbot_corpus.json"
        ingested_atoms: List[KnowledgeAtomIR] = []

        if candidates:
            for idx, (fpath, fam) in enumerate(candidates, start=1):
                atom = self._compile_markdown_to_atom(fpath, fam, idx)
                if atom is not None:
                    ingested_atoms.append(atom)

            safe_corpus = ensure_safe_write_path(corpus_path, self.allowed_root)
            safe_corpus.parent.mkdir(parents=True, exist_ok=True)
            corpus_payload = {
                "schema_version": "autotango.kir_cannbot_corpus.v2",
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "zero_pii_sanitized": True,
                "ingested_count": len(ingested_atoms),
                "atoms": [a.to_dict() for a in ingested_atoms],
            }
            safe_corpus.write_text(
                sanitize_text(
                    json.dumps(corpus_payload, indent=2, ensure_ascii=False),
                    repo_root=self.repo_root,
                ),
                encoding="utf-8",
            )
        elif corpus_path.is_file():
            raw = json.loads(corpus_path.read_text(encoding="utf-8"))
            ingested_atoms = [KnowledgeAtomIR.from_dict(x) for x in raw.get("atoms", [])]

        # Merge with bridged v1.0 GeneBank + ecosystem corpus + any previously RSI-crystallized atoms
        kb_path = self.assets_dir / "kir_knowledge_base.json"
        preserved_extra: List[KnowledgeAtomIR] = []
        eco_path = self.assets_dir / "kir_ecosystem_corpus.json"
        if eco_path.is_file():
            raw_eco = json.loads(eco_path.read_text(encoding="utf-8"))
            for item in raw_eco.get("atoms", []):
                preserved_extra.append(KnowledgeAtomIR.from_dict(item))
        hist_path = self.assets_dir / "kir_history_corpus.json"
        if hist_path.is_file():
            raw_hist = json.loads(hist_path.read_text(encoding="utf-8"))
            for item in raw_hist.get("atoms", []):
                preserved_extra.append(KnowledgeAtomIR.from_dict(item))
        field_path = self.assets_dir / "kir_field_kb_corpus.json"
        if field_path.is_file():
            raw_field = json.loads(field_path.read_text(encoding="utf-8"))
            for item in raw_field.get("atoms", []):
                preserved_extra.append(KnowledgeAtomIR.from_dict(item))
        if kb_path.is_file():
            existing_kb = KIRKnowledgeBase.load(kb_path)
            for a in existing_kb.all_atoms():
                if a.provenance.get("source_family") in (
                    "rsi_crystallized",
                    "ascend_history_fa",
                    "ascend_950dt_field_kb",
                ):
                    preserved_extra.append(a)

        gene_bank_path = self.assets_dir / "gene_bank.json"
        gbank = GeneBank.load(gene_bank_path) if gene_bank_path.is_file() else build_seed_gene_bank()

        unified_kb = KIRKnowledgeBase()
        for g in gbank.all_genes():
            unified_kb.register(gene_to_kir_atom(g))
        for a in ingested_atoms:
            unified_kb.register(a)
        for a in preserved_extra:
            unified_kb.register(a)

        unified_kb.save(kb_path, allowed_root=self.allowed_root)
        return ingested_atoms, unified_kb
