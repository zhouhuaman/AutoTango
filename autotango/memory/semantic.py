"""Semantic Memory: 60-Operator RSI Asset Miner & Bayesian Posterior Gene Distiller."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from autotango import (
    ASSETS_DIR,
    AUTOTANGO_ROOT,
    REPO_ROOT,
    ensure_safe_write_path,
    sanitize_text,
    to_rel_posix_path,
)
from autotango.kb.genes import GeneBank
from autotango.kb.seed_genes import build_seed_gene_bank
from autotango.memory.episodic import EpisodeRecord, EpisodicLedger
from autotango.verification.microscope import BOTTLENECK_TYPES, MsprofCausalMicroscope

# Regex cues mapping battle-tested documentation evidence in `ops/*` to language-agnostic RSI genes
GENE_EVIDENCE_PATTERNS: List[Tuple[str, str]] = [
    ("G01_SUBWAVE_DYNAMIC_LOW_GRID", r"grid\s*=\s*min|1[~..]8\s*核|sub[-_ ]?wave|启动地板|小算例派发|grid=1\b"),
    ("G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION", r"1-Launch|1-kernel|零\s*`?K2`?|sync_grid|cross_core_set_flag|单核融合"),
    ("G03_CONTRACT_INPLACE_2N_ELISION", r"in[-_ ]?place|原地|2N\s*搬运|elide|免搬运"),
    ("G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER", r"Pipelined|双缓冲|double[-_ ]?buffer|乒乓|ping[-_ ]?pong|尾块"),
    ("G05_UB_MULTI_ITER_REGISTER_PERSISTENCE", r"常驻\s*UB|alloc_var|多步迭代|Sinkhorn|零\s*GM\s*回写"),
    ("G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE", r"MixedKernel|gemm_v0|Cube|MIX_CV|32\s*AIC|L0C"),
    ("G07_HALO_ZERO_BARRIER_DECOUPLED_SIMD", r"halo|冗余加载|解耦|TensorProgramVm|zero[-_ ]?barrier"),
    ("G08_UB_HISTOGRAM_RADIX_SELECT", r"dhistv2|radix|直方图|histogram|bitonic|分桶"),
    ("G09_COALESCED_2D_TILE_TRANSPOSE_UB", r"transpose|目标序|dst_order|合并访存|伪共享"),
    ("G10_ONLINE_TILED_SOFTMAX_LOGSUMEXP", r"online\s*softmax|logsumexp|单遍扫|单趟"),
    ("G11_SEGMENT_CSR_TWO_STAGE_REDUCTION", r"CSR|两级归约|atomic|私有化|segment"),
    ("G12_ALGORITHMIC_STRENGTH_REDUCTION_BINARY_SIMD", r"Hillis-Steele|Stein|无整除|vselr|位运算|二分"),
    ("G13_ODD_PRIME_STRIDE_NO_DOUBLE_READ", r"奇\s*H|质数|%\s*32\s*!=\s*0|no_dblread|双读"),
    ("G14_L2_CACHE_POLICY_SIZE_DISPATCH", r"NOTALLOC_KEEP|NORMAL_FV|128MB\s*L2|48MB"),
    ("AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS", r"perf-restore-inputs|measured invocation|脏缓冲|清零"),
    ("AP02_BF16_FP16_CANCELLATION_FP32_ACCUM", r"相消|Cauchy-Schwarz|TwoSum|MARE|FP32\s*累加"),
    ("AP03_IEEE_NAN_INF_OOB_INDEX_BEFORE_LOAD", r"NONFINITE|Inf\s*\*\s*0|NaN|越界"),
    ("AP04_SIMDVF_6KB_THREAD_STACK_CAP", r"shared capacity|UB\s*溢出|6KB|dtiled|175\s*KB"),
    ("AP05_CONDITIONAL_THREADSYNC_HOIST_RACE", r"ThreadSync|Hoisting sync|共享内存竞态"),
    ("AP06_ZERO_LENGTH_DEGENERATE_SHAPE_EARLY_EXIT", r"A=0|H=0|退化输入|N=0"),
]


class RSIAssetMiner:
    """Mines battle-tested RSI optimization & anti-pattern assets across all 60 Ascend operators."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        assets_dir: Path = ASSETS_DIR,
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.repo_root = repo_root
        self.assets_dir = assets_dir
        self.allowed_root = allowed_root
        self.microscope = MsprofCausalMicroscope(repo_root=repo_root)

    def discover_operators(self) -> List[str]:
        ops_root = self.repo_root / "ops"
        if not ops_root.is_dir():
            return []
        return sorted(
            d.name
            for d in ops_root.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )

    def _mine_single_operator(self, op_name: str) -> Dict[str, Any]:
        op_dir = self.repo_root / "ops" / op_name
        diag = self.microscope.diagnose(op_name, arch="950DT")

        # Count historical rounds without reading giant full_archive files
        all_files = [p.name for p in op_dir.iterdir() if p.is_file()] if op_dir.is_dir() else []
        m0_rounds = sum(1 for f in all_files if f.startswith("M0"))
        result_rounds = sum(1 for f in all_files if f.startswith("RESULT") and "full_archive" not in f)

        result_text = ""
        brief_text = ""
        state_text = ""
        doc_refs: List[str] = []

        for fname, bucket in (("RESULT.md", "res"), ("COMPACT_BRIEF.md", "brief"), ("STATE.md", "state")):
            fp = op_dir / fname
            if fp.is_file():
                doc_refs.append(to_rel_posix_path(fp, self.repo_root))
                snippet = fp.read_text(encoding="utf-8", errors="replace")[:4500]
                if bucket == "res":
                    result_text = snippet
                elif bucket == "brief":
                    brief_text = snippet
                else:
                    state_text = snippet

        combined_raw = f"{result_text}\n{brief_text}\n{state_text}"
        combined_clean = sanitize_text(combined_raw, repo_root=self.repo_root)

        # Parse latest verdict (KEEP / DROP / SATURATED)
        verdict = "KEEP"
        first_lines = "\n".join(combined_clean.splitlines()[:30])
        if re.search(r"\bVERDICT:\s*DROP\b|\|\s*DROP\s*\||SATURATED\s*\(DROP", first_lines):
            verdict = "DROP"
        elif re.search(r"\bKEEP\b", first_lines):
            verdict = "KEEP"

        keep_mentions = len(re.findall(r"\bKEEP\b", combined_clean))
        drop_mentions = len(re.findall(r"\bDROP\b", combined_clean))

        # Match empirical gene hits from operator tuning history
        matched_genes: List[str] = []
        for gene_id, pattern in GENE_EVIDENCE_PATTERNS:
            if re.search(pattern, combined_clean, flags=re.IGNORECASE):
                matched_genes.append(gene_id)

        # Extract concise dead-end / blacklist lines from COMPACT_BRIEF.md or RESULT.md
        dead_ends: List[str] = []
        in_blacklist = False
        for raw_ln in sanitize_text(brief_text or result_text, repo_root=self.repo_root).splitlines():
            ln = raw_ln.strip()
            if ln.startswith("#") and any(k in ln for k in ("黑名单", "止损", "已否证")):
                in_blacklist = True
                continue
            if in_blacklist and ln.startswith("#"):
                in_blacklist = False
                continue
            if in_blacklist and ln.startswith("-"):
                cleaned_bullet = re.sub(r"^-\s*", "", ln).strip()
                if len(cleaned_bullet) >= 10:
                    dead_ends.append(cleaned_bullet[:140])
                if len(dead_ends) >= 3:
                    break

        return {
            "op_name": op_name,
            "archetype": diag.archetype,
            "profile_source": diag.profile_source,
            "latest_verdict": verdict,
            "tl_only_verified": diag.f1_compile_purity["tl_only_verified"],
            "historical_m0_files": m0_rounds,
            "historical_result_files": result_rounds,
            "keep_mentions": keep_mentions,
            "drop_mentions": drop_mentions,
            "current_std_score": diag.current_std_score,
            "current_hid_score": diag.current_hid_score,
            "top1_std_score": diag.top1_std_score,
            "top1_hid_score": diag.top1_hid_score,
            "top1_lang": diag.top1_lang,
            "std_gap_to_top1": diag.std_gap_to_top1,
            "hid_gap_to_top1": diag.hid_gap_to_top1,
            "total_gap_to_top1": diag.total_gap_to_top1,
            "perf_points_lost_of_60": diag.perf_points_lost_of_60,
            "estimated_recoverable_std_pts": diag.estimated_recoverable_std_pts,
            "dominant_bottleneck": diag.dominant_bottleneck,
            "bottleneck_histogram": diag.bottleneck_histogram,
            "triggered_genes": diag.triggered_gene_ids,
            "mined_empirical_genes": matched_genes,
            "falsified_dead_ends": dead_ends,
            "doc_sources": doc_refs,
        }

    def mine_all(self) -> Tuple[Dict[str, Any], GeneBank]:
        """Scan all 60 operators (or hydrate from bundled assets in standalone mode) & update `gene_bank.json`."""
        op_names = self.discover_operators()
        gene_bank = build_seed_gene_bank()

        # Standalone git-clone fallback: when `ops/` directory is absent, hydrate from bundled `rsi_60ops_assets.json`
        bundled_assets_file = ASSETS_DIR / "rsi_60ops_assets.json"
        if not op_names and bundled_assets_file.is_file():
            bundled_payload = json.loads(bundled_assets_file.read_text(encoding="utf-8"))
            for op, asset in bundled_payload.get("operators", {}).items():
                for gid in asset.get("mined_empirical_genes", []):
                    if gid in gene_bank:
                        g_obj = gene_bank.get(gid)
                        if op not in g_obj.mined_op_hits:
                            g_obj.mined_op_hits.append(op)
                        if asset.get("latest_verdict") == "KEEP":
                            g_obj.wins += 1
                            g_obj.trials += 1
                            g_obj.alpha = round(g_obj.alpha + 0.35, 4)
                        else:
                            g_obj.trials += 1
                            g_obj.alpha = round(g_obj.alpha + 0.15, 4)
                            g_obj.beta = round(g_obj.beta + 0.15, 4)
            ledger = EpisodicLedger(
                ledger_path=self.assets_dir / "episodic_ledger.jsonl",
                allowed_root=self.allowed_root,
            )
            for ep in ledger.load_all():
                for gid in ep.genes:
                    if gid in gene_bank:
                        gene_bank.get(gid).update_posterior(ep.verdict, ep.delta_pct, op_name=ep.op_name)
            assets_path = ensure_safe_write_path(
                self.assets_dir / "rsi_60ops_assets.json",
                self.allowed_root,
            )
            assets_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = sanitize_text(
                json.dumps(bundled_payload, indent=2, ensure_ascii=False),
                repo_root=self.repo_root,
            )
            assets_path.write_text(serialized, encoding="utf-8")
            gene_bank.save(self.assets_dir / "gene_bank.json", allowed_root=self.allowed_root)
            return json.loads(serialized), gene_bank

        per_op_assets: Dict[str, Dict[str, Any]] = {}
        global_bottlenecks: Dict[str, int] = {b: 0 for b in BOTTLENECK_TYPES}
        archetype_counts: Dict[str, int] = {}
        verdict_counts: Dict[str, int] = {"KEEP": 0, "DROP": 0}
        gene_hit_counts: Dict[str, int] = {g.gene_id: 0 for g in gene_bank.all_genes()}

        total_cur_std = 0.0
        total_cur_hid = 0.0
        total_top1_std = 0.0
        total_top1_hid = 0.0
        total_recoverable_std = 0.0
        tl_only_count = 0

        for op in op_names:
            asset = self._mine_single_operator(op)
            per_op_assets[op] = asset

            arch_key = asset["archetype"]
            archetype_counts[arch_key] = archetype_counts.get(arch_key, 0) + 1
            v_key = asset["latest_verdict"]
            verdict_counts[v_key] = verdict_counts.get(v_key, 0) + 1
            if asset["tl_only_verified"]:
                tl_only_count += 1

            total_cur_std += asset["current_std_score"]
            total_cur_hid += asset["current_hid_score"]
            total_top1_std += asset["top1_std_score"]
            total_top1_hid += asset["top1_hid_score"]
            total_recoverable_std += asset["estimated_recoverable_std_pts"]

            for b_name, cnt in asset["bottleneck_histogram"].items():
                global_bottlenecks[b_name] = global_bottlenecks.get(b_name, 0) + int(cnt)

            for gid in asset["mined_empirical_genes"]:
                if gid in gene_bank:
                    gene_hit_counts[gid] = gene_hit_counts.get(gid, 0) + 1
                    g_obj = gene_bank.get(gid)
                    if op not in g_obj.mined_op_hits:
                        g_obj.mined_op_hits.append(op)
                    # Gently reinforce Bayesian posterior from battle-tested KEEP evidence
                    if asset["latest_verdict"] == "KEEP":
                        g_obj.wins += 1
                        g_obj.trials += 1
                        g_obj.alpha = round(g_obj.alpha + 0.35, 4)
                    else:
                        g_obj.trials += 1
                        g_obj.alpha = round(g_obj.alpha + 0.15, 4)
                        g_obj.beta = round(g_obj.beta + 0.15, 4)

        # Replay any existing episodic ledger entries so `mine` never clobbers live RSI feedback
        ledger = EpisodicLedger(
            ledger_path=self.assets_dir / "episodic_ledger.jsonl",
            allowed_root=self.allowed_root,
        )
        for ep in ledger.load_all():
            for gid in ep.genes:
                if gid in gene_bank:
                    gene_bank.get(gid).update_posterior(ep.verdict, ep.delta_pct, op_name=ep.op_name)

        top_gap_ops = sorted(
            per_op_assets.values(),
            key=lambda a: -a["total_gap_to_top1"],
        )[:10]

        summary_payload: Dict[str, Any] = {
            "schema_version": "autotango.rsi_60ops_assets.v1",
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "zero_pii_sanitized": True,
            "summary": {
                "total_operators": len(op_names),
                "case_gap_cache_direct_ops": sum(
                    1 for a in per_op_assets.values() if a["profile_source"] == "case_gap_cache"
                ),
                "doc_reconstructed_ops": sum(
                    1 for a in per_op_assets.values() if a["profile_source"] != "case_gap_cache"
                ),
                "total_cases_analyzed": len(op_names) * 20,
                "tl_only_verified_ops": tl_only_count,
                "latest_verdict_distribution": verdict_counts,
                "archetype_distribution": archetype_counts,
                "aggregate_current_std_score": round(total_cur_std, 2),
                "aggregate_current_hid_score": round(total_cur_hid, 2),
                "aggregate_clowder_rsi_top1_std": round(total_top1_std, 2),
                "aggregate_clowder_rsi_top1_hid": round(total_top1_hid, 2),
                "aggregate_std_gap": round(max(0.0, total_top1_std - total_cur_std), 2),
                "aggregate_hid_gap": round(max(0.0, total_top1_hid - total_cur_hid), 2),
                "estimated_recoverable_std_points": round(total_recoverable_std, 2),
                "global_case_bottleneck_histogram": global_bottlenecks,
                "gene_empirical_hit_counts": gene_hit_counts,
                "top10_recoverable_gap_operators": [
                    {
                        "op_name": item["op_name"],
                        "total_gap_to_top1": item["total_gap_to_top1"],
                        "dominant_bottleneck": item["dominant_bottleneck"],
                    }
                    for item in top_gap_ops
                ],
            },
            "operators": per_op_assets,
        }

        assets_path = ensure_safe_write_path(
            self.assets_dir / "rsi_60ops_assets.json",
            self.allowed_root,
        )
        assets_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = sanitize_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            repo_root=self.repo_root,
        )
        assets_path.write_text(serialized, encoding="utf-8")

        gene_bank.save(self.assets_dir / "gene_bank.json", allowed_root=self.allowed_root)
        return json.loads(serialized), gene_bank


class SemanticDistiller:
    """Distills Episodic feedback records into Bayesian Posterior updates in `gene_bank.json`."""

    def __init__(
        self,
        gene_bank_path: Path = ASSETS_DIR / "gene_bank.json",
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.gene_bank_path = gene_bank_path
        self.allowed_root = allowed_root

    def distill_episode(
        self,
        episode: EpisodeRecord,
        gene_bank: Optional[GeneBank] = None,
    ) -> Tuple[GeneBank, List[Dict[str, Any]]]:
        """Apply Bayesian Beta/Empirical posterior updates for all genes participating in `episode`."""
        bank = gene_bank or GeneBank.load_or_seed(self.gene_bank_path)
        updates: List[Dict[str, Any]] = []

        for gid in episode.genes:
            if gid not in bank:
                continue
            gene = bank.get(gid)
            before_rate = gene.posterior_win_rate
            before_gain = gene.mean_gain_pct
            gene.update_posterior(
                verdict=episode.verdict,
                delta_pct=episode.delta_pct,
                op_name=episode.op_name,
            )
            updates.append(
                {
                    "gene_id": gid,
                    "before_win_rate": round(before_rate, 4),
                    "after_win_rate": round(gene.posterior_win_rate, 4),
                    "before_mean_gain_pct": round(before_gain, 3),
                    "after_mean_gain_pct": round(gene.mean_gain_pct, 3),
                    "trials": gene.trials,
                    "wins": gene.wins,
                }
            )

        bank.save(self.gene_bank_path, allowed_root=self.allowed_root)
        return bank, updates
