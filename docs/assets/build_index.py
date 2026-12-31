#!/usr/bin/env python3
"""Build search-index.json and validate relative Markdown links for AutoTango v5.2 docs.

Pure Python 3.9+ standard library script:
  - Scans `docs/` according to the canonical 44-chapter (+ Home) curriculum manifest.
  - Extracts titles, ATX headings (with deterministic slugs), plain-text excerpts,
    and estimated reading time.
  - Emits `docs/assets/search-index.json` consumed by the `Cmd/Ctrl+K` instant search modal.
  - Checks relative Markdown links across textbook Markdown files and exits non-zero if
    any broken links are detected or if any canonical chapter is missing (unless
    `--allow-missing` is supplied while sibling subagents are still writing chapters).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Canonical Navigation Manifest (MUST match docs/assets/site.js, mkdocs.yml, docs/index.md)
CANONICAL_MANIFEST: Tuple[Tuple[str, str, str, str], ...] = (
    ('HOME', '首页', 'index.md', '昇腾全栈性能优化手册'),
    ('0.1', 'Part 0 · 硬件与三大场景总览', '00-foundations/01-ascend-hardware-architecture.md', '达芬奇微架构与 Roofline'),
    ('0.2', 'Part 0 · 硬件与三大场景总览', '00-foundations/02-llm-infra-landscape.md', '预训练 · 推理 · RL 三大场景全景'),
    ('0.3', 'Part 0 · 硬件与三大场景总览', '00-foundations/03-ecosystem-docs-index.md', '八大昇腾上游框架文档总索引'),
    ('1.1', 'Part 1 · 大模型预训练', '01-pretraining/01-fundamentals-and-memory.md', '单层计算、显存峰值与词表投影'),
    ('1.2', 'Part 1 · 大模型预训练', '01-pretraining/02-recompute-offload-and-precision.md', '重算、卸载、优化器与低精度'),
    ('1.3', 'Part 1 · 大模型预训练', '01-pretraining/03-packed-sequence-and-isolation.md', '长序列变长拼包与跨段零泄漏'),
    ('1.4', 'Part 1 · 大模型预训练', '01-pretraining/04-dp-fsdp2-and-tp-mc2.md', '数据并行、FSDP2、TP 与 MC2'),
    ('1.5', 'Part 1 · 大模型预训练', '01-pretraining/05-context-and-pipeline-parallel.md', '上下文并行与流水线调度'),
    ('1.6', 'Part 1 · 大模型预训练', '01-pretraining/06-moe-ep-and-hccl.md', 'MoE 专家并行与 HCCL 通信'),
    ('1.7', 'Part 1 · 大模型预训练', '01-pretraining/07-mindspeed-llm-deep-dive.md', 'MindSpeed-LLM 深度剖析'),
    ('1.8', 'Part 1 · 大模型预训练', '01-pretraining/08-torchtitan-npu-deep-dive.md', 'TorchTitan-NPU 深度剖析'),
    ('1.9', 'Part 1 · 大模型预训练', '01-pretraining/09-pretraining-pitfalls-and-docs.md', '910B2 八大陷阱与官方文档总表'),
    ('2.1', 'Part 2 · 大模型推理 Serving', '02-serving/01-prefill-decode-and-kv-cache.md', 'Prefill/Decode 物理与整页 KV 池'),
    ('2.2', 'Part 2 · 大模型推理 Serving', '02-serving/02-kv-offload-pd-and-slo.md', 'KV 多级卸载、PD 分离与 SLO 调度'),
    ('2.3', 'Part 2 · 大模型推理 Serving', '02-serving/03-graph-capture-and-async-sched.md', '图捕获、静态编译与异步重叠'),
    ('2.4', 'Part 2 · 大模型推理 Serving', '02-serving/04-radix-speculative-and-quant.md', 'Radix 前缀复用、投机解码与量化'),
    ('2.5', 'Part 2 · 大模型推理 Serving', '02-serving/05-vllm-ascend-and-sglang-arch.md', 'vLLM-Ascend 与 SGLang 架构对照'),
    ('2.6', 'Part 2 · 大模型推理 Serving', '02-serving/06-single-and-dual-card-dense.md', '单卡 8B 与双卡 14B Dense 实战'),
    ('2.7', 'Part 2 · 大模型推理 Serving', '02-serving/07-moe-ep-and-eplb-serving.md', '大规模 MoE 专家并行与 EPLB'),
    ('2.8', 'Part 2 · 大模型推理 Serving', '02-serving/08-hybrid-lfm25-and-serving-docs.md', 'LFM2.5 混合推理与官方文档总表'),
    ('3.1', 'Part 3 · 在线强化学习 (RL)', '03-rl/01-grpo-ppo-math-and-lifecycle.md', 'PPO/GRPO 数学、GAE/KL 与显存潮汐'),
    ('3.2', 'Part 3 · 在线强化学习 (RL)', '03-rl/02-online-rl-algorithms-evolution.md', '在线 RL 算法演进：DAPO、IS 与 LoRA'),
    ('3.3', 'Part 3 · 在线强化学习 (RL)', '03-rl/03-weight-resharding-and-graph-stability.md', '控制器、权重重切分与图地址稳定'),
    ('3.4', 'Part 3 · 在线强化学习 (RL)', '03-rl/04-placement-offload-and-multi-turn.md', '角色摆位、卸载、续跑与多轮沙箱'),
    ('3.5', 'Part 3 · 在线强化学习 (RL)', '03-rl/05-verl-ascend-deep-dive.md', 'verl-Ascend 深度剖析'),
    ('3.6', 'Part 3 · 在线强化学习 (RL)', '03-rl/06-mindspeed-rl-deep-dive.md', 'MindSpeed-RL 深度剖析'),
    ('3.7', 'Part 3 · 在线强化学习 (RL)', '03-rl/07-hybrid-lfm25-rl-and-docs.md', 'LFM2.5 混合架构 RL 与官方文档总表'),
    ('4.1', 'Part 4 · AutoTango 全栈 RSI', '04-rsi-architecture/01-overview-and-fullstack-ir.md', '总体架构与全栈统一 IR'),
    ('4.2', 'Part 4 · AutoTango 全栈 RSI', '04-rsi-architecture/02-knowledge-base-and-guards.md', '全栈知识库、Atom 与 7-Slot 护栏'),
    ('4.3', 'Part 4 · AutoTango 全栈 RSI', '04-rsi-architecture/03-tango-hgr-retrieval.md', 'Tango-HGR 四通道检索与治理'),
    ('4.4', 'Part 4 · AutoTango 全栈 RSI', '04-rsi-architecture/04-evolution-and-memory.md', '帕累托进化、MAP-Elites 与三层记忆'),
    ('4.5', 'Part 4 · AutoTango 全栈 RSI', '04-rsi-architecture/05-virtual-runtime-and-sim2real.md', 'V1/V1.5 虚拟拦截与 Sim2Real 校准'),
    ('4.6', 'Part 4 · AutoTango 全栈 RSI', '04-rsi-architecture/06-v60-meta-compiler-and-learned-infra.md', 'v6.0 蓝图：元编译器与可学习 AI Infra'),
    ('5.1', 'Part 5 · 使用与开发手册', '05-guides/01-quickstart-and-cli.md', '快速上手、离线 CLI 与 Studio'),
    ('5.2', 'Part 5 · 使用与开发手册', '05-guides/02-extending-autotango.md', '开发者扩展：原子、LUT 与适配器'),
    ('5.3', 'Part 5 · 使用与开发手册', '05-guides/03-troubleshooting-and-multi-agent.md', '13 项排错速查与多 Agent 协同'),
    ('6.1', 'Part 6 · 实证基准与 24 题战报', '06-benchmarks/01-operator-rsi-and-910b2-calibration.md', '算子 RSI 与 910B2 V2 校准'),
    ('6.2', 'Part 6 · 实证基准与 24 题战报', '06-benchmarks/02-pretraining-t01-t06.md', '预训练 T01–T06 真机实测'),
    ('6.3', 'Part 6 · 实证基准与 24 题战报', '06-benchmarks/03-rl-r01-r05.md', '强化学习 R01–R05 真机实测'),
    ('6.4', 'Part 6 · 实证基准与 24 题战报', '06-benchmarks/04-serving-s01-s13.md', '推理服务 S01–S13 真机实测'),
    ('6.5', 'Part 6 · 实证基准与 24 题战报', '06-benchmarks/05-master-24task-report.md', 'AscendInfraBench 24 题全栈总战报'),
    ('7.1', 'Part 7 · openPangu 昇腾超节点全栈实践', '07-openpangu/01-openpangu-training-system.md', '505B 预训练与 950 超节点低精训练'),
    ('7.2', 'Part 7 · openPangu 昇腾超节点全栈实践', '07-openpangu/02-openpangu-rl-and-sandbox.md', 'Agentic RL 与十万级异构沙箱平台'),
    ('7.3', 'Part 7 · openPangu 昇腾超节点全栈实践', '07-openpangu/03-openpangu-inference-system.md', 'A3 超节点推理与 GenRec-Infer'),
    ('7.4', 'Part 7 · openPangu 昇腾超节点全栈实践', '07-openpangu/04-openpangu-ascend-ops.md', 'openPangu-op 核心算子重写与 KIR 映射'),
)

CURRICULUM_DIRS = frozenset(
    {
        "00-foundations",
        "01-pretraining",
        "02-serving",
        "03-rl",
        "04-rsi-architecture",
        "05-guides",
        "06-benchmarks",
        "07-openpangu",
    }
)

MANIFEST_RELPATHS = frozenset(item[2] for item in CANONICAL_MANIFEST)

_FENCED_CODE_RE = re.compile(r"^(`{3,4}|~{3,4})[^\n]*\n[\s\S]*?^\1\s*$", re.MULTILINE)
_FRONTMATTER_RE = re.compile(r"^---\r?\n[\s\S]*?\r?\n---\r?\n")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")


def slugify(text: str, counts: Dict[str, int]) -> str:
    clean = re.sub(r"<[^>]+>", "", text)
    clean = re.sub(r"[`*_~]", "", clean).strip().lower()
    clean = re.sub(r"[^\w\u4e00-\u9fff\s-]", "", clean)
    clean = re.sub(r"\s+", "-", clean)
    clean = re.sub(r"-+", "-", clean).strip("-") or "section"
    idx = counts.get(clean, 0)
    counts[clean] = idx + 1
    return clean if idx == 0 else f"{clean}-{idx}"


def strip_code_and_frontmatter(markdown: str) -> str:
    no_fm = _FRONTMATTER_RE.sub("", markdown)
    return _FENCED_CODE_RE.sub("\n", no_fm)


def extract_plain_text(markdown_without_code: str) -> str:
    txt = re.sub(r"\$\$[\s\S]+?\$\$", " ", markdown_without_code)
    txt = _INLINE_CODE_RE.sub(lambda m: m.group(0).strip("`"), txt)
    txt = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", txt)
    txt = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", txt)
    txt = re.sub(r"\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION|DANGER)\]", " ", txt, flags=re.I)
    txt = re.sub(r"[#>*_|~`]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def compute_reading_time_minutes(plain_text: str) -> Tuple[int, int]:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", plain_text))
    en = len(re.findall(r"[A-Za-z0-9_.-]+", re.sub(r"[\u4e00-\u9fff]", " ", plain_text)))
    words = cjk + en
    minutes = max(1, round(cjk / 380.0 + en / 220.0))
    return minutes, words


def extract_headings(markdown_without_code: str) -> Tuple[Optional[str], List[Dict[str, object]]]:
    slug_counts: Dict[str, int] = {}
    h1_title: Optional[str] = None
    headings: List[Dict[str, object]] = []
    for match in _HEADING_RE.finditer(markdown_without_code):
        level = len(match.group(1))
        raw_text = re.sub(r"\s+#+\s*$", "", match.group(2)).strip()
        clean_text = re.sub(r"[`*_~]", "", raw_text).strip()
        slug = slugify(raw_text, slug_counts)
        if level == 1 and h1_title is None:
            h1_title = clean_text
        if level in (2, 3, 4):
            headings.append({"level": level, "text": clean_text, "slug": slug})
    return h1_title, headings


def validate_relative_markdown_links(
    md_file: Path,
    docs_root: Path,
    markdown_without_code: str,
    allow_missing_manifest: bool,
) -> Tuple[List[str], List[str]]:
    """Return (broken_errors, pending_manifest_notices) for relative links in `md_file`."""
    errors: List[str] = []
    pending: List[str] = []
    scannable = _INLINE_CODE_RE.sub("", markdown_without_code)
    rel_src = md_file.relative_to(docs_root).as_posix()

    for match in _MD_LINK_RE.finditer(scannable):
        raw_target = match.group(2).strip()
        if not raw_target:
            continue
        target_url = raw_target.split()[0].strip("<>")
        if target_url.startswith(("http://", "https://", "mailto:", "tel:", "#", "javascript:")):
            continue

        path_part = target_url.split("#", 1)[0].split("?", 1)[0].strip()
        if not path_part:
            continue

        # Only enforce Markdown / doc links inside docs/
        resolved = (md_file.parent / path_part).resolve()
        if resolved.exists():
            continue

        try:
            rel_target = resolved.relative_to(docs_root.resolve()).as_posix()
        except ValueError:
            rel_target = ""

        if allow_missing_manifest and rel_target in MANIFEST_RELPATHS:
            pending.append(f"{rel_src} -> {path_part} (pending manifest chapter)")
        else:
            errors.append(f"{rel_src}: broken relative link -> {target_url}")

    return errors, pending


def collect_curriculum_files(docs_root: Path) -> List[Path]:
    """Collect all textbook Markdown files under docs/ (index.md, README.md, Parts 0-7)."""
    found: List[Path] = []
    for top_name in ("index.md", "README.md"):
        p = docs_root / top_name
        if p.is_file():
            found.append(p)
    for sub in sorted(CURRICULUM_DIRS):
        subdir = docs_root / sub
        if subdir.is_dir():
            for md_path in sorted(subdir.rglob("*.md")):
                if md_path.is_file():
                    found.append(md_path)
    return found


def build_index(docs_root: Path, output_path: Path, allow_missing: bool) -> int:
    docs_root = docs_root.resolve()
    documents: List[Dict[str, object]] = []
    missing_chapters: List[str] = []
    broken_links: List[str] = []
    pending_links: List[str] = []

    # 1. Process canonical manifest in exact reading order
    for code, part_title, rel_path, manifest_title in CANONICAL_MANIFEST:
        md_file = docs_root / rel_path
        if not md_file.is_file():
            missing_chapters.append(rel_path)
            if allow_missing:
                documents.append(
                    {
                        "code": code,
                        "part": part_title,
                        "path": rel_path,
                        "title": manifest_title,
                        "h1": manifest_title,
                        "reading_minutes": 0,
                        "word_count": 0,
                        "available": False,
                        "headings": [],
                        "excerpt": f"{part_title} · {manifest_title}（章节构建中）",
                        "content": f"{part_title} {manifest_title}",
                    }
                )
            continue

        raw_md = md_file.read_text(encoding="utf-8")
        no_code = strip_code_and_frontmatter(raw_md)
        h1_title, headings = extract_headings(no_code)
        plain = extract_plain_text(no_code)
        minutes, words = compute_reading_time_minutes(plain)

        documents.append(
            {
                "code": code,
                "part": part_title,
                "path": rel_path,
                "title": manifest_title,
                "h1": h1_title or manifest_title,
                "reading_minutes": minutes,
                "word_count": words,
                "available": True,
                "headings": headings,
                "excerpt": plain[:260],
                "content": plain[:12000],
            }
        )

    # 2. Validate relative Markdown links across all present curriculum files
    for md_file in collect_curriculum_files(docs_root):
        raw_md = md_file.read_text(encoding="utf-8")
        no_code = strip_code_and_frontmatter(raw_md)
        errs, pend = validate_relative_markdown_links(
            md_file, docs_root, no_code, allow_missing_manifest=allow_missing
        )
        broken_links.extend(errs)
        pending_links.extend(pend)

    # 3. Emit docs/assets/search-index.json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "autotango.docs.search_index.v5",
        "total_manifest_docs": len(CANONICAL_MANIFEST),
        "available_docs": len(CANONICAL_MANIFEST) - len(missing_chapters),
        "missing_docs": missing_chapters,
        "documents": documents,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    present_count = len(CANONICAL_MANIFEST) - len(missing_chapters)
    print(
        f"[build_index] Indexed {present_count}/{len(CANONICAL_MANIFEST)} canonical docs -> {output_path}"
    )
    if pending_links:
        print(
            f"[build_index] Deferred {len(pending_links)} link(s) pointing to pending sibling chapters (--allow-missing)."
        )

    exit_code = 0
    if missing_chapters and not allow_missing:
        for m in missing_chapters:
            print(f"[build_index] ERROR: missing canonical chapter: docs/{m}", file=sys.stderr)
        exit_code = 1

    if broken_links:
        for err in broken_links:
            print(f"[build_index] ERROR: {err}", file=sys.stderr)
        exit_code = 1

    return exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    default_docs = script_dir.parent
    parser = argparse.ArgumentParser(
        description="Build AutoTango v5.2 search-index.json and check relative Markdown links."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=default_docs,
        help="Path to docs/ directory (default: parent of assets/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for search-index.json (default: <docs-dir>/assets/search-index.json).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Do not fail when sibling chapters in the canonical manifest are not yet created.",
    )
    args = parser.parse_args(argv)
    out_path = args.output or (args.docs_dir / "assets" / "search-index.json")
    return build_index(args.docs_dir, out_path, allow_missing=args.allow_missing)


if __name__ == "__main__":
    raise SystemExit(main())
