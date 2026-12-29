#!/usr/bin/env python3
"""Build search-index.json and validate relative Markdown links for AutoTango v5.0 docs.

Pure Python 3.9+ standard library script:
  - Scans `docs/` according to the canonical 21-chapter (+ Home) curriculum manifest.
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
    ("HOME", "首页", "index.md", "AutoTango v5.0 全栈昇腾 RSI 技术教科书"),
    (
        "0.1",
        "Part 0 · 昇腾硬件与全景导论",
        "00-foundations/01-ascend-hardware-architecture.md",
        "昇腾达芬奇架构与 Roofline 模型",
    ),
    (
        "0.2",
        "Part 0 · 昇腾硬件与全景导论",
        "00-foundations/02-llm-infra-landscape.md",
        "大模型全生命周期基础设施与生态映射",
    ),
    (
        "1.1",
        "Part 1 · 大模型预训练原理与优化",
        "01-pretraining/01-fundamentals-and-memory.md",
        "预训练数学、显存解剖与长序列打包",
    ),
    (
        "1.2",
        "Part 1 · 大模型预训练原理与优化",
        "01-pretraining/02-parallelism-and-comm.md",
        "5D 并行策略、HCCL 集合通信与重叠调度",
    ),
    (
        "1.3",
        "Part 1 · 大模型预训练原理与优化",
        "01-pretraining/03-frameworks-mindspeed-torchtitan.md",
        "MindSpeed-LLM 与 TorchTitan-NPU 框架剖析",
    ),
    (
        "2.1",
        "Part 2 · 大模型推理 Serving 原理与优化",
        "02-serving/01-prefill-decode-and-kv-cache.md",
        "Prefill/Decode 物理机制、Paged KV 与 SLO 护栏",
    ),
    (
        "2.2",
        "Part 2 · 大模型推理 Serving 原理与优化",
        "02-serving/02-graph-prefix-speculative.md",
        "ACLGraph 分桶捕获、Radix 前缀复用与投机解码",
    ),
    (
        "2.3",
        "Part 2 · 大模型推理 Serving 原理与优化",
        "02-serving/03-frameworks-vllm-sglang-moe.md",
        "vLLM-Ascend、SGLang-NPU 与多卡 MoE/混合架构",
    ),
    (
        "3.1",
        "Part 3 · 大模型强化学习 (RL) 原理与优化",
        "03-rl/01-grpo-ppo-math-and-lifecycle.md",
        "GRPO/PPO 数学推导与五阶段显存潮汐",
    ),
    (
        "3.2",
        "Part 3 · 大模型强化学习 (RL) 原理与优化",
        "03-rl/02-distributed-rl-architecture.md",
        "分布式 RL 突破：消除 Ray 税与同进程常驻引擎",
    ),
    (
        "3.3",
        "Part 3 · 大模型强化学习 (RL) 原理与优化",
        "03-rl/03-frameworks-verl-mindspeed-rl.md",
        "verl-Ascend、MindSpeed-RL 与混合短卷积适配",
    ),
    (
        "4.1",
        "Part 4 · AutoTango 全栈 RSI 系统设计",
        "04-rsi-architecture/01-overview-and-fullstack-ir.md",
        "全栈 RSI 架构、统一 IR 与框架双向映射",
    ),
    (
        "4.2",
        "Part 4 · AutoTango 全栈 RSI 系统设计",
        "04-rsi-architecture/02-knowledge-base-and-tango-hgr.md",
        "全栈知识库、7-Slot 护栏与 Tango-HGR 检索",
    ),
    (
        "4.3",
        "Part 4 · AutoTango 全栈 RSI 系统设计",
        "04-rsi-architecture/03-evolution-and-memory.md",
        "多目标帕累托进化、MAP-Elites 与分层记忆",
    ),
    (
        "4.4",
        "Part 4 · AutoTango 全栈 RSI 系统设计",
        "04-rsi-architecture/04-virtual-runtime-and-sim2real.md",
        "V1/V1.5 虚拟执行拦截与 910B2 Sim2Real 校准",
    ),
    (
        "5.1",
        "Part 5 · 使用手册与开发者指南",
        "05-guides/01-quickstart-and-cli.md",
        "快速上手、全栈 CLI 手册与 Studio 驾驶舱",
    ),
    (
        "5.2",
        "Part 5 · 使用手册与开发者指南",
        "05-guides/02-extending-autotango.md",
        "开发者扩展指南：原子、硬件 LUT 与多 Agent 协同",
    ),
    (
        "6.1",
        "Part 6 · 实证基准与 24 题全栈战报",
        "06-benchmarks/01-operator-rsi-and-910b2-calibration.md",
        "算子 RSI 与 Ascend 910B2 V2 硬件校准",
    ),
    (
        "6.2",
        "Part 6 · 实证基准与 24 题全栈战报",
        "06-benchmarks/02-pretraining-t01-t06.md",
        "预训练 T01–T06 虚拟闭环与 910B2 真机实测",
    ),
    (
        "6.3",
        "Part 6 · 实证基准与 24 题全栈战报",
        "06-benchmarks/03-rl-r01-r05.md",
        "强化学习 R01–R05 910B2 真机实测与二轮突破",
    ),
    (
        "6.4",
        "Part 6 · 实证基准与 24 题全栈战报",
        "06-benchmarks/04-serving-s01-s13.md",
        "推理服务 S01–S13 910B2 真机实测与护栏审计",
    ),
    (
        "6.5",
        "Part 6 · 实证基准与 24 题全栈战报",
        "06-benchmarks/05-master-24task-report.md",
        "AscendInfraBench 24 题全栈总战报与边界声明",
    ),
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
    """Collect all textbook Markdown files under docs/ (index.md, README.md, Parts 0-6)."""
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
        description="Build AutoTango v5.0 search-index.json and check relative Markdown links."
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
