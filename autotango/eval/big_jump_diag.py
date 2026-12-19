"""AutoTango v3.0 Big-Jump Diagnostic Engine (Roofline + Bloat Audit + Synthetic-Hidden Mandate).

Eliminates incremental micro-patching (+0.3~+1.5pt) by diagnosing structural causes of large
Standard/Hidden performance gaps (+10~+50pt) BEFORE a worker writes a single line of code:
  1. Static Bloat & Shape-Overfit Audit (# of @T.prim_func, total LOC, missing T.Pipelined /
     T.gemm / T.SimdVF, torch_npu fallback leftovers).
  2. Automatic Track Classification:
     - CLEAN_SLATE_REWRITE: bloated (>=1200 LOC or >=20 prim_funcs) or deep valley (<55pt, gap>=12)
       -> forbid patching legacy monolith; mandate <=400-line, 1~3 dynamic-shape @T.prim_func rewrite.
     - HIDDEN_CLIFF_REPAIR: Hidden lags Standard by >=8pt -> optimize composite 0.45*Std + 0.55*SynthHidden
       and unify slow generic fallback paths.
     - BIG_JUMP_PARADIGM: paradigm-level hardware rewrite (Cube GEMM, 1-Launch fusion, wide SimdVF).
  3. Roofline & Launch-Count Bottleneck Extraction from latest eval reports / COMPACT_BRIEF.md.
  4. Synthetic-Hidden 24-Shape Stress & Speedup Benchmark prescription.
"""
from __future__ import annotations

import glob
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


CUBE_ELIGIBLE_ARCHETYPES = {"matmul_conv", "attention", "reduction"}
VECTOR_SPATIAL_ARCHETYPES = {"stencil_vm", "routing_scatter", "sort_select", "elementwise", "norm_quant"}


@dataclass
class StaticZipAudit:
    zip_exists: bool = False
    total_lines: int = 0
    prim_func_count: int = 0
    uses_pipeline: bool = False
    uses_gemm: bool = False
    uses_simdvf: bool = False
    uses_sync_cross_core: bool = False
    has_torch_npu_fallback: bool = False
    has_triton: bool = False
    py_file_count: int = 0


@dataclass
class CaseLossItem:
    case_id: str
    elapsed_us: float
    perf_score: float
    launch_count: int = 1
    recoverable_pts: float = 0.0


@dataclass
class BigJumpPrescription:
    op_name: str
    archetype: str
    mode: str  # CLEAN_SLATE_REWRITE | HIDDEN_CLIFF_REPAIR | BIG_JUMP_PARADIGM | TARGETED_SURGERY
    official_std: float
    official_hidden: float
    top1_std: float
    top1_hidden: float
    std_gap: float
    hid_gap: float
    hidden_cliff: float
    audit: StaticZipAudit
    bottlenecks: list[str] = field(default_factory=list)
    top_loss_cases: list[CaseLossItem] = field(default_factory=list)
    hardware_directives: list[str] = field(default_factory=list)
    target_jump_pts: float = 8.0
    max_ssh_budget: int = 10

    def to_markdown(self) -> str:
        mode_badge = {
            "CLEAN_SLATE_REWRITE": "🔥 白板极简重写模式（严禁在历史大包上打补丁！）",
            "HIDDEN_CLIFF_REPAIR": "🌉 Hidden 断崖填平专项（Std+SynthHidden 综合分驱动）",
            "BIG_JUMP_PARADIGM": "⚡ 硬件范式大跃迁模式（Cube/1-Launch/宽向量重构）",
            "TARGETED_SURGERY": "🩺 保底定向手术模式（保留现役优包主干，专修 Hidden 挂例与小包快径，严禁全白板推倒！）",
        }.get(self.mode, self.mode)

        lines = [
            f"## 🚀 AutoTango Big-Jump 硬件诊断与大跃迁处方 — `{self.op_name}`",
            f"- **作战档位**：{mode_badge}（远程 SSH 预算放宽至 **`<= {self.max_ssh_budget}` 次**，目标单轮跃迁 **`>= +{self.target_jump_pts:.1f}` 分**）",
            f"- **差距坐标**：Std `{self.official_std:.1f}` vs #1 `{self.top1_std:.1f}`（缺口 **`+{self.std_gap:.1f}`**）｜Hid `{self.official_hidden:.1f}` vs #1 `{self.top1_hidden:.1f}`（缺口 **`+{self.hid_gap:.1f}`**，Hidden 断崖 **`{self.hidden_cliff:+.1f}`**）",
            f"- **现役代码体检**：LOC=`{self.audit.total_lines}`，`@T.prim_func` 数量=`{self.audit.prim_func_count}`，`T.Pipelined`=`{self.audit.uses_pipeline}`，`T.gemm`=`{self.audit.uses_gemm}`，`T.SimdVF`=`{self.audit.uses_simdvf}`，`torch_npu兜底`=`{self.audit.has_torch_npu_fallback}`",
        ]

        if self.bottlenecks:
            lines.append("- **锁定的主要硬件/结构瓶颈**：")
            for b in self.bottlenecks:
                lines.append(f"  - {b}")

        if self.top_loss_cases:
            lines.append("- **失分显微镜 Top 拖分算例（优先爆破）**：")
            for c in self.top_loss_cases[:5]:
                lines.append(
                    f"  - `{c.case_id}`: `elapsed={c.elapsed_us:.2f}us`, `perf_score={c.perf_score:.3f}`, `launches={c.launch_count}`, `可追回≈+{c.recoverable_pts:.2f}pt`"
                )

        lines.append("- **强制执行的大跃迁工程指令**：")
        if self.mode == "CLEAN_SLATE_REWRITE":
            lines.extend([
                "  1. **【白板重写铁律】** 现役 zip 仅作为 Stage-1/Stage-2 同窗 A/B 对照基准！**严禁**在现役几千行代码里继续堆第 N+1 个分支；请新建一份 **`<= 400 行`、仅含 `1~3` 个动态泛化 `@T.prim_func`** 的极简核心 `.py`（覆盖全部 Standard + Hidden 形状）。",
                "  2. **【第 1 次 SSH 必先跑 Roofline 诊断】** 实测 Top-5 慢用例的 `launch_count`、`elapsed_us` 与理论带宽/算力利用率，定位到底是 `Launch-Bound`、`Memory-Bound` 还是 `Compute-Bound`，再动第一行重构代码。",
                "  3. **【大跃迁止盈纪律】** 若新核相对旧包仅涨 `< +2.0` 分，不要草草收官，继续利用剩余 SSH 预算叠加核心范式（流水线双缓冲 / 1-Launch 融合 / Cube 卸载 / 宽向量）；仅当新包 20/20 全过、合成 Hidden 频谱提速且净增显著时覆盖导出。",
            ])
        elif self.mode == "HIDDEN_CLIFF_REPAIR":
            lines.extend([
                "  1. **【填平 Hidden 断崖铁律】** 本算子 Hidden 远低于 Standard（断崖高达 "
                f"`{self.hidden_cliff:+.1f}` 分），根因为 20 个 Std 走特化快径而 80 个 Hidden 形状掉入慢速兜底分支！",
                "  2. **【双目标函数 `0.45*Std + 0.55*SynthHidden`】** Stage-1 必须构造 **24 例合成 Hidden 形状**（非 16/32 对齐尾块、质数维、小/大 Batch、极端 K/C 维、fp16/bf16/fp32、脏输出缓冲），将**通用主核**的 Hidden 几何平均提速拉高 `>= 1.3x~2.5x`，同时保证 20/20 Std 不回退（`AB Δ >= -0.05` 即可，若 Hidden 合成提速 `>= +20%` 视为重大 `KEEP`！）。",
                "  3. **【严禁硬编码 20 Std 特化表】** 把碎片化特化分支收敛为泛化参数化内核（动态 `grid = min(64, needed_blocks)` + 通用尾块掩码 + UB 对齐搬运）。",
            ])
        elif self.mode == "TARGETED_SURGERY":
            lines.extend([
                f"  1. **【保底定向手术铁律】** 历史多轮实测已证伪本算子的全白板推倒重写！**严禁从零重写全部内核**；必须直接基于现役 `official/zips/{self.op_name}_tl_candidate.zip` 主干进行增量定向手术，完整保留已验证高速路径，零性能回退！",
                "  2. **【第一优先级：修通 Hidden 挂例拿 +5.0 全通奖励】** 线上每修通一个算子的全部 Hidden 挂例即可直接解锁 **`+5.0` Hidden All-Pass Bonus + 挂例单例分（合计 `+6 ~ +15` 分）**！请先针对已知挂例签名（非整除尾块、高幅相消 fp32 累加、奇异 stride/dilation/BF16 溢出、越界/NaN、残留 `torch_npu` fallback）构造 24+ 例高压合成探针，精准定位并修通至 `100% PASS`（含 20× 脏输出零漂移）。",
                "  3. **【第二优先级：小/中 shape 增量提速 & 果断止盈 KEEP】** 仅对失分 Top-6 小/中 shape 增量增加低 `grid` 1-Launch 快径或合并冗余核发射，大 shape 不动现役主干。只要 Hidden 挂例探针 `100% PASS`（或清掉唯一残留 fallback）且官方 20/20 Std `>= 现役基线 - 0.10`，立即导出覆盖并记 **`KEEP`**！",
            ])
        else:
            lines.extend([
                "  1. **【架构范式跃迁】** 禁止微调单个 tile 参数草草交卷，必须引入至少 1 项硬件级范式升级（`T.Pipelined` 掩盖 MTE2、`32-AIC T.gemm_v0` 卸载、1-Launch 融合砍启动税、或宽 `T.SimdVF` 合并访存）。",
                "  2. **【Stage-1 同步考核 Std + 24 例合成 Hidden 速度】** 确保主干优化对 Standard 和 Hidden 80 算例同时带来大提速。",
            ])

        if self.hardware_directives:
            lines.append("- **针对性 950DT 硬件加速处方**：")
            for d in self.hardware_directives:
                lines.append(f"  - {d}")

        return "\n".join(lines) + "\n"


def audit_candidate_zip(zip_path: str | Path) -> StaticZipAudit:
    p = Path(zip_path)
    audit = StaticZipAudit(zip_exists=p.is_file())
    if not audit.zip_exists:
        return audit
    try:
        with zipfile.ZipFile(p) as zf:
            chunks: list[str] = []
            for name in zf.namelist():
                if name.endswith(".py") and "__pycache__" not in name:
                    audit.py_file_count += 1
                    txt = zf.read(name).decode("utf-8", errors="ignore")
                    chunks.append(txt)
            code = "\n".join(chunks)
            audit.total_lines = len(code.splitlines())
            audit.prim_func_count = len(re.findall(r"@T\.prim_func|@tilelang\.jit", code))
            audit.uses_pipeline = ("T.Pipelined" in code or "T.pipelined" in code)
            audit.uses_gemm = ("T.gemm" in code or "T.tile.gemm" in code)
            audit.uses_simdvf = ("T.SimdVF" in code or "T.simt" in code or "SIMT" in code)
            audit.uses_sync_cross_core = (
                "ascend_cross_core_set_flag" in code or "T.sync_all" in code
            )
            audit.has_torch_npu_fallback = bool(
                re.search(r"torch_npu\.npu_|torch\.nn\.functional\.conv", code)
            )
            audit.has_triton = bool(
                re.search(r"^\s*(?:import\s+triton|from\s+triton\b)", code, re.M)
            )
    except Exception:
        pass
    return audit


def extract_top_loss_cases(op_dir: Path) -> list[CaseLossItem]:
    """Parse latest eval report json or COMPACT_BRIEF.md for top point-loss cases."""
    items: list[CaseLossItem] = []
    # 1. Try JSON eval reports under ops/<op>/
    json_cands = sorted(
        glob.glob(str(op_dir / "**/*eval*.json"), recursive=True),
        key=lambda x: os.path.getmtime(x),
        reverse=True,
    )[:3]
    for jp in json_cands:
        try:
            obj = json.loads(Path(jp).read_text(encoding="utf-8", errors="ignore"))
            ops_list = obj.get("operators") or []
            if ops_list and isinstance(ops_list[0], dict):
                cases = ops_list[0].get("cases") or []
                for c in cases:
                    ps = float(c.get("perf_score") or 0.0)
                    us = float(c.get("elapsed_us") or 0.0)
                    dk = (c.get("op_times") or {}).get("device_kernels") or {}
                    nk = int(sum(dk.values())) if isinstance(dk, dict) and dk else 1
                    rec = max(0.0, (1.0 - ps) * 3.5)
                    items.append(
                        CaseLossItem(
                            case_id=str(c.get("case_id") or "?"),
                            elapsed_us=us,
                            perf_score=ps,
                            launch_count=nk,
                            recoverable_pts=rec,
                        )
                    )
                if items:
                    items.sort(key=lambda x: (x.recoverable_pts, x.elapsed_us), reverse=True)
                    return items[:6]
        except Exception:
            continue

    # 2. Fallback: parse COMPACT_BRIEF.md lines matching `case_id ... us ... ps=`
    brief_p = op_dir / "COMPACT_BRIEF.md"
    if brief_p.is_file():
        txt = brief_p.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(
            r"([a-z0-9_]+_\d+)[^\n]{0,40}?(\d+(?:\.\d+)?)\s*us[^\n]{0,40}?(?:ps|perf)[=:\s]+(\d+\.\d+)",
            txt,
            re.I,
        ):
            cid, us_s, ps_s = m.group(1), m.group(2), m.group(3)
            ps = float(ps_s)
            items.append(
                CaseLossItem(
                    case_id=cid,
                    elapsed_us=float(us_s),
                    perf_score=ps,
                    launch_count=1,
                    recoverable_pts=max(0.0, (1.0 - ps) * 3.5),
                )
            )
        if items:
            items.sort(key=lambda x: (x.recoverable_pts, x.elapsed_us), reverse=True)
            return items[:6]
    return items


def build_big_jump_prescription(
    op_name: str,
    archetype: str = "generic",
    zip_path: str | Path | None = None,
    op_dir: str | Path | None = None,
    official_std: float = 0.0,
    official_hidden: float = 0.0,
    top1_std: float = 0.0,
    top1_hidden: float = 0.0,
    force_mode: str | None = None,
) -> BigJumpPrescription:
    audit = audit_candidate_zip(zip_path) if zip_path else StaticZipAudit()
    top_cases = extract_top_loss_cases(Path(op_dir)) if op_dir else []
    std_gap = max(0.0, top1_std - official_std)
    hid_gap = max(0.0, top1_hidden - official_hidden)
    cliff = (official_hidden - official_std) if (official_std > 0 and official_hidden > 0) else 0.0

    # Complex multi-kernel ops where clean-slate rewrites have been empirically falsified -> Targeted Surgery!
    TARGETED_SURGERY_OPS = {
        "FlashAttentionScoreGradEnhance",
        "Conv2D",
        "ROIAlign",
        "AttentionResidual",
    }

    # Classify Big-Jump mode
    if force_mode in ("CLEAN_SLATE_REWRITE", "HIDDEN_CLIFF_REPAIR", "BIG_JUMP_PARADIGM", "TARGETED_SURGERY"):
        mode = force_mode
    elif op_name in TARGETED_SURGERY_OPS:
        mode = "TARGETED_SURGERY"
    elif cliff <= -8.0 and (hid_gap >= 10.0) and official_std >= 52.0:
        mode = "HIDDEN_CLIFF_REPAIR"
    elif (
        audit.total_lines >= 1200
        or audit.prim_func_count >= 20
        or (official_std > 0 and official_std < 55.0 and std_gap >= 12.0)
    ):
        mode = "CLEAN_SLATE_REWRITE"
    else:
        mode = "BIG_JUMP_PARADIGM"

    bottlenecks: list[str] = []
    directives: list[str] = []

    if audit.prim_func_count >= 20 or audit.total_lines >= 1200:
        bottlenecks.append(
            f"**严重过拟合/代码膨胀**：现役包有 `{audit.total_lines}` 行、`{audit.prim_func_count}` 个 `@T.prim_func`，分支碎片化导致 80 Hidden 算例频繁跌入低效兜底核。"
        )
    if cliff <= -8.0:
        bottlenecks.append(
            f"**Hidden 断崖失血（`{cliff:+.1f}` 分）**：Standard `{official_std:.1f}` vs Hidden `{official_hidden:.1f}`，必须优先重构通用主核与尾块路径。"
        )
    if audit.zip_exists and not audit.uses_pipeline:
        bottlenecks.append("**缺失 `T.Pipelined` 流水双缓冲**：MTE2 访存与 VEC/AIC 计算串行执行，带宽利用率严重受限。")
        directives.append("在主循环显式引入 `T.Pipelined(..., num_stages=2)` 分离精确主块与尾块，隐藏 GM->UB/L1 搬运延迟。")
    if audit.zip_exists and archetype in CUBE_ELIGIBLE_ARCHETYPES and not audit.uses_gemm:
        bottlenecks.append("**未启用 32-AIC Cube 矩阵引擎**：计算密集算子仍停留在 AIV 向量循环，吞吐受限。")
        directives.append("将主干矩阵/卷积/投影切入 32-AIC `T.gemm_v0` + L1 双缓冲 CV 融合流水，释放 Ascend950DT Cube 算力。")
    if audit.zip_exists and archetype in VECTOR_SPATIAL_ARCHETYPES and not audit.uses_simdvf:
        bottlenecks.append("**缺失宽向量 `T.SimdVF` / SIMT 并行**：标量循环逐元素处理导致 AIV 向量吞吐大打折扣。")
        directives.append("在连续通道/归约维度展开 `T.SimdVF`（128~256 宽向量）+ 128MB L2 `NORMAL_FV` 突发读写，消除逐元素标量循环。")
    if audit.has_torch_npu_fallback:
        bottlenecks.append("**残留 `torch_npu` / `F.conv` 兜底路径**：存在额外 host/aclnn 开销或 Hidden 退化风险，必须彻底替换为原生纯 TileLang。")
        directives.append("彻底移除 `torch_npu.npu_*` / `F.conv` 兜底代码，用统一纯 TileLang 动态内核全覆盖。")
    if any(c.launch_count >= 2 for c in top_cases):
        bottlenecks.append("**多核发射启动税（`launches >= 2`）**：小算例单次 launch 开销 ~1.05us，多发射直接吞噬大部分得分。")
        directives.append("将多步 kernel 融合为 1-Launch 持久核 + 动态缩核 `grid = min(64, needed_blocks)`，压低小算例耗时至 `1.1~2.0us`。")

    if not directives:
        directives.append("围绕 Roofline 第一瓶颈实施算法级重写（1-Launch 融合 + 双缓冲流水 + 动态泛化 grid），同步在 24 例合成 Hidden 形状上验证大提速。")

    target_jump = round(max(4.0, min(18.0, 0.35 * max(std_gap, hid_gap))), 1)
    max_ssh = 10 if mode in ("CLEAN_SLATE_REWRITE", "HIDDEN_CLIFF_REPAIR", "TARGETED_SURGERY") else 8

    return BigJumpPrescription(
        op_name=op_name,
        archetype=archetype,
        mode=mode,
        official_std=official_std,
        official_hidden=official_hidden,
        top1_std=top1_std,
        top1_hidden=top1_hidden,
        std_gap=std_gap,
        hid_gap=hid_gap,
        hidden_cliff=cliff,
        audit=audit,
        bottlenecks=bottlenecks,
        top_loss_cases=top_cases,
        hardware_directives=directives,
        target_jump_pts=target_jump,
        max_ssh_budget=max_ssh,
    )
