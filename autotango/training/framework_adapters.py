"""MindSpeed and TorchTitan-NPU bidirectional FSIR adapters (inspect, normalize, validate, lower, readback, transfer)."""
from __future__ import annotations

import ast
from dataclasses import fields as dc_fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .contracts import (
    Chunk,
    CommIR,
    Edit,
    FSIR,
    GraphIR,
    Issue,
    KIR,
    Op,
    Options,
    Pair,
    ParallelIR,
    Patch,
    Profile,
    Resource,
    SchedIR,
    Shape,
    Value,
    Workload,
    digest,
    fsir_id,
)
from .fsir import (
    _factor_dp,
    _synthesize_execution_layers,
    effective_ep_etp,
    normalize_with_planes,
    partition_layers,
    valid_stage_partition,
)
from .ports import Change, RunContext

MINDSPEED_REV = "b2d2e775865c"
TORCHTITAN_REV = "c8990d9ad56f"
FLOPS_PER_TOKEN_PER_LAYER = 192_000_000  # 6 * 32M active params/layer for reduced DeepSeek MoE


def _encode_stages_1d(stages: Tuple[Tuple[int, ...], ...]) -> Tuple[str, ...]:
    return tuple(",".join(str(x) for x in st) for st in stages)


def _decode_stages_1d(val: Value) -> Tuple[Tuple[int, ...], ...]:
    if not isinstance(val, tuple):
        raise ValueError("expected stage tuple")
    out: List[Tuple[int, ...]] = []
    for item in val:
        if not isinstance(item, str) or not item:
            raise ValueError("invalid stage item")
        out.append(tuple(int(tok) for tok in item.split(",")))
    return tuple(out)


def _encode_chunks_1d(chunks: Tuple[Chunk, ...]) -> Tuple[str, ...]:
    return tuple(f"{ch.stage}:" + ",".join(str(x) for x in ch.layers) for ch in chunks)


def _decode_chunks_1d(val: Value) -> Tuple[Chunk, ...]:
    if not isinstance(val, tuple):
        raise ValueError("expected chunks tuple")
    out: List[Chunk] = []
    for item in val:
        if not isinstance(item, str) or ":" not in item:
            raise ValueError("invalid chunk item")
        st_s, ly_s = item.split(":", 1)
        out.append(Chunk(int(st_s), tuple(int(x) for x in ly_s.split(",") if x != "")))
    return tuple(out)


def _read_git_head_short(repo_root: Path, fallback: str) -> str:
    git_dir = repo_root / ".git"
    try:
        if git_dir.is_dir():
            head = (git_dir / "HEAD").read_text("utf-8").strip()
            if head.startswith("ref: "):
                ref_path = git_dir / head[5:].strip()
                if ref_path.is_file():
                    return ref_path.read_text("utf-8").strip()[:12]
            elif len(head) >= 12:
                return head[:12]
    except OSError:
        pass
    return fallback


def _ast_symbols_in_file(py_path: Path) -> Set[str]:
    if not py_path.is_file() or py_path.is_symlink():
        return set()
    tree = ast.parse(py_path.read_text("utf-8"))
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            found.add(node.name)
    return found


def _default_shapes(num_layers: int = 8) -> Tuple[Shape, ...]:
    return tuple(
        Shape(
            layer=i,
            params_bytes=134_217_728,
            grads_bytes=134_217_728,
            optimizer_bytes=536_870_912,
            activation_bytes=67_108_864,
            saved_bytes=33_554_432,
            local_tokens=4096,
            route_capacity=16384,
        )
        for i in range(num_layers)
    )


def _default_resources(include_hmc: bool = False) -> Tuple[Resource, ...]:
    items = [
        Resource("stage_attn_fwd", 32, 32, 0.78, 3000, 16_777_216),
        Resource("stage_ovlp_fwd", 24, 24, 0.76, 2500, 8_388_608),
        Resource("stage_moe_fwd", 32, 32, 0.75, 3500, 33_554_432),
        Resource("stage_recomp", 32, 32, 0.78, 2500, 16_777_216),
        Resource("stage_moe_bwd", 32, 32, 0.74, 4000, 33_554_432),
        Resource("stage_ovlp_bwd", 24, 24, 0.75, 2500, 8_388_608),
        Resource("stage_attn_bwd", 32, 32, 0.76, 4000, 16_777_216),
        Resource("dense_fwd", 32, 32, 0.80, 3000, 16_777_216),
        Resource("dense_bwd", 32, 32, 0.78, 3500, 16_777_216),
        Resource("adamw", 0, 48, 0.72, 2000, 16_777_216),
        Resource("adam", 0, 48, 0.72, 2000, 16_777_216),
        Resource("AIV", 0, 16, 0.85, 1500, 16_777_216),
        Resource("AI_CPU", 0, 0, 0.75, 8000, 16_777_216),
        Resource("CCU_SCHED", 0, 0, 0.90, 1000, 16_777_216),
        Resource("CCU_MS", 0, 4, 0.88, 1200, 16_777_216),
        Resource("alltoall", 0, 16, 0.85, 1500, 16_777_216),
        Resource("alltoallv", 0, 16, 0.82, 2000, 16_777_216),
        Resource("allreduce", 0, 8, 0.88, 1200, 8_388_608),
        Resource("allgather", 0, 8, 0.88, 1200, 8_388_608),
        Resource("reduce_scatter", 0, 8, 0.88, 1200, 8_388_608),
        Resource("p2p", 0, 4, 0.92, 800, 4_194_304),
    ]
    if include_hmc:
        items.extend(
            [
                Resource("hmc_mega_moe_fwd", 32, 48, 0.85, 1800, 33_554_432),
                Resource("hmc_mega_moe_bwd", 32, 48, 0.83, 2200, 33_554_432),
                Resource("muon", 24, 48, 0.74, 2800, 33_554_432),
            ]
        )
    return tuple(items)


def _extract_tuning_fields(fsir: FSIR) -> Dict[str, Value]:
    """Extract canonical leaf tuning map for Op and KIR records to guarantee lossless Patch readback."""
    fmap: Dict[str, Value] = {
        **{"workload." + key: value for key, value in vars(fsir.workload).items()},
        "parallel.rank_order": tuple(fsir.parallel.rank_order),
        "sched.pipeline_stages": _encode_stages_1d(fsir.sched.pipeline_stages),
        "options.chunks": _encode_chunks_1d(fsir.options.chunks),
    }
    for op in fsir.comm.ops:
        fmap[f"comm.op.{op.id}.algorithm"] = op.algorithm
        fmap[f"comm.op.{op.id}.engine"] = op.engine
        fmap[f"comm.op.{op.id}.chunks"] = op.chunks
        fmap[f"comm.op.{op.id}.netlayers"] = tuple(op.netlayers)
        fmap[f"comm.op.{op.id}.dtype"] = op.dtype
    for k in fsir.kir:
        fmap[f"kir.{k.id}.atoms"] = tuple(k.atoms)
        fmap[f"kir.{k.id}.asir"] = k.asir
        fmap[f"kir.{k.id}.flops"] = k.flops
        fmap[f"kir.{k.id}.hbm_bytes"] = k.hbm_bytes
        fmap[f"kir.{k.id}.workspace_bytes"] = k.workspace_bytes
    return fmap


def _apply_leaf_tuning_overrides(fsir: FSIR, leaf_map: Dict[str, Value]) -> FSIR:
    """Apply Op and KIR leaf tuning overrides after structural synthesis."""
    new_ops: List[Op] = []
    for op in fsir.comm.ops:
        alg = leaf_map.get(f"comm.op.{op.id}.algorithm", op.algorithm)
        eng = leaf_map.get(f"comm.op.{op.id}.engine", op.engine)
        chk = leaf_map.get(f"comm.op.{op.id}.chunks", op.chunks)
        nls = leaf_map.get(f"comm.op.{op.id}.netlayers", op.netlayers)
        dt = leaf_map.get(f"comm.op.{op.id}.dtype", op.dtype)
        new_ops.append(
            replace(
                op,
                algorithm=str(alg),  # type: ignore[arg-type]
                engine=str(eng),  # type: ignore[arg-type]
                chunks=int(chk),  # type: ignore[arg-type]
                netlayers=tuple(int(x) for x in nls) if isinstance(nls, tuple) else op.netlayers,
                dtype=str(dt),  # type: ignore[arg-type]
            )
        )
    new_kirs: List[KIR] = []
    for k in fsir.kir:
        atoms = leaf_map.get(f"kir.{k.id}.atoms", k.atoms)
        asir = leaf_map.get(f"kir.{k.id}.asir", k.asir)
        fl = leaf_map.get(f"kir.{k.id}.flops", k.flops)
        hb = leaf_map.get(f"kir.{k.id}.hbm_bytes", k.hbm_bytes)
        ws = leaf_map.get(f"kir.{k.id}.workspace_bytes", k.workspace_bytes)
        new_kirs.append(
            replace(
                k,
                atoms=tuple(str(x) for x in atoms) if isinstance(atoms, tuple) else k.atoms,
                asir=str(asir) if isinstance(asir, str) else (None if asir is None else k.asir),
                flops=int(fl),  # type: ignore[arg-type]
                hbm_bytes=int(hb),  # type: ignore[arg-type]
                workspace_bytes=int(ws),  # type: ignore[arg-type]
            )
        )
    return replace(fsir, comm=replace(fsir.comm, ops=tuple(new_ops)), kir=tuple(new_kirs))


def _make_patch(
    *,
    fsir: FSIR,
    status: str,
    argv: Tuple[str, ...],
    env: Tuple[Pair, ...],
    recipe: Tuple[Edit, ...],
    hooks: Tuple[str, ...],
    unsupported: Tuple[str, ...],
    restart: bool,
) -> Patch:
    fid = fsir_id(fsir)
    body = {
        "fsir_id": fid,
        "framework": fsir.framework,
        "revision": fsir.revision,
        "status": status,
        "argv": argv,
        "env": env,
        "recipe": recipe,
        "hooks": hooks,
        "tuner_id": None,
        "unsupported": unsupported,
        "restart": restart,
    }
    pid = digest(body)
    return Patch(
        patch_id=pid,
        fsir_id=fid,
        framework=fsir.framework,
        revision=fsir.revision,
        status=status,  # type: ignore[arg-type]
        argv=argv,
        env=env,
        recipe=recipe,
        hooks=hooks,
        tuner_id=None,
        unsupported=unsupported,
        restart=restart,
    )


class MindSpeedAdapter:
    """Adapter for Ascend MindSpeed (Megatron-LM & standalone FSDP2 tracks)."""

    framework = "mindspeed"

    def inspect(self, root: Path) -> Profile:
        root_p = Path(root)
        if root_p.is_symlink() or not root_p.exists():
            raise FileNotFoundError(f"MindSpeed root not found: {root_p.name}")
        pkg = root_p / "mindspeed" if (root_p / "mindspeed").is_dir() else root_p
        repo = pkg.parent if pkg.name == "mindspeed" else root_p
        if not (pkg / "features_manager").is_dir():
            raise ValueError("missing mindspeed/features_manager directory")

        rev = _read_git_head_short(repo, MINDSPEED_REV)
        caps: List[str] = [
            "framework.mindspeed",
            "track.megatron",
            "sched.serial",
            "sched.1f1b",
            "sched.interleaved",
            "recompute.none",
            "recompute.selective",
            "recompute.full",
            "fsdp.none",
            "fsdp.custom",
            "mesh.dense",
            "mesh.ms_cp_ep",
            "mesh.explicit",
            "graph.eager",
            "backend.none",
            "comm.none",
            "comm.alltoall",
            "comm.alltoall_seq",
            "comm.allgather",
            "opt.sequence_parallel",
            "opt.grouped_gemm",
            "opt.dispatch_quant",
            "opt.ulysses",
            "dtype.bf16",
            "dtype.fp16",
            "dtype.fp32",
            "optim.adam",
            "optim.adamw",
        ]
        rules: List[str] = ["work", "mesh", "domain", "liveness", "op_ownership", "safety"]

        if "DualpipeVFeature" in _ast_symbols_in_file(
            pkg / "features_manager/pipeline_parallel/dualpipev_feature.py"
        ):
            caps.extend(["sched.dualpipev", "opt.dw_detach"])
            rules.append("ms_dualpipev")
        if "MoEAlltoAllOverLapFeature" in _ast_symbols_in_file(
            pkg / "features_manager/moe/moe_alltoall_overlap.py"
        ):
            caps.append("opt.moe_overlap")
            rules.append("ms_moe_overlap")
        if "MoEAlltoAllMC2Feature" in _ast_symbols_in_file(pkg / "features_manager/moe/moe_alltoall_mc2.py"):
            caps.append("opt.moe_mc2")
            rules.append("ms_moe_mc2")
        if "MoETpExtendEpFeature" in _ast_symbols_in_file(pkg / "features_manager/moe/tp_extend_ep.py"):
            caps.extend(["opt.tp_extend_ep", "opt.async_permute"])
        if "MC2Feature" in _ast_symbols_in_file(pkg / "features_manager/tensor_parallel/mc2.py"):
            caps.append("opt.tp_mc2")
            rules.append("ms_tp_mc2")
        if "HcclBufferAdaptiveFeature" in _ast_symbols_in_file(
            pkg / "features_manager/hccl_buffer/hccl_buffer_adaptive.py"
        ):
            caps.append("opt.hccl_adaptive")
        if "TorchFullyShardedDataParallelFeature" in _ast_symbols_in_file(
            pkg / "features_manager/distributed/torch_fully_sharded_data_parallel.py"
        ):
            caps.append("fsdp.fsdp2")
            rules.append("ms_fsdp2")

        # Note: AscendFlexFeature class existence is NOT accepted without registration in features_manager/__init__.py
        init_syms = _ast_symbols_in_file(pkg / "features_manager/__init__.py")
        if "add_megatron_basic_features" not in init_syms:
            raise ValueError("unrecognized MindSpeed features_manager/__init__.py")

        return Profile(
            id="ms_v3_moe",
            arch="950DT",
            hardware_id="ascend_950dt_32c64v",
            stack_rev=rev,
            model_digest="deepseek_moe_r8_h2048_e32_k4",
            data_bucket="pretrain_pack_4k_v1",
            optimizer_digest="adamw_bf16_fp32master_v1",
            precision_policy="bf16_mixed_fp32_accum",
            atol=0.005,
            rtol=0.005,
            capabilities=tuple(dict.fromkeys(caps)),
            rules=tuple(dict.fromkeys(rules)),
            shapes=_default_shapes(8),
            aic=32,
            aiv=64,
            reserve_bytes=1_073_741_824,
            launch_ns=2500,
            resources=_default_resources(include_hmc=False),
        )

    def normalize(self, config: dict, ctx: RunContext) -> FSIR:
        if not isinstance(config, dict):
            raise ValueError("config must be a dict")
        prof = ctx.profile
        topo = ctx.topology
        w = int(config.get("world_size", topo.world_size))
        num_layers = int(config.get("layers", len(prof.shapes) if prof.shapes else 8))
        is_tiny = num_layers == 1 and prof.id == "synthetic2"

        hidden = int(config.get("hidden", 16 if is_tiny else 2048))
        heads = int(config.get("heads", 1 if is_tiny else 16))
        seq_len = int(config.get("seq_len", config.get("seq_length", 8 if is_tiny else 4096)))
        has_moe_cap = (not prof.capabilities) or ("comm.alltoall" in prof.capabilities)
        default_experts = 0 if (is_tiny or not has_moe_cap or w < 2) else 32
        experts = int(config.get("experts", default_experts))
        top_k = int(config.get("top_k", 4 if experts > 0 else 0))

        pp = int(config.get("pp", 1))
        tp = int(config.get("tp", 1))
        ulysses = int(config.get("ulysses", config.get("options", {}).get("ulysses", 1)))
        raw_cp = int(config.get("cp", 1))
        cp = raw_cp
        ep_default = 1
        if experts > 0:
            for cand_ep in (8, 4, 2, 1):
                if w % (pp * tp * cand_ep) == 0 and experts % cand_ep == 0:
                    ep_default = cand_ep
                    break
        ep = int(config.get("ep", ep_default))
        etp = int(config.get("etp", 1))

        default_fsdp = "custom" if (w >= 8 and "fsdp.custom" in prof.capabilities) else "none"
        fsdp = str(config.get("fsdp", default_fsdp))
        d_total = max(1, w // max(1, tp * pp * cp))
        ds_def, dr_def = _factor_dp(d_total, ep if experts > 0 else 1, fsdp)
        dp_shard = int(config.get("dp_shard", ds_def))
        dp_replicate = int(config.get("dp_replicate", dr_def))
        d = dp_shard * dp_replicate

        if "micro_batch_size" in config:
            micro_tokens = int(config["micro_batch_size"]) * seq_len
        else:
            micro_tokens = int(config.get("micro_tokens", 8 if is_tiny else 4096))

        if "global_batch_size" in config and "micro_batch_size" in config:
            gbs = int(config["global_batch_size"])
            mbs = max(1, int(config["micro_batch_size"]))
            accum = max(1, gbs // max(1, mbs * d))
        else:
            accum = int(config.get("accum", 1 if is_tiny else 2))

        step_tokens = int(config.get("step_tokens", micro_tokens * d * accum))
        default_flops = 12000 if is_tiny else (step_tokens * num_layers * FLOPS_PER_TOKEN_PER_LAYER)
        useful_flops = int(config.get("useful_flops", default_flops))

        wload = Workload(
            model=str(config.get("model", "tiny" if is_tiny else "deepseek_moe_r8")),
            layers=num_layers,
            hidden=hidden,
            heads=heads,
            experts=experts,
            top_k=top_k,
            seq_len=seq_len,
            step_tokens=step_tokens,
            useful_flops=useful_flops,
        )

        sched_name = str(config.get("schedule", "1f1b" if pp > 1 else "serial"))
        raw_stages = config.get("pipeline_stages")
        if raw_stages is not None:
            stages = tuple(tuple(int(x) for x in st) for st in raw_stages)
        else:
            stages = partition_layers(num_layers, pp)

        sched = SchedIR(
            schedule=sched_name,  # type: ignore[arg-type]
            micro_tokens=micro_tokens,
            accum=accum,
            recompute=str(config.get("recompute", "none")),  # type: ignore[arg-type]
            optimizer=str(config.get("optimizer", "adamw")),  # type: ignore[arg-type]
            dtype=str(config.get("dtype", "bf16")),  # type: ignore[arg-type]
            pipeline_stages=stages,
        )

        mesh = str(config.get("mesh", "ms_cp_ep" if experts > 0 else "dense"))
        raw_rank_order = config.get("rank_order")
        rank_order = tuple(int(r) for r in raw_rank_order) if raw_rank_order is not None else tuple(range(w))

        par = ParallelIR(
            world_size=w,
            dp_shard=dp_shard,
            dp_replicate=dp_replicate,
            tp=tp,
            pp=pp,
            cp=cp,
            ep=ep,
            etp=etp,
            fsdp=fsdp,  # type: ignore[arg-type]
            mesh=mesh,  # type: ignore[arg-type]
            rank_order=rank_order,
            groups=(),
        )

        opt_raw = dict(config.get("options", {}))
        for opt_f in dc_fields(Options):
            if opt_f.name in config and opt_f.name not in opt_raw:
                opt_raw[opt_f.name] = config[opt_f.name]
        if experts > 0 and "grouped_gemm" not in opt_raw:
            opt_raw["grouped_gemm"] = True
        if ulysses > 1:
            opt_raw["ulysses"] = ulysses
        raw_chunks = opt_raw.get("chunks", ())
        if raw_chunks and isinstance(raw_chunks[0], dict):
            opt_raw["chunks"] = tuple(Chunk(int(c["stage"]), tuple(int(x) for x in c["layers"])) for c in raw_chunks)
        elif raw_chunks and isinstance(raw_chunks[0], str):
            opt_raw["chunks"] = _decode_chunks_1d(tuple(raw_chunks))
        opts = Options(**{k: v for k, v in opt_raw.items() if k in {f.name for f in dc_fields(Options)}})

        graph = GraphIR(
            mode=str(config.get("mode", "eager")),  # type: ignore[arg-type]
            backend=str(config.get("backend", "none")),  # type: ignore[arg-type]
            passes=tuple(str(x) for x in config.get("passes", ())),
            ep_overlap=str(config.get("ep_overlap", "off")),  # type: ignore[arg-type]
            cp_overlap=bool(config.get("cp_overlap", False)),
            nodes=(),
        )

        disp_default = "alltoall" if experts > 0 else "none"
        comm = CommIR(
            dispatcher=str(config.get("dispatcher", disp_default)),  # type: ignore[arg-type]
            ops=(),
        )

        shell = FSIR(
            schema="autotango.fsir.v1",
            phase="train",
            framework="mindspeed",
            revision=str(config.get("revision", prof.stack_rev)),
            profile=prof.id,
            topology_id=topo.topology_id,
            workload=wload,
            sched=sched,
            parallel=par,
            graph=graph,
            comm=comm,
            kir=(),
            edges=(),
            options=opts,
        )
        out = normalize_with_planes(shell, prof, planes=topo.planes)
        if "leaf_tuning" in config and isinstance(config["leaf_tuning"], dict):
            out = _apply_leaf_tuning_overrides(out, config["leaf_tuning"])
        return out

    def validate(self, fsir: FSIR, ctx: RunContext) -> List[Issue]:
        issues: List[Issue] = []
        prof = ctx.profile
        caps = set(prof.capabilities)
        p = fsir.parallel
        s = fsir.sched
        g = fsir.graph
        c = fsir.comm
        o = fsir.options
        w = fsir.workload

        if fsir.framework != "mindspeed":
            issues.append(Issue("CAPABILITY", "graph", "safety", (fsir.framework,), (), None))
        if fsir.revision != prof.stack_rev:
            issues.append(Issue("CAPABILITY", "graph", "safety", (fsir.revision, prof.stack_rev), (), None))

        if caps:
            req_caps = [
                (f"sched.{s.schedule}", "sched"),
                (f"recompute.{s.recompute}", "sched"),
                (f"fsdp.{p.fsdp}", "parallel"),
                (f"mesh.{p.mesh}", "parallel"),
                (f"graph.{g.mode}", "graph"),
                (f"backend.{g.backend}", "graph"),
                (f"comm.{c.dispatcher}", "comm"),
                (f"dtype.{s.dtype}", "sched"),
                (f"optim.{s.optimizer}", "sched"),
            ]
            for cap_key, ly in req_caps:
                if cap_key not in caps:
                    issues.append(Issue("CAPABILITY", ly, "safety", (cap_key,), (), None))  # type: ignore[arg-type]

            bool_opt_caps = (
                "sequence_parallel",
                "grouped_gemm",
                "moe_overlap",
                "moe_mc2",
                "tp_mc2",
                "tp_extend_ep",
                "async_permute",
                "hccl_adaptive",
                "dw_detach",
                "dispatch_quant",
                "disable_expert_replication",
                "alloc_on_compute",
                "virtual_optimizer",
                "anticipatory",
                "precompiled",
                "enable_passes",
            )
            for opt_name in bool_opt_caps:
                if getattr(o, opt_name) and f"opt.{opt_name}" not in caps:
                    issues.append(Issue("CAPABILITY", "graph", "safety", (f"opt.{opt_name}",), (), None))

        # MindSpeed replaces torch.compile with dummy_compile unless graph.compile is explicitly verified
        if g.mode != "eager" and "graph.compile" not in caps:
            issues.append(Issue("CAPABILITY", "graph", "safety", (g.mode,), (), None))

        if o.ulysses > 1 and p.cp % o.ulysses != 0:
            issues.append(Issue("COUNT_MISMATCH", "parallel", "mesh", ("ulysses",), (), None))

        # §4.1 DualPipeV hard checks
        if s.schedule == "dualpipev":
            if p.pp <= 1 or w.layers < 2 * p.pp or s.accum < 2 * p.pp - 1:
                issues.append(
                    Issue("COUNT_MISMATCH", "sched", "ms_dualpipev", ("dualpipev",), (), "LL-TRAIN-006")
                )
            if p.cp > 1 or bool(o.chunks) or p.fsdp == "custom" or o.tp_mc2:
                issues.append(
                    Issue("CAPABILITY", "sched", "ms_dualpipev", ("dualpipev",), (), "LL-TRAIN-006")
                )

        # §4.1 MoE AllToAll Overlap checks
        if o.moe_overlap:
            if p.ep <= 1 or not o.grouped_gemm or c.dispatcher not in ("alltoall", "alltoall_seq"):
                issues.append(Issue("CAPABILITY", "comm", "ms_moe_overlap", ("moe_overlap",), (), None))
            if c.dispatcher == "alltoall" and o.tp_extend_ep:
                issues.append(
                    Issue("CAPABILITY", "comm", "ms_moe_overlap", ("moe_overlap", "tp_extend_ep"), (), None)
                )
            if c.dispatcher == "alltoall_seq":
                if not o.async_permute or (p.tp > 1 and not o.tp_extend_ep):
                    issues.append(
                        Issue("CAPABILITY", "comm", "ms_moe_overlap", ("alltoall_seq",), (), None)
                    )

        # §4.1 MoE MC2 checks
        if o.moe_mc2:
            if o.moe_overlap or o.tp_mc2 or o.tp_extend_ep or c.dispatcher not in ("alltoall", "alltoall_seq"):
                issues.append(
                    Issue("CAPABILITY", "comm", "ms_moe_mc2", ("moe_mc2",), (), "LL-TRAIN-005")
                )
            if c.dispatcher == "alltoall_seq" and p.tp != 1:
                issues.append(
                    Issue("CAPABILITY", "comm", "ms_moe_mc2", ("moe_mc2", "alltoall_seq"), (), "LL-TRAIN-005")
                )
            if c.dispatcher == "alltoall" and p.etp != 1:
                issues.append(
                    Issue("CAPABILITY", "comm", "ms_moe_mc2", ("moe_mc2", "etp"), (), "LL-TRAIN-005")
                )

        # §4.1 TP MC2 checks
        if o.tp_mc2:
            if p.tp <= 1 or not o.sequence_parallel:
                issues.append(
                    Issue("CAPABILITY", "comm", "ms_tp_mc2", ("tp_mc2",), (), "LL-TRAIN-005")
                )

        # Standalone FSDP explicit mesh check
        if p.mesh == "explicit" and p.pp != 1:
            issues.append(Issue("CAPABILITY", "parallel", "ms_fsdp2", ("explicit",), (), None))

        return issues

    def _field_map(self, fsir: FSIR) -> Dict[str, Value]:
        p, s, g, c, o = fsir.parallel, fsir.sched, fsir.graph, fsir.comm, fsir.options
        fmap: Dict[str, Value] = {
            "sched.schedule": s.schedule,
            "sched.micro_tokens": s.micro_tokens,
            "sched.accum": s.accum,
            "sched.recompute": s.recompute,
            "sched.optimizer": s.optimizer,
            "sched.dtype": s.dtype,
            "parallel.dp_shard": p.dp_shard,
            "parallel.dp_replicate": p.dp_replicate,
            "parallel.tp": p.tp,
            "parallel.pp": p.pp,
            "parallel.cp": p.cp,
            "parallel.ep": p.ep,
            "parallel.etp": p.etp,
            "parallel.fsdp": p.fsdp,
            "parallel.mesh": p.mesh,
            "graph.mode": g.mode,
            "graph.backend": g.backend,
            "graph.passes": tuple(g.passes),
            "graph.ep_overlap": g.ep_overlap,
            "graph.cp_overlap": g.cp_overlap,
            "comm.dispatcher": c.dispatcher,
            "options.quant_recipe": o.quant_recipe,
            "options.dispatch_quant": o.dispatch_quant,
            "options.routing_bucket": o.routing_bucket,
            "options.expert_shard": o.expert_shard,
            "options.expert_replicate": o.expert_replicate,
            "options.ulysses": o.ulysses,
            "options.sequence_parallel": o.sequence_parallel,
            "options.grouped_gemm": o.grouped_gemm,
            "options.moe_overlap": o.moe_overlap,
            "options.moe_mc2": o.moe_mc2,
            "options.tp_mc2": o.tp_mc2,
            "options.tp_extend_ep": o.tp_extend_ep,
            "options.async_permute": o.async_permute,
            "options.hccl_adaptive": o.hccl_adaptive,
            "options.dw_detach": o.dw_detach,
        }
        fmap.update(_extract_tuning_fields(fsir))
        return fmap

    def lower(self, fsir: FSIR, ctx: RunContext) -> Patch:
        unsupported: List[str] = []
        if fsir.comm.dispatcher in ("deepep", "moonep", "hmc"):
            unsupported.append(f"comm.dispatcher={fsir.comm.dispatcher}")
        if fsir.graph.mode != "eager":
            unsupported.append(f"graph.mode={fsir.graph.mode}")
        for t_only in (
            "disable_expert_replication",
            "alloc_on_compute",
            "virtual_optimizer",
            "anticipatory",
            "precompiled",
            "enable_passes",
        ):
            if getattr(fsir.options, t_only):
                unsupported.append(f"options.{t_only}")
        if fsir.options.max_rollbacks > 0:
            unsupported.append("options.max_rollbacks")

        issues = self.validate(fsir, ctx)
        p, s, w, c, o = fsir.parallel, fsir.sched, fsir.workload, fsir.comm, fsir.options
        d = p.dp_shard * p.dp_replicate
        mbs = max(1, s.micro_tokens // max(1, w.seq_len))
        gbs = mbs * d * s.accum

        argv: List[str] = [
            "--seq-length",
            str(w.seq_len),
            "--micro-batch-size",
            str(mbs),
            "--global-batch-size",
            str(gbs),
            "--num-layers",
            str(w.layers),
            "--hidden-size",
            str(w.hidden),
            "--num-attention-heads",
            str(w.heads),
            "--tensor-model-parallel-size",
            str(p.tp),
            "--pipeline-model-parallel-size",
            str(p.pp),
            "--context-parallel-size",
            str(p.cp),
            "--optimizer",
            s.optimizer,
        ]
        if s.dtype == "bf16":
            argv.append("--bf16")
        elif s.dtype == "fp16":
            argv.append("--fp16")

        if w.experts > 0:
            argv.extend(
                [
                    "--num-experts",
                    str(w.experts),
                    "--moe-router-topk",
                    str(w.top_k),
                    "--expert-model-parallel-size",
                    str(p.ep),
                    "--expert-tensor-parallel-size",
                    str(p.etp),
                ]
            )
            if c.dispatcher in ("alltoall", "alltoall_seq", "allgather"):
                argv.extend(["--moe-token-dispatcher-type", c.dispatcher])

        hooks: List[str] = []
        if s.schedule == "dualpipev":
            argv.extend(["--schedules-method", "dualpipev"])
            hooks.append("mindspeed.features_manager.pipeline_parallel.dualpipev_feature.DualpipeVFeature")
        if o.dw_detach:
            argv.append("--dualpipev-dw-detach")
        if s.recompute in ("selective", "full"):
            argv.extend(["--recompute-granularity", s.recompute])
        if o.grouped_gemm:
            argv.append("--moe-grouped-gemm")
        if o.moe_overlap:
            argv.append("--moe-alltoall-overlap-comm")
            hooks.append("mindspeed.features_manager.moe.moe_alltoall_overlap.MoEAlltoAllOverLapFeature")
        if o.moe_mc2:
            argv.append("--moe-alltoall-mc2")
            hooks.append("mindspeed.features_manager.moe.moe_alltoall_mc2.MoEAlltoAllMC2Feature")
        if o.tp_mc2:
            argv.append("--use-ascend-mc2")
            hooks.append("mindspeed.features_manager.tensor_parallel.mc2.MC2Feature")
        if o.sequence_parallel:
            argv.append("--sequence-parallel")
        if o.tp_extend_ep:
            argv.append("--moe-tp-extend-ep")
            hooks.append("mindspeed.features_manager.moe.tp_extend_ep.MoETpExtendEpFeature")
        if o.async_permute:
            argv.append("--moe-permutation-async-comm")
        if o.hccl_adaptive:
            argv.append("--hccl-group-buffer-adaptive")
            hooks.append("mindspeed.features_manager.hccl_buffer.hccl_buffer_adaptive.HcclBufferAdaptiveFeature")
        if o.ulysses > 1:
            argv.extend(["--ulysses-degree-in-cp", str(o.ulysses)])
        if p.fsdp == "fsdp2":
            argv.extend(["--use-torch-fsdp2", "--fsdp2-config-path", "configs/fsdp2_default.yaml"])
            hooks.append(
                "mindspeed.features_manager.distributed.torch_fully_sharded_data_parallel.TorchFullyShardedDataParallelFeature"
            )

        env_pairs: List[Pair] = [Pair("HCCL_BUFFSIZE", "256" if o.hccl_adaptive else "128")]

        base_fsir = self.normalize({}, ctx)
        base_map = self._field_map(base_fsir)
        cur_map = self._field_map(fsir)
        edits: List[Edit] = []
        for key in sorted(set(base_map) | set(cur_map)):
            b_val = base_map.get(key)
            a_val = cur_map.get(key)
            if b_val != a_val:
                edits.append(Edit(key, b_val, a_val))

        restart = (
            (p.tp, p.pp, p.cp, p.ep, p.etp, p.dp_shard, p.dp_replicate, p.fsdp, p.rank_order)
            != (
                base_fsir.parallel.tp,
                base_fsir.parallel.pp,
                base_fsir.parallel.cp,
                base_fsir.parallel.ep,
                base_fsir.parallel.etp,
                base_fsir.parallel.dp_shard,
                base_fsir.parallel.dp_replicate,
                base_fsir.parallel.fsdp,
                base_fsir.parallel.rank_order,
            )
            or o.hccl_adaptive != base_fsir.options.hccl_adaptive
        )

        status = "blocked" if (unsupported or issues) else "ready"
        provisional = _make_patch(
            fsir=fsir,
            status=status,
            argv=tuple(argv),
            env=tuple(env_pairs),
            recipe=tuple(edits),
            hooks=tuple(dict.fromkeys(hooks)),
            unsupported=tuple(unsupported),
            restart=restart,
        )
        if status == "ready":
            try:
                rb = self.readback(provisional, ctx)
                if fsir_id(rb) != fsir_id(fsir):
                    status = "partial"
            except ValueError:
                status = "partial"
            if status != "ready":
                provisional = _make_patch(
                    fsir=fsir,
                    status=status,
                    argv=provisional.argv,
                    env=provisional.env,
                    recipe=provisional.recipe,
                    hooks=provisional.hooks,
                    unsupported=provisional.unsupported,
                    restart=provisional.restart,
                )
        return provisional

    def readback(self, patch: Patch, ctx: RunContext) -> FSIR:
        if patch.framework != "mindspeed" or patch.revision != ctx.profile.stack_rev:
            raise ValueError("patch framework or revision mismatch")
        if patch.status == "blocked" and patch.unsupported:
            raise ValueError("cannot readback blocked patch with unsupported features")

        base_fsir = self.normalize({}, ctx)
        base_map = self._field_map(base_fsir)
        merged = dict(base_map)

        # 1. Parse CLI argv first as effective launch base
        av = list(patch.argv)
        idx = 0
        cli_mbs: Optional[int] = None
        cli_gbs: Optional[int] = None
        cli_seq: int = base_fsir.workload.seq_len
        while idx < len(av):
            tok = av[idx]
            nxt = av[idx + 1] if idx + 1 < len(av) else None
            if tok == "--seq-length" and nxt is not None:
                cli_seq = int(nxt)
                idx += 2
            elif tok == "--micro-batch-size" and nxt is not None:
                cli_mbs = int(nxt)
                idx += 2
            elif tok == "--global-batch-size" and nxt is not None:
                cli_gbs = int(nxt)
                idx += 2
            elif tok == "--tensor-model-parallel-size" and nxt is not None:
                merged["parallel.tp"] = int(nxt)
                idx += 2
            elif tok == "--pipeline-model-parallel-size" and nxt is not None:
                merged["parallel.pp"] = int(nxt)
                idx += 2
            elif tok == "--context-parallel-size" and nxt is not None:
                merged["parallel.cp"] = int(nxt)
                idx += 2
            elif tok == "--expert-model-parallel-size" and nxt is not None:
                merged["parallel.ep"] = int(nxt)
                idx += 2
            elif tok == "--expert-tensor-parallel-size" and nxt is not None:
                merged["parallel.etp"] = int(nxt)
                idx += 2
            elif tok == "--moe-token-dispatcher-type" and nxt is not None:
                merged["comm.dispatcher"] = nxt
                idx += 2
            elif tok == "--optimizer" and nxt is not None:
                merged["sched.optimizer"] = nxt
                idx += 2
            elif tok == "--schedules-method" and nxt is not None:
                merged["sched.schedule"] = nxt
                idx += 2
            elif tok == "--recompute-granularity" and nxt is not None:
                merged["sched.recompute"] = nxt
                idx += 2
            elif tok == "--ulysses-degree-in-cp" and nxt is not None:
                merged["options.ulysses"] = int(nxt)
                idx += 2
            elif tok == "--fsdp2-config-path" and nxt is not None:
                idx += 2
            elif tok in ("--num-layers", "--hidden-size", "--num-attention-heads", "--num-experts", "--moe-router-topk"):
                idx += 2
            elif tok == "--bf16":
                merged["sched.dtype"] = "bf16"
                idx += 1
            elif tok == "--fp16":
                merged["sched.dtype"] = "fp16"
                idx += 1
            elif tok == "--dualpipev-dw-detach":
                merged["options.dw_detach"] = True
                idx += 1
            elif tok == "--moe-grouped-gemm":
                merged["options.grouped_gemm"] = True
                idx += 1
            elif tok == "--moe-alltoall-overlap-comm":
                merged["options.moe_overlap"] = True
                idx += 1
            elif tok == "--moe-alltoall-mc2":
                merged["options.moe_mc2"] = True
                idx += 1
            elif tok == "--use-ascend-mc2":
                merged["options.tp_mc2"] = True
                idx += 1
            elif tok == "--sequence-parallel":
                merged["options.sequence_parallel"] = True
                idx += 1
            elif tok == "--moe-tp-extend-ep":
                merged["options.tp_extend_ep"] = True
                idx += 1
            elif tok == "--moe-permutation-async-comm":
                merged["options.async_permute"] = True
                idx += 1
            elif tok == "--hccl-group-buffer-adaptive":
                merged["options.hccl_adaptive"] = True
                idx += 1
            elif tok == "--use-torch-fsdp2":
                merged["parallel.fsdp"] = "fsdp2"
                idx += 1
            else:
                idx += 1

        # 2. Verify and apply recipe edits against baseline
        for ed in patch.recipe:
            if base_map.get(ed.field) != ed.before:
                raise ValueError(f"recipe edit.before mismatch on {ed.field}")
            if ed.after is None and ed.field not in base_map:
                merged.pop(ed.field, None)
            else:
                merged[ed.field] = ed.after

        d_eff = int(merged["parallel.dp_shard"]) * int(merged["parallel.dp_replicate"])  # type: ignore[arg-type]
        if cli_mbs is not None and "sched.micro_tokens" not in {e.field for e in patch.recipe}:
            merged["sched.micro_tokens"] = cli_mbs * cli_seq
        if cli_gbs is not None and cli_mbs is not None and "sched.accum" not in {e.field for e in patch.recipe}:
            merged["sched.accum"] = max(1, cli_gbs // max(1, cli_mbs * d_eff))

        cfg: Dict[str, Any] = {
            **{k.split(".", 1)[1]: v for k, v in merged.items() if k.startswith("workload.")},
            "seq_len": cli_seq,
            "schedule": merged["sched.schedule"],
            "micro_tokens": int(merged["sched.micro_tokens"]),  # type: ignore[arg-type]
            "accum": int(merged["sched.accum"]),  # type: ignore[arg-type]
            "recompute": merged["sched.recompute"],
            "optimizer": merged["sched.optimizer"],
            "dtype": merged["sched.dtype"],
            "pipeline_stages": _decode_stages_1d(merged["sched.pipeline_stages"]),
            "dp_shard": int(merged["parallel.dp_shard"]),  # type: ignore[arg-type]
            "dp_replicate": int(merged["parallel.dp_replicate"]),  # type: ignore[arg-type]
            "tp": int(merged["parallel.tp"]),  # type: ignore[arg-type]
            "pp": int(merged["parallel.pp"]),  # type: ignore[arg-type]
            "cp": int(merged["parallel.cp"]),  # type: ignore[arg-type]
            "ep": int(merged["parallel.ep"]),  # type: ignore[arg-type]
            "etp": int(merged["parallel.etp"]),  # type: ignore[arg-type]
            "fsdp": merged["parallel.fsdp"],
            "mesh": merged["parallel.mesh"],
            "rank_order": merged["parallel.rank_order"],
            "mode": merged["graph.mode"],
            "backend": merged["graph.backend"],
            "passes": merged["graph.passes"],
            "ep_overlap": merged["graph.ep_overlap"],
            "cp_overlap": bool(merged["graph.cp_overlap"]),
            "dispatcher": merged["comm.dispatcher"],
            "options": {
                "chunks": _decode_chunks_1d(merged["options.chunks"]),
                "quant_recipe": merged["options.quant_recipe"],
                "dispatch_quant": bool(merged["options.dispatch_quant"]),
                "routing_bucket": merged["options.routing_bucket"],
                "expert_shard": merged["options.expert_shard"],
                "expert_replicate": merged["options.expert_replicate"],
                "ulysses": int(merged["options.ulysses"]),  # type: ignore[arg-type]
                "sequence_parallel": bool(merged["options.sequence_parallel"]),
                "grouped_gemm": bool(merged["options.grouped_gemm"]),
                "moe_overlap": bool(merged["options.moe_overlap"]),
                "moe_mc2": bool(merged["options.moe_mc2"]),
                "tp_mc2": bool(merged["options.tp_mc2"]),
                "tp_extend_ep": bool(merged["options.tp_extend_ep"]),
                "async_permute": bool(merged["options.async_permute"]),
                "hccl_adaptive": bool(merged["options.hccl_adaptive"]),
                "dw_detach": bool(merged["options.dw_detach"]),
            },
            "leaf_tuning": {
                k: v for k, v in merged.items() if k.startswith("comm.op.") or k.startswith("kir.")
            },
        }
        return self.normalize(cfg, ctx)

    def transfer(self, fsir: FSIR, target: Profile) -> Change:
        return transfer_fsir(fsir, target)


class TorchTitanNPUAdapter:
    """Adapter for TorchTitan-NPU (GraphTrainer, FSDP2, DeepEP/MoonEP/HMC MegaMoE)."""

    framework = "torchtitan_npu"

    def inspect(self, root: Path) -> Profile:
        root_p = Path(root)
        if root_p.is_symlink() or not root_p.exists():
            raise FileNotFoundError(f"torchtitan-npu root not found: {root_p.name}")
        pkg = root_p / "torchtitan_npu" if (root_p / "torchtitan_npu").is_dir() else root_p
        repo = pkg.parent if pkg.name == "torchtitan_npu" else root_p
        if not (pkg / "config").is_dir():
            raise ValueError("missing torchtitan_npu/config directory")

        rev = _read_git_head_short(repo, TORCHTITAN_REV)
        caps: List[str] = [
            "framework.torchtitan_npu",
            "track.torchtitan",
            "sched.serial",
            "sched.1f1b",
            "recompute.none",
            "recompute.selective",
            "recompute.full",
            "fsdp.fsdp2",
            "fsdp.hsdp",
            "fsdp.simple",
            "mesh.tt_expert",
            "mesh.explicit",
            "mesh.dense",
            "graph.eager",
            "graph.compile",
            "backend.none",
            "backend.inductor",
            "backend.npugraph_ex",
            "comm.none",
            "comm.alltoall",
            "opt.alloc_on_compute",
            "dtype.bf16",
            "dtype.fp16",
            "dtype.fp32",
            "optim.adam",
            "optim.adamw",
        ]
        rules: List[str] = ["work", "mesh", "domain", "liveness", "op_ownership", "safety"]

        cfg_syms = _ast_symbols_in_file(pkg / "config/configs.py")
        if "QuantizationExtensionConfig" in cfg_syms:
            caps.extend(["opt.quant_recipe", "opt.dispatch_quant", "dtype.fp8"])
        if "MuonOptimizerProfile" in cfg_syms:
            caps.append("optim.muon")

        ao_syms = _ast_symbols_in_file(
            pkg / "extensions/torchtitan/experiments/graph_trainer/auto_overlap.py"
        )
        if "enable_npu_auto_overlap" in ao_syms:
            caps.extend(["graph.graph_trainer", "opt.enable_passes", "opt.precompiled"])
            rules.append("tt_graph_trainer")

        td_syms = _ast_symbols_in_file(pkg / "override/common/token_dispatcher.py")
        if "AscDeepEPTokenDispatcher" in td_syms:
            caps.append("comm.deepep")
            rules.append("tt_deepep")
        if "AscMoonEPTokenDispatcher" in td_syms and "MoonEPExpertsTransform" in _ast_symbols_in_file(
            pkg / "override/common/moonep.py"
        ):
            caps.append("comm.moonep")
            rules.append("tt_moonep")

        if "MegaMoeRoutedExperts" in _ast_symbols_in_file(pkg / "override/common/hmc_megamoe.py"):
            caps.append("comm.hmc")
            rules.append("tt_hmc")

        if "disable_expert_replication_dims" in _ast_symbols_in_file(pkg / "models/common/fsdp.py"):
            caps.append("opt.disable_expert_replication")
            rules.append("tt_expert_replication")

        if "_NovaSwapAdamW" in _ast_symbols_in_file(pkg / "override/common/optimizer.py"):
            caps.append("opt.virtual_optimizer")
            rules.append("tt_virtual_optimizer")

        if "validate_anticipatory_config" in _ast_symbols_in_file(
            pkg / "extensions/experiment/anticipatory_routing/config.py"
        ):
            caps.append("opt.anticipatory")
            rules.append("tt_anticipatory")

        return Profile(
            id="tt_v4_graph",
            arch="950DT",
            hardware_id="ascend_950dt_32c64v",
            stack_rev=rev,
            model_digest="deepseek_moe_r8_h2048_e32_k4",
            data_bucket="pretrain_pack_4k_v1",
            optimizer_digest="adamw_bf16_fp32master_v1",
            precision_policy="bf16_mixed_fp32_accum",
            atol=0.005,
            rtol=0.005,
            capabilities=tuple(dict.fromkeys(caps)),
            rules=tuple(dict.fromkeys(rules)),
            shapes=_default_shapes(8),
            aic=32,
            aiv=64,
            reserve_bytes=1_073_741_824,
            launch_ns=2000,
            resources=_default_resources(include_hmc=True),
        )

    def normalize(self, config: dict, ctx: RunContext) -> FSIR:
        if not isinstance(config, dict):
            raise ValueError("config must be a dict")
        prof = ctx.profile
        topo = ctx.topology
        w = int(config.get("world_size", topo.world_size))
        num_layers = int(config.get("layers", len(prof.shapes) if prof.shapes else 8))
        is_tiny = num_layers == 1 and prof.id == "synthetic2"

        hidden = int(config.get("hidden", 16 if is_tiny else 2048))
        heads = int(config.get("heads", 1 if is_tiny else 16))
        seq_len = int(config.get("seq_len", 8 if is_tiny else 4096))
        has_moe_cap = (not prof.capabilities) or ("comm.alltoall" in prof.capabilities)
        default_experts = 0 if (is_tiny or not has_moe_cap or w < 2) else 32
        experts = int(config.get("experts", default_experts))
        top_k = int(config.get("top_k", 4 if experts > 0 else 0))

        pp = int(config.get("pp", 1))
        tp = int(config.get("tp", 1))
        cp = int(config.get("cp", 1))
        ep_default = 1
        if experts > 0:
            for cand_ep in (8, 4, 2, 1):
                if w % (pp * tp * cand_ep) == 0 and experts % cand_ep == 0:
                    ep_default = cand_ep
                    break
        ep = int(config.get("ep", ep_default))
        etp = int(config.get("etp", 1))

        fsdp = str(config.get("fsdp", "fsdp2" if "fsdp.fsdp2" in prof.capabilities else "none"))
        d_total = max(1, w // max(1, tp * pp * cp))
        ds_def, dr_def = _factor_dp(d_total, ep if experts > 0 else 1, fsdp)
        dp_shard = int(config.get("dp_shard", ds_def))
        dp_replicate = int(config.get("dp_replicate", dr_def))
        d = dp_shard * dp_replicate

        micro_tokens = int(
            config.get(
                "micro_tokens",
                config.get("training.num_tokens_per_microbatch_per_dp_rank", 8 if is_tiny else 8192),
            )
        )
        raw_step_tok = config.get("step_tokens", config.get("training.num_tokens_per_train_step"))
        if raw_step_tok is not None and int(raw_step_tok) == -1:
            # §4.2: TorchTitan recipe uses -1 for single microbatch step; normalize on readback
            accum = 1
            step_tokens = micro_tokens * d
        elif raw_step_tok is not None:
            step_tokens = int(raw_step_tok)
            accum = int(config.get("accum", max(1, step_tokens // max(1, micro_tokens * d))))
        else:
            accum = int(config.get("accum", 1))
            step_tokens = micro_tokens * d * accum

        default_flops = 12000 if is_tiny else (step_tokens * num_layers * FLOPS_PER_TOKEN_PER_LAYER)
        useful_flops = int(config.get("useful_flops", default_flops))

        wload = Workload(
            model=str(config.get("model", "tiny" if is_tiny else "deepseek_moe_r8")),
            layers=num_layers,
            hidden=hidden,
            heads=heads,
            experts=experts,
            top_k=top_k,
            seq_len=seq_len,
            step_tokens=step_tokens,
            useful_flops=useful_flops,
        )

        sched_name = str(config.get("schedule", "1f1b" if pp > 1 else "serial"))
        raw_stages = config.get("pipeline_stages")
        stages = (
            tuple(tuple(int(x) for x in st) for st in raw_stages)
            if raw_stages is not None
            else partition_layers(num_layers, pp)
        )

        sched = SchedIR(
            schedule=sched_name,  # type: ignore[arg-type]
            micro_tokens=micro_tokens,
            accum=accum,
            recompute=str(config.get("recompute", "none")),  # type: ignore[arg-type]
            optimizer=str(config.get("optimizer", "adamw")),  # type: ignore[arg-type]
            dtype=str(config.get("dtype", "bf16")),  # type: ignore[arg-type]
            pipeline_stages=stages,
        )

        mesh_default = "tt_expert" if (experts > 0 and tp == 1 and cp == 1) else "dense"
        mesh = str(config.get("mesh", mesh_default))
        raw_rank_order = config.get("rank_order")
        rank_order = tuple(int(r) for r in raw_rank_order) if raw_rank_order is not None else tuple(range(w))

        opt_raw = dict(config.get("options", {}))
        for opt_f in dc_fields(Options):
            if opt_f.name in config and opt_f.name not in opt_raw:
                opt_raw[opt_f.name] = config[opt_f.name]

        default_mode = "graph_trainer" if "graph.graph_trainer" in prof.capabilities else "eager"
        mode = str(config.get("mode", default_mode))
        default_backend = "inductor" if mode in ("compile", "graph_trainer") else "none"
        backend = str(config.get("backend", default_backend))
        disp_default = "alltoall" if experts > 0 else "none"
        dispatcher = str(config.get("dispatcher", disp_default))
        ep_overlap = str(config.get("ep_overlap", "off"))
        cp_overlap = bool(config.get("cp_overlap", False))

        if mode == "graph_trainer" and "enable_passes" not in opt_raw:
            opt_raw["enable_passes"] = True
        if opt_raw.get("disable_expert_replication") and mesh == "tt_expert" and "mesh" not in config:
            mesh = "explicit"
        if mesh == "explicit" and experts > 0 and ("expert_shard" not in opt_raw or "expert_replicate" not in opt_raw):
            edp_total = max(1, w // max(1, pp * ep * etp))
            if opt_raw.get("disable_expert_replication"):
                opt_raw["expert_replicate"] = 1
                opt_raw["expert_shard"] = edp_total
            else:
                es = min(edp_total, max(1, dp_shard // max(1, ep)))
                while edp_total % es != 0 and es > 1:
                    es -= 1
                opt_raw["expert_shard"] = es
                opt_raw["expert_replicate"] = edp_total // es

        raw_passes = config.get("passes")
        if raw_passes is not None:
            passes = tuple(str(x) for x in raw_passes)
        else:
            p_list: List[str] = []
            if mode == "graph_trainer" and not opt_raw.get("precompiled", False):
                if ep_overlap == "auto":
                    p_list.extend(["moe_metadata_pass", "npu_moe_auto_overlap_pass"])
                elif ep_overlap == "fixed":
                    p_list.extend(["moe_metadata_pass", "ep_schedule_pass"])
                if cp_overlap and cp > 1:
                    p_list.append("cp_overlap_pass")
            passes = tuple(p_list)

        raw_chunks = opt_raw.get("chunks", ())
        if raw_chunks and isinstance(raw_chunks[0], dict):
            opt_raw["chunks"] = tuple(Chunk(int(c["stage"]), tuple(int(x) for x in c["layers"])) for c in raw_chunks)
        elif raw_chunks and isinstance(raw_chunks[0], str):
            opt_raw["chunks"] = _decode_chunks_1d(tuple(raw_chunks))
        opts = Options(**{k: v for k, v in opt_raw.items() if k in {f.name for f in dc_fields(Options)}})

        par = ParallelIR(
            world_size=w,
            dp_shard=dp_shard,
            dp_replicate=dp_replicate,
            tp=tp,
            pp=pp,
            cp=cp,
            ep=ep,
            etp=etp,
            fsdp=fsdp,  # type: ignore[arg-type]
            mesh=mesh,  # type: ignore[arg-type]
            rank_order=rank_order,
            groups=(),
        )
        graph = GraphIR(
            mode=mode,  # type: ignore[arg-type]
            backend=backend,  # type: ignore[arg-type]
            passes=passes,
            ep_overlap=ep_overlap,  # type: ignore[arg-type]
            cp_overlap=cp_overlap,
            nodes=(),
        )
        comm = CommIR(dispatcher=dispatcher, ops=())  # type: ignore[arg-type]

        shell = FSIR(
            schema="autotango.fsir.v1",
            phase="train",
            framework="torchtitan_npu",
            revision=str(config.get("revision", prof.stack_rev)),
            profile=prof.id,
            topology_id=topo.topology_id,
            workload=wload,
            sched=sched,
            parallel=par,
            graph=graph,
            comm=comm,
            kir=(),
            edges=(),
            options=opts,
        )
        out = normalize_with_planes(shell, prof, planes=topo.planes)
        if "leaf_tuning" in config and isinstance(config["leaf_tuning"], dict):
            out = _apply_leaf_tuning_overrides(out, config["leaf_tuning"])
        return out

    def validate(self, fsir: FSIR, ctx: RunContext) -> List[Issue]:
        issues: List[Issue] = []
        prof = ctx.profile
        caps = set(prof.capabilities)
        p = fsir.parallel
        s = fsir.sched
        g = fsir.graph
        c = fsir.comm
        o = fsir.options
        w = fsir.workload

        if fsir.framework != "torchtitan_npu":
            issues.append(Issue("CAPABILITY", "graph", "safety", (fsir.framework,), (), None))
        if fsir.revision != prof.stack_rev:
            issues.append(Issue("CAPABILITY", "graph", "safety", (fsir.revision, prof.stack_rev), (), None))

        if caps:
            req_caps = [
                (f"sched.{s.schedule}", "sched"),
                (f"recompute.{s.recompute}", "sched"),
                (f"fsdp.{p.fsdp}", "parallel"),
                (f"mesh.{p.mesh}", "parallel"),
                (f"graph.{g.mode}", "graph"),
                (f"backend.{g.backend}", "graph"),
                (f"comm.{c.dispatcher}", "comm"),
                (f"dtype.{s.dtype}", "sched"),
                (f"optim.{s.optimizer}", "sched"),
            ]
            for cap_key, ly in req_caps:
                if cap_key not in caps:
                    issues.append(Issue("CAPABILITY", ly, "safety", (cap_key,), (), None))  # type: ignore[arg-type]

            for ms_only in (
                "sequence_parallel",
                "grouped_gemm",
                "moe_overlap",
                "moe_mc2",
                "tp_mc2",
                "tp_extend_ep",
                "async_permute",
                "hccl_adaptive",
                "dw_detach",
            ):
                if getattr(o, ms_only) and f"opt.{ms_only}" not in caps:
                    issues.append(Issue("CAPABILITY", "graph", "safety", (f"opt.{ms_only}",), (), None))
            if o.ulysses > 1 and "opt.ulysses" not in caps:
                issues.append(Issue("CAPABILITY", "parallel", "safety", ("opt.ulysses",), (), None))

        # §4.1 GraphTrainer EP overlap, Auto overlap, and CP overlap checks
        if g.ep_overlap in ("fixed", "auto"):
            if g.mode != "graph_trainer" or g.backend == "none":
                issues.append(
                    Issue("CAPABILITY", "graph", "tt_graph_trainer", (g.mode, g.ep_overlap), (), "LL-TRAIN-002")
                )
            if p.ep <= 1 or p.pp > 1:
                issues.append(
                    Issue("GROUP_MISMATCH", "parallel", "tt_graph_trainer", ("ep_overlap",), (), "LL-TRAIN-002")
                )
            # Single microbatch required unless V4.1 CP > 1 outer accumulation exception
            if s.accum > 1 and p.cp == 1:
                issues.append(
                    Issue("COUNT_MISMATCH", "sched", "tt_graph_trainer", ("accum",), (), "LL-TRAIN-002")
                )
            local_toks = s.micro_tokens // max(1, p.tp * p.cp)
            if local_toks % 2 != 0:
                issues.append(
                    Issue("COUNT_MISMATCH", "sched", "tt_graph_trainer", ("local_tokens_odd",), (), "LL-TRAIN-002")
                )
            # Precompiled or disabled passes skip auto/fixed schedule -> forbid misattribution
            if o.precompiled or not o.enable_passes:
                issues.append(
                    Issue(
                        "CAPABILITY",
                        "graph",
                        "tt_graph_trainer",
                        ("precompiled_or_passes_disabled",),
                        (),
                        "LL-TRAIN-002",
                    )
                )
            # Unique metadata pass strictly preceding unique schedule pass
            meta_cnt = g.passes.count("moe_metadata_pass")
            target_sched_pass = "npu_moe_auto_overlap_pass" if g.ep_overlap == "auto" else "ep_schedule_pass"
            other_sched_pass = "ep_schedule_pass" if g.ep_overlap == "auto" else "npu_moe_auto_overlap_pass"
            sched_cnt = g.passes.count(target_sched_pass)
            other_cnt = g.passes.count(other_sched_pass)
            if meta_cnt != 1 or sched_cnt != 1 or other_cnt > 0:
                issues.append(
                    Issue("CAPABILITY", "graph", "tt_graph_trainer", g.passes or ("missing_passes",), (), "LL-TRAIN-002")
                )
            elif g.passes.index("moe_metadata_pass") >= g.passes.index(target_sched_pass):
                issues.append(
                    Issue("CAPABILITY", "graph", "tt_graph_trainer", g.passes, (), "LL-TRAIN-002")
                )
            # Dual-chunk check on EP ops
            group_axis = {grp.id: grp.axis for grp in p.groups}
            for op in fsir.comm.ops:
                if group_axis.get(op.group) == "ep" and op.chunks < 2:
                    issues.append(
                        Issue("COUNT_MISMATCH", "comm", "tt_graph_trainer", (op.id,), (), "LL-TRAIN-002")
                    )
                    break

        if g.cp_overlap:
            if p.cp <= 1 or not o.enable_passes or o.precompiled or "cp_overlap_pass" not in g.passes:
                issues.append(
                    Issue("CAPABILITY", "graph", "tt_graph_trainer", ("cp_overlap",), (), "LL-TRAIN-002")
                )

        # §4.1 DeepEP checks
        if c.dispatcher == "deepep":
            if p.ep <= 1:
                issues.append(Issue("CAPABILITY", "comm", "tt_deepep", ("deepep",), (), None))
            elif prof.shapes:
                cap_per_layer = prof.shapes[0].route_capacity
                if cap_per_layer > 0 and (s.micro_tokens * w.top_k) > (cap_per_layer * p.ep):
                    issues.append(Issue("COUNT_MISMATCH", "comm", "tt_deepep", ("route_capacity",), (), None))

        # §4.1 MoonEP checks
        if c.dispatcher == "moonep":
            if p.ep <= 1 or s.dtype != "bf16" or o.dispatch_quant or o.quant_recipe is not None:
                issues.append(Issue("CAPABILITY", "comm", "tt_moonep", ("moonep",), (), None))

        # §4.1 HMC MegaMoE checks
        if c.dispatcher == "hmc":
            if (
                p.tp != 1
                or p.cp != 1
                or p.pp != 1
                or p.ep <= 1
                or w.experts % p.ep != 0
                or s.dtype != "bf16"
                or g.mode != "graph_trainer"
                or g.ep_overlap != "off"
            ):
                issues.append(
                    Issue("CAPABILITY", "kir", "tt_hmc", ("hmc",), (), "LL-TRAIN-007")
                )

        # §4.1 disable_expert_replication checks
        if o.disable_expert_replication:
            merged_shard = o.expert_shard if o.expert_shard is not None else ((p.dp_shard * p.dp_replicate) // max(1, p.ep))
            if (
                g.mode != "eager"
                or p.dp_replicate <= 1
                or p.ep <= 1
                or p.tp != 1
                or p.cp != 1
                or p.pp != 1
                or p.mesh != "explicit"
                or s.optimizer == "muon"
                or (merged_shard * p.ep) > w.experts
            ):
                issues.append(
                    Issue(
                        "CAPABILITY",
                        "parallel",
                        "tt_expert_replication",
                        ("disable_expert_replication",),
                        (),
                        "LL-TRAIN-001",
                    )
                )

        # §4.1 VirtualOptimizersContainer & Anticipatory routing checks
        if o.virtual_optimizer and s.optimizer not in ("adam", "adamw"):
            issues.append(Issue("CAPABILITY", "sched", "tt_virtual_optimizer", ("virtual_optimizer",), (), None))
        if (o.anticipatory or o.max_rollbacks > 0) and (p.pp != 1 or not o.anticipatory):
            issues.append(Issue("CAPABILITY", "sched", "tt_anticipatory", ("anticipatory",), (), None))

        return issues

    def _field_map(self, fsir: FSIR) -> Dict[str, Value]:
        p, s, g, c, o, w = fsir.parallel, fsir.sched, fsir.graph, fsir.comm, fsir.options, fsir.workload
        fmap: Dict[str, Value] = {
            "training.num_tokens_per_microbatch_per_dp_rank": s.micro_tokens,
            "training.num_tokens_per_train_step": w.step_tokens,
            "training.accum": s.accum,
            "training.schedule": s.schedule,
            "training.dtype": s.dtype,
            "activation_remat": s.recompute,
            "optimizer.name": s.optimizer,
            "optimizer.virtual_optimizer": o.virtual_optimizer,
            "parallelism.data_parallel_shard_degree": p.dp_shard,
            "parallelism.data_parallel_replicate_degree": p.dp_replicate,
            "parallelism.tensor_parallel_degree": p.tp,
            "parallelism.pipeline_parallel_degree": p.pp,
            "parallelism.context_parallel_degree": p.cp,
            "parallelism.expert_parallel_degree": p.ep,
            "parallelism.expert_tensor_parallel_degree": p.etp,
            "parallelism.fsdp_mode": p.fsdp,
            "parallelism.mesh_mode": p.mesh,
            "parallelism.disable_expert_replication": o.disable_expert_replication,
            "parallelism.expert_shard": o.expert_shard,
            "parallelism.expert_replicate": o.expert_replicate,
            "compile.mode": g.mode,
            "compile.backend": g.backend,
            "compile.passes": tuple(g.passes),
            "compile.ep_overlap": g.ep_overlap,
            "compile.cp_overlap": g.cp_overlap,
            "compile.enable_passes": o.enable_passes,
            "compile.precompiled": o.precompiled,
            "comm.dispatcher": c.dispatcher,
            "comm.routing_bucket": o.routing_bucket,
            "memory.alloc_on_compute": o.alloc_on_compute,
            "quantization.recipe": o.quant_recipe,
            "quantization.dispatch_quant": o.dispatch_quant,
            "anticipatory.enable": o.anticipatory,
            "anticipatory.max_rollbacks": o.max_rollbacks,
        }
        fmap.update(_extract_tuning_fields(fsir))
        return fmap

    def lower(self, fsir: FSIR, ctx: RunContext) -> Patch:
        unsupported: List[str] = []
        if fsir.sched.schedule in ("dualpipev", "interleaved"):
            unsupported.append(f"sched.schedule={fsir.sched.schedule}")
        if fsir.comm.dispatcher in ("alltoall_seq", "allgather"):
            unsupported.append(f"comm.dispatcher={fsir.comm.dispatcher}")
        for ms_only in (
            "sequence_parallel",
            "grouped_gemm",
            "moe_overlap",
            "moe_mc2",
            "tp_mc2",
            "tp_extend_ep",
            "async_permute",
            "hccl_adaptive",
            "dw_detach",
        ):
            if getattr(fsir.options, ms_only):
                unsupported.append(f"options.{ms_only}")
        if fsir.options.ulysses > 1:
            unsupported.append("options.ulysses")

        issues = self.validate(fsir, ctx)
        p, g, c, o = fsir.parallel, fsir.graph, fsir.comm, fsir.options

        cfg_fn = (
            "graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5_hmc_megamoe"
            if c.dispatcher == "hmc"
            else "graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5"
        )
        argv = (
            "--module",
            "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4",
            "--config",
            cfg_fn,
        )

        env_pairs: List[Pair] = []
        if g.mode == "graph_trainer" and g.ep_overlap == "auto":
            env_pairs.append(Pair("TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER", "1"))
            env_pairs.append(Pair("TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER", "0"))
        if o.alloc_on_compute:
            env_pairs.append(Pair("TORCHTITAN_NPU_FSDP_ALLOC_ON_COMPUTE_STREAM", "1"))

        hooks: List[str] = []
        if g.mode == "graph_trainer" and g.ep_overlap in ("fixed", "auto"):
            hooks.append(
                "torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.auto_overlap.enable_npu_auto_overlap"
            )
        if c.dispatcher == "deepep":
            hooks.append("torchtitan_npu.override.common.token_dispatcher.AscDeepEPTokenDispatcher")
        elif c.dispatcher == "moonep":
            hooks.append("torchtitan_npu.override.common.token_dispatcher.AscMoonEPTokenDispatcher")
            hooks.append("torchtitan_npu.override.common.moonep.MoonEPExpertsTransform")
        elif c.dispatcher == "hmc":
            hooks.append("torchtitan_npu.override.common.hmc_megamoe.MegaMoeRoutedExperts")
        if o.virtual_optimizer:
            hooks.append("torchtitan_npu.override.common.optimizer._NovaSwapAdamW")
        if o.disable_expert_replication:
            hooks.append("torchtitan_npu.models.common.fsdp.disable_expert_replication_dims")

        base_fsir = self.normalize({}, ctx)
        base_map = self._field_map(base_fsir)
        cur_map = self._field_map(fsir)
        edits: List[Edit] = []
        for key in sorted(set(base_map) | set(cur_map)):
            b_val = base_map.get(key)
            a_val = cur_map.get(key)
            if b_val != a_val:
                edits.append(Edit(key, b_val, a_val))

        restart = bool(env_pairs) or (
            (p.tp, p.pp, p.cp, p.ep, p.etp, p.dp_shard, p.dp_replicate, p.fsdp, p.mesh, p.rank_order)
            != (
                base_fsir.parallel.tp,
                base_fsir.parallel.pp,
                base_fsir.parallel.cp,
                base_fsir.parallel.ep,
                base_fsir.parallel.etp,
                base_fsir.parallel.dp_shard,
                base_fsir.parallel.dp_replicate,
                base_fsir.parallel.fsdp,
                base_fsir.parallel.mesh,
                base_fsir.parallel.rank_order,
            )
        )

        status = "blocked" if (unsupported or issues) else "ready"
        provisional = _make_patch(
            fsir=fsir,
            status=status,
            argv=argv,
            env=tuple(env_pairs),
            recipe=tuple(edits),
            hooks=tuple(dict.fromkeys(hooks)),
            unsupported=tuple(unsupported),
            restart=restart,
        )
        if status == "ready":
            try:
                rb = self.readback(provisional, ctx)
                if fsir_id(rb) != fsir_id(fsir):
                    status = "partial"
            except ValueError:
                status = "partial"
            if status != "ready":
                provisional = _make_patch(
                    fsir=fsir,
                    status=status,
                    argv=provisional.argv,
                    env=provisional.env,
                    recipe=provisional.recipe,
                    hooks=provisional.hooks,
                    unsupported=provisional.unsupported,
                    restart=provisional.restart,
                )
        return provisional

    def readback(self, patch: Patch, ctx: RunContext) -> FSIR:
        if patch.framework != "torchtitan_npu" or patch.revision != ctx.profile.stack_rev:
            raise ValueError("patch framework or revision mismatch")
        if patch.status == "blocked" and patch.unsupported:
            raise ValueError("cannot readback blocked patch with unsupported features")

        base_fsir = self.normalize({}, ctx)
        base_map = self._field_map(base_fsir)
        merged = dict(base_map)

        # 1. Inspect argv & env switches
        av = list(patch.argv)
        for i, tok in enumerate(av):
            if tok == "--config" and i + 1 < len(av):
                if av[i + 1].endswith("_hmc_megamoe"):
                    merged["comm.dispatcher"] = "hmc"
        env_dict = {pair.name: pair.value for pair in patch.env}
        if env_dict.get("TORCHTITAN_NPU_FSDP_ALLOC_ON_COMPUTE_STREAM") == "1":
            merged["memory.alloc_on_compute"] = True

        # 2. Verify and apply recipe edits against baseline
        for ed in patch.recipe:
            if base_map.get(ed.field) != ed.before:
                raise ValueError(f"recipe edit.before mismatch on {ed.field}")
            if ed.after is None and ed.field not in base_map:
                merged.pop(ed.field, None)
            else:
                merged[ed.field] = ed.after

        # Verify auto_overlap benchmarker env consistency when ep_overlap == 'auto'
        if merged["compile.mode"] == "graph_trainer" and merged["compile.ep_overlap"] == "auto":
            if (
                env_dict.get("TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER") != "1"
                or env_dict.get("TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER") != "0"
            ):
                raise ValueError("missing required TorchInductor profiler benchmarker env for auto overlap")

        d_eff = int(merged["parallelism.data_parallel_shard_degree"]) * int(  # type: ignore[arg-type]
            merged["parallelism.data_parallel_replicate_degree"]  # type: ignore[arg-type]
        )
        micro_tok = int(merged["training.num_tokens_per_microbatch_per_dp_rank"])  # type: ignore[arg-type]
        step_tok = int(merged["training.num_tokens_per_train_step"])  # type: ignore[arg-type]
        if step_tok == -1:
            step_tok = micro_tok * d_eff
            accum = 1
        else:
            accum = int(merged["training.accum"])  # type: ignore[arg-type]

        cfg: Dict[str, Any] = {
            **{k.split(".", 1)[1]: v for k, v in merged.items() if k.startswith("workload.")},
            "schedule": merged["training.schedule"],
            "micro_tokens": micro_tok,
            "accum": accum,
            "step_tokens": step_tok,
            "recompute": merged["activation_remat"],
            "optimizer": merged["optimizer.name"],
            "dtype": merged["training.dtype"],
            "pipeline_stages": _decode_stages_1d(merged["sched.pipeline_stages"]),
            "dp_shard": int(merged["parallelism.data_parallel_shard_degree"]),  # type: ignore[arg-type]
            "dp_replicate": int(merged["parallelism.data_parallel_replicate_degree"]),  # type: ignore[arg-type]
            "tp": int(merged["parallelism.tensor_parallel_degree"]),  # type: ignore[arg-type]
            "pp": int(merged["parallelism.pipeline_parallel_degree"]),  # type: ignore[arg-type]
            "cp": int(merged["parallelism.context_parallel_degree"]),  # type: ignore[arg-type]
            "ep": int(merged["parallelism.expert_parallel_degree"]),  # type: ignore[arg-type]
            "etp": int(merged["parallelism.expert_tensor_parallel_degree"]),  # type: ignore[arg-type]
            "fsdp": merged["parallelism.fsdp_mode"],
            "mesh": merged["parallelism.mesh_mode"],
            "rank_order": merged["parallel.rank_order"],
            "mode": merged["compile.mode"],
            "backend": merged["compile.backend"],
            "passes": merged["compile.passes"],
            "ep_overlap": merged["compile.ep_overlap"],
            "cp_overlap": bool(merged["compile.cp_overlap"]),
            "dispatcher": merged["comm.dispatcher"],
            "options": {
                "chunks": _decode_chunks_1d(merged["options.chunks"]),
                "quant_recipe": merged["quantization.recipe"],
                "dispatch_quant": bool(merged["quantization.dispatch_quant"]),
                "routing_bucket": merged["comm.routing_bucket"],
                "expert_shard": merged["parallelism.expert_shard"],
                "expert_replicate": merged["parallelism.expert_replicate"],
                "disable_expert_replication": bool(merged["parallelism.disable_expert_replication"]),
                "alloc_on_compute": bool(merged["memory.alloc_on_compute"]),
                "virtual_optimizer": bool(merged["optimizer.virtual_optimizer"]),
                "anticipatory": bool(merged["anticipatory.enable"]),
                "precompiled": bool(merged["compile.precompiled"]),
                "enable_passes": bool(merged["compile.enable_passes"]),
                "max_rollbacks": int(merged["anticipatory.max_rollbacks"]),  # type: ignore[arg-type]
            },
            "leaf_tuning": {
                k: v for k, v in merged.items() if k.startswith("comm.op.") or k.startswith("kir.")
            },
        }
        return self.normalize(cfg, ctx)

    def transfer(self, fsir: FSIR, target: Profile) -> Change:
        return transfer_fsir(fsir, target)


def get_adapter(framework_or_profile: str) -> Any:
    """Resolve framework adapter by framework enum or profile ID/capabilities."""
    if framework_or_profile == "mindspeed" or framework_or_profile.startswith("ms_"):
        return MindSpeedAdapter()
    if framework_or_profile == "torchtitan_npu" or framework_or_profile.startswith("tt_"):
        return TorchTitanNPUAdapter()
    raise ValueError(f"unsupported framework or profile: {framework_or_profile}")


def _target_framework(target: Profile) -> str:
    caps = set(target.capabilities)
    if "framework.torchtitan_npu" in caps or target.id.startswith("tt_"):
        return "torchtitan_npu"
    return "mindspeed"


def transfer_fsir(fsir: FSIR, target: Profile) -> Change:
    """Transfer common optimization intent across MindSpeed <-> TorchTitan-NPU while strictly preserving Workload."""
    parent_id = fsir_id(fsir)
    tgt_fw = _target_framework(target)
    caps = set(target.capabilities)
    issues: List[Issue] = []

    p = fsir.parallel
    s = fsir.sched
    g = fsir.graph
    c = fsir.comm
    o = fsir.options
    w = fsir.workload  # Strictly preserved unchanged!

    if tgt_fw == fsir.framework:
        rebound = replace(fsir, profile=target.id, revision=target.stack_rev)
        rebound = _synthesize_execution_layers(rebound, target)
        return Change(rebound, (parent_id,), "transfer", ("parallel", "graph", "comm"), tuple(issues))

    if tgt_fw == "torchtitan_npu":
        # MindSpeed -> TorchTitan-NPU transfer
        new_pp = p.pp
        new_sched = s.schedule
        if s.schedule in ("dualpipev", "interleaved") or f"sched.{s.schedule}" not in caps:
            issues.append(Issue("CAPABILITY", "sched", "ms_dualpipev", (s.schedule,), (), "LL-TRAIN-006"))
            if s.schedule == "dualpipev":
                # Keep unmappable schedule blocked rather than silently claiming equivalence
                pass

        eff_ep, _ = effective_ep_etp(fsir)
        new_tp = 1 if (o.moe_overlap or p.tp > 1 and w.step_tokens % (p.world_size // p.pp) == 0) else p.tp
        new_cp = p.cp // max(1, o.ulysses) if o.ulysses > 1 else p.cp
        d_total = max(1, p.world_size // max(1, new_tp * new_pp * new_cp))
        new_ep = eff_ep if (w.experts > 0 and w.experts % eff_ep == 0 and d_total % eff_ep == 0) else p.ep
        new_fsdp = "fsdp2" if "fsdp.fsdp2" in caps else p.fsdp
        ds, dr = _factor_dp(d_total, new_ep if w.experts > 0 else 1, new_fsdp)

        overlap_intent = o.moe_overlap or g.ep_overlap in ("fixed", "auto")
        if o.moe_mc2 or o.tp_mc2:
            issues.append(Issue("CAPABILITY", "comm", "ms_moe_mc2", ("mc2_no_tt_equiv",), (), "LL-TRAIN-005"))

        # Preserve workload.step_tokens == micro_tokens * D * accum
        if overlap_intent and new_pp == 1 and w.step_tokens % d_total == 0 and ((w.step_tokens // d_total) // max(1, new_tp * new_cp)) % 2 == 0:
            new_accum = 1
            new_micro = w.step_tokens // d_total
        elif w.step_tokens % (s.micro_tokens * d_total) == 0:
            new_micro = s.micro_tokens
            new_accum = w.step_tokens // (s.micro_tokens * d_total)
        else:
            new_accum = 1
            new_micro = max(1, w.step_tokens // d_total)

        new_mode = "graph_trainer" if "graph.graph_trainer" in caps else "eager"
        new_backend = "inductor" if new_mode == "graph_trainer" else "none"
        new_ep_ovlp = "fixed" if (overlap_intent and new_mode == "graph_trainer" and new_pp == 1 and new_accum == 1) else "off"
        new_passes: Tuple[str, ...] = (
            ("moe_metadata_pass", "ep_schedule_pass") if new_ep_ovlp == "fixed" else ()
        )

        new_disp = "alltoall" if c.dispatcher in ("alltoall", "alltoall_seq") else (
            "none" if w.experts == 0 else c.dispatcher
        )
        if c.dispatcher == "allgather":
            issues.append(Issue("CAPABILITY", "comm", "domain", ("allgather",), (), None))

        new_opts = Options(
            quant_recipe=o.quant_recipe,
            dispatch_quant=o.dispatch_quant,
            routing_bucket=o.routing_bucket,
            enable_passes=(new_mode == "graph_trainer"),
        )
        new_stages = s.pipeline_stages if valid_stage_partition(s.pipeline_stages, w.layers, new_pp) else partition_layers(w.layers, new_pp)

        transferred = FSIR(
            schema="autotango.fsir.v1",
            phase="train",
            framework="torchtitan_npu",
            revision=target.stack_rev,
            profile=target.id,
            topology_id=fsir.topology_id,
            workload=w,
            sched=SchedIR(
                schedule=new_sched,  # type: ignore[arg-type]
                micro_tokens=new_micro,
                accum=new_accum,
                recompute=s.recompute,
                optimizer=s.optimizer,
                dtype=s.dtype,
                pipeline_stages=new_stages,
            ),
            parallel=ParallelIR(
                world_size=p.world_size,
                dp_shard=ds,
                dp_replicate=dr,
                tp=new_tp,
                pp=new_pp,
                cp=new_cp,
                ep=new_ep,
                etp=1,
                fsdp=new_fsdp,  # type: ignore[arg-type]
                mesh="tt_expert" if (w.experts > 0 and new_tp == 1 and new_cp == 1) else "dense",
                rank_order=p.rank_order,
                groups=(),
            ),
            graph=GraphIR(
                mode=new_mode,  # type: ignore[arg-type]
                backend=new_backend,  # type: ignore[arg-type]
                passes=new_passes,
                ep_overlap=new_ep_ovlp,  # type: ignore[arg-type]
                cp_overlap=g.cp_overlap and new_cp > 1,
                nodes=(),
            ),
            comm=CommIR(dispatcher=new_disp, ops=c.ops),  # type: ignore[arg-type]
            kir=fsir.kir,
            edges=(),
            options=new_opts,
        )
        transferred = _synthesize_execution_layers(transferred, target)
        return Change(
            fsir=transferred,
            parent_ids=(parent_id,),
            operator="transfer_ms_to_tt",
            touched=("sched", "parallel", "graph", "comm"),
            issues=tuple(issues),
        )

    # TorchTitan-NPU -> MindSpeed transfer
    # §4.2: MoonEP expert transform/replication semantics have NO equivalent in MindSpeed -> keep blocked, never silent fallback!
    blocked_disp = c.dispatcher in ("moonep", "hmc", "deepep")
    if c.dispatcher == "moonep":
        issues.append(Issue("CAPABILITY", "comm", "tt_moonep", ("moonep",), (), "LL-TRAIN-007"))
        new_disp_ms = "moonep"
    elif c.dispatcher == "hmc":
        issues.append(Issue("CAPABILITY", "kir", "tt_hmc", ("hmc",), (), "LL-TRAIN-007"))
        new_disp_ms = "hmc"
    elif c.dispatcher == "deepep":
        issues.append(Issue("CAPABILITY", "comm", "tt_deepep", ("deepep",), (), None))
        new_disp_ms = "deepep"
    else:
        new_disp_ms = c.dispatcher

    if o.disable_expert_replication:
        issues.append(
            Issue("CAPABILITY", "parallel", "tt_expert_replication", ("disable_expert_replication",), (), "LL-TRAIN-001")
        )
    if o.anticipatory or o.max_rollbacks > 0:
        issues.append(Issue("CAPABILITY", "sched", "tt_anticipatory", ("anticipatory",), (), None))
    if o.virtual_optimizer:
        issues.append(Issue("CAPABILITY", "sched", "tt_virtual_optimizer", ("virtual_optimizer",), (), None))
    if s.optimizer == "muon" and "optim.muon" not in caps:
        issues.append(Issue("CAPABILITY", "sched", "safety", ("optim.muon",), (), None))
    if s.dtype == "fp8" and "dtype.fp8" not in caps:
        issues.append(Issue("CAPABILITY", "sched", "safety", ("dtype.fp8",), (), None))

    overlap_intent_ms = (g.ep_overlap in ("fixed", "auto")) and not blocked_disp and p.ep > 1
    new_fsdp_ms = "fsdp2" if (p.fsdp in ("fsdp2", "hsdp") and "fsdp.fsdp2" in caps) else (
        "custom" if "fsdp.custom" in caps else "none"
    )
    d_total_ms = p.dp_shard * p.dp_replicate
    ds_ms, dr_ms = _factor_dp(d_total_ms, p.ep if w.experts > 0 else 1, new_fsdp_ms)

    new_opts_ms = Options(
        quant_recipe=o.quant_recipe,
        dispatch_quant=o.dispatch_quant,
        routing_bucket=o.routing_bucket,
        grouped_gemm=(w.experts > 0),
        moe_overlap=overlap_intent_ms,
        disable_expert_replication=o.disable_expert_replication,
        virtual_optimizer=o.virtual_optimizer,
        anticipatory=o.anticipatory,
        max_rollbacks=o.max_rollbacks,
    )

    transferred_ms = FSIR(
        schema="autotango.fsir.v1",
        phase="train",
        framework="mindspeed",
        revision=target.stack_rev,
        profile=target.id,
        topology_id=fsir.topology_id,
        workload=w,
        sched=s,
        parallel=ParallelIR(
            world_size=p.world_size,
            dp_shard=ds_ms,
            dp_replicate=dr_ms,
            tp=p.tp,
            pp=p.pp,
            cp=p.cp,
            ep=p.ep,
            etp=p.etp,
            fsdp=new_fsdp_ms,  # type: ignore[arg-type]
            mesh="ms_cp_ep" if w.experts > 0 else "dense",
            rank_order=p.rank_order,
            groups=(),
        ),
        graph=GraphIR(
            mode="eager",
            backend="none",
            passes=(),
            ep_overlap="off",
            cp_overlap=False,
            nodes=(),
        ),
        comm=CommIR(dispatcher=new_disp_ms, ops=c.ops),  # type: ignore[arg-type]
        kir=fsir.kir,
        edges=(),
        options=new_opts_ms,
    )
    transferred_ms = _synthesize_execution_layers(transferred_ms, target)
    return Change(
        fsir=transferred_ms,
        parent_ids=(parent_id,),
        operator="transfer_tt_to_ms",
        touched=("parallel", "graph", "comm"),
        issues=tuple(issues),
    )
