"""Track 1. Execute upstream Qwen3 under the unmodified V1.5 interceptor.

Run with -B -m autotango.training.virtual_runtime.pretrain_t01_t03 [T01 ...].
Torch and all upstream imports are lazy. Never writes knowledge or calibration.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import gc
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

from . import upstream_mindspeed_llm as ms
from .contracts import EventTape, VirtualCommEvent, VirtualOpEvent
from .virtual_profiler import VirtualAscendProfiler

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "agents/v44_pretrain_t01_t06"
LEVEL = {"level": "V1.5", "V2": 0, "verified_npu": False,
         "measurement": "V1.5 冻结标尺虚拟拦截回放（V2 = 0）"}
CASES = {"T01": {"causal": 1}, "T02": {"causal": 1},
         "T03": {"many_boundary": 16, "mixed_boundary": 4}}
FUSIONS = ("attention", "rmsnorm", "rope", "swiglu")
KERNELS = dict(zip(FUSIONS, ("npu_fusion_attention", "npu_rms_norm",
                             "npu_rotary_mul", "npu_swiglu")))


@dataclass(frozen=True)
class Plan:
    task: str
    case: str = "causal"
    mode: str = "sync"
    patches: tuple = ()
    packed_linear: bool | str = False  # True packs both, names isolate either ablation

    def __post_init__(self):
        object.__setattr__(self, "patches", tuple(self.patches))
        if self.packed_linear not in (True, False, "qkv", "gateup"):
            raise ValueError("invalid projection packing")
        if self.case not in CASES[self.task]:
            raise ValueError("wrong document regime")
        if self.mode not in (("sync", "async", "sp", "sp_async", "mc2") if self.tp
                             else ("sync", "async", "zero2")):
            raise ValueError("incompatible topology")
        if set(self.patches) - set(ms.PATCHES) or "overlap" in self.patches:
            raise ValueError("use mode to select communication")
        if self.tnd and (self.task != "T03" or "attention" not in self.patches):
            raise ValueError("TND requires packed FA")

    @property
    def tp(self):
        return self.task == "T02"

    @property
    def sp(self):
        return self.mode in ("sp", "sp_async", "mc2")

    @property
    def tnd(self):
        return "varlen" in self.patches

    @property
    def accumulation(self):
        return 16 if self.tp else 8

    def ends(self, seq):
        return ms._packed_cu_seqlens(seq, CASES[self.task][self.case])


class _Collectives:
    """TP2 rank adapter. Exchange is optional and used only by the CPU oracle."""
    def __init__(self, rank=0, group=None, exchange=None):
        self.rank, self.group, self.exchange = rank, group, exchange

    def launch(self, kind, x, defer=False):
        import torch.distributed as dist
        x = x.contiguous()
        if self.exchange:
            out = self.exchange(self.rank, kind, x)
            return lambda: out
        if kind == "ar":
            out = x
            work = dist.all_reduce(out, group=self.group, async_op=defer)
        else:
            n = x.size(0) * 2 if kind == "ag" else x.size(0) // 2
            out = x.new_empty((n, *x.shape[1:]))
            op = dist.all_gather_into_tensor if kind == "ag" else dist.reduce_scatter_tensor
            work = op(out, x, group=self.group, async_op=defer)

        def finish():
            if work is not None:
                work.wait()
            return out
        return finish


def _parallel_ops(plan, comm):
    """The MC2 shim's shape-only autograd does not emit reverse collectives.
    Supply the adjoints explicitly, including the weight GEMM on full tokens.
    """
    import torch
    mc2 = plan.mode == "mc2"

    def gather_mm(x, w):
        if mc2 and not comm.exchange:
            return sys.modules["torch_npu"].npu_all_gather_base_mm(x, w, "tp", 2)
        full = comm.launch("ag", x)()
        return full @ w, full

    def mm_scatter(x, w):
        if mc2 and not comm.exchange:
            return sys.modules["torch_npu"].npu_mm_reduce_scatter_base(x, w, "tp", 2)
        return comm.launch("rs", x @ w)()

    class Column(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            if plan.sp:
                y, full = gather_mm(x, weight.t())
            else:
                y, full = x @ weight.t(), x
            ctx.save_for_backward(full, weight)
            return y

        @staticmethod
        def backward(ctx, dy):
            full, w = ctx.saved_tensors
            dy = dy.contiguous()
            if mc2:
                return mm_scatter(dy, w), dy.t() @ full
            finish = comm.launch("rs" if plan.sp else "ar", dy @ w,
                                 plan.mode in ("async", "sp_async"))
            dw = dy.t() @ full
            return finish(), dw

    class Row(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            ctx.save_for_backward(x, weight)
            if plan.sp:
                return mm_scatter(x, weight.t())
            return comm.launch("ar", x @ weight.t())()

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            dy = dy.contiguous()
            dx, full = gather_mm(dy, w) if plan.sp else (dy @ w, dy)
            return dx, full.t() @ x

    class Split(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.chunk(2, dim=1)[comm.rank].contiguous()

        @staticmethod
        def backward(ctx, dx):
            return comm.launch("ag", dx.squeeze(0))().unsqueeze(0)

    class Join(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return comm.launch("ag", x.squeeze(0))().unsqueeze(0)

        @staticmethod
        def backward(ctx, dx):
            return dx.chunk(2, dim=1)[comm.rank].contiguous()

    return Column, Row, Split, Join


def _transform(model, plan, comm):
    """Pack once before optimizer creation. Preserve upstream attention and GQA.

    The packed projections feed the original Q/K/V views through short-lived
    instance hooks. For SP the pre-hook presents full token geometry only;
    actual data comes from the gathered GEMM, never from this shape view.
    """
    import torch
    from torch import nn
    if not (plan.tp or plan.packed_linear):
        return
    column, row, split, join = _parallel_ops(plan, comm)

    def pack(block, names):
        shards = []
        for name in names:
            w = getattr(block, name).weight.detach()
            shards.append(w.chunk(2, 0)[comm.rank] if plan.tp else w)
            delattr(block, name)
        block.register_parameter("packed_weight", nn.Parameter(torch.cat(shards)))
        return [w.size(0) for w in shards]

    def project(block, x):
        if plan.tp:
            return column.apply(x.flatten(0, 1), block.packed_weight).unsqueeze(0)
        return nn.functional.linear(x, block.packed_weight)

    def install_qkv(attn):
        names = ("q_proj", "k_proj", "v_proj")
        sizes = pack(attn, names)
        cache = {}
        for i, name in enumerate(names):
            slot = nn.Identity()
            slot.register_forward_hook(lambda module, args, result, index=i: cache.pop(index))
            setattr(attn, name, slot)

        def pre(block, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            y = project(block, x)
            cache.update(enumerate(y.split(sizes, dim=-1)))
            if plan.sp:
                shape_view = x[:, :1].expand(-1, y.size(1), -1)
                if args:
                    return (shape_view, *args[1:]), kwargs
                return args, dict(kwargs, hidden_states=shape_view)
        attn.register_forward_pre_hook(pre, with_kwargs=True)

    def install_mlp(mlp):
        pack(mlp, ("gate_proj", "up_proj"))

        def forward(x):
            gu = project(mlp, x)
            if "swiglu" in plan.patches:
                h = sys.modules["torch_npu"].npu_swiglu(gu, dim=-1)
            else:
                gate, up = gu.chunk(2, dim=-1)
                h = mlp.act_fn(gate) * up
            return mlp.down_proj(h)
        mlp.forward = forward

    def shard_row(linear):
        linear.weight = nn.Parameter(linear.weight.detach().chunk(2, 1)[comm.rank].contiguous())
        linear.in_features //= 2
        linear.forward = lambda x: row.apply(x.flatten(0, 1), linear.weight).unsqueeze(0)

    for layer in model.model.layers:
        if plan.tp or plan.packed_linear != "gateup":
            install_qkv(layer.self_attn)
        if plan.tp or plan.packed_linear != "qkv":
            install_mlp(layer.mlp)
        if plan.tp:
            shard_row(layer.self_attn.o_proj)
            shard_row(layer.mlp.down_proj)
    if plan.sp:
        model.model.embed_tokens.register_forward_hook(lambda m, a, out: split.apply(out))
        model.model.norm.register_forward_pre_hook(lambda m, a: (join.apply(a[0]),))


def _norm_reduce(model, plan, comm):
    for name, p in model.named_parameters():
        if name.endswith(("q_norm.weight", "k_norm.weight")) or (
                plan.sp and name.endswith("layernorm.weight")):
            p.grad = comm.launch("ar", p.grad)()


def _batch(torch, plan, tokens, dtype, corrupt=False):
    ends = plan.ends(tokens.size(1))
    pos, mask, cu = ms._build_packed_metadata(
        torch, 1, tokens.size(1), ends, dtype=dtype, device=tokens.device,
        use_varlen=plan.tnd, use_bool_4d=dtype == torch.float64 and "attention" not in plan.patches)
    if corrupt:
        if plan.tnd:
            cu = [ends[-1]]  # preserve causality, remove document boundaries only
        else:
            allow = torch.ones((1, 1, ends[-1], ends[-1]), dtype=torch.bool).tril()
            mask["full_attention"] = (allow if mask["full_attention"].dtype == torch.bool
                                      else torch.zeros_like(allow, dtype=dtype).masked_fill(~allow, -math.inf))
    labels = ms._build_aligned_causal_labels(torch, tokens, ends)
    return labels, dict(position_ids=pos, attention_mask=mask, cu_seqlens=cu,
                        use_varlen=plan.tnd)


def _model(plan, layers, tiny=False):
    torch, config, _, _, _, cls = ms._load_upstream()
    spec = dict(ms._QWEN3_4B_SPEC)
    if tiny:
        spec.update(vocab_size=128, hidden_size=64, intermediate_size=128,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    dtype = torch.float64 if tiny else torch.bfloat16
    cfg = config(**spec, num_hidden_layers=layers, dtype=dtype, use_cache=False,
                 attn_implementation="sdpa" if tiny and "attention" not in plan.patches else "eager")
    return ms._construct_qwen3_model(torch, cls, cfg, dtype=dtype).train()


def _optimizer(model, plan, tape, comm):
    """Prepare AdamW state outside the steady window, then sync only at GBS."""
    import torch
    import torch.distributed as dist
    from .upstream_training import _ParallelAdamW
    state = _ParallelAdamW(model, plan.mode == "zero2", 2, 0)
    with tape.scope("optimizer"):
        opts = [o for _, o in state.shards.values()] if state.shards else [state.optimizer]
        for opt in opts:
            for p in opt.param_groups[0]["params"]:
                opt.state[p].update(step=torch.tensor(0.), exp_avg=torch.zeros_like(p),
                                    exp_avg_sq=torch.zeros_like(p))

    def update(loss):
        if plan.mode == "zero2" or (not plan.tp and plan.mode == "sync"):
            state.update(loss, tape)
            return
        works, handles = [], []
        if not plan.tp:
            def launch(p):
                works.append(dist.all_reduce(p.grad, async_op=True))
            handles = [p.register_post_accumulate_grad_hook(launch) for p in state.params]
        try:
            loss.backward()
        finally:
            for handle in handles:
                handle.remove()
            for work in works:
                work.wait()
        if plan.tp:
            _norm_reduce(model, plan, comm)
        else:
            if len(works) != len(state.params):
                raise RuntimeError("missing DP bucket")
            for p in state.params:
                p.grad.div_(2)
        tape.phase = "optimizer"
        state.optimizer.step()
        state.optimizer.zero_grad(set_to_none=True)
    return update


def capture(plan, layers=2):
    """One complete GBS=16 update on virtual rank zero. No layer extrapolation."""
    torch = ms._load_upstream()[0]
    from .dispatch_interceptor import VirtualDispatchMode
    from .fake_hccl import FakeHCCLContext
    from .npu_shim import VirtualNPUShim
    tape = EventTape()
    counter, chunks = {"count": 0}, {"count": 0}
    with torch.random.fork_rng(devices=[]), VirtualNPUShim(tape) as shim, FakeHCCLContext(
            tape, world_size=2, tp=2 if plan.tp else 1) as hccl, VirtualDispatchMode(tape):
        shim.hccl = hccl
        torch.manual_seed(17)
        model = _model(plan, layers)
        comm = _Collectives(group=hccl.get_group("tp"))
        original = sum(p.numel() for p in model.parameters())
        _transform(model, plan, comm)
        update = _optimizer(model, plan, tape, comm)
        with ms.install_patches(plan.patches, model=model, _checkpoint_counter=counter):
            for i in range(plan.accumulation):
                tape.step, tape.phase = i + 1, "forward"
                tokens = torch.randint(0, model.config.vocab_size, (1, 2048))
                labels, kwargs = _batch(torch, plan, tokens, torch.bfloat16)
                loss = ms._make_loss_closure(
                    torch, model, tokens, labels, **kwargs, use_chunk_loss="chunk_loss" in plan.patches,
                    chunk_counter=chunks)() / plan.accumulation
                tape.phase = "backward"
                if i + 1 == plan.accumulation:
                    update(loss)
                else:
                    loss.backward()
        tape.info.update(**LEVEL, model=type(model).__module__ + "." + type(model).__name__,
                         layers=layers, plan=asdict(plan), seq_len=2048, cu_seqlens=plan.ends(2048),
                         param_count=original, rank_params=sum(p.numel() for p in model.parameters()),
                         chunk_calls=chunks["count"], checkpoint_calls=counter["count"],
                         tied=model.lm_head.weight is model.model.embed_tokens.weight)
    return tape


def _profile(plan, layers, trace=None):
    gc.collect()
    tape = capture(plan, layers)
    raw = {} if trace is not None else None
    report = VirtualAscendProfiler(top_k=24).profile(tape, export_trace=raw)
    if raw is not None:
        # Keep all lanes and dependency flows of the last microbatch + update.
        offset = 10 * len(trace)
        start = report.info["per_step"][-1]["window_start_ms"] * 1000
        events = []
        for e in raw["traceEvents"]:
            if e["ph"] == "M" or e.get("args", {}).get("step") == plan.accumulation or (
                    e["ph"] in ("s", "f") and e["ts"] >= start):
                e["pid"] += offset
                if "id" in e:
                    e["id"] += 1000000 * offset
                if e["name"] == "process_name":
                    e["args"]["name"] = plan.case + " " + e["args"]["name"]
                events.append(e)
        trace[plan.case] = events
    ops = Counter()
    comm = Counter()
    asynchronous = Counter()
    comm_bytes = Counter()
    fa = set()
    for e in tape.events:
        if not e.step:
            continue
        if isinstance(e, VirtualOpEvent):
            if e.fusion == "fused_hit":
                ops[e.name] += 1
            if e.name == "npu_fusion_attention":
                fa.add((e.shapes[0], e.flops))
        elif isinstance(e, VirtualCommEvent):
            if e.ranks != (0, 1):
                raise RuntimeError("unexpected collective ranks")
            comm[e.name] += 1
            comm_bytes[e.name] += e.nbytes
            if e.async_op:
                asynchronous[e.name] += 1
    n = layers * plan.accumulation
    if report.bottlenecks.silent_fallbacks or report.bottlenecks.implicit_syncs:
        raise RuntimeError(report.bottlenecks)
    for flag, op in KERNELS.items():
        if flag in plan.patches and (ops[op] < n or ops[op + "_backward"] < n):
            raise RuntimeError("fusion missing: " + op)
    if plan.tnd:
        lengths = ms._cu_to_lengths(plan.ends(2048), 2048)
        if fa != {((2048, 32, 128), 4 * 32 * 128 * sum(x*x for x in lengths))}:
            raise RuntimeError("incorrect TND metadata")
    if plan.mode == "mc2":
        if any(ops[k] != 4*n for k in ("npu_all_gather_base_mm", "npu_mm_reduce_scatter_base")):
            raise RuntimeError("MC2 must execute forward and adjoint")
    if "checkpoint" in plan.patches and not tape.info["checkpoint_calls"]:
        raise RuntimeError("inactive checkpoint")
    if "chunk_loss" in plan.patches and tape.info["chunk_calls"] != plan.accumulation:
        raise RuntimeError("missing LMHead.loss_ctx")
    if plan.mode == "async" and not asynchronous["all_reduce"]:
        raise RuntimeError("missing asynchronous reduction")
    if plan.mode == "zero2" and not (asynchronous["reduce_scatter_tensor"] and
                                     asynchronous["all_gather_into_tensor"]):
        raise RuntimeError("missing shard communication")
    scale = report.steps
    if scale != plan.accumulation or not tape.info["tied"]:
        raise RuntimeError("workload drift")
    ms_update = report.step_time_ms * scale
    cold = report.info["per_step"][0]["window_start_ms"]
    steps = 20 if plan.task == "T03" else 30
    steady = 32768000 / ms_update
    e2e = 32768000 / (ms_update + cold / steps)
    return dict(capture=tape.info, update_ms=ms_update, setup_ms=cold,
                steady_tok_s=steady, e2e_proxy_tok_s=e2e,
                score_proxy=None if report.memory.oom else steady**.8 * e2e**.2,
                compute_ms=report.compute_ms*scale, exposed_ms=report.exposed_comm_ms*scale,
                hidden_ms=report.overlapped_comm_ms*scale, overlap=report.comm_overlap_ratio,
                bubble_ms=report.bubble_ms*scale, host_bound_ms=report.host_bound_ms*scale,
                memory=asdict(report.memory), hotspots=asdict(report.bottlenecks),
                op_count=report.op_count, fused=dict(ops), fa=sorted(fa), comm=dict(comm),
                async_comm=dict(asynchronous), comm_bytes=dict(comm_bytes),
                micro_ms=[m["step_time_ms"] for m in report.info["per_step"]])


def _recall(task, profile, dead):
    from .upstream_rsi_loop import _cached_seed_knowledge
    from ..contracts import Query
    from ..ports import RunContext, Calibration
    from .fake_hccl import build_virtual_topology
    from autotango.kb.training_ingestor import load_profile
    from autotango.kb.training_hgr import TrainingHGR
    hgr = TrainingHGR(*_cached_seed_knowledge())
    # Reuse only the seed's retrieval capability vocabulary.
    p = replace(load_profile("ms_v3_moe"), id="qwen3_4b_" + task, arch="Ascend910B2",
                hardware_id="910b2", model_digest="qwen3_4b", data_bucket="seq2048", stack_rev="")
    ctx = RunContext(task, task, task, p, build_virtual_topology(2, arch=p.arch),
                     Calibration("raw", {}, None), 17, "python")
    hot = profile["hotspots"]["hot_ops"]
    terms = [name for name, _ in hot[:8]]
    terms += {"T01": ["distributed_optimizer", "bucket", "qkv", "swiglu"],
              "T02": ["tp", "sequence_parallel", "mc2", "reduce_scatter"],
              "T03": ["reset_attention_mask", "varlen", "tnd", "packed"]}[task]
    signals = [task]
    if profile["exposed_ms"] > 0:
        terms += ["overlap", "allgather"]
        signals.append("comm_exposed")
    if profile["memory"]["peak_reserved_bytes"] > 8 << 30:
        signals.append("hbm_pressure")
    q = Query("mindspeed", p.id, None, tuple(terms), tuple(signals), tuple(dead), 6)
    hits = hgr.retrieve(q, ctx)
    return dict(terms=terms, signals=signals, dead_ends=list(dead),
                hits=[dict(atom=h.atom_id, layer=h.layer, score=h.score) for h in hits.hits],
                guards=hits.guard_ids)


def _search(task, case):
    base = Plan(task, case)
    runs, history = {}, []
    incumbent, dead = None, []
    fused = replace(base, patches=FUSIONS, mode="async")
    if task == "T03":
        fused = replace(fused, patches=FUSIONS + ("varlen",))
    target = replace(fused, mode="mc2" if base.tp else "zero2", packed_linear=not base.tp)

    def evaluate(plan):
        if plan not in runs:
            runs[plan] = _profile(plan, 2)
        return runs[plan]

    for gen in range(4):
        parent = incumbent
        kb = None
        if gen == 0:
            proposals = [base]
        else:
            last = runs[parent]
            kb = _recall(task, last, dead)
            if gen == 1:
                # Isolate the exposed communication and attention bottlenecks.
                proposals = [replace(base, mode="async")]
                if any("softmax" in op for op, _ in last["hotspots"]["hot_ops"]):
                    proposals += [replace(base, mode=m, patches=("attention",))
                                  for m in ("sync", "async")]
            elif gen == 2:
                proposals = [replace(parent, patches=FUSIONS), fused]
                if last["exposed_ms"] > 0:
                    modes = ("sp", "sp_async") if base.tp else ("zero2",)
                    proposals += [replace(fused, mode=m) for m in modes]
                if not base.tp:
                    proposals += [replace(fused, packed_linear=True)]
            else:
                proposals = [target]
                if not base.tp and last["memory"]["peak_allocated_bytes"] > 4 << 30:
                    proposals += [replace(target, patches=target.patches+(p,))
                                  for p in ("chunk_loss", "checkpoint")]
                if task == "T02":
                    proposals.append(replace(parent, mode="mc2"))
                elif task == "T03":
                    proposals.append(replace(target, patches=FUSIONS))
            # KB votes prioritize the corresponding family for evaluation.
            votes = Counter(h["layer"] for h in kb["hits"])
            proposals.sort(key=lambda x: -votes["comm" if x.mode != parent.mode else "kir"])
        trials = []
        for plan in dict.fromkeys(proposals):
            if plan in runs:
                continue
            result = evaluate(plan)
            trials.append(result)
            if result["score_proxy"] and (incumbent is None or
                    result["score_proxy"] > runs[incumbent]["score_proxy"]):
                incumbent = plan
            elif "chunk_loss" in plan.patches or "checkpoint" in plan.patches:
                dead.append(plan.patches[-1])
        history.append(dict(gen=gen, parent=asdict(parent) if parent else None,
                            kb=kb, trials=trials, selected=asdict(incumbent)))
        print(task, case, gen, incumbent, runs[incumbent]["update_ms"], flush=True)

    factors = {}
    for flag in target.patches:
        if flag == "attention" and target.tnd:
            continue  # TND requires FA. Compare BNSD with and without FA separately.
        factors[flag] = replace(target, patches=tuple(p for p in target.patches if p != flag))
    if base.tp:
        factors.update(mc2=replace(target, mode="sp_async"))
    else:
        factors.update(prepack=replace(target, packed_linear=False),
                       qkv=replace(target, packed_linear="gateup"),
                       gateup=replace(target, packed_linear="qkv"),
                       zero2=replace(target, mode="async"),
                       add_checkpoint=replace(target, patches=target.patches+("checkpoint",)),
                       add_chunk_loss=replace(target, patches=target.patches+("chunk_loss",)))
    pairs = {label: (target, alt) for label, alt in factors.items()}
    if target.tnd:
        pairs["attention_4d"] = (replace(target, patches=FUSIONS),
                                 replace(target, patches=FUSIONS[1:]))
    pairs["async"] = (fused, replace(fused, mode="sync"))
    if base.tp:
        pairs["sequence_parallel"] = (replace(fused, mode="sp"), replace(fused, mode="sync"))
        pairs["sp_async"] = (replace(fused, mode="sp_async"), replace(fused, mode="sp"))
    ablations = {}
    for label, (anchor, variant) in pairs.items():
        a, b = evaluate(anchor), evaluate(variant)
        ablations[label] = dict(anchor=a, variant=b, anchor_over_variant=a["score_proxy"]/b["score_proxy"])
    return history, ablations, target, incumbent


def _save(task, name, data):
    from ..storage import safe_payload
    if task not in CASES or name not in {"summary", "generations", "ablations",
                                       "baseline_trace", "winner_trace"}:
        raise ValueError("outside Track 1 outputs")
    path = OUT / "results" / task / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**LEVEL, "task": task, **data}
    if not name.endswith("_trace"):
        payload = safe_payload(payload)
    path.write_text(json.dumps(payload, allow_nan=False, ensure_ascii=False,
                               indent=None if name.endswith("_trace") else 2,
                               separators=(",", ":")) + "\n", encoding="utf-8")


def _experiment(task):
    if task not in CASES:
        raise ValueError(task)
    seed = ROOT / "autotango/assets/training/seeds/ascendinfrabench_24.json"
    spec = next(t for t in json.loads(seed.read_text())["task_catalog"] if t["code"] == task)
    if spec["scope"] != "Fixed" or spec["npus"] != 2:
        raise ValueError("seed drift")
    gen, abl, results = {}, {}, {}
    traces = {"baseline": {}, "winner": {}}
    for case in CASES[task]:
        gen[case], abl[case], target, selected = _search(task, case)
        base = Plan(task, case)
        baseline = replace(base, patches=("attention",))
        plans = dict(eager=base, baseline=baseline, async_ar=replace(baseline, mode="async"),
                     strong=replace(base, mode="async", patches=FUSIONS))
        if base.tp:
            plans.update(sp=replace(target, mode="sp"), sp_async=replace(target, mode="sp_async"))
        else:
            plans.update(packed_async=replace(target, mode="async", patches=FUSIONS))
        if target.tnd:
            plans["packed_bnsd_zero2"] = replace(target, patches=FUSIONS)
        if selected != target:
            plans["challenger"] = target
        plans["winner"] = selected
        full = {}
        for name, plan in plans.items():
            row = full[name] = _profile(plan, 36, traces.get(name))
            print(task, case, name, round(row["update_ms"], 2), row["score_proxy"], flush=True)
            if name != "eager" and row["score_proxy"] is None:
                raise RuntimeError("infeasible full depth plan " + name)
        results[case] = dict(full_depth=full, gains={
            k: full["winner"]["score_proxy"]/v["score_proxy"]
            for k, v in full.items() if v["score_proxy"]})
    for name, trace in traces.items():
        _save(task, name + "_trace", dict(displayTimeUnit="ms",
              otherData=dict(**LEVEL, layers=36, scope="last microbatch + AdamW", cases=list(trace)),
              traceEvents=[e for events in trace.values() for e in events]))
    _save(task, "generations", dict(layers=2, cases=gen))
    _save(task, "ablations", dict(layers=2, cases=abl))
    aggregate = {name: math.prod(c["gains"][name] for c in results.values())**(1/len(results))
                 for name in set.intersection(*(set(c["gains"]) for c in results.values()))}
    _save(task, "summary", dict(
        workload=dict(seed=spec["workload_en"], scope=spec["scope"], geometry=ms._QWEN3_4B_SPEC,
                      dtype="BF16", arch="Ascend910B2", world_size=2, tp=2 if task=="T02" else 1,
                      dp=1 if task=="T02" else 2, gbs=16, mbs=1, seq=2048, depth=36,
                      reset_attention_mask=task=="T03", accum=base.accumulation,
                      captured_updates_per_plan=1, projected_updates=20 if task=="T03" else 30),
        score="steady^0.8 * (32768000 / (update_ms + setup_ms / projected_updates))^0.2, equal case GM",
        cases=results, speedup_geomean=aggregate, speedup_vs_sync=aggregate["baseline"],
        speedup_vs_strong=aggregate["strong"], incremental_pct=100*(aggregate["strong"]-1)))


@contextmanager
def _cpu():
    torch, _, hf, *_ = ms._load_upstream()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def norm(module, hidden_states):
        return torch.nn.functional.rms_norm(hidden_states, (hidden_states.size(-1),),
                                            module.weight, module.variance_epsilon)
    try:
        with torch.random.fork_rng(devices=[]), patch.object(hf.Qwen3RMSNorm, "forward", norm):
            torch.manual_seed(17)
            yield torch, ms._build_cpu_fp64_npu_reference(torch)
    finally:
        torch.set_num_threads(threads)


def _exchange_pair(torch):
    """Blocking, two genuine CPU tensors per collective. No network or c10d."""
    from threading import Barrier
    fence = Barrier(2, timeout=15)
    slots = [None, None]

    def exchange(rank, kind, x):
        slots[rank] = kind, x
        fence.wait()
        (k0, left), (k1, right) = slots
        if k0 != k1 or left.shape != right.shape:
            raise RuntimeError("asymmetric rank execution")
        if kind == "ag":
            out = torch.cat([left, right])
        else:
            out = left + right
            if kind == "rs":
                out = out.chunk(2)[rank].contiguous()
        fence.wait()
        return out
    return exchange


def _expected(torch, reference, name, plan, rank, grad):
    """Map dense oracle gradients/weights to the local shard independently."""
    if name.endswith("packed_weight"):
        prefix = name.rsplit(".", 1)[0]
        parts = ("q", "k", "v") if "self_attn" in name else ("gate", "up")
        keys = [prefix + "." + p + "_proj.weight" for p in parts]
        dim = 0
    else:
        keys = [name]
        dim = 1 if name.endswith(("down_proj.weight", "o_proj.weight")) else None
    values = []
    for k in keys:
        p = reference.get_parameter(k)
        v = p.grad if grad else p.detach()
        if plan.tp and dim is not None:
            size = v.size(dim)//2
            v = v.narrow(dim, rank*size, size)
        values.append(v)
    return torch.cat(values) if len(values) > 1 else values[0]


def _adam(torch, model, zero2):
    if not zero2:
        torch.optim.AdamW(model.parameters(), lr=.001, foreach=False).step()
        return
    for rank in range(2):
        shards = []
        for p in model.parameters():
            s = torch.nn.Parameter(p.detach().view(2, -1)[rank])
            s.grad = p.grad.view(2, -1)[rank]
            shards.append(s)
        torch.optim.AdamW(shards, lr=.001, foreach=False).step()


def tiny_gate(plan, corrupt=False):
    """Compare two ranks against unmodified dense FP64 SDPA + full AdamW."""
    from concurrent.futures import ThreadPoolExecutor
    with _cpu() as (torch, backend):
        dense_plan = Plan(plan.task, plan.case)
        dense = _model(dense_plan, 2, tiny=True)
        models = [_model(plan, 2, tiny=True) for _ in range(2)]
        exchange = _exchange_pair(torch)
        comms = [_Collectives(i, exchange=exchange) for i in range(2)]
        for m, comm in zip(models, comms):
            m.load_state_dict(dense.state_dict())
            _transform(m, plan, comm)
        if corrupt and plan.tp:
            with torch.no_grad():
                # Delete one rank's row contribution.
                models[1].model.layers[0].self_attn.o_proj.weight.zero_()
        batches = [torch.randint(0, 128, (1, 64)) for _ in range(1 if plan.tp else 2)]

        def loss(m, p, ids, bad=False):
            y, kwargs = _batch(torch, p, ids, torch.float64, corrupt=bad and p.tnd)
            if bad and not p.tp and not p.tnd:
                y = y.roll(1, dims=1)
            return ms._make_loss_closure(torch, m, ids, y, **kwargs,
                                         use_chunk_loss="chunk_loss" in p.patches)()
        ref = sum(loss(dense, dense_plan, x) for x in batches)/len(batches)
        ref.backward()

        def worker(i):
            m = models[i]
            val = loss(m, plan, batches[i % len(batches)], corrupt)
            val.backward()
            if plan.tp:
                _norm_reduce(m, plan, comms[i])
            return float(val.detach())

        with ms.install_patches(plan.patches, model=models[0], torch_npu_module=backend):
            if plan.tp:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    losses = list(pool.map(worker, range(2)))
            else:
                losses = [worker(0), worker(1)]
                for a, b in zip(models[0].parameters(), models[1].parameters()):
                    a.grad = (a.grad + b.grad) / 2
                models = models[:1]
        ref_loss = float(ref.detach())
        loss_diff = (max(abs(x-ref_loss) for x in losses) if plan.tp
                     else abs(sum(losses)/2-ref_loss))

        def error(grad):
            differences = []
            for i, model in enumerate(models):
                for name, p in model.named_parameters():
                    expected = _expected(torch, dense, name, plan, i, grad)
                    actual = p.grad if grad else p.detach()
                    differences.append(float((actual - expected).abs().max()))
            if not all(math.isfinite(x) for x in differences):
                raise RuntimeError("non-finite gate")
            return max(differences)
        grad_diff = error(True)
        _adam(torch, dense, False)
        for m in models:
            _adam(torch, m, plan.mode == "zero2")
        update_diff = error(False)
        tol = 1e-10
        return dict(passed=max(loss_diff, grad_diff, update_diff) < tol, tolerance=tol,
                    loss_diff=loss_diff, grad_diff=grad_diff, update_diff=update_diff,
                    ref_loss=ref_loss, corrupt=corrupt, plan=asdict(plan),
                    negative_control=("rank1_missing_o_proj" if plan.tp else
                                      "merge_documents" if plan.tnd else "shift_labels") if corrupt else None,
                    dtype="cpu_fp64", seq=64, layers=2, ranks=2, verified_npu=False)


def leakage_probe(case, tnd=True, corrupt=False):
    """Perturb the immediately preceding document, compare current logits and VJP."""
    plan = Plan("T03", case, "zero2", FUSIONS + (("varlen",) if tnd else ()), True)
    ends = plan.ends(2048)
    start, stop = ends[:2]
    with _cpu() as (torch, backend):
        model = _model(plan, 1, tiny=True)
        _transform(model, plan, _Collectives())
        ids = torch.randint(0, 128, (1, 2048))
        changed = ids.clone()
        changed[:, :start] = (changed[:, :start] + 17) % 128

        def measure(tokens):
            labels, kw = _batch(torch, plan, tokens, torch.float64, corrupt)
            if labels.eq(-100).nonzero()[:, 1].tolist() != [x-1 for x in ends]:
                raise AssertionError("wrong -100 positions")
            if kw["position_ids"].eq(0).nonzero()[:, 1].tolist() != [0] + ends[:-1]:
                raise AssertionError("position reset lost")
            cu = kw.pop("cu_seqlens")
            if kw.pop("use_varlen"):
                kw.update(actual_seq_qlen=cu, actual_seq_kvlen=cu)
            x = model.model.embed_tokens(tokens).detach().requires_grad_()
            logits = model(inputs_embeds=x, **kw).logits[:, start:stop]
            objective = logits.square().mean()
            dx, dw = torch.autograd.grad(objective, (x, model.model.layers[0].self_attn.packed_weight))
            return logits.detach(), dx, dw

        with ms.install_patches(plan.patches, model=model, torch_npu_module=backend):
            y0, g0, w0 = measure(ids)
            y1, g1, w1 = measure(changed)
        output = float((y1-y0).abs().max())
        grad = float((g1[:, start:stop]-g0[:, start:stop]).abs().max())
        cross = float(g0[:, :start].abs().max())
        weight = float((w1-w0).abs().max())
        return dict(case=case, layout="TND" if tnd else "BNSD", corrupt=corrupt,
                    seq=2048, cu_seqlens=ends, ignored=[x-1 for x in ends],
                    perturbed=[0, start], observed=[start, stop], dtype="cpu_fp64",
                    doc_output_diff=output, doc_grad_diff=grad, weight_grad_diff=weight,
                    cross_grad=cross, passed=output == grad == cross == weight == 0.0)


def _gates(task):
    file = OUT / "results" / task / "summary.json"
    data = json.loads(file.read_text())
    for case, row in data["cases"].items():
        plan = Plan(**row["full_depth"]["winner"]["capture"]["plan"])
        gates = row["gates"] = dict(positive=tiny_gate(plan), negative=tiny_gate(plan, True))
        if task == "T03":
            for tnd, label in ((False, "BNSD"), (True, "TND")):
                gates[label] = leakage_probe(case, tnd)
                gates[label + "_broken"] = leakage_probe(case, tnd, True)
        if task == "T02":
            for mode in ("sync", "async", "sp", "sp_async"):
                gates[mode] = tiny_gate(replace(plan, mode=mode))
        if task == "T01":
            gates["chunk_and_checkpoint"] = tiny_gate(
                replace(plan, patches=tuple(plan.patches)+("chunk_loss", "checkpoint")))
        for key, gate in gates.items():
            if gate["passed"] == gate["corrupt"]:
                raise AssertionError((key, gate))
    _save(task, "summary", data)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="T01 T02 T03 (default all)")
    args = parser.parse_args(argv)
    if set(args.tasks) - CASES.keys():
        parser.error("only T01, T02 and T03 are supported")
    for task in args.tasks or CASES:
        _experiment(task)
        _gates(task)


if __name__ == "__main__":
    main()

