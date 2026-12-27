"""Local 910B2 training proxies. Shape and traffic assumptions are inputs to V1 only."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Tuple

from autotango.kb.hardware import ASCEND_910B2
from autotango.kb.training_ingestor import load_profile
from .contracts import Plane, Shape, Topology, digest
from .ports import Calibration, RunContext


@dataclass(frozen=True)
class TrainingCase:
    code: str
    name: str = "default"
    npus: int = 2
    seq: int = 2048
    gbs: int = 16
    tp: int = 1
    pp: int = 1
    segments: int = 1
    updates: int = 30

    @property
    def geometry(self):
        # Approximate dense layer equivalents, not a model checkpoint.
        if self.code == "T05":
            return "LFM2.5-1.2B-Base", 1_200_000_000, 16, 2048, 32
        if self.code == "T04":
            return "Qwen3-8B-Base", 8_000_000_000, 36, 4096, 32
        return "Qwen3-4B-Base", 4_000_000_000, 36, 2560, 32

    def prepare(self, seed, framework="mindspeed"):
        from .session import PROFILES, _candidate, adapter
        model, params, layers, hidden, heads = self.geometry
        hw = ASCEND_910B2
        topology = Topology("autotango.topology.v1", f"ascend910b2_{self.npus}", hw.arch_id,
                            self.npus, 64 << 30, int(hw.cube_fp16_tflops * 1e12),
                            int(hw.hbm_peak_bw_gbps * 1e9),
                            (Plane(0, "nd_fullmesh", (self.npus,), self.npus, 1500,
                                   100_000_000_000, "directed_link", ()),))
        base = load_profile(PROFILES[framework])
        # BF16 weights, FP32 gradients, FP32 master + two Adam moments.
        n = (params + layers - 1) // layers
        x = self.seq * hidden * 2
        shapes = tuple(Shape(i, 2*n, 4*n, 12*n, 8*x, 4*x, self.seq, 0) for i in range(layers))
        resources = tuple(replace(r, aic=round(r.aic * hw.aic_cores/base.aic),
                                  aiv=round(r.aiv * hw.aiv_cores/base.aiv))
                          for r in base.resources if not r.op.startswith("CCU"))
        profile = replace(base, arch=hw.arch_id, hardware_id="ascend_910b2",
                          capabilities=(*base.capabilities, "no_tuner_engine_ccusched", "no_tuner_engine_ccums"),
                          model_digest=digest(self.geometry), data_bucket=f"{self.code}.{self.name}",
                          rules=(*base.rules, "ascend_infra_bench"), shapes=shapes,
                          aic=hw.aic_cores, aiv=hw.aiv_cores, resources=resources,
                          launch_ns=round(hw.full_grid_launch_tax_us * 1000))
        dp = self.npus // (self.tp * self.pp)
        tokens = self.seq * self.gbs
        config = dict(model=model, hidden=hidden, heads=heads, layers=layers,
                      tp=self.tp, pp=self.pp, ep=1, experts=0, top_k=0,
                      seq_len=self.seq, micro_tokens=self.seq, step_tokens=tokens,
                      accum=self.gbs // dp, useful_flops=6*params*tokens,
                      fsdp=("custom" if framework == "mindspeed" else "fsdp2") if dp > 1 else "none",
                      dp_shard=dp, dp_replicate=1)
        context_id = digest(["shadow-v4.1", profile, topology, config, seed])
        ctx = RunContext(f"aib-{self.code}-{self.name}-{seed}", "baseline", context_id,
                         profile, topology, Calibration("raw", {}, None), seed, "python")
        return _candidate(adapter(framework).normalize(config, ctx), seed), ctx


CASES: Tuple[TrainingCase, ...] = (
    TrainingCase("T01"), TrainingCase("T02", tp=2),
    TrainingCase("T03", "many_boundary", segments=16, updates=20),
    TrainingCase("T03", "mixed_boundary", segments=4, updates=20),
    TrainingCase("T04", npus=4, pp=2),
    TrainingCase("T05", npus=1, seq=4096, gbs=4, updates=20),
    TrainingCase("T06", "long_seq"),
    TrainingCase("T06", "update_heavy", seq=512, gbs=64),
)


def case_for(profile):
    if "ascend_infra_bench" not in profile.rules:
        return None
    return next(c for c in CASES if profile.data_bucket == f"{c.code}.{c.name}")


def expand_dense_tasks(tasks, fsir, ctx, transforms):
    """Split serial vector/attention traffic from GEMMs before VM scheduling.

    6*N*tokens covers parameter GEMMs. Add QK and PV work and model BF16
    score materialization, pointwise passes and launches independently.
    Grouped per pipeline stage. No official scores enter the cost model.
    """
    case = case_for(ctx.profile)
    fused = "enable_fused_ascend_kernels" in transforms
    packed = "enable_varlen_thd_packing" in transforms
    streaming = fused or packed
    w, p = fsir.workload, fsir.parallel
    tokens = fsir.sched.micro_tokens
    expanded = []
    for t in tasks:
        if (t.kind != "compute" or t.phase not in ("forward", "backward")
                or not ("_attn_" in t.node_id or "_dense_" in t.node_id)):
            expanded.append(t)
            continue
        layers = len(fsir.sched.pipeline_stages[t.stage])
        # T05 approximates six attention layers and ten short-convolution layers.
        attention = layers if not case or case.code != "T05" else round(6 * layers / 16)
        factor = 2 if t.phase == "backward" else 1
        # Equal-length segments proxy sum(length_i**2). No removal of useful tokens.
        span = w.seq_len // case.segments if packed and case else w.seq_len
        scores = attention * tokens * span * w.heads // p.tp
        attn_flops = 4 * attention * tokens * span * w.hidden // p.tp
        # Unfused attention writes/reads scores and probabilities. Fused
        # attention retains only the FP32 normalization statistic per row.
        score_bytes = (4 * tokens * w.heads * attention // p.tp if streaming else 4 * 2 * scores)
        # Hidden-width equivalents for two RMSNorms, RoPE and SwiGLU.
        # Each read/write pair moves 2 BF16 elements, excluding GEMM traffic.
        pairs = (2 + 2 + 3) if fused else (6 + 4 + 6)
        pointwise = 4 * pairs * layers * tokens * w.hidden // p.tp
        traffic = factor * (score_bytes + pointwise)
        launches = factor * (layers * (4 if fused else 13) + attention * (1 if streaming else 3))
        aux = t.task_id + ".vector"
        expanded.append(replace(t, task_id=aux, event_id=aux, node_id=t.node_id + ".vector",
                                flops=0, hbm_traffic_bytes=traffic, payload_bytes=traffic,
                                req_aic=0, req_aiv=ctx.profile.aiv, is_pure_vector=True,
                                launch_ns=launches * ctx.profile.launch_ns,
                                cache_read_keys=(), cache_write_keys=(), releases_on_end=()))
        expanded.append(replace(t, predecessors=(aux,), acquires_on_start=(),
                                flops=t.flops + factor * attn_flops))
    if case and "enable_dist_opt_overlap" in transforms:
        return overlap_buckets(expanded, fsir)
    return tuple(expanded)


def overlap_buckets(tasks, fsir):
    """Release each reduce-scatter after its last accumulated backward bucket.

    Adam waits for the full gradient (including global clipping). All-gather
    starts only once the corresponding updated shard is ready. The existing
    compute and communication FIFOs still serialize work on each stream.
    """
    if fsir.parallel.fsdp != "custom" or fsir.parallel.tp != 1:
        return tasks
    producers = {}
    consumers = {}
    by_id = {t.task_id: t for t in tasks}
    for task in tasks:
        if task.comm_op is None:
            continue
        if "_fsdp_rs_" in task.comm_op.id:
            phase = "backward"
        elif "_fsdp_ag_upd_" in task.comm_op.id:
            phase = "update"
        else:
            continue
        deps = [by_id[d] for d in task.predecessors if d in by_id and by_id[d].phase == phase
                and by_id[d].kind == "compute"]
        if not deps:
            continue
        producer = max(deps, key=lambda t: t.microbatch)
        producers.setdefault(producer.task_id, []).append(task)
    for key, group in producers.items():
        for i, task in enumerate(group[:-1]):
            consumers[task.task_id] = (key, f"{key}.ready{i}")

    def split(total, i, count):
        return (i+1)*total//count - i*total//count

    result = []
    for task in tasks:
        if task.task_id in consumers:
            src, ready = consumers[task.task_id]
            result.append(replace(task, predecessors=tuple(ready if d == src else d for d in task.predecessors)))
            continue
        count = len(producers.get(task.task_id, ()))
        if count < 2:
            result.append(task)
            continue
        pred = task.predecessors
        for i in range(count):
            last = i == count - 1
            key = task.task_id if last else f"{task.task_id}.ready{i}"
            traffic = split(task.hbm_traffic_bytes, i, count)
            result.append(replace(task, task_id=key, event_id=key, predecessors=pred,
                                  flops=split(task.flops, i, count),
                                  hbm_traffic_bytes=traffic, payload_bytes=traffic,
                                  launch_ns=split(task.launch_ns, i, count),
                                  cache_read_keys=tuple((k, split(v, i, count)) for k, v in task.cache_read_keys),
                                  cache_write_keys=tuple((k, split(v, i, count)) for k, v in task.cache_write_keys),
                                  acquires_on_start=task.acquires_on_start if i == 0 else (),
                                  releases_on_end=task.releases_on_end if last else ()))
            pred = (key,)
    return tuple(result)
