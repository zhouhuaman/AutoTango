"""Event-driven virtual serving. Time in ms internally, seconds in public latencies."""

import json
import math
import random
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from statistics import median

from autotango import ASSETS_DIR

from .contracts import ServingFSIR, ServingWorkloadSpec

GIB = 1 << 30


class Calibration910B2:
    """Read only the V2 asset. Interpolate HCCL independently per kind and world."""

    def __init__(self):
        path = ASSETS_DIR / "training/calibration/ascend910b2_v2_lut.json"
        data = json.loads(path.read_text(encoding="utf8"))
        if data["arch"] != "Ascend910B2" or data["calibrated_samples"] <= 0:
            raise ValueError("invalid calibration")
        self.samples = data["calibrated_samples"]
        self.ops = data["op_scales"]
        self.curves = {}
        for key, ms in data["comm_fixed_ms"].items():
            kind, world, size = key.split("|")
            self.curves.setdefault((kind, int(world)), []).append((int(size), ms))
        for points in self.curves.values():
            points.sort()

    def comm_ms(self, kind, world, size):
        if world == 1 or size == 0:
            return 0.0
        points = self.curves[kind, world]
        a, b = 0, 0.015
        for x, y in points:
            if size <= x:
                return b + (size - a) * (y - b) / (x - a)
            a, b = x, y
        return size * b / a


@lru_cache(None)
def calibration():
    return Calibration910B2()


class RadixTree:
    """Compressed trie over symbolic KV blocks. Only completed prefills publish."""

    def __init__(self):
        self.root = {}
        self.blocks = 0

    def _walk(self, path, insert):
        node = self.root
        offset = 0
        while offset < len(path):
            key = path[offset]
            if key not in node:
                break
            label, child = node[key]
            n = 0
            while n < len(label) and offset < len(path) and label[n] == path[offset]:
                offset += 1
                n += 1
            if n < len(label):
                if insert:
                    branch = {label[n]: (label[n:], child)}
                    node[key] = (label[:n], branch)
                    node = branch
                break
            node = child
        if insert and offset < len(path):
            node[path[offset]] = (path[offset:], {})
            self.blocks += len(path) - offset
        return offset

    def match(self, path):
        return self._walk(path, False)

    def insert(self, path):
        return self._walk(path, True)


@dataclass
class _Request:
    index: int
    arrival: float
    inputs: int
    outputs: int
    long: bool
    prefix: tuple
    shared: int = 0
    consumed: int = 0
    generated: int = 0
    first: float = 0.0
    end: float = 0.0


@dataclass(frozen=True)
class ServingMetrics:
    output_tok_s: float
    req_s: float
    median_ttft: float
    p90_ttft: float
    p95_e2e: float
    max_long_e2e: float
    slo_attainment_req_s: float
    peak_hbm_gib: float
    elapsed_s: float
    scored_requests: int
    output_tokens: int
    slo_met: int
    prefix_hit_tokens: int
    prefill_tokens: int
    batches: int
    accepted_tokens: int


@dataclass(frozen=True)
class ServingResult:
    spec: ServingWorkloadSpec
    plan: ServingFSIR
    profiles: dict[str, ServingMetrics]
    oom: bool

    @property
    def peak_hbm_gib(self):
        return max(p.peak_hbm_gib for p in self.profiles.values())

    @property
    def values(self):
        return {o.key: getattr(self.profiles[o.profile], o.metric) for o in self.spec.objectives}


# Approximate BF16 model geometry: billions (resident, active), layers, width, KV KiB/token.
_GEOMETRY = {
    "Qwen3-0.6B": (0.6, 0.6, 28, 1024, 112),
    "Qwen3-8B": (8, 8, 36, 4096, 144),
    "Qwen3-14B": (14, 14, 40, 5120, 160),
    "Qwen3-30B-A3B": (30, 3, 48, 2048, 96),
    "LFM2.5-1.2B-Instruct": (1.2, 1.2, 16, 2048, 24),
}


class _Device:
    def __init__(self, spec, plan, profile):
        self.active = []
        self.busy = False
        self.tree = RadixTree()
        self.retained = OrderedDict()
        self.plan = plan
        self.lut = calibration()
        self.params, self.active_b, self.layers, self.width, kv = _GEOMETRY[spec.model]
        self.moe = self.params != self.active_b
        self.conv = spec.model.startswith("LFM")
        self.topology = plan.parallel.topology
        self.shards = 2 if self.topology in ("ep2", "tp2") else 1
        self.skew = plan.parallel.domain_skew[profile.domain] if profile.domain >= 0 else 0.04
        self.kv_bytes = kv * 1024 / (2 if self.topology == "tp2" else 1)
        self.host = {"SGLang": 1.6, "Open Build": 1.9, "vLLM-Ascend": 2.1}[spec.framework]
        self.base = (
            self.params * 2e9 / self.shards / GIB
            + 2.0
            + {"aclgraph": 1.4, "piecewise": 0.7, "eager": 0}[plan.graph.capture]
            + (1.2 if plan.graph.draft_tokens else 0)
        )
        self.peak = self.base

    def publish(self, path):
        if path:
            self.tree.insert(path)
            self.retained[path] = None
            self.retained.move_to_end(path)

    def evict(self):
        # Rebuild the compressed index only on eviction. Pin even partial
        # matches while a request still depends on the matching branch.
        if len(self.retained) <= self.plan.kv.cache_entries:
            return
        pins = {r.prefix[: r.shared // 128] for r in self.active if r.shared}
        for path in list(self.retained):
            if not any(path[: len(pin)] == pin for pin in pins):
                del self.retained[path]
                if len(self.retained) <= self.plan.kv.cache_entries:
                    break
        self.tree = RadixTree()
        for path in self.retained:
            self.tree.insert(path)

    def watermark(self, tokens):
        kv = self.tree.blocks * 128
        conv_bytes = 0
        for r in self.active:
            kv += r.consumed + r.generated - r.shared
            if self.conv and self.plan.kv.conv_state:
                conv_bytes += 3 * self.width * 2 * self.layers
        workspace = tokens * self.width * 12
        self.peak = max(self.peak, self.base + (kv * self.kv_bytes + conv_bytes + workspace) / GIB)

    def duration(self, prefill, decode, contexts, pairs):
        # One launch group per iteration, with draft verification on the target.
        g = self.plan.graph
        ops = self.lut.ops
        verified = decode * (1 + g.draft_tokens)
        tokens = prefill + verified
        host = self.host
        if not prefill or g.capture == "piecewise":
            host *= {"aclgraph": 0.18, "piecewise": 0.38, "eager": 1.0}[g.capture]
        compute = 2 * self.active_b * tokens / (320 * 0.62)
        touched = self.active_b
        if self.moe:
            touched = min(self.params, 3 + 27 * (1 - math.exp(-(tokens - 1) / 23)))
        read = 2 * touched / (1.6 * 0.8)
        gemm = max(compute, read) * ops["mm"] / self.shards
        if self.moe:
            imbalance = self.skew * (0.32 if self.plan.parallel.balance_experts else 1.0)
            gemm *= 1 + imbalance * (1.35 if self.topology == "ep2" else 0.7)
        attn = contexts * self.kv_bytes / 1.6e9 * ops["npu_fusion_attention"]
        attn += (
            4
            * self.layers
            * self.width
            * pairs
            * ops["npu_fusion_attention"]
            / (320e9 * 0.62 * self.shards)
        )
        vector = (ops["npu_rms_norm"] + ops["npu_rotary_mul"]) * self.layers
        vector *= (0.001 + tokens * self.width * 4 / 1.6e9) / self.shards
        if self.plan.kir.qkv_rmsnorm_rope:
            vector *= 0.48
        conv = 0.0
        if self.conv:
            conv = ops["convolution"] * (0.04 + 0.00045 * tokens)
            if not self.plan.kv.conv_state:
                conv += ops["convolution"] * contexts * 0.000025
        comm = 0.0
        if self.shards > 1:
            kind = "all_reduce" if self.topology == "tp2" else "all_gather"
            comm = 2 * self.layers * self.lut.comm_ms(kind, 2, tokens * self.width * 2)
        draft = g.draft_tokens * (0.2 + 0.004 * decode) if decode else 0.0
        return host + gemm + attn + vector + conv + comm + draft


def _request(p, i, now):
    long = p.mode == "waves" and i == 0
    inputs, outputs = p.inputs, p.outputs
    if long or (p.mode == "interleaved" and i % 2):
        inputs, outputs = p.alternate
    # Leave a private suffix. Each symbol denotes a 128-token KV block.
    path = ()
    if p.mode == "shared":
        path = (0,) * 16
    elif p.mode == "tree":
        path = (0,) * 8 + (1 + i % 4,) * 4 + (5 + i % 64,) * 4
    elif p.mode == "independent":
        path = (i,) * 16
    return _Request(i, now, inputs, outputs, long, path)


def _batch(device, rng):
    plan = device.plan
    budget = plan.sched.batch_tokens
    actions = []
    prefill = decode = contexts = accepted = pairs = 0
    # Running decoders retain priority. Each action commits at the completion event.
    for r in device.active:
        if r.generated and budget:
            n = 1
            while (
                n <= plan.graph.draft_tokens
                and n < r.outputs - r.generated
                and rng.random() < plan.graph.acceptance
            ):
                n += 1
            accepted += n - 1
            decode += 1
            contexts += r.inputs + r.generated
            budget -= 1
            actions.append((r, 0, n))
    pending = [r for r in device.active if not r.generated]
    if plan.sched.short_first:
        pending.sort(key=lambda r: r.inputs)
    for r in pending:
        left = r.inputs - r.consumed
        if plan.sched.chunk_tokens:
            n = min(left, plan.sched.chunk_tokens, budget)
        elif left <= budget or not actions:
            n = left
        else:
            break
        if not n:
            break
        pairs += n * (r.consumed + n / 2)
        prefill += n
        budget -= n
        actions.append((r, n, int(n == left)))
    return actions, device.duration(prefill, decode, contexts, pairs), prefill, accepted


def _quantile(values, q):
    pos = q * (len(values) - 1)
    lo = int(pos)
    return values[lo] + (pos - lo) * (values[math.ceil(pos)] - values[lo])


@lru_cache(maxsize=512)
def _simulate_profile(spec, p, plan):
    rng = random.Random(9102)
    devices = [_Device(spec, plan, p) for _ in range(2 if plan.parallel.topology == "dp2" else 1)]
    completed = []
    hits = prefill = batches = accepted = 0
    now = start = 0.0
    for _wave in range(p.waves):
        total = p.requests + p.ramp
        # Heap events are (time, kind, tie-breaker, payload). Dispatch only after
        # draining all arrivals and completions at this timestamp.
        events = []
        submitted = 0
        waiting = []
        live = 0
        origin = now

        def submit(t, events=events):
            nonlocal submitted
            heappush(events, (t, 0, submitted, _request(p, submitted, t)))
            submitted += 1

        if p.mode == "fixed":
            for i in range(total):
                submit(origin + 1000 * i / p.rate)
            start = origin + 1000 * p.ramp / p.rate
        else:
            for _ in range(min(total, p.concurrency)):
                submit(origin)
        while events:
            now = events[0][0]
            while events and events[0][0] == now:
                _, kind, idx, payload = heappop(events)
                if kind == 0:
                    priority = payload.inputs if plan.sched.short_first else 0
                    heappush(waiting, (priority, idx, payload))
                    continue
                dev = devices[idx]
                dev.busy = False
                actions, workspace = payload
                for r, n, out in actions:
                    r.consumed += n
                    if out and not r.generated:
                        r.first = now
                        dev.publish(r.prefix)
                        r.shared = len(r.prefix) * 128
                    r.generated += out
                dev.watermark(workspace)
                for r, _, _ in actions:
                    if r.generated == r.outputs:
                        r.end = now
                        dev.active.remove(r)
                        live -= 1
                        if r.index >= p.ramp:
                            completed.append(r)
                        if submitted < total:
                            submit(now)
                dev.evict()
            ready = [d for d in devices if not d.busy and (plan.sched.continuous or not d.active)]
            while waiting and ready and live < p.concurrency:
                dev = min(ready, key=lambda d: len(d.active))
                if len(dev.active) >= plan.sched.max_sequences:
                    break
                r = heappop(waiting)[2]
                if not plan.kv.radix:
                    r.prefix = ()
                r.shared = r.consumed = dev.tree.match(r.prefix) * 128
                hits += r.consumed
                dev.active.append(r)
                live += 1
            for idx, dev in enumerate(devices):
                if dev.active and not dev.busy:
                    actions, dt, n, a = _batch(dev, rng)
                    prefill += n
                    batches += 1
                    accepted += a
                    heappush(events, (now + dt, 1, idx, (actions, n)))
                    dev.busy = True
    if len(completed) != p.waves * p.requests:
        raise RuntimeError("incomplete request stream")
    elapsed = (now - start) / 1000
    short = [r for r in completed if not r.long]
    ttft = sorted((r.first - r.arrival) / 1000 for r in short)
    e2e = sorted((r.end - r.arrival) / 1000 for r in short)
    longest = max(((r.end - r.arrival) / 1000 for r in completed if r.long), default=0.0)
    met = sum(t <= p.slo_s for t in e2e)
    tokens = sum(r.outputs for r in completed)
    return ServingMetrics(
        tokens / elapsed,
        len(short) / elapsed,
        median(ttft),
        _quantile(ttft, 0.9),
        _quantile(e2e, 0.95),
        longest,
        met / elapsed,
        max(d.peak for d in devices),
        elapsed,
        len(completed),
        tokens,
        met,
        hits,
        prefill,
        batches,
        accepted,
    )


def simulate_serving(task, plan=None, capacity_gib=64.0):
    spec = ServingWorkloadSpec.for_task(task) if isinstance(task, str) else task
    plan = plan or ServingFSIR.baseline(spec.code)
    plan.validate(spec)
    if not math.isfinite(capacity_gib) or capacity_gib <= 0:
        raise ValueError("invalid HBM cap")
    profiles = {p.name: _simulate_profile(spec, p, plan) for p in spec.profiles}
    return ServingResult(
        spec, plan, profiles, any(p.peak_hbm_gib > capacity_gib for p in profiles.values())
    )
