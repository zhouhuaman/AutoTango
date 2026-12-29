"""Immutable serving plans and benchmark work, kept separate from the search space."""

import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache

from autotango import ASSETS_DIR


@lru_cache(None)
def _catalog():
    path = ASSETS_DIR / "training/seeds/ascendinfrabench_24.json"
    return {t["code"]: t for t in json.loads(path.read_text(encoding="utf8"))["task_catalog"]}


def task_metadata(code):
    return dict(_catalog()[code])


@dataclass(frozen=True)
class RequestSchedIR:
    continuous: bool = True
    chunk_tokens: int = 0  # zero keeps prompts atomic
    short_first: bool = False
    batch_tokens: int = 8192
    max_sequences: int = 64
    batch_invariant: bool = False
    cpu_binding: bool = False
    multi_lora: bool = False

    def __post_init__(self):
        if min(self.batch_tokens, self.max_sequences) < 1 or self.chunk_tokens < 0:
            raise ValueError("invalid scheduler budget")
        if not all(
            isinstance(x, bool)
            for x in (
                self.continuous,
                self.short_first,
                self.batch_invariant,
                self.cpu_binding,
                self.multi_lora,
            )
        ):
            raise ValueError("invalid scheduler flag")


@dataclass(frozen=True)
class BatchGraphIR:
    capture: str = "eager"
    draft_tokens: int = 0
    acceptance: float = 0.7
    npugraph_ex: bool = False
    block_verify_size: int = 0
    jit_warmup: bool = False

    def __post_init__(self):
        if self.capture not in ("eager", "aclgraph", "piecewise"):
            raise ValueError("unknown capture mode")
        if not 0 <= self.acceptance <= 1 or not 0 <= self.draft_tokens <= 8:
            raise ValueError("invalid draft")
        if self.block_verify_size != 0 and not 4 <= self.block_verify_size <= 16:
            raise ValueError("invalid block verify size")
        if not all(isinstance(x, bool) for x in (self.npugraph_ex, self.jit_warmup)):
            raise ValueError("invalid graph flag")


@dataclass(frozen=True)
class KVCacheIR:
    radix: bool = False
    conv_state: bool = False
    cache_entries: int = 64
    slot_partitioned_radix: bool = False
    kv_tier: str = "hbm"
    kv_quant: str = "none"
    non_contiguous_kv: bool = False

    def __post_init__(self):
        if self.cache_entries < 1:
            raise ValueError("invalid radix capacity")
        if self.kv_tier not in (
            "hbm",
            "cpu_offload",
            "hicache",
            "lmcache",
            "ascend_store",
            "hisparse",
            "kvpp",
        ):
            raise ValueError("unknown kv tier")
        if self.kv_quant not in ("none", "int8_dsa"):
            raise ValueError("unknown kv quant")
        if not all(
            isinstance(x, bool)
            for x in (self.radix, self.conv_state, self.slot_partitioned_radix, self.non_contiguous_kv)
        ):
            raise ValueError("invalid kv flag")


@dataclass(frozen=True)
class ParallelMoEIR:
    topology: str = "single"
    balance_experts: bool = False
    domain_skew: tuple[float, ...] = (0.06, 0.22, 0.43, 0.68)
    disagg_mode: str = "colocated"
    moe_dual_path_threshold: int = 0
    fine_grained_tp: bool = False
    cp_mode: str = "none"
    pp_stages: int = 1
    expert_offload: bool = False

    def __post_init__(self):
        if self.topology not in ("single", "dp2", "tp2", "ep2"):
            raise ValueError("unknown parallelism")
        if len(self.domain_skew) != 4 or not all(0 <= x <= 1 for x in self.domain_skew):
            raise ValueError("expected four domain skews")
        if self.disagg_mode not in (
            "colocated",
            "pd_mooncake",
            "pd_mooncake_v2_push",
            "pd_memfabric",
            "epd",
        ):
            raise ValueError("unknown disaggregation mode")
        if self.moe_dual_path_threshold < 0:
            raise ValueError("invalid moe dual-path threshold")
        if self.cp_mode not in ("none", "pcp_zigzag", "dcp_mla"):
            raise ValueError("unknown context parallel mode")
        if self.pp_stages < 1:
            raise ValueError("invalid pipeline stages")
        if not all(
            isinstance(x, bool)
            for x in (self.balance_experts, self.fine_grained_tp, self.expert_offload)
        ):
            raise ValueError("invalid parallel flag")


@dataclass(frozen=True)
class ServingKirIR:
    qkv_rmsnorm_rope: bool = False
    quant_mode: str = "bf16"
    msprobe_diag: bool = False

    def __post_init__(self):
        if self.quant_mode not in ("bf16", "w8a8", "w4a8", "w8a16"):
            raise ValueError("unknown quant mode")
        if not all(isinstance(x, bool) for x in (self.qkv_rmsnorm_rope, self.msprobe_diag)):
            raise ValueError("invalid kir flag")


@dataclass(frozen=True)
class ServingFSIR:
    sched: RequestSchedIR = RequestSchedIR()
    graph: BatchGraphIR = BatchGraphIR()
    kv: KVCacheIR = KVCacheIR()
    parallel: ParallelMoEIR = ParallelMoEIR()
    kir: ServingKirIR = ServingKirIR()

    @classmethod
    def baseline(cls, code):
        return cls(parallel=ParallelMoEIR("tp2" if task_metadata(code)["npus"] == 2 else "single"))

    def validate(self, spec):
        topology = self.parallel.topology
        if (topology != "single" or self.parallel.pp_stages > 1) and spec.npus < 2:
            raise ValueError("device cap")
        if topology == "ep2" and spec.code != "S11":
            raise ValueError("expert parallel requires MoE")


@dataclass(frozen=True)
class Profile:
    name: str
    concurrency: int
    inputs: int
    outputs: int
    requests: int  # scored requests per wave
    weight: float
    mode: str = "saturation"
    metric: str = "output_tok_s"
    rate: float = 0.0
    ramp: int = 0
    slo_s: float = 0.0
    waves: int = 1
    domain: int = -1
    alternate: tuple[int, int] = ()  # long request in a wave or odd interleaved item

    def __post_init__(self):
        if self.mode not in (
            "saturation",
            "offline",
            "fixed",
            "waves",
            "shared",
            "tree",
            "independent",
            "interleaved",
        ):
            raise ValueError("invalid request stream")
        if self.mode in ("shared", "tree", "independent") and self.inputs <= 2048:
            raise ValueError("prefix needs a private suffix")
        if self.mode in ("waves", "interleaved") and (
            len(self.alternate) != 2 or min(self.alternate) < 1
        ):
            raise ValueError("missing mixed lengths")
        if self.mode == "waves" and self.requests < 2:
            raise ValueError("mixed wave needs short requests")
        if min(self.concurrency, self.inputs, self.outputs, self.requests, self.waves) < 1:
            raise ValueError("empty profile")
        if self.mode == "fixed" and not self.rate > 0:
            raise ValueError("fixed arrivals need a rate")
        if self.ramp < 0 or not all(
            math.isfinite(x) and x >= 0 for x in (self.weight, self.rate, self.slo_s)
        ):
            raise ValueError("invalid profile")


@dataclass(frozen=True)
class Objective:
    profile: str
    metric: str
    weight: float
    floor: bool

    @property
    def key(self):
        return self.profile + "." + self.metric

    @property
    def minimize(self):
        return self.metric in ("median_ttft", "p90_ttft", "p95_e2e", "max_long_e2e")


@dataclass(frozen=True)
class ServingWorkloadSpec:
    code: str
    framework: str
    model: str
    scope: str
    npus: int
    profiles: tuple[Profile, ...]

    def __post_init__(self):
        canonical = _profiles(self.code)
        # Replay may refine unknown trace parameters but cannot change scoring,
        # device limits, model identity or remove a control from the suite.
        t = task_metadata(self.code)
        if any(getattr(self, k) != t[k] for k in ("npus", "framework", "model", "scope")):
            raise ValueError("locked task metadata")

        def identity(p):
            return p.name, p.mode, p.metric, p.weight, p.domain

        if tuple(map(identity, self.profiles)) != tuple(map(identity, canonical)):
            raise ValueError("locked objective manifest")

    @property
    def objectives(self):
        items = []
        for p in self.profiles:
            floor = self.code in ("S01", "S02", "S03", "S09") or p.weight == 0
            items.append(Objective(p.name, p.metric, p.weight, floor))
            if p.mode == "waves":
                items.extend(
                    Objective(p.name, m, 0, True) for m in ("req_s", "p95_e2e", "max_long_e2e")
                )
        return tuple(items)

    @classmethod
    def for_task(cls, code):
        t = task_metadata(code)
        profiles = _profiles(code)
        return cls(code, t["framework"], t["model"], t["scope"], t["npus"], profiles)


def _saturation(small=False, weight=1.0):
    counts = (64, 128, 128) if small else (448, 640, 512)
    concurrency = (8, 32, 32) if small else (32, 64, 64)
    return tuple(
        Profile(n, c, i, o, r, weight / 3)
        for (n, i, o), c, r in zip(
            (("prefill", 2048, 64), ("balanced", 512, 256), ("decode", 128, 512)),
            concurrency,
            counts,
        )
    )


def _profiles(code):
    # Reproducible proxies for fields absent from the seed are documented in the architecture.
    if code == "S01":
        return tuple(
            Profile(f"i{i}", 160, i, o, 160, 0.5, "offline") for i, o in ((384, 256), (768, 128))
        )
    if code == "S02":
        return _saturation(True)
    if code == "S03":
        return tuple(
            Profile(n, 8, i, 32, 64, 0.5, "fixed", "median_ttft", r)
            for n, i, r in (("short", 256, 5), ("long", 1024, 3))
        )
    if code == "S04":
        return (
            Profile("slo", 64, 512, 128, 1200, 1, "fixed", "slo_attainment_req_s", 10, 300, 3.2),
        )
    if code == "S05":
        return (
            Profile(
                "mixed", 8, 512, 128, 65, 1, "waves", "p90_ttft", waves=8, alternate=(16384, 64)
            ),
        )
    if code == "S06":
        return tuple(
            Profile(n, 32, 2304, 16, 1024, w, n)
            for n, w in (("shared", 0.5), ("tree", 0.5), ("independent", 0))
        )
    if code in ("S07", "S08"):
        return _saturation()
    if code == "S09":
        return tuple(
            replace(p, name=k + "/" + p.name, weight=p.weight / 6)
            for k in ("S01", "S02", "S03", "S04", "S05", "S06")
            for p in _profiles(k)
        )
    if code == "S10":
        return (
            Profile("mixed", 32, 2048, 64, 256, 0.5, "interleaved", "req_s", alternate=(128, 512)),
            Profile("balanced", 32, 512, 256, 256, 0.5, metric="req_s"),
        )
    if code == "S11":
        return (Profile("steady", 64, 128, 512, 384, 0.5),) + tuple(
            Profile(f"domain{d}", 32, 2048, 64, 192, 0.125, domain=d) for d in range(4)
        )
    if code == "S12":
        return (
            Profile("prefill", 16, 2048, 64, 96, 0.5),
            Profile("decode", 32, 128, 512, 192, 0.5),
        )
    if code == "S13":
        return (
            (
                Profile("single_prefill", 1, 2048, 32, 1, 0.25),
                Profile("single_decode", 1, 128, 512, 1, 0.25),
            )
            + _saturation(weight=0.25)
            + (Profile("slo", 64, 512, 128, 128, 0.25, "fixed", "slo_attainment_req_s", 2, 0, 3.2),)
        )
    raise ValueError("not a serving task")
