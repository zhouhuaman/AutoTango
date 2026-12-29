"""Immutable Tango-FSIR v1 wire records. Field order follows the architecture."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import re
from dataclasses import MISSING, dataclass, fields, is_dataclass
from functools import lru_cache
from typing import Any, Dict, Literal, Optional, Tuple, Type, TypeVar, Union, get_args, get_origin, get_type_hints

ID = str
Positive = int
Unsigned = int
Ratio = float
Layer = Literal["sched", "parallel", "graph", "comm", "kir"]
LAYERS = get_args(Layer)
T = TypeVar("T")
Scalar = Union[str, int, float, bool, None]
Value = Union[Scalar, Tuple[Scalar, ...]]


@dataclass(frozen=True)
class FSIR:
    schema: Literal['autotango.fsir.v1']
    phase: Literal['train']
    framework: Literal['mindspeed', 'torchtitan_npu']
    revision: ID
    profile: ID
    topology_id: ID
    workload: Workload
    sched: SchedIR
    parallel: ParallelIR
    graph: GraphIR
    comm: CommIR
    kir: Tuple[KIR, ...]
    edges: Tuple[Edge, ...]
    options: Options


@dataclass(frozen=True)
class Workload:
    model: ID
    layers: Positive
    hidden: Positive
    heads: Positive
    experts: Unsigned
    top_k: Unsigned
    seq_len: Positive
    step_tokens: Positive
    useful_flops: Positive
    kv_heads: Unsigned = 0
    qk_norm: bool = False
    mla_latent_dim: Unsigned = 0
    rope_scaling: ID = "none"
    mtp_layers: Unsigned = 0
    hybrid_conv_layers: Unsigned = 0
    tied_embeddings: bool = False
    varlen_layout: Literal['bsh', 'thd', 'tnd'] = "bsh"
    per_doc_alignment: Positive = 1


@dataclass(frozen=True)
class SchedIR:
    schedule: Literal['serial', '1f1b', 'interleaved', 'dualpipev']
    micro_tokens: Positive
    accum: Positive
    recompute: Literal['none', 'selective', 'full']
    optimizer: Literal['adam', 'adamw', 'muon']
    dtype: Literal['bf16', 'fp16', 'fp32', 'fp8']
    pipeline_stages: Tuple[Tuple[Unsigned, ...], ...]
    recompute_policy: Literal['uniform', 'block', 'dsv4_mhc'] = "uniform"
    swap_attention: bool = False
    async_save_on_cpu: bool = False
    quant_states: Literal['none', 'mxfp8'] = "none"
    chunk_loss_size: Unsigned = 0
    zerobubble: Literal['none', 'zb_h1', 'zb_h2', 'zb_v'] = "none"


@dataclass(frozen=True)
class ParallelIR:
    world_size: Positive
    dp_shard: Positive
    dp_replicate: Positive
    tp: Positive
    pp: Positive
    cp: Positive
    ep: Positive
    etp: Positive
    fsdp: Literal['none', 'fsdp2', 'hsdp', 'custom', 'simple']
    mesh: Literal['dense', 'ms_cp_ep', 'tt_expert', 'explicit']
    rank_order: Tuple[Unsigned, ...]
    groups: Tuple[Group, ...]
    cp_algo: Literal['ring', 'double_ring', 'ulysses', 'unaligned_ulysses', 'hybrid', 'kvallgather'] = "ring"
    cp_window_size: Unsigned = 0
    automated_pipeline: bool = False
    dynamic_expert_placement: bool = False


@dataclass(frozen=True)
class Group:
    id: ID
    axis: Literal['dp', 'dp_shard', 'dp_replicate', 'tp', 'pp', 'cp', 'ep', 'etp', 'expert_dp', 'world', 'p2p']
    ranks: Tuple[Unsigned, ...]


@dataclass(frozen=True)
class GraphIR:
    mode: Literal['eager', 'compile', 'graph_trainer']
    backend: Literal['none', 'torchair', 'inductor', 'npugraph_ex']
    passes: Tuple[ID, ...]
    ep_overlap: Literal['off', 'fixed', 'auto']
    cp_overlap: bool
    nodes: Tuple[Node, ...]


@dataclass(frozen=True)
class Node:
    id: ID
    phase: Literal['forward', 'backward', 'recompute', 'update']
    stage: Unsigned
    stream: ID
    ref: ID
    repeat: Literal['micro', 'step']
    deps: Tuple[ID, ...]


@dataclass(frozen=True)
class CommIR:
    dispatcher: Literal['none', 'alltoall', 'alltoall_seq', 'allgather', 'deepep', 'moonep', 'hmc']
    ops: Tuple[Op, ...]
    disable_gloo_group: bool = False
    hccl_slice_size_mb: Unsigned = 0
    aiqos_schedule: ID = "none"
    async_log_allreduce: bool = False
    overlap_grad_reduce: bool = False
    overlap_param_gather: bool = False
    eager_grad_bucket_alloc: bool = False


@dataclass(frozen=True)
class Op:
    id: ID
    group: ID
    kind: Literal['allreduce', 'allgather', 'reduce_scatter', 'alltoall', 'alltoallv', 'p2p']
    dtype: Literal['bf16', 'fp16', 'fp32', 'fp8', 'int32']
    reduce: Literal['sum', 'max', 'none']
    bytes: Unsigned
    matrix: Tuple[Tuple[Unsigned, ...], ...]
    algorithm: Literal['ring', 'hd', 'mesh', 'hierarchical', 'direct']
    engine: Literal['AI_CPU', 'AIV', 'CCU_SCHED', 'CCU_MS']
    netlayers: Tuple[Unsigned, ...]
    chunks: Positive


@dataclass(frozen=True)
class KIR:
    id: ID
    op: ID
    atoms: Tuple[ID, ...]
    asir: Optional[ID]
    flops: Unsigned
    hbm_bytes: Unsigned
    workspace_bytes: Unsigned
    internal_comm: Tuple[ID, ...]


@dataclass(frozen=True)
class Edge:
    src: ID
    dst: ID
    kind: Literal['requires', 'excludes', 'binds', 'shares', 'invalidates', 'fuses']
    rule: ID


@dataclass(frozen=True)
class Profile:
    id: ID
    arch: ID
    hardware_id: ID
    stack_rev: ID
    model_digest: ID
    data_bucket: ID
    optimizer_digest: ID
    precision_policy: ID
    atol: float
    rtol: float
    capabilities: Tuple[ID, ...]
    rules: Tuple[ID, ...]
    shapes: Tuple[Shape, ...]
    aic: Positive
    aiv: Positive
    reserve_bytes: Unsigned
    launch_ns: Unsigned
    resources: Tuple[Resource, ...]


@dataclass(frozen=True)
class Shape:
    layer: Unsigned
    params_bytes: Unsigned
    grads_bytes: Unsigned
    optimizer_bytes: Unsigned
    activation_bytes: Unsigned
    saved_bytes: Unsigned
    local_tokens: Positive
    route_capacity: Unsigned


@dataclass(frozen=True)
class Resource:
    op: ID
    aic: Unsigned
    aiv: Unsigned
    efficiency: Ratio
    launch_ns: Unsigned
    buffer_bytes: Unsigned


@dataclass(frozen=True)
class Topology:
    schema: Literal['autotango.topology.v1']
    topology_id: ID
    arch: ID
    world_size: Positive
    hbm_bytes: Positive
    peak_flops_s: Positive
    hbm_bytes_s: Positive
    planes: Tuple[Plane, ...]


@dataclass(frozen=True)
class Plane:
    netlayer: Unsigned
    kind: Literal['nd_fullmesh', 'clos']
    dims: Tuple[Positive, ...]
    group_size: Positive
    alpha_ns: Unsigned
    bytes_s: Positive
    sharing: Literal['directed_link', 'leaf_uplink']
    disabled_pairs: Tuple[Tuple[Unsigned, ...], ...]


@dataclass(frozen=True)
class Metrics:
    mfu: Ratio
    step_ns: Positive
    peak_hbm_bytes: Unsigned
    bubble_ratio: Ratio
    comm_exposed_ratio: Ratio


@dataclass(frozen=True)
class Event:
    event_id: ID
    node_id: ID
    rank: Unsigned
    stream: ID
    start_ns: Unsigned
    end_ns: Positive
    predecessors: Tuple[ID, ...]
    kind: Literal['compute', 'comm', 'bubble', 'other']
    group_id: Optional[ID]
    netlayer: Optional[Unsigned]
    bytes: Unsigned
    hbm_bytes: Unsigned


@dataclass(frozen=True)
class Issue:
    code: ID
    layer: Layer
    rule: ID
    refs: Tuple[ID, ...]
    ranks: Tuple[Unsigned, ...]
    lesson_id: Optional[ID]


@dataclass(frozen=True)
class Result:
    schema: Literal['autotango.result.v1']
    run_id: ID
    trial_id: ID
    genome_id: ID
    fsir_id: ID
    context_id: ID
    level: Literal['V0', 'V1', 'V2', 'V3']
    backend: Literal['static', 'python', 'python_hccl_vm', 'npu']
    verdict: Literal['pass', 'reject', 'unsupported', 'inconclusive']
    metrics: Optional[Metrics]
    issues: Tuple[Issue, ...]
    trace_id: Optional[ID]
    receipt_id: Optional[ID]
    calibration_id: Optional[ID]
    vm: VM


@dataclass(frozen=True)
class VM:
    runner: Literal['skip', 'pass', 'fail', 'unavailable']
    checker: Literal['skip', 'pass', 'fail', 'unsupported']
    self_check: Literal['skip', 'pass', 'fail']
    coverage: Tuple[ID, ...]
    profile_id: Optional[ID]


@dataclass(frozen=True)
class Receipt:
    receipt_id: ID
    fsir_id: ID
    context_id: ID
    level: Literal['V2', 'V3']
    baseline_id: Optional[ID]
    family_id: ID
    stack_rev: ID
    topology_digest: ID
    independent: bool
    numeric_ok: bool
    effective_patch_id: ID
    active_hooks: Tuple[ID, ...]
    samples: Tuple[Metrics, ...]
    evidence_digest: ID


@dataclass(frozen=True)
class Atom:
    atom_id: ID
    layer: Layer
    applies: Tuple[ID, ...]
    triggers: Tuple[ID, ...]
    edits: Tuple[Edit, ...]
    guards: Tuple[ID, ...]
    negatives: Tuple[ID, ...]
    links: Tuple[Edge, ...]
    sources: Tuple[SourceRef, ...]
    kir_ids: Tuple[ID, ...]


@dataclass(frozen=True)
class Posterior:
    atom_id: ID
    scope_id: ID
    level: Literal['V0', 'V1', 'V2', 'V3']
    trials: Unsigned
    wins: Unsigned
    maturity: ID
    receipt_ids: Tuple[ID, ...]


@dataclass(frozen=True)
class Query:
    framework: ID
    profile: ID
    layer: Optional[Layer]
    terms: Tuple[ID, ...]
    signals: Tuple[ID, ...]
    dead_ends: Tuple[ID, ...]
    top_k: Positive


@dataclass(frozen=True)
class Hit:
    atom_id: ID
    layer: Layer
    score: float
    bm25f: float
    hw_cosine: float
    ucb: float
    coupling: float
    penalty: Ratio
    maturity: ID
    lesson_ids: Tuple[ID, ...]
    sources: Tuple[SourceRef, ...]


@dataclass(frozen=True)
class Retrieval:
    query: Query
    hits: Tuple[Hit, ...]
    guard_ids: Tuple[ID, ...]
    latency_ns: Unsigned
    diversity: Ratio


@dataclass(frozen=True)
class Lesson:
    lesson_id: ID
    status: Literal['draft', 'validated', 'archived']
    pitfall: str
    root_cause: str
    trigger_condition: str
    fix: str
    guard: ID
    source: SourceRef
    atom_ids: Tuple[ID, ...]
    evidence_ids: Tuple[ID, ...]


@dataclass(frozen=True)
class Snapshot:
    schema: Literal['autotango.studio.training.v1']
    state: Literal['empty', 'ready', 'stale']
    snapshot_id: Optional[ID]
    run_id: Optional[ID]
    trial_id: Optional[ID]
    fsir: Optional[FSIR]
    result: Optional[Result]
    retrieval: Optional[Retrieval]
    topology: Optional[Topology]
    timeline: Tuple[Event, ...]
    frontier: Tuple[Point, ...]
    credits: Tuple[Credit, ...]
    patches: Tuple[Patch, ...]
    agents: Tuple[Agent, ...]
    memory: MemorySummary
    issues: Tuple[Issue, ...]
    ascend_infra_bench: Optional[Dict[str, Any]] = None
    gpu_ecosystem: Optional[Dict[str, int]] = None
    v15_virtual_runtime: Optional[Dict[str, Any]] = None
    upstream_rsi: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class Point:
    trial_id: ID
    fsir_id: ID
    level: ID
    generation: Unsigned
    cell: Tuple[ID, ...]
    metrics: Metrics


@dataclass(frozen=True)
class Credit:
    layer: Layer
    operator: ID
    level: ID
    trials: Unsigned
    wins: Unsigned
    rejects: Unsigned
    reward_sum: float
    method: Literal['ablation', 'equal', 'single']


@dataclass(frozen=True)
class Agent:
    role: ID
    model: ID
    state: Literal['queued', 'running', 'done', 'failed', 'unknown']
    task_id: ID
    artifact_id: Optional[ID]


@dataclass(frozen=True)
class MemorySummary:
    episodes: Unsigned
    lessons: Unsigned
    virtual_drafts: Unsigned
    maturity: Dict[str, int]
    calibration_id: Optional[ID]
    holdout_mape: Optional[float]


@dataclass(frozen=True)
class Page:
    schema: Literal['autotango.page.v1']
    snapshot_id: ID
    items: Tuple[Any, ...]
    next_cursor: Optional[ID]


@dataclass(frozen=True)
class Error:
    schema: Literal['autotango.error.v1']
    code: ID
    request_id: ID


@dataclass(frozen=True)
class Chunk:
    stage: Unsigned
    layers: Tuple[Unsigned, ...]


@dataclass(frozen=True)
class Options:
    chunks: Tuple[Chunk, ...] = ()
    quant_recipe: Optional[ID] = None
    dispatch_quant: bool = False
    routing_bucket: Optional[ID] = None
    expert_shard: Optional[Positive] = None
    expert_replicate: Optional[Positive] = None
    ulysses: Positive = 1
    sequence_parallel: bool = False
    grouped_gemm: bool = False
    moe_overlap: bool = False
    moe_mc2: bool = False
    tp_mc2: bool = False
    tp_extend_ep: bool = False
    async_permute: bool = False
    hccl_adaptive: bool = False
    dw_detach: bool = False
    disable_expert_replication: bool = False
    alloc_on_compute: bool = False
    virtual_optimizer: bool = False
    anticipatory: bool = False
    precompiled: bool = False
    enable_passes: bool = False
    max_rollbacks: Unsigned = 0
    grad_accum_fusion: bool = False
    npu_vocab_ce: bool = False
    npu_deterministic: bool = False
    sdc_mode: Literal['none', 'detect', 'replay'] = "none"
    torchft_preemption: bool = False
    torchft_last_words: bool = False
    cpu_affinity: bool = False
    sync_gc_interval: Unsigned = 0
    auto_parallel_search: bool = False


@dataclass(frozen=True)
class TrainingGenome:
    genome_id: ID
    fsir_id: ID
    parent_ids: Tuple[ID, ...]
    operator: ID
    touched: Tuple[Layer, ...]
    seed: Unsigned
    generation: Unsigned


@dataclass(frozen=True)
class SourceRef:
    repo: ID
    revision: ID
    path: str
    symbol: str
    line: Positive


@dataclass(frozen=True)
class Patch:
    patch_id: ID
    fsir_id: ID
    framework: ID
    revision: ID
    status: Literal['ready', 'partial', 'blocked']
    argv: Tuple[str, ...]
    env: Tuple[Pair, ...]
    recipe: Tuple[Edit, ...]
    hooks: Tuple[ID, ...]
    tuner_id: Optional[ID]
    unsupported: Tuple[ID, ...]
    restart: bool


@dataclass(frozen=True)
class Pair:
    name: ID
    value: str


@dataclass(frozen=True)
class Edit:
    field: ID
    before: Value
    after: Value


@dataclass(frozen=True)
class Episode:
    trial_id: ID
    run_id: ID
    genome: TrainingGenome
    result: Result
    baseline_id: Optional[ID]
    atom_ids: Tuple[ID, ...]
    lesson_ids: Tuple[ID, ...]
    reward: float


def identifier(value: str) -> str:
    if (not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", value)
            or value in (".", "..")):
        raise ValueError("invalid identifier")
    return value


def loads(data):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite")
        return number
    return json.loads(data, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def encode(record):
    if is_dataclass(record):
        return {f.name: encode(getattr(record, f.name)) for f in fields(record)
                if type(record) not in (Workload, SchedIR, ParallelIR, CommIR, Options, Snapshot)
                or getattr(record, f.name) != f.default}
    if isinstance(record, (list, tuple)):
        return [encode(x) for x in record]
    if isinstance(record, dict):
        return {key: encode(v) for key, v in record.items()}
    return record


def canonical(value):
    return json.dumps(encode(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def fsir_id(fsir: FSIR) -> str:
    return digest(fsir)


@lru_cache(None)
def _spec(cls):
    hints = get_type_hints(cls)
    return {f.name: (hints[f.name], str(f.type)) for f in fields(cls)}


def _convert(t, value, label):
    origin = get_origin(t)
    args = get_args(t)
    if origin is Union:
        if value is None and type(None) in args:
            return None
        for branch in args:
            try:
                return _convert(branch, value, label)
            except ValueError:
                continue
        raise ValueError("invalid union value")
    if origin is Literal:
        if value not in args:
            raise ValueError("unknown enum")
    elif origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError("expected array")
        return tuple(_convert(args[0], v, label) for v in value)
    elif origin in (dict, Mapping):
        if not isinstance(value, dict):
            raise ValueError("expected object")
        return {_convert(args[0], k, ""): _convert(args[1], v, "") for k, v in value.items()}
    elif is_dataclass(t):
        return decode(t, value)
    elif t is float:
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("expected finite number")
        if "Ratio" in label and not 0 <= value <= 1:
            raise ValueError("invalid ratio")
    elif t is not Any and type(value) is not t:
        raise ValueError("wrong scalar type")
    elif t is int and (("Positive" in label and value <= 0) or ("Unsigned" in label and value < 0)):
        raise ValueError("integer out of range")
    elif t is str and "ID" in label:
        identifier(value)
    return value


def decode(cls: Type[T], raw: dict) -> T:
    if cls in (dict, list):
        if not isinstance(raw, cls):
            raise ValueError("wrong container")
        return raw
    if not isinstance(raw, dict):
        raise ValueError("expected record")
    spec = _spec(cls)
    if raw.keys() - spec.keys() or (raw.keys() != spec.keys() and any(
            f.default is MISSING and f.name not in raw for f in fields(cls))):
        raise ValueError("invalid fields in " + cls.__name__)
    obj = cls(**{k: _convert(spec[k][0], v, spec[k][1]) for k, v in raw.items()})
    if cls is Event and obj.end_ns <= obj.start_ns:
        raise ValueError("empty event")
    if cls is Resource and not obj.efficiency:
        raise ValueError("invalid efficiency")
    if cls is SourceRef and (obj.path.startswith("/") or "\\" in obj.path or ".." in obj.path.split("/")):
        raise ValueError("invalid source path")
    if cls is Result:
        allowed = {"V0": ("static",), "V1": ("python", "python_hccl_vm"),
                   "V2": ("npu",), "V3": ("npu",)}
        if (obj.backend not in allowed[obj.level]
                or (obj.metrics is not None) != (obj.level != "V0" and obj.verdict == "pass")
                or obj.level in ("V0", "V1") and obj.receipt_id is not None
                or obj.level in ("V2", "V3") and obj.verdict == "pass" and not obj.receipt_id):
            raise ValueError("inconsistent evidence")
    return obj
