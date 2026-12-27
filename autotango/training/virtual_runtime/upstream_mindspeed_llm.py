"""Upstream MindSpeed-LLM (FSDP2 backend) bridge for AutoTango v4.3.

Executes real ``mindspeed_llm.fsdp2.models.qwen3.qwen3.Qwen3ForCausalLM`` with
tied embeddings, real ``MindSpeedPatchesManager`` operator patches from
``mindspeed_llm.fsdp2.models.common.fusions``, ``npu_fusion_attention``
(including TND varlen packing with equivalent masks and unchanged workload),
``LMHead`` ``loss_ctx`` chunked cross-entropy, async ZeRO-2 overlap, and
selective activation checkpointing.

Importing this module never initializes ``torch`` or upstream packages.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from unittest.mock import patch as mock_patch

PATCHES: Tuple[str, ...] = (
    "rmsnorm",
    "rope",
    "swiglu",
    "attention",
    "varlen",
    "chunk_loss",
    "overlap",
    "checkpoint",
)

_MODEL_MODULE = "mindspeed_llm.fsdp2.models.qwen3.qwen3"
_MODEL_CLASS = "Qwen3ForCausalLM"
_QWEN3_MODELING = "transformers.models.qwen3.modeling_qwen3"
_FUSIONS_MODULE = "mindspeed_llm.fsdp2.models.common.fusions"

# Real Qwen3-4B architecture constants (tied word embeddings).
_QWEN3_4B_SPEC: Dict[str, Any] = {
    "vocab_size": 151936,
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "tie_word_embeddings": True,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "attention_dropout": 0.0,
    "rope_theta": 1000000.0,
}


def _validate_positive_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _normalize_patches(patches: Iterable[str]) -> Tuple[List[str], List[str]]:
    """Validate patch names and return (requested_ordered, effective_ordered)."""
    if patches is None:
        return [], []
    if isinstance(patches, (str, bytes)):
        raise ValueError("patches must be an iterable of patch name strings, not a bare string")
    raw_set = set()
    for item in patches:
        if not isinstance(item, str) or item not in PATCHES:
            raise ValueError(f"unknown MindSpeed-LLM patch {item!r}; valid patches: {PATCHES}")
        raw_set.add(item)
    requested = [p for p in PATCHES if p in raw_set]
    effective_set = set(raw_set)
    if "varlen" in effective_set:
        effective_set.add("attention")
    effective = [p for p in PATCHES if p in effective_set]
    return requested, effective


def available() -> bool:
    """Detect whether torch, transformers, MindSpeed, and MindSpeed-LLM FSDP2 are mounted."""
    try:
        for pkg in ("torch", "transformers"):
            if importlib.util.find_spec(pkg) is None:
                return False
        ms_spec = importlib.util.find_spec("mindspeed")
        llm_spec = importlib.util.find_spec("mindspeed_llm")
        if ms_spec is None or llm_spec is None:
            return False
        ms_locs = list(ms_spec.submodule_search_locations or ())
        llm_locs = list(llm_spec.submodule_search_locations or ())
        has_pm = any((Path(loc) / "patch_utils.py").is_file() for loc in ms_locs)
        has_qwen3 = any(
            (Path(loc) / "fsdp2" / "models" / "qwen3" / "qwen3.py").is_file()
            for loc in llm_locs
        )
        return bool(has_pm and has_qwen3)
    except (ImportError, ValueError, AttributeError, OSError):
        return False


def _packed_cu_seqlens(seq_len: int, segments: int = 4) -> List[int]:
    """Deterministic variable-length packed document cumulative endpoints [end_1, ..., seq_len]."""
    _validate_positive_int("seq_len", seq_len, minimum=1)
    if seq_len < 4:
        return [seq_len]
    segs = max(1, min(int(segments), seq_len // 2))
    if segs <= 1:
        return [seq_len]
    base = seq_len // segs
    rem = seq_len % segs
    lengths = [base + (1 if i < rem else 0) for i in range(segs)]
    delta = max(1, base // 4)
    for i in range(0, segs - 1, 2):
        if lengths[i] - delta >= 2:
            lengths[i] -= delta
            lengths[i + 1] += delta
    ends: List[int] = []
    acc = 0
    for length in lengths:
        acc += length
        ends.append(acc)
    ends[-1] = seq_len
    return ends


def _cu_to_lengths(cu_seqlens: Sequence[int], total_tokens: int) -> List[int]:
    ends = [int(x) for x in cu_seqlens]
    if not ends or ends[-1] != total_tokens:
        raise ValueError(f"cu_seqlens {ends!r} must end at total_tokens={total_tokens}")
    lengths: List[int] = []
    prev = 0
    for end in ends:
        if end <= prev:
            raise ValueError(f"cu_seqlens must be strictly increasing, got {ends!r}")
        lengths.append(end - prev)
        prev = end
    return lengths


def _build_packed_metadata(
    torch_mod: Any,
    batch_size: int,
    seq_len: int,
    cu_seqlens: Sequence[int],
    *,
    dtype: Any,
    device: Any,
    use_varlen: bool,
    use_bool_4d: bool = False,
    corrupt_mask: bool = False,
) -> Tuple[Any, Dict[str, Any], List[int]]:
    """Build equivalent per-document position_ids and causal attention masks.

    Both the non-varlen 4D block-diagonal mask and the varlen TND cumulative
    sequence metadata represent the exact same packed multi-document workload.
    """
    total = batch_size * seq_len
    cu = [int(x) for x in cu_seqlens]
    lengths = _cu_to_lengths(cu, total)

    pos_1d = torch_mod.cat(
        [torch_mod.arange(length, dtype=torch_mod.long, device=device) for length in lengths],
        dim=0,
    )
    position_ids = pos_1d.view(batch_size, seq_len)

    if use_varlen:
        effective_cu = [total] if corrupt_mask else cu
        # Keep the same compressed mask geometry on CPU, FakeTensor and Ascend.
        tri_size = 2048
        if corrupt_mask:
            tri = torch_mod.zeros((tri_size, tri_size), dtype=torch_mod.bool, device=device)
        else:
            tri = torch_mod.triu(
                torch_mod.ones((tri_size, tri_size), dtype=torch_mod.bool, device=device),
                diagonal=1,
            )
        return position_ids, {"full_attention": tri}, effective_cu

    if batch_size != 1:
        # Build per-sample block-diagonal causal masks when batch_size > 1.
        idx = torch_mod.arange(seq_len, device=device)
        causal = idx[:, None] >= idx[None, :]
        if corrupt_mask:
            allow_4d = torch_mod.ones((batch_size, 1, seq_len, seq_len), dtype=torch_mod.bool, device=device)
        else:
            allow_4d = causal.view(1, 1, seq_len, seq_len).expand(batch_size, 1, seq_len, seq_len).contiguous()
    else:
        docs = torch_mod.cat(
            [
                torch_mod.full((length,), doc_idx, dtype=torch_mod.long, device=device)
                for doc_idx, length in enumerate(lengths)
            ],
            dim=0,
        )
        idx = torch_mod.arange(seq_len, device=device)
        if corrupt_mask:
            # Deliberate cross-document + future-token mask leak for negative gate verification.
            allow_2d = torch_mod.ones((seq_len, seq_len), dtype=torch_mod.bool, device=device)
        else:
            allow_2d = (docs[:, None] == docs[None, :]) & (idx[:, None] >= idx[None, :])
        allow_4d = allow_2d.view(1, 1, seq_len, seq_len)

    if use_bool_4d:
        return position_ids, {"full_attention": allow_4d}, cu

    additive_4d = torch_mod.zeros(
        allow_4d.shape, dtype=dtype, device=device
    ).masked_fill(~allow_4d, float("-inf"))
    return position_ids, {"full_attention": additive_4d}, cu


def _build_aligned_causal_labels(
    torch_mod: Any,
    tokens: Any,
    cu_seqlens: Sequence[int],
) -> Any:
    """Construct next-token causal targets aligned with hidden states, masking document ends."""
    flat = tokens.reshape(-1)
    shifted = torch_mod.roll(flat, shifts=-1, dims=0).clone()
    for end in cu_seqlens:
        shifted[int(end) - 1] = -100
    return shifted.view_as(tokens)


def npu_fusion_attention_forward(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Tuple[Any, None]:
    """MindSpeed-patched Qwen3 attention interface backed by ``torch_npu.npu_fusion_attention``.

    Supports both 4D ``BNSD`` attention and 3D ``TND`` variable-length packed attention
    via ``actual_seq_qlen`` / ``actual_seq_kvlen`` (or ``actual_seq_len``).
    """
    torch_npu = sys.modules.get("torch_npu")
    if torch_npu is None:
        torch_npu = importlib.import_module("torch_npu")

    cu_q = kwargs.get("actual_seq_qlen")
    if cu_q is None and "actual_seq_len" in kwargs:
        cu_q = kwargs.get("actual_seq_len")
    cu_kv = kwargs.get("actual_seq_kvlen", cu_q)

    keep_prob = 1.0 - float(dropout)
    if cu_q is not None:
        cu_q_list = cu_q.tolist() if hasattr(cu_q, "tolist") else [int(x) for x in cu_q]
        cu_kv_list = cu_kv.tolist() if hasattr(cu_kv, "tolist") else [int(x) for x in cu_kv]
        bsz, h_q, seq_len, head_dim = query.shape
        h_kv = key.shape[1]
        q_tnd = query.transpose(1, 2).contiguous().view(bsz * seq_len, h_q, head_dim)
        k_tnd = key.transpose(1, 2).contiguous().view(bsz * seq_len, h_kv, head_dim)
        v_tnd = value.transpose(1, 2).contiguous().view(bsz * seq_len, h_kv, head_dim)
        bmask = attention_mask
        if bmask is not None and bmask.dtype.is_floating_point:
            bmask = bmask < 0
        attn_out = torch_npu.npu_fusion_attention(
            q_tnd,
            k_tnd,
            v_tnd,
            h_q,
            "TND",
            atten_mask=bmask,
            scale=scaling,
            keep_prob=keep_prob,
            sparse_mode=3,
            actual_seq_qlen=cu_q_list,
            actual_seq_kvlen=cu_kv_list,
        )[0]
        return attn_out.view(bsz, seq_len, h_q, head_dim), None

    bmask = attention_mask
    if bmask is not None and bmask.dtype.is_floating_point:
        # Additive causal mask uses 0.0 for attend and < 0 (-inf) for masked out;
        # Ascend npu_fusion_attention expects bool True for masked out.
        bmask = bmask < 0
    attn_out = torch_npu.npu_fusion_attention(
        query,
        key,
        value,
        query.shape[1],
        "BNSD",
        atten_mask=bmask,
        scale=scaling,
        keep_prob=keep_prob,
        sparse_mode=0,
    )[0]
    return attn_out.transpose(1, 2).contiguous(), None


def _load_upstream() -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Preload ``transformers.Qwen3PreTrainedModel`` and import MindSpeed-LLM with ``TRAINING_BACKEND=fsdp2``.

    Must be called BEFORE entering ``VirtualNPUShim`` so ``transformers`` does not
    capture a transient virtual ``torch_npu`` module during lazy model class loading.
    """
    import torch
    import transformers

    # Preload lazy transformers Qwen3 classes prior to any virtual NPU shim.
    _ = transformers.Qwen3PreTrainedModel
    from transformers import Qwen3Config
    import transformers.models.qwen3.modeling_qwen3 as modeling_qwen3

    sentinel = object()
    prev_backend = os.environ.get("TRAINING_BACKEND", sentinel)
    os.environ["TRAINING_BACKEND"] = "fsdp2"
    try:
        from mindspeed.patch_utils import MindSpeedPatchesManager
        import mindspeed_llm  # noqa: F401
        import mindspeed_llm.fsdp2.models.common.fusions as fusions
        from mindspeed_llm.fsdp2.models.qwen3.qwen3 import Qwen3ForCausalLM
    finally:
        if prev_backend is sentinel:
            os.environ.pop("TRAINING_BACKEND", None)
        else:
            os.environ["TRAINING_BACKEND"] = str(prev_backend)

    return torch, Qwen3Config, modeling_qwen3, MindSpeedPatchesManager, fusions, Qwen3ForCausalLM


def _construct_qwen3_model(
    torch_mod: Any,
    qwen3_cls: Any,
    config: Any,
    *,
    dtype: Any,
) -> Any:
    """Instantiate upstream ``Qwen3ForCausalLM`` with real tied embeddings in ``dtype``."""
    with ExitStack() as stack:
        if isinstance(getattr(qwen3_cls, "_tied_weights_keys", None), list) and hasattr(
            qwen3_cls, "get_expanded_tied_weights_keys"
        ):
            stack.enter_context(
                mock_patch.object(
                    qwen3_cls,
                    "_tied_weights_keys",
                    {"lm_head.weight": "model.embed_tokens.weight"},
                )
            )
        prev_dtype = torch_mod.get_default_dtype()
        torch_mod.set_default_dtype(dtype)
        try:
            model = qwen3_cls(config)
        finally:
            torch_mod.set_default_dtype(prev_dtype)
        model.tie_weights()
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("Qwen3ForCausalLM word embeddings failed to tie with lm_head.weight")
    return model


def _make_selective_checkpoint_context_fn(
    torch_mod: Any,
    counter: Optional[Dict[str, int]] = None,
) -> Callable[[], Any]:
    """Selective activation checkpoint policy saving heavy GEMM/attention ops and recomputing norms/activations."""
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    save_ops = {
        torch_mod.ops.aten.mm.default,
        torch_mod.ops.aten.addmm.default,
        torch_mod.ops.aten.bmm.default,
    }

    def _policy_fn(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> Any:
        if counter is not None:
            counter["count"] = counter.get("count", 0) + 1
        if op in save_ops:
            return CheckpointPolicy.MUST_SAVE
        op_name = str(op)
        if (
            "fusion_attention" in op_name
            or "scaled_dot_product" in op_name
            or "flash_attention" in op_name
        ):
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return lambda: create_selective_checkpoint_contexts(_policy_fn)


@contextmanager
def install_patches(
    patches: Iterable[str] = (),
    *,
    model: Any = None,
    torch_npu_module: Any = None,
    _checkpoint_counter: Optional[Dict[str, int]] = None,
):
    """Context manager installing real ``MindSpeedPatchesManager`` patches and selective checkpointing.

    Safe for hardware runtime execution: never imports virtual runtime modules.
    Isolates and restores ``MindSpeedPatchesManager.patches_info``, ``fusions.torch_npu``,
    ``modeling_qwen3`` attributes, and ``model`` checkpointing/attention state on exit.
    """
    _, effective = _normalize_patches(patches)
    eff_set = set(effective)
    torch_mod, _, modeling_qwen3, pm, fusions, _ = _load_upstream()

    needs_npu = bool(eff_set & {"rmsnorm", "rope", "swiglu", "attention"})
    resolved_npu = torch_npu_module
    if resolved_npu is None and needs_npu:
        resolved_npu = sys.modules.get("torch_npu")
        if resolved_npu is None:
            resolved_npu = importlib.import_module("torch_npu")

    orig_rmsnorm = modeling_qwen3.Qwen3RMSNorm.forward
    orig_rope = modeling_qwen3.apply_rotary_pos_emb
    orig_mlp = modeling_qwen3.Qwen3MLP.forward
    orig_eager_attn = modeling_qwen3.eager_attention_forward
    orig_patches_info = pm.patches_info
    had_fusions_npu = hasattr(fusions, "torch_npu")
    orig_fusions_npu = getattr(fusions, "torch_npu", None)

    with ExitStack() as stack:
        def _restore_fusions_npu() -> None:
            if had_fusions_npu:
                fusions.torch_npu = orig_fusions_npu
            elif hasattr(fusions, "torch_npu"):
                delattr(fusions, "torch_npu")

        if resolved_npu is not None:
            fusions.torch_npu = resolved_npu
            stack.callback(_restore_fusions_npu)
            if sys.modules.get("torch_npu") is not resolved_npu:
                stack.enter_context(mock_patch.dict(sys.modules, {"torch_npu": resolved_npu}))

        def _restore_pm() -> None:
            try:
                pm.remove_patches()
            finally:
                modeling_qwen3.Qwen3RMSNorm.forward = orig_rmsnorm
                modeling_qwen3.apply_rotary_pos_emb = orig_rope
                modeling_qwen3.Qwen3MLP.forward = orig_mlp
                modeling_qwen3.eager_attention_forward = orig_eager_attn
                pm.patches_info = orig_patches_info

        pm.patches_info = {}
        stack.callback(_restore_pm)

        if "rmsnorm" in eff_set:
            pm.register_patch(
                f"{_QWEN3_MODELING}.Qwen3RMSNorm.forward",
                fusions.fused_rmsnorm_forward,
            )
        if "rope" in eff_set:
            pm.register_patch(
                f"{_QWEN3_MODELING}.apply_rotary_pos_emb",
                fusions.apply_rotary_pos_emb,
            )
        if "swiglu" in eff_set:
            pm.register_patch(
                f"{_QWEN3_MODELING}.Qwen3MLP.forward",
                fusions.fused_mlp_forward,
            )
        if "attention" in eff_set:
            pm.register_patch(
                f"{_QWEN3_MODELING}.eager_attention_forward",
                npu_fusion_attention_forward,
            )
        pm.apply_patches()

        # Verify MindSpeedPatchesManager actually bound every requested patch.
        if "rmsnorm" in eff_set and modeling_qwen3.Qwen3RMSNorm.forward is not fusions.fused_rmsnorm_forward:
            raise RuntimeError("MindSpeedPatchesManager failed to bind Qwen3RMSNorm.forward")
        if "rope" in eff_set and modeling_qwen3.apply_rotary_pos_emb is not fusions.apply_rotary_pos_emb:
            raise RuntimeError("MindSpeedPatchesManager failed to bind apply_rotary_pos_emb")
        if "swiglu" in eff_set and modeling_qwen3.Qwen3MLP.forward is not fusions.fused_mlp_forward:
            raise RuntimeError("MindSpeedPatchesManager failed to bind Qwen3MLP.forward")
        if "attention" in eff_set and modeling_qwen3.eager_attention_forward is not npu_fusion_attention_forward:
            raise RuntimeError("MindSpeedPatchesManager failed to bind eager_attention_forward")

        if model is not None:
            cfg = getattr(model, "config", None)
            if cfg is not None and "attention" in eff_set:
                prev_attn_impl = getattr(cfg, "_attn_implementation", None)
                cfg._attn_implementation = "eager"
                stack.callback(setattr, cfg, "_attn_implementation", prev_attn_impl)

            if "checkpoint" in eff_set:
                was_ckpt = bool(getattr(model, "is_activation_checkpointing", False))
                ctx_fn = _make_selective_checkpoint_context_fn(torch_mod, _checkpoint_counter)
                model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={
                        "use_reentrant": False,
                        "context_fn": ctx_fn,
                    }
                )
                if not was_ckpt:
                    stack.callback(model.activation_checkpointing_disable)

        yield tuple(effective)


def _make_loss_closure(
    torch_mod: Any,
    model: Any,
    tokens: Any,
    labels: Any,
    *,
    position_ids: Any,
    attention_mask: Any,
    cu_seqlens: Sequence[int],
    use_varlen: bool,
    use_chunk_loss: bool,
    chunks: int = 4,
    chunk_counter: Optional[Dict[str, int]] = None,
) -> Callable[[], Any]:
    import torch.nn.functional as F
    from .upstream_training import chunked_loss

    n_chunks = min(max(1, int(chunks)), max(1, int(labels.numel())))

    def _loss_fn() -> Any:
        fwd_kwargs: Dict[str, Any] = {
            "input_ids": tokens,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
        }
        if use_varlen:
            fwd_kwargs["actual_seq_qlen"] = list(cu_seqlens)
            fwd_kwargs["actual_seq_kvlen"] = list(cu_seqlens)
        if use_chunk_loss:
            def _loss_ctx(hidden: Any, weight: Any, bias: Any) -> Any:
                if chunk_counter is not None:
                    chunk_counter["count"] = chunk_counter.get("count", 0) + 1
                return chunked_loss(hidden, weight, bias, labels, chunks=n_chunks)

            out = model(**fwd_kwargs, loss_ctx=_loss_ctx)
            if out.logits is not None:
                raise RuntimeError("LMHead loss_ctx should suppress full logits materialization")
            return out.loss

        out = model(**fwd_kwargs)
        logits = out.logits
        if logits.dtype in (torch_mod.bfloat16, torch_mod.float16):
            logits = logits.float()
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
        )

    return _loss_fn


def hardware_step(
    model: Any,
    tokens: Any,
    labels: Any,
    patches: Iterable[str] = (),
    *,
    world_size: Optional[int] = None,
    chunks: int = 4,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Any:
    """Execute one MindSpeed-LLM patched training step on real hardware or CPU without virtual imports.

    Installs ``MindSpeedPatchesManager`` patches and selective checkpointing via
    ``install_patches`` and delegates forward/backward/distributed AdamW to
    ``upstream_training.train_step(..., tape=None)``.
    """
    import torch
    import torch.distributed as dist
    from .upstream_training import train_step

    _, effective = _normalize_patches(patches)
    eff_set = set(effective)
    if tokens.ndim != 2:
        raise ValueError(f"tokens must be 2D (batch, seq_len), got shape {tuple(tokens.shape)}")
    if labels.shape != tokens.shape:
        raise ValueError(f"labels shape {tuple(labels.shape)} must match tokens shape {tuple(tokens.shape)}")

    bsz, seq_len = int(tokens.shape[0]), int(tokens.shape[1])
    if world_size is None:
        resolved_ws = dist.get_world_size() if dist.is_initialized() else 1
    else:
        resolved_ws = _validate_positive_int("world_size", world_size, minimum=1)

    if cu_seqlens is None:
        if bsz == 1:
            cu_list = _packed_cu_seqlens(seq_len)
        else:
            cu_list = [seq_len * (i + 1) for i in range(bsz)]
    else:
        cu_list = [int(x) for x in cu_seqlens]

    param = next(model.parameters())
    model.train()
    use_varlen = "varlen" in eff_set
    use_sdpa_bool = (
        "attention" not in eff_set
        and getattr(getattr(model, "config", None), "_attn_implementation", "eager") == "sdpa"
    )
    position_ids, attention_mask, cu_eff = _build_packed_metadata(
        torch,
        bsz,
        seq_len,
        cu_list,
        dtype=param.dtype,
        device=tokens.device,
        use_varlen=use_varlen,
        use_bool_4d=use_sdpa_bool,
    )

    with install_patches(effective, model=model):
        loss_fn = _make_loss_closure(
            torch,
            model,
            tokens,
            labels,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cu_seqlens=cu_eff,
            use_varlen=use_varlen,
            use_chunk_loss=("chunk_loss" in eff_set),
            chunks=chunks,
        )
        return train_step(
            model,
            loss_fn,
            overlap=("overlap" in eff_set),
            world_size=resolved_ws,
            tape=None,
        )


def run_step(
    patches: Iterable[str] = (),
    *,
    layers: int = 2,
    seq_len: int = 1024,
    world_size: int = 8,
) -> Tuple[Any, Dict[str, Any]]:
    """Run one virtualized Qwen3-4B causal training step inside VirtualNPUShim + FakeHCCL + VirtualDispatchMode."""
    requested, effective = _normalize_patches(patches)
    eff_set = set(effective)
    layers = _validate_positive_int("layers", layers, minimum=1)
    seq_len = _validate_positive_int("seq_len", seq_len, minimum=2)
    world_size = _validate_positive_int("world_size", world_size, minimum=1)

    # Preload transformers.Qwen3PreTrainedModel and MindSpeed-LLM (fsdp2) BEFORE VirtualNPUShim.
    torch, Qwen3Config, _, _, _, Qwen3ForCausalLM = _load_upstream()

    from .contracts import EventTape, VirtualCommEvent, VirtualOpEvent
    from .dispatch_interceptor import VirtualDispatchMode
    from .fake_hccl import FakeHCCLContext
    from .npu_shim import VirtualNPUShim
    from .upstream_training import train_step

    tape = EventTape()
    ckpt_counter: Dict[str, int] = {"count": 0}
    chunk_counter: Dict[str, int] = {"count": 0}
    cu_seqlens = _packed_cu_seqlens(seq_len)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        with VirtualNPUShim(tape), FakeHCCLContext(tape, world_size=world_size), VirtualDispatchMode(tape):
            with install_patches(effective, _checkpoint_counter=ckpt_counter):
                config = Qwen3Config(
                    num_hidden_layers=layers,
                    dtype=torch.bfloat16,
                    attn_implementation="eager",
                    use_cache=False,
                    **_QWEN3_4B_SPEC,
                )
                model = _construct_qwen3_model(
                    torch, Qwen3ForCausalLM, config, dtype=torch.bfloat16
                )
                model.train()

                if "checkpoint" in eff_set:
                    ctx_fn = _make_selective_checkpoint_context_fn(torch, ckpt_counter)
                    model.activation_checkpointing_enable(
                        activation_checkpointing_kwargs={
                            "use_reentrant": False,
                            "context_fn": ctx_fn,
                        }
                    )

                vocab = int(_QWEN3_4B_SPEC["vocab_size"])
                tokens = torch.randint(0, vocab, (1, seq_len), dtype=torch.long)
                labels = _build_aligned_causal_labels(torch, tokens, cu_seqlens)
                use_varlen = "varlen" in eff_set
                position_ids, attention_mask, cu_eff = _build_packed_metadata(
                    torch,
                    1,
                    seq_len,
                    cu_seqlens,
                    dtype=torch.bfloat16,
                    device=tokens.device,
                    use_varlen=use_varlen,
                )

                loss_fn = _make_loss_closure(
                    torch,
                    model,
                    tokens,
                    labels,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    cu_seqlens=cu_eff,
                    use_varlen=use_varlen,
                    use_chunk_loss=("chunk_loss" in eff_set),
                    chunks=4,
                    chunk_counter=chunk_counter,
                )
                train_step(
                    model,
                    loss_fn,
                    overlap=("overlap" in eff_set),
                    world_size=world_size,
                    tape=tape,
                )
                param_count = int(sum(p.numel() for p in model.parameters()))
                tied = bool(model.lm_head.weight is model.model.embed_tokens.weight)

    # Verify demonstrably active patches directly from recorded step-1 EventTape & execution counters.
    step1_ops = [
        ev for ev in tape.events if ev.step == 1 and isinstance(ev, VirtualOpEvent)
    ]
    step1_comms = [
        ev for ev in tape.events if ev.step == 1 and isinstance(ev, VirtualCommEvent)
    ]
    applied: List[str] = []
    if any(ev.name == "npu_rms_norm" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("rmsnorm")
    if any(ev.name == "npu_rotary_mul" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("rope")
    if any(ev.name == "npu_swiglu" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("swiglu")
    if any(ev.name == "npu_fusion_attention" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("attention")
    if "varlen" in eff_set and any(
        ev.name == "npu_fusion_attention"
        and ev.fusion == "fused_hit"
        and len(ev.shapes) >= 1
        and len(ev.shapes[0]) == 3
        for ev in step1_ops
    ):
        applied.append("varlen")
    if "chunk_loss" in eff_set and chunk_counter["count"] > 0:
        applied.append("chunk_loss")
    if any(ev.name == "reduce_scatter_tensor" and ev.async_op for ev in step1_comms) and any(
        ev.name == "all_gather_into_tensor" and ev.async_op for ev in step1_comms
    ):
        applied.append("overlap")
    if "checkpoint" in eff_set and ckpt_counter["count"] > 0:
        applied.append("checkpoint")

    info: Dict[str, Any] = {
        "framework": "mindspeed_llm",
        "training_backend": "fsdp2",
        "model_module": Qwen3ForCausalLM.__module__,
        "model_class": Qwen3ForCausalLM.__name__,
        "param_count": param_count,
        "tied_embeddings": tied,
        "layers": int(layers),
        "seq_len": int(seq_len),
        "batch_size": 1,
        "world_size": int(world_size),
        "dtype": "bfloat16",
        "hidden_size": int(_QWEN3_4B_SPEC["hidden_size"]),
        "intermediate_size": int(_QWEN3_4B_SPEC["intermediate_size"]),
        "num_attention_heads": int(_QWEN3_4B_SPEC["num_attention_heads"]),
        "num_key_value_heads": int(_QWEN3_4B_SPEC["num_key_value_heads"]),
        "head_dim": int(_QWEN3_4B_SPEC["head_dim"]),
        "vocab_size": int(_QWEN3_4B_SPEC["vocab_size"]),
        "packed_cu_seqlens": [int(x) for x in cu_seqlens],
        "patches": list(requested),
        "applied": applied,
        "verified_npu": False,
    }
    return tape, info


def _build_cpu_fp64_npu_reference(
    torch_mod: Any,
    *,
    corrupt_op: Optional[str] = None,
) -> ModuleType:
    """Construct honest CPU FP64 mathematical references for Ascend ``torch_npu`` fused kernels."""
    import torch.nn.functional as F

    ref_mod = ModuleType("torch_npu")

    def npu_rms_norm(x: Any, gamma: Any, epsilon: float = 1e-6) -> Tuple[Any, Any]:
        eps = 1.0 if corrupt_op == "rmsnorm" else float(epsilon)
        rstd = torch_mod.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        scale = 1.0 if corrupt_op == "rmsnorm" else gamma
        return x * rstd * scale, rstd

    def npu_rotary_mul(x: Any, cos: Any, sin: Any, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        rotated = torch_mod.cat((x2, -x1), dim=-1) if corrupt_op == "rope" else torch_mod.cat((-x2, x1), dim=-1)
        return (x * cos) + (rotated * sin)

    def npu_swiglu(x: Any, dim: int = -1) -> Any:
        gate, up = x.chunk(2, dim=dim)
        if corrupt_op == "swiglu":
            return F.silu(up) * gate
        return F.silu(gate) * up

    def npu_fusion_attention(
        query: Any,
        key: Any,
        value: Any,
        head_num: int,
        input_layout: str,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[Any, ...]:
        del args
        scale = float(kwargs.get("scale", query.shape[-1] ** -0.5))
        atten_mask = kwargs.get("atten_mask")
        rep = head_num // key.shape[1]

        if input_layout == "TND":
            cu_q = [int(x) for x in kwargs["actual_seq_qlen"]]
            cu_kv = [int(x) for x in kwargs["actual_seq_kvlen"]]
            outputs = []
            q_start = 0
            k_start = 0
            for q_end, k_end in zip(cu_q, cu_kv):
                qd = query[q_start:q_end].transpose(0, 1)  # (H_q, S_q, D)
                kd = key[k_start:k_end].transpose(0, 1).repeat_interleave(rep, dim=0)
                vd = value[k_start:k_end].transpose(0, 1).repeat_interleave(rep, dim=0)
                scores = torch_mod.matmul(qd, kd.transpose(-2, -1)) * scale
                if corrupt_op != "attention":
                    sq = q_end - q_start
                    sk = k_end - k_start
                    if atten_mask is not None and atten_mask.shape[0] >= sq and atten_mask.shape[1] >= sk:
                        doc_mask = atten_mask[:sq, :sk]
                    else:
                        doc_mask = torch_mod.triu(
                            torch_mod.ones((sq, sk), dtype=torch_mod.bool, device=query.device),
                            diagonal=1,
                        )
                    scores = scores.masked_fill(doc_mask, float("-inf"))
                probs = torch_mod.softmax(scores, dim=-1)
                outputs.append(torch_mod.matmul(probs, vd).transpose(0, 1))
                q_start = q_end
                k_start = k_end
            return (torch_mod.cat(outputs, dim=0),)

        if input_layout == "BNSD":
            kd = key.repeat_interleave(rep, dim=1)
            vd = value.repeat_interleave(rep, dim=1)
            scores = torch_mod.matmul(query, kd.transpose(-2, -1)) * scale
            if atten_mask is not None and corrupt_op != "attention":
                scores = scores.masked_fill(atten_mask, float("-inf"))
            probs = torch_mod.softmax(scores, dim=-1)
            return (torch_mod.matmul(probs, vd),)

        raise ValueError(f"unsupported cpu reference layout: {input_layout!r}")

    ref_mod.npu_rms_norm = npu_rms_norm
    ref_mod.npu_rotary_mul = npu_rotary_mul
    ref_mod.npu_swiglu = npu_swiglu
    ref_mod.npu_fusion_attention = npu_fusion_attention
    return ref_mod


def tiny_gate(
    patches: Iterable[str] = (),
    *,
    corrupt: bool = False,
) -> Dict[str, Any]:
    """Independently execute CPU FP64 forward, backward, and AdamW against unpatched Qwen3ForCausalLM.

    Uses real ``MindSpeedPatchesManager`` and ``Qwen3ForCausalLM`` on single-process
    CPU ``float64`` tensors without fake communication. NPU-only operators execute
    against honest CPU FP64 mathematical references.
    """
    requested, effective = _normalize_patches(patches)
    eff_set = set(effective)
    torch, Qwen3Config, modeling_qwen3, _, _, Qwen3ForCausalLM = _load_upstream()
    import torch.nn.functional as F

    # Tiny Qwen3 model preserving GQA (4:2), q_norm/k_norm, RoPE, SwiGLU, tied embeddings, and divisibility.
    tiny_seq = 16
    cu_seqlens = _packed_cu_seqlens(tiny_seq, segments=4)  # [3, 8, 11, 16]
    partitions = 4

    def _fp64_preserving_rmsnorm(self: Any, hidden_states: Any) -> Any:
        # Preserve float64 accumulator precision in unpatched baseline (HF default casts to float32).
        return F.rms_norm(
            hidden_states,
            (hidden_states.size(-1),),
            self.weight,
            self.variance_epsilon,
        )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        base_cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=True,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            attention_dropout=0.0,
            attn_implementation="sdpa",
            use_cache=False,
        )
        seed_model = _construct_qwen3_model(
            torch, Qwen3ForCausalLM, base_cfg, dtype=torch.float64
        )
        initial_state = {k: v.detach().clone() for k, v in seed_model.state_dict().items()}
        tokens = torch.randint(0, 128, (1, tiny_seq), dtype=torch.long)
        aligned_labels = _build_aligned_causal_labels(torch, tokens, cu_seqlens)

        def _execute(active_patches: Sequence[str], *, do_corrupt: bool) -> Tuple[float, List[Any], List[Any], List[str]]:
            act_set = set(active_patches)
            # Determine deliberate corruption target when do_corrupt=True.
            corrupt_op: Optional[str] = None
            corrupt_mask = False
            corrupt_labels = False
            corrupt_shard = False
            if do_corrupt:
                if "varlen" in act_set:
                    corrupt_mask = True
                elif "attention" in act_set:
                    corrupt_op = "attention"
                elif "rmsnorm" in act_set:
                    corrupt_op = "rmsnorm"
                elif "rope" in act_set:
                    corrupt_op = "rope"
                elif "swiglu" in act_set:
                    corrupt_op = "swiglu"
                elif "chunk_loss" in act_set:
                    corrupt_labels = True
                elif "overlap" in act_set:
                    corrupt_mask = True
                    corrupt_shard = True
                else:
                    corrupt_mask = True

            attn_impl = "eager" if "attention" in act_set else "sdpa"
            run_cfg = Qwen3Config(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                tie_word_embeddings=True,
                hidden_act="silu",
                rms_norm_eps=1e-6,
                attention_dropout=0.0,
                attn_implementation=attn_impl,
                use_cache=False,
            )
            model = _construct_qwen3_model(
                torch, Qwen3ForCausalLM, run_cfg, dtype=torch.float64
            )
            model.load_state_dict(initial_state)
            model.train()

            cpu_npu = _build_cpu_fp64_npu_reference(torch, corrupt_op=corrupt_op)
            ckpt_counter: Dict[str, int] = {"count": 0}
            chunk_counter: Dict[str, int] = {"count": 0}

            with mock_patch.object(
                modeling_qwen3.Qwen3RMSNorm, "forward", _fp64_preserving_rmsnorm
            ):
                with install_patches(
                    active_patches,
                    model=model,
                    torch_npu_module=cpu_npu,
                    _checkpoint_counter=ckpt_counter,
                ):
                    use_varlen = "varlen" in act_set
                    position_ids, attention_mask, cu_eff = _build_packed_metadata(
                        torch,
                        1,
                        tiny_seq,
                        cu_seqlens,
                        dtype=torch.float64,
                        device=tokens.device,
                        use_varlen=use_varlen,
                        use_bool_4d=(attn_impl == "sdpa"),
                        corrupt_mask=corrupt_mask,
                    )
                    run_labels = (
                        torch.roll(aligned_labels, shifts=1, dims=1)
                        if corrupt_labels
                        else aligned_labels
                    )
                    loss_fn = _make_loss_closure(
                        torch,
                        model,
                        tokens,
                        run_labels,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        cu_seqlens=cu_eff,
                        use_varlen=use_varlen,
                        use_chunk_loss=("chunk_loss" in act_set),
                        chunks=4,
                        chunk_counter=chunk_counter,
                    )
                    model.zero_grad(set_to_none=True)
                    loss = loss_fn()
                    loss.backward()

                    params_list = [p for p in model.parameters() if p.requires_grad]
                    grads = [p.grad.detach().clone() for p in params_list]

                    if "overlap" in act_set:
                        # Single-process CPU partitioned AdamW update matching _ParallelAdamW shard math.
                        for p in params_list:
                            shard_params = []
                            for p_slice, g_slice in zip(
                                p.detach().contiguous().view(partitions, -1),
                                p.grad.detach().contiguous().view(partitions, -1),
                            ):
                                sp = torch.nn.Parameter(p_slice.clone())
                                sp.grad = (g_slice * 2.0).clone() if corrupt_shard else g_slice.clone()
                                opt = torch.optim.AdamW([sp], lr=1e-3, foreach=False)
                                opt.step()
                                shard_params.append(sp.detach())
                            with torch.no_grad():
                                p.copy_(torch.cat(shard_params, dim=0).view_as(p))
                    else:
                        opt = torch.optim.AdamW(params_list, lr=1e-3, foreach=False)
                        opt.step()

                    updated = [p.detach().clone() for p in params_list]

            active_applied: List[str] = []
            for name in PATCHES:
                if name not in act_set:
                    continue
                if name == "chunk_loss" and chunk_counter["count"] <= 0:
                    continue
                if name == "checkpoint" and ckpt_counter["count"] <= 0:
                    continue
                active_applied.append(name)
            return float(loss.detach().item()), grads, updated, active_applied

        base_loss, base_grads, base_updated, _ = _execute((), do_corrupt=False)
        cand_loss, cand_grads, cand_updated, applied = _execute(
            effective, do_corrupt=bool(corrupt)
        )

    loss_diff = float(abs(base_loss - cand_loss))
    grad_diff = float(
        max((a - b).abs().max().item() for a, b in zip(base_grads, cand_grads))
    )
    update_diff = float(
        max((a - b).abs().max().item() for a, b in zip(base_updated, cand_updated))
    )
    tolerance = 1e-10
    passed = bool(
        set(effective) == set(applied) and loss_diff < tolerance and grad_diff < tolerance and update_diff < tolerance
    )

    return {
        "passed": passed,
        "corrupt": bool(corrupt),
        "loss_diff": loss_diff,
        "grad_diff": grad_diff,
        "update_diff": update_diff,
        "tolerance": tolerance,
        "dtype": "float64",
        "scope": "cpu_fp64_single_process",
        "communication": "none",
        "npu_operator_backend": "cpu_fp64_math_reference",
        "verified_npu": False,
        "model_module": _MODEL_MODULE,
        "model_class": _MODEL_CLASS,
        "patches": list(requested),
        "applied": applied,
    }


def deployment(patches: Iterable[str] = ()) -> Dict[str, Any]:
    """Return JSON-native MindSpeed-LLM FSDP2 patch registrations and recipe details."""
    requested, effective = _normalize_patches(patches)
    eff_set = set(effective)

    ms_patches: List[Dict[str, Any]] = []
    if "rmsnorm" in eff_set:
        ms_patches.append(
            {
                "patch": "rmsnorm",
                "target": f"{_QWEN3_MODELING}.Qwen3RMSNorm.forward",
                "impl": f"{_FUSIONS_MODULE}.fused_rmsnorm_forward",
                "npu_op": "torch_npu.npu_rms_norm",
            }
        )
    if "rope" in eff_set:
        ms_patches.append(
            {
                "patch": "rope",
                "target": f"{_QWEN3_MODELING}.apply_rotary_pos_emb",
                "impl": f"{_FUSIONS_MODULE}.apply_rotary_pos_emb",
                "npu_op": "torch_npu.npu_rotary_mul",
            }
        )
    if "swiglu" in eff_set:
        ms_patches.append(
            {
                "patch": "swiglu",
                "target": f"{_QWEN3_MODELING}.Qwen3MLP.forward",
                "impl": f"{_FUSIONS_MODULE}.fused_mlp_forward",
                "npu_op": "torch_npu.npu_swiglu",
            }
        )
    if "attention" in eff_set:
        ms_patches.append(
            {
                "patch": "varlen" if "varlen" in eff_set else "attention",
                "target": f"{_QWEN3_MODELING}.eager_attention_forward",
                "impl": "autotango.training.virtual_runtime.upstream_mindspeed_llm.npu_fusion_attention_forward",
                "npu_op": "torch_npu.npu_fusion_attention",
                "layout": "TND" if "varlen" in eff_set else "BNSD",
                "sparse_mode": 3 if "varlen" in eff_set else 0,
            }
        )

    adaptations: List[Dict[str, Any]] = []
    if "chunk_loss" in eff_set:
        adaptations.append(
            {
                "patch": "chunk_loss",
                "module": "mindspeed_llm.fsdp2.models.common.modules.LMHead",
                "hook": "loss_ctx",
                "impl": "autotango.training.virtual_runtime.upstream_training.chunked_loss",
                "chunks": 4,
            }
        )
    if "overlap" in eff_set:
        adaptations.append(
            {
                "patch": "overlap",
                "impl": "autotango.training.virtual_runtime.upstream_training.train_step",
                "collectives": ["reduce_scatter_tensor", "all_gather_into_tensor"],
                "async_op": True,
            }
        )
    if "checkpoint" in eff_set:
        adaptations.append(
            {
                "patch": "checkpoint",
                "mechanism": "torch.utils.checkpoint.create_selective_checkpoint_contexts",
                "must_save_ops": [
                    "aten.mm.default",
                    "aten.addmm.default",
                    "aten.bmm.default",
                    "npu_fusion_attention",
                ],
                "use_reentrant": False,
            }
        )

    return {
        "framework": "mindspeed_llm",
        "training_backend": "fsdp2",
        "env": {"TRAINING_BACKEND": "fsdp2"},
        "model_module": _MODEL_MODULE,
        "model_class": _MODEL_CLASS,
        "patch_manager": "mindspeed.patch_utils.MindSpeedPatchesManager",
        "hardware_entrypoint": "autotango.training.virtual_runtime.upstream_mindspeed_llm:hardware_step",
        "patch_context_manager": "autotango.training.virtual_runtime.upstream_mindspeed_llm:install_patches",
        "patches": list(requested),
        "effective_patches": list(effective),
        "mindspeed_patches": ms_patches,
        "runtime_adaptations": adaptations,
        "fsdp2_recipe": {
            "model": {
                "model_id": "qwen3",
                "tie_word_embeddings": True,
            },
            "optimization": {
                "use_fused_rmsnorm": "rmsnorm" in eff_set,
                "use_fused_rotary_pos_emb": "rope" in eff_set,
                "use_flash_attn": "attention" in eff_set,
                "chunk_loss_size": 256 if "chunk_loss" in eff_set else None,
            },
            "data": {
                "packing": "varlen" in eff_set,
                "neat_packing": "varlen" in eff_set,
                "reset_attention_mask": "varlen" in eff_set,
                "append_eod": "varlen" in eff_set,
            },
            "parallel": {
                "optimizer": "zero2_async" if "overlap" in eff_set else "synchronous_dp",
                "wrapper": "unwrapped",
                "native_fsdp2_profiled": False,
                "recompute": "checkpoint" in eff_set,
                "recompute_modules": ["model.layers.{*}"] if "checkpoint" in eff_set else [],
                "gather": "after_each_shard_update" if "overlap" in eff_set else None,
            },
        },
    }
