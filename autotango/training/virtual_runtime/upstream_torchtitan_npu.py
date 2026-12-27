"""Bridge to real upstream TorchTitan Qwen3-4B and TorchTitan-NPU operator overrides.

Importing this module never imports ``torch`` or upstream packages so Python 3.9
environments without ``torch`` or upstream mounts can inspect ``PATCHES``,
``available()``, and ``deployment()``.

Exact lightweight Python dependencies installed into ``refs_v4/.venv_real_rsi``
(via ``pip install --no-deps``, leaving ``torch`` and ``transformers`` untouched):
- ``spmd_types==0.3.1`` (pure-Python SPMD annotation runtime required by ``torchtitan``)
- ``torch_remat==0.2.3`` (pure-Python selective activation rematerialization required by ``torchtitan``)
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import importlib
import importlib.machinery
import importlib.util
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple
from unittest.mock import patch as mock_patch

PATCHES: Tuple[str, ...] = (
    "rmsnorm",
    "rope",
    "swiglu",
    "chunk_loss",
    "overlap",
    "checkpoint",
)

_MINDSPEED_ONLY_PATCHES = frozenset({"attention", "varlen"})

_SELECTIVE_REMAT_SAVE_REGIONS: Tuple[str, ...] = (
    "*inner_attention*",
    "*wo.linear",
    "*w2.linear",
)

_QWEN3_4B_SPEC: Dict[str, Any] = {
    "flavor": "4B",
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_heads": 32,
    "num_kv_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "default_layers": 36,
    "rope_theta": 1000000.0,
    "tied_embeddings": True,
}

_REQUIRED_DEPS: Dict[str, str] = {
    "spmd_types": "0.3.1",
    "torch_remat": "0.2.3",
}

_NPU_NAMESPACE_SUBPACKAGES: Tuple[Tuple[str, str], ...] = (
    ("torchtitan_npu", "."),
    ("torchtitan_npu.override", "override"),
    ("torchtitan_npu.override.common", "override/common"),
    ("torchtitan_npu.patches", "patches"),
    ("torchtitan_npu.patches.torchtitan", "patches/torchtitan"),
    ("torchtitan_npu.patches.torchtitan.models", "patches/torchtitan/models"),
    ("torchtitan_npu.patches.torchtitan.models.common", "patches/torchtitan/models/common"),
)

_CAPTURED_OVERRIDES: Dict[str, Any] = {}


def _normalize_patches(patches: Iterable[str]) -> Tuple[str, ...]:
    if patches is None:
        return ()
    if isinstance(patches, (str, bytes)):
        raise ValueError("patches must be an iterable of patch names, not a bare string")
    requested = []
    seen = set()
    for item in patches:
        if not isinstance(item, str):
            raise ValueError(f"patch name must be str, got {type(item).__name__}")
        if item in _MINDSPEED_ONLY_PATCHES:
            raise ValueError(f"patch {item!r} is MindSpeed-only and unsupported on torchtitan_npu")
        if item not in PATCHES:
            raise ValueError(f"unknown torchtitan_npu patch {item!r}; valid patches: {PATCHES}")
        if item not in seen:
            seen.add(item)
            requested.append(item)
    requested_set = set(requested)
    return tuple(p for p in PATCHES if p in requested_set)


def _validate_positive_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _locate_package_dir(pkg_name: str) -> Optional[Path]:
    existing = sys.modules.get(pkg_name)
    if existing is not None:
        mod_paths = getattr(existing, "__path__", None)
        if mod_paths:
            candidate = Path(next(iter(mod_paths)))
            if candidate.is_dir():
                return candidate
        mod_file = getattr(existing, "__file__", None)
        if mod_file:
            candidate = Path(mod_file).parent
            if candidate.is_dir():
                return candidate
    try:
        spec = importlib.machinery.PathFinder.find_spec(pkg_name)
    except Exception:
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        loc = Path(next(iter(spec.submodule_search_locations)))
        if loc.is_dir():
            return loc
    if spec.origin:
        loc = Path(spec.origin).parent
        if loc.is_dir():
            return loc
    return None


def available() -> bool:
    """Detect upstream TorchTitan + TorchTitan-NPU mounts and runtime deps without importing torch."""
    for dep in ("torch", "spmd_types", "torch_remat"):
        try:
            if importlib.util.find_spec(dep) is None:
                return False
        except Exception:
            return False
    tt_dir = _locate_package_dir("torchtitan")
    npu_dir = _locate_package_dir("torchtitan_npu")
    if tt_dir is None or npu_dir is None:
        return False
    required_files = (
        tt_dir / "models" / "qwen3" / "model.py",
        tt_dir / "models" / "qwen3" / "flavors.py",
        npu_dir / "override" / "common" / "rms_norm.py",
        npu_dir / "override" / "common" / "rope.py",
        npu_dir / "override" / "common" / "swiglu_group" / "__init__.py",
        npu_dir / "override" / "common" / "swiglu_group" / "ascendc.py",
    )
    return all(path.is_file() for path in required_files)


def deployment(patches: Iterable[str] = ()) -> Dict[str, Any]:
    """Return JSON-native patch and recipe specification for TorchTitan-NPU deployment."""
    active = _normalize_patches(patches)
    active_set = set(active)
    overrides: List[str] = []
    if "rmsnorm" in active_set:
        overrides.append("torchtitan_npu.override.common.rms_norm.asc")
    if "rope" in active_set:
        overrides.append("torchtitan_npu.override.common.rope.asc_cossin")
    if "swiglu" in active_set:
        overrides.append("torchtitan_npu.override.common.swiglu_group.asc")

    return {
        "framework": "torchtitan_npu",
        "model": {
            "module": "torchtitan.models.qwen3.model",
            "class": "Qwen3Model",
            **dict(_QWEN3_4B_SPEC),
        },
        "patches": list(active),
        "overrides": overrides,
        "recipe": {
            "rmsnorm": {
                "enabled": "rmsnorm" in active_set,
                "target": "torchtitan.models.common.nn_modules.RMSNorm.Config",
                "override": "torchtitan_npu.override.common.rms_norm.asc",
                "module": "torchtitan_npu.override.common.rms_norm",
                "replacement": "AscRMSNorm",
                "operator": "torch_npu.npu_rms_norm",
            },
            "rope": {
                "enabled": "rope" in active_set,
                "target": "torchtitan.models.common.rope.CosSinRoPE.Config",
                "override": "torchtitan_npu.override.common.rope.asc_cossin",
                "module": "torchtitan_npu.override.common.rope",
                "replacement": "AscCosSinRoPE",
                "operator": "torch_npu.npu_rotary_mul",
            },
            "swiglu": {
                "enabled": "swiglu" in active_set,
                "target": "torchtitan.models.common.activation.SwiGLU.Config",
                "override": "torchtitan_npu.override.common.swiglu_group.asc",
                "module": "torchtitan_npu.override.common.swiglu_group.ascendc",
                "replacement": "AscSwiGLU",
                "operator": "torch.ops.cann_ops_nn.swiglu_group.default",
            },
            "chunk_loss": {
                "enabled": "chunk_loss" in active_set,
                "skip_lm_head": "chunk_loss" in active_set,
                "function": "autotango.training.virtual_runtime.upstream_training.chunked_loss",
                "chunks": 4,
            },
            "overlap": {
                "enabled": "overlap" in active_set,
                "step_fn": "autotango.training.virtual_runtime.upstream_training.train_step",
                "mode": (
                    "async_reduce_scatter_sharded_adamw_all_gather"
                    if "overlap" in active_set
                    else "sync_all_reduce_adamw"
                ),
            },
            "checkpoint": {
                "enabled": "checkpoint" in active_set,
                "policy": "torchtitan.distributed.activation_remat.ActivationRematConfig",
                "engine": "torch_remat.checkpoint",
                "save_regions": list(_SELECTIVE_REMAT_SAVE_REGIONS),
            },
        },
        "graph_regions": {
            "mechanism": "torch.profiler.record_function",
            "regions": [
                "fused_binary_activation",
                "rope",
                "fp32_to_bf16_split",
                "score_scale",
                "residual_sum_and_norm",
                "flex_attention",
            ],
        },
        "entrypoint": "autotango.training.virtual_runtime.upstream_torchtitan_npu.hardware_step",
        "context_manager": "autotango.training.virtual_runtime.upstream_torchtitan_npu.hardware_patches",
        "dependencies": dict(_REQUIRED_DEPS),
    }


class _DynamicTorchNPUProxy:
    """Resolve ``torch_npu`` dynamically from ``sys.modules`` to avoid stale shim imports."""

    def __getattr__(self, name: str) -> Any:
        mod = sys.modules.get("torch_npu")
        if mod is None:
            mod = importlib.import_module("torch_npu")
        if name == "npu_rotary_mul":
            def rotary(x, cos, sin, **kwargs):
                # AscCosSinRoPE widens Q/K before calling its operator.
                # Align the operand to the model's low-precision tables.
                import torch
                if cos.dtype in (torch.bfloat16, torch.float16):
                    x = x.to(cos.dtype)
                return mod.npu_rotary_mul(x, cos, sin, **kwargs)
            return rotary
        return getattr(mod, name)


_TORCH_NPU_PROXY = _DynamicTorchNPUProxy()


def _ensure_npu_namespace_packages() -> Path:
    npu_dir = _locate_package_dir("torchtitan_npu")
    if npu_dir is None:
        raise ModuleNotFoundError("torchtitan_npu mount is not available on sys.path")
    for pkg_name, rel in _NPU_NAMESPACE_SUBPACKAGES:
        if pkg_name in sys.modules:
            continue
        sub_dir = (npu_dir / rel).resolve()
        mod = ModuleType(pkg_name)
        mod.__path__ = [str(sub_dir)]
        mod.__package__ = pkg_name
        spec = importlib.machinery.ModuleSpec(pkg_name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(sub_dir)]
        mod.__spec__ = spec
        sys.modules[pkg_name] = mod
        parent_name, _, child_attr = pkg_name.rpartition(".")
        if parent_name and parent_name in sys.modules:
            setattr(sys.modules[parent_name], child_attr, mod)
    return npu_dir


def _load_upstream_modules() -> Tuple[Any, Any, Any, Any]:
    """Import real upstream Qwen3Model and TorchTitan-NPU override modules safely."""
    if not available():
        raise ModuleNotFoundError(
            "upstream torchtitan / torchtitan_npu or required dependencies "
            "(spmd_types, torch_remat) are not available"
        )
    _ensure_npu_namespace_packages()
    override_mod = importlib.import_module("torchtitan.config.override")
    from torchtitan.models.qwen3 import flavors as qwen3_flavors
    from torchtitan.models.qwen3 import model as qwen3_model_mod

    had_torch_npu = "torch_npu" in sys.modules
    if not had_torch_npu:
        placeholder = ModuleType("torch_npu")
        placeholder.__spec__ = importlib.machinery.ModuleSpec("torch_npu", loader=None)
        sys.modules["torch_npu"] = placeholder
    try:
        rms_mod = importlib.import_module("torchtitan_npu.override.common.rms_norm")
        rope_mod = importlib.import_module("torchtitan_npu.override.common.rope")
        swiglu_mod = importlib.import_module("torchtitan_npu.override.common.swiglu_group")
    finally:
        if not had_torch_npu:
            sys.modules.pop("torch_npu", None)

    # Replace module-global torch_npu bindings with dynamic lookup so subsequent
    # virtual or hardware contexts never see a stale VirtualNPUShim reference.
    rms_mod.torch_npu = _TORCH_NPU_PROXY
    rope_mod.torch_npu = _TORCH_NPU_PROXY

    for key in (
        "torchtitan_npu.override.common.rms_norm.asc",
        "torchtitan_npu.override.common.rope.asc_cossin",
        "torchtitan_npu.override.common.rope.asc_complex",
        "torchtitan_npu.override.common.swiglu_group.asc",
        "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
    ):
        if key in override_mod._REGISTRY:
            _CAPTURED_OVERRIDES[key] = override_mod._REGISTRY[key]

    return (qwen3_model_mod, qwen3_flavors), rms_mod, rope_mod, swiglu_mod


def _apply_config_patches(
    cfg: Any,
    active: Tuple[str, ...],
    swiglu_mod: Any,
    stack: ExitStack,
    *,
    allow_missing_cann: bool,
) -> List[str]:
    """Apply real TorchTitan OverrideConfig transforms onto ``Qwen3Model.Config``."""
    from torchtitan.config import OverrideConfig, apply_overrides
    override_mod = importlib.import_module("torchtitan.config.override")
    from torchtitan.models.common.activation import SwiGLU

    active_set = set(active)
    imports: List[str] = []
    if "rmsnorm" in active_set:
        imports.append("torchtitan_npu.override.common.rms_norm.asc")
    if "rope" in active_set:
        imports.append("torchtitan_npu.override.common.rope.asc_cossin")
    if "swiglu" in active_set:
        imports.append("torchtitan_npu.override.common.swiglu_group.asc")

    if not imports:
        return []

    saved_registry = dict(override_mod._REGISTRY)
    stack.callback(
        lambda: (override_mod._REGISTRY.clear(), override_mod._REGISTRY.update(saved_registry))
    )
    for key, ov in _CAPTURED_OVERRIDES.items():
        override_mod._REGISTRY.setdefault(key, ov)

    if "swiglu" in active_set:
        if allow_missing_cann:
            orig_loader = swiglu_mod._ensure_cann_ops_loaded

            def _safe_cann_loader() -> None:
                try:
                    orig_loader()
                except Exception:
                    return None

            stack.enter_context(
                mock_patch.object(swiglu_mod, "_ensure_cann_ops_loaded", _safe_cann_loader)
            )

        dense_key = f"{__name__}._asc_dense_swiglu"

        def _asc_dense_swiglu(sw_cfg: Any) -> Any:
            swiglu_mod._ensure_cann_ops_loaded()
            return swiglu_mod._activation_config(sw_cfg)

        _asc_dense_swiglu.__module__ = __name__
        _asc_dense_swiglu.__name__ = "_asc_dense_swiglu"
        override_mod._REGISTRY[dense_key] = override_mod.Override(
            target_cls=SwiGLU.Config,
            factory=_asc_dense_swiglu,
            fqns=["*.feed_forward.activation_fn"],
            description="Use cann_ops_nn.swiglu_group for dense SwiGLU feed-forward.",
            origin_module=__name__,
            exact=False,
        )
        imports.append(dense_key)

    return apply_overrides(OverrideConfig(imports=imports), cfg)


@contextmanager
def _scoped_record_function_regions(regions: Iterable[str]) -> Iterator[Tuple[str, ...]]:
    """Bind TorchTitan local_compile regions and FlexInnerAttention to record_function only."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, create_mask
    import torchtitan.models.common.attention.attention as attn_mod
    from torchtitan.distributed.local_compile import (
        LocalCompileConfig,
        _LOCAL_COMPILE_CALLBACKS,
    )

    try:
        from torch.nn.attention.flex_attention import AuxOutput as _AuxOutput
    except ImportError:
        _AuxOutput = None

    class _RecordFunctionCompileConfig(LocalCompileConfig):
        @staticmethod
        def _compile(reference: Callable[..., Any], **compile_kwargs: Any) -> Callable[..., Any]:
            del compile_kwargs
            name = getattr(reference, "__qualname__", getattr(reference, "__name__", "region"))
            label = f"torchtitan.local_compile.{name}"

            @functools.wraps(reference)
            def _marked(*args: Any, **kwargs: Any) -> Any:
                with torch.profiler.record_function(label):
                    return reference(*args, **kwargs)

            return _marked

    def _make_aux() -> Any:
        if _AuxOutput is not None:
            return _AuxOutput(lse=None, max_scores=None)
        return type("_Aux", (), {"lse": None, "max_scores": None})()

    def _eager_record_flex_attn(
        q: Any,
        k: Any,
        v: Any,
        *,
        score_mod: Any,
        block_mask: Any,
        scale: Optional[float],
        enable_gqa: bool,
        return_aux: Any,
        kernel_options: Any,
    ) -> Tuple[Any, Any]:
        del return_aux, kernel_options
        with torch.profiler.record_function("torchtitan.local_compile.flex_attention"):
            if score_mod is None and q.shape[2] == k.shape[2]:
                # Check if block_mask carries multi-document boundaries; single-doc causal uses native is_causal.
                multi_doc = bool(
                    isinstance(block_mask, BlockMask)
                    and getattr(block_mask, "_autotango_multi_doc", False)
                )
                if not multi_doc:
                    out = F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        is_causal=True,
                        scale=scale,
                        enable_gqa=enable_gqa,
                    )
                    return out, _make_aux()
                dense_mask = create_mask(
                    block_mask.mask_mod,
                    q.shape[0],
                    1,
                    q.shape[2],
                    k.shape[2],
                    device=q.device,
                )
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=dense_mask,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )
                return out, _make_aux()
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                scale=scale,
                enable_gqa=enable_gqa,
            )
            return out, _make_aux()

    def _eager_create_block_mask(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("separate_full_blocks", None)
        kwargs["_compile"] = False
        return create_block_mask(*args, **kwargs)

    active_regions = tuple(r for r in regions if r in _LOCAL_COMPILE_CALLBACKS)
    orig_flex = attn_mod.FlexInnerAttention.__dict__.get("_compiled_flex_attn")
    orig_bm = attn_mod._compiled_create_block_mask
    try:
        _RecordFunctionCompileConfig(regions=list(active_regions)).apply()
        attn_mod.FlexInnerAttention._compiled_flex_attn = staticmethod(_eager_record_flex_attn)
        attn_mod._compiled_create_block_mask = _eager_create_block_mask
        yield active_regions + ("flex_attention",)
    finally:
        LocalCompileConfig(regions=[]).apply()
        if orig_flex is not None:
            attn_mod.FlexInnerAttention._compiled_flex_attn = orig_flex
        attn_mod._compiled_create_block_mask = orig_bm


@contextmanager
def _scoped_fake_remat_placeholders() -> Iterator[None]:
    """Allow ``torch_remat`` zero-HBM saved-output placeholders to operate on FakeTensors."""
    import torch
    from torch._guards import detect_fake_mode
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.utils._python_dispatch import _disable_current_modes
    import torch_remat._placeholder as remat_ph

    orig_make = remat_ph._make_placeholder_tensor
    orig_is = remat_ph._is_placeholder
    orig_msg = remat_ph._placeholder_message

    def _make_ph(metadata: Any, message: str, *, requires_grad: bool = False) -> Any:
        fake_mode = detect_fake_mode()
        if fake_mode is not None:
            with _disable_current_modes():
                with fake_mode:
                    tensor = torch.empty_strided(
                        metadata.shape,
                        metadata.stride,
                        dtype=metadata.dtype,
                        device=metadata.device,
                        requires_grad=requires_grad,
                    )
            tensor._autotango_remat_ph = True
            tensor._autotango_remat_msg = message
            return tensor
        return orig_make(metadata, message, requires_grad=requires_grad)

    def _is_ph(tensor: Any) -> bool:
        if isinstance(tensor, FakeTensor):
            return bool(getattr(tensor, "_autotango_remat_ph", False))
        return orig_is(tensor)

    def _ph_msg(tensor: Any) -> str:
        if isinstance(tensor, FakeTensor) and getattr(tensor, "_autotango_remat_ph", False):
            return str(getattr(tensor, "_autotango_remat_msg", ""))
        return orig_msg(tensor)

    with ExitStack() as stack:
        for mod in list(sys.modules.values()):
            mod_name = getattr(mod, "__name__", "")
            if mod is None or not (mod_name == "torch_remat" or mod_name.startswith("torch_remat.")):
                continue
            if hasattr(mod, "_make_placeholder_tensor"):
                stack.enter_context(mock_patch.object(mod, "_make_placeholder_tensor", _make_ph))
            if hasattr(mod, "_is_placeholder"):
                stack.enter_context(mock_patch.object(mod, "_is_placeholder", _is_ph))
            if hasattr(mod, "_placeholder_message"):
                stack.enter_context(mock_patch.object(mod, "_placeholder_message", _ph_msg))
        yield


def _build_qwen3_4b_config(qwen3_flavors: Any, *, layers: int, seq_len: int) -> Any:
    from torchtitan.config.parallelism import ParallelismConfig

    cfg = qwen3_flavors._4b("flex", seq_len=seq_len, parallelism=ParallelismConfig())
    if layers <= len(cfg.layers):
        selected = list(cfg.layers[:layers])
    else:
        selected = list(cfg.layers)
        template = cfg.layers[-1]
        while len(selected) < layers:
            selected.append(copy.deepcopy(template))
    return dataclasses.replace(cfg, layers=selected)


def _apply_selective_checkpoint(model: Any) -> None:
    from torchtitan.distributed.activation_remat import ActivationRematConfig

    ActivationRematConfig(save_regions=list(_SELECTIVE_REMAT_SAVE_REGIONS)).apply(model)


def _upgrade_live_model_modules(
    model: Any,
    active: Tuple[str, ...],
    rms_mod: Any,
    rope_mod: Any,
    swiglu_mod: Any,
    stack: ExitStack,
) -> None:
    """Install requested TorchTitan-NPU overrides onto an already-instantiated Qwen3Model."""
    from torchtitan.config import derive
    from torchtitan.models.common.activation import SwiGLU
    from torchtitan.models.common.nn_modules import RMSNorm
    from torchtitan.models.common.rope import CosSinRoPE

    active_set = set(active)

    if "rmsnorm" in active_set:
        def _swap_rms(parent: Any, attr: str) -> None:
            cur = getattr(parent, attr, None)
            if cur is None or isinstance(cur, rms_mod.AscRMSNorm) or not isinstance(cur, RMSNorm):
                return
            norm_dim = (
                cur.normalized_shape[0]
                if isinstance(cur.normalized_shape, tuple) and len(cur.normalized_shape) == 1
                else cur.normalized_shape
            )
            asc_cfg = rms_mod.AscRMSNorm.Config(
                normalized_shape=norm_dim,
                eps=cur.eps,
                elementwise_affine=cur.elementwise_affine,
            )
            replacement = asc_cfg.build()
            if cur.elementwise_affine:
                replacement.weight = cur.weight
            else:
                replacement._buffers["weight"] = cur.weight
            stack.callback(setattr, parent, attr, cur)
            setattr(parent, attr, replacement)

        _swap_rms(model, "norm")
        for block in model.layers.values():
            _swap_rms(block, "attention_norm")
            _swap_rms(block, "ffn_norm")
            attn = getattr(block, "attention", None)
            if attn is not None:
                _swap_rms(attn, "q_norm")
                _swap_rms(attn, "k_norm")

    if "rope" in active_set:
        for block in model.layers.values():
            attn = getattr(block, "attention", None)
            cur_rope = getattr(attn, "rope", None) if attn is not None else None
            if (
                cur_rope is None
                or isinstance(cur_rope, rope_mod.AscCosSinRoPE)
                or not isinstance(cur_rope, CosSinRoPE)
            ):
                continue
            asc_rope = derive(cur_rope.config, rope_mod.AscCosSinRoPE.Config).build()
            asc_rope.cache = cur_rope.cache
            stack.callback(setattr, attn, "rope", cur_rope)
            attn.rope = asc_rope
        if hasattr(model, "_tie_rope_caches"):
            model._tie_rope_caches()

    if "swiglu" in active_set:
        for block in model.layers.values():
            ffn = getattr(block, "feed_forward", None)
            cur_act = getattr(ffn, "activation_fn", None) if ffn is not None else None
            if (
                cur_act is None
                or isinstance(cur_act, swiglu_mod.AscSwiGLU)
                or not isinstance(cur_act, SwiGLU)
            ):
                continue
            limit = float(getattr(cur_act, "swiglu_limit", 0.0) or 0.0)
            asc_act = swiglu_mod.AscSwiGLU.Config(swiglu_limit=limit).build()
            stack.callback(setattr, ffn, "activation_fn", cur_act)
            ffn.activation_fn = asc_act

    if "checkpoint" in active_set:
        already_ckpt = all(
            bool(getattr(block, "_remat_block_fqn", "")) for block in model.layers.values()
        )
        if not already_ckpt:
            orig_forwards = [
                (
                    block,
                    block.__dict__.get("forward"),
                    block._remat_block_fqn,
                    [
                        (m, m._remat_module_fqn, m._remat_save_patterns, m._remat_recompute_patterns)
                        for _, m in block.named_modules()
                        if hasattr(m, "_remat_module_fqn")
                    ],
                )
                for block in model.layers.values()
            ]

            def _restore_ckpt() -> None:
                for block, saved_fwd, blk_fqn, sub_states in orig_forwards:
                    if saved_fwd is None:
                        block.__dict__.pop("forward", None)
                    else:
                        block.forward = saved_fwd
                    block._remat_block_fqn = blk_fqn
                    for m, m_fqn, m_save, m_rec in sub_states:
                        m._remat_module_fqn = m_fqn
                        m._remat_save_patterns = m_save
                        m._remat_recompute_patterns = m_rec

            stack.callback(_restore_ckpt)
            _apply_selective_checkpoint(model)

    old_skip = getattr(model, "_skip_lm_head", False)
    stack.callback(setattr, model, "_skip_lm_head", old_skip)
    model._skip_lm_head = "chunk_loss" in active_set


@contextmanager
def hardware_patches(
    patches: Iterable[str] = (),
    *,
    model: Optional[Any] = None,
    config: Optional[Any] = None,
) -> Iterator[Dict[str, Any]]:
    """Install real TorchTitan-NPU framework patches for hardware execution.

    Contains zero virtual runtime imports (no ``VirtualNPUShim``, ``FakeHCCLContext``,
    ``VirtualDispatchMode``, or ``FakeTensorMode``).
    """
    active = _normalize_patches(patches)
    import torch
    import torch.nn.functional as F

    (_, _), rms_mod, rope_mod, swiglu_mod = _load_upstream_modules()

    with ExitStack() as stack:
        stack.callback(rope_mod._INTERLEAVED_CACHE_POOL.clear)

        if "swiglu" in active:
            has_real_cann = False
            try:
                swiglu_mod._ensure_cann_ops_loaded()
                has_real_cann = hasattr(torch.ops, "cann_ops_nn") and hasattr(
                    torch.ops.cann_ops_nn, "swiglu_group"
                )
            except Exception:
                has_real_cann = False

            if not has_real_cann:
                cann_ns = ModuleType("cann_ops_nn")

                class _HardwareSwigluFallback:
                    @staticmethod
                    def default(
                        h: Any,
                        weight: Optional[Any] = None,
                        group_index: Optional[Any] = None,
                        clamp_limit: float = -1.0,
                    ) -> Any:
                        del group_index
                        npu_mod = sys.modules.get("torch_npu")
                        if (
                            npu_mod is not None
                            and hasattr(npu_mod, "npu_swiglu")
                            and getattr(h.device, "type", "") == "npu"
                            and (clamp_limit is None or float(clamp_limit) <= 0.0)
                            and weight is None
                        ):
                            return npu_mod.npu_swiglu(h, dim=-1)
                        if h.device.type != "cpu":
                            raise RuntimeError("CANN SwigluGroup or npu_swiglu required")
                        gate, up = h.chunk(2, dim=-1)
                        if clamp_limit is not None and float(clamp_limit) > 0.0:
                            lim = float(clamp_limit)
                            gate = gate.clamp(max=lim)
                            up = up.clamp(min=-lim, max=lim)
                        out = F.silu(gate) * up
                        if weight is not None:
                            out = out * weight.to(out.dtype)
                        return out

                cann_ns.swiglu_group = _HardwareSwigluFallback()
                stack.enter_context(mock_patch.object(torch.ops, "cann_ops_nn", cann_ns, create=True))

        if config is not None:
            _apply_config_patches(cfg=config, active=active, swiglu_mod=swiglu_mod, stack=stack, allow_missing_cann=True)

        regions = (
            getattr(getattr(model, "config", config), "local_compile", None).regions
            if getattr(getattr(model, "config", config), "local_compile", None) is not None
            else ("fused_binary_activation", "rope", "fp32_to_bf16_split", "score_scale", "residual_sum_and_norm")
        )
        marked_regions = stack.enter_context(_scoped_record_function_regions(regions))

        if model is not None:
            _upgrade_live_model_modules(model, active, rms_mod, rope_mod, swiglu_mod, stack)

        yield {
            "patches": list(active),
            "record_function_regions": list(marked_regions),
        }


def hardware_step(
    model: Any,
    tokens: Any,
    labels: Any,
    patches: Iterable[str] = (),
    *,
    world_size: Optional[int] = None,
    chunks: int = 4,
) -> Any:
    """Execute one real TorchTitan-NPU training step without any virtual runtime imports."""
    active = _normalize_patches(patches)
    _validate_positive_int("chunks", chunks, minimum=1)

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    from .upstream_training import chunked_loss, train_step

    if world_size is None:
        resolved_world_size = dist.get_world_size() if dist.is_initialized() else 1
    else:
        resolved_world_size = _validate_positive_int("world_size", world_size, minimum=1)

    flat_tokens = tokens.reshape(-1)
    flat_labels = labels.reshape(-1)
    if flat_tokens.numel() != flat_labels.numel() or flat_tokens.numel() < 1:
        raise ValueError("tokens and labels must be non-empty and have matching token count")

    seq_len = int(flat_tokens.numel())
    positions = torch.arange(seq_len, device=flat_tokens.device, dtype=torch.int64)

    with hardware_patches(active, model=model):
        attention_metadata = (
            model._get_attention_metadata(positions)
            if hasattr(model, "_get_attention_metadata")
            else None
        )
        use_chunk_loss = "chunk_loss" in active

        def loss_fn() -> Any:
            out = model(flat_tokens, positions, attention_metadata)
            if use_chunk_loss:
                eff_chunks = min(int(chunks), seq_len)
                return chunked_loss(
                    out,
                    model.lm_head.weight,
                    model.lm_head.bias,
                    flat_labels,
                    chunks=eff_chunks,
                )
            logits = out.float() if out.dtype in (torch.bfloat16, torch.float16) else out
            return F.cross_entropy(logits, flat_labels, ignore_index=-100)

        return train_step(
            model,
            loss_fn,
            overlap=("overlap" in active),
            world_size=resolved_world_size,
            tape=None,
        )


def _verify_applied_virtual_patches(
    model: Any,
    tape: Any,
    active: Tuple[str, ...],
    rms_mod: Any,
    rope_mod: Any,
    swiglu_mod: Any,
    chunk_calls: int,
    remat_recomputed: int,
     VirtualOpEvent: Any,
    VirtualCommEvent: Any,
) -> List[str]:
    """Verify from live module types and EventTape events which patches were demonstrably active."""
    active_set = set(active)
    step1_ops = [e for e in tape.events if isinstance(e, VirtualOpEvent) and e.step >= 1]
    step1_comms = [e for e in tape.events if isinstance(e, VirtualCommEvent) and e.step >= 1]
    applied: List[str] = []

    if "rmsnorm" in active_set:
        norms_ok = isinstance(model.norm, rms_mod.AscRMSNorm) and all(
            isinstance(blk.attention_norm, rms_mod.AscRMSNorm)
            and isinstance(blk.ffn_norm, rms_mod.AscRMSNorm)
            and isinstance(blk.attention.q_norm, rms_mod.AscRMSNorm)
            and isinstance(blk.attention.k_norm, rms_mod.AscRMSNorm)
            for blk in model.layers.values()
        )
        events_ok = any(e.name == "npu_rms_norm" for e in step1_ops) and any(
            e.name == "npu_rms_norm_backward" for e in step1_ops
        )
        if norms_ok and events_ok:
            applied.append("rmsnorm")

    if "rope" in active_set:
        ropes_ok = all(
            isinstance(blk.attention.rope, rope_mod.AscCosSinRoPE) for blk in model.layers.values()
        )
        events_ok = any(e.name == "npu_rotary_mul" for e in step1_ops) and any(
            e.name == "npu_rotary_mul_backward" for e in step1_ops
        )
        if ropes_ok and events_ok:
            applied.append("rope")

    if "swiglu" in active_set:
        swiglu_ok = all(
            isinstance(blk.feed_forward.activation_fn, swiglu_mod.AscSwiGLU)
            for blk in model.layers.values()
        )
        events_ok = any(e.name == "npu_swiglu" for e in step1_ops) and any(
            e.name == "npu_swiglu_backward" for e in step1_ops
        )
        if swiglu_ok and events_ok:
            applied.append("swiglu")

    if "chunk_loss" in active_set:
        if bool(getattr(model, "_skip_lm_head", False)) and chunk_calls >= 1:
            applied.append("chunk_loss")

    if "overlap" in active_set:
        opt_state = getattr(model, "_autotango_adamw", None)
        has_shards = opt_state is not None and bool(getattr(opt_state, "shards", None))
        has_rs = any(e.name == "reduce_scatter_tensor" and e.async_op for e in step1_comms)
        has_ag = any(e.name == "all_gather_into_tensor" and e.async_op for e in step1_comms)
        if has_shards and has_rs and has_ag:
            applied.append("overlap")

    if "checkpoint" in active_set:
        blocks_wrapped = all(
            bool(getattr(blk, "_remat_block_fqn", "")) for blk in model.layers.values()
        )
        if blocks_wrapped and remat_recomputed >= len(model.layers):
            applied.append("checkpoint")

    return applied


def run_step(
    patches: Iterable[str] = (),
    *,
    layers: int = 2,
    seq_len: int = 1024,
    world_size: int = 8,
) -> Tuple[Any, Dict[str, Any]]:
    """Run one virtual causal training step of real TorchTitan Qwen3-4B with TorchTitan-NPU patches."""
    active = _normalize_patches(patches)
    n_layers = _validate_positive_int("layers", layers, minimum=1)
    n_seq = _validate_positive_int("seq_len", seq_len, minimum=1)
    n_world = _validate_positive_int("world_size", world_size, minimum=1)
    if "overlap" in active and n_world < 2:
        raise ValueError("overlap patch requires world_size >= 2")

    import torch
    import torch.nn.functional as F
    import torch_remat as remat

    from .contracts import EventTape, VirtualCommEvent, VirtualOpEvent
    from .dispatch_interceptor import VirtualDispatchMode
    from .fake_hccl import FakeHCCLContext
    from .npu_shim import VirtualNPUShim
    from .upstream_training import chunked_loss, train_step

    (qwen3_model_mod, qwen3_flavors), rms_mod, rope_mod, swiglu_mod = _load_upstream_modules()
    tape = EventTape()

    with ExitStack() as stack:
        stack.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        stack.callback(rope_mod._INTERLEAVED_CACHE_POOL.clear)
        stack.enter_context(_scoped_fake_remat_placeholders())

        cfg = _build_qwen3_4b_config(qwen3_flavors, layers=n_layers, seq_len=n_seq)
        _apply_config_patches(
            cfg=cfg,
            active=active,
            swiglu_mod=swiglu_mod,
            stack=stack,
            allow_missing_cann=True,
        )

        marked_regions = stack.enter_context(
            _scoped_record_function_regions(cfg.local_compile.regions)
        )

        # Bridge cann_ops_nn.swiglu_group.default to VirtualNPUShim.npu_swiglu inside virtual context.
        cann_ns = ModuleType("cann_ops_nn")

        class _VirtualSwigluOp:
            @staticmethod
            def default(
                h: Any,
                weight: Optional[Any] = None,
                group_index: Optional[Any] = None,
                clamp_limit: float = -1.0,
            ) -> Any:
                del group_index
                out = _TORCH_NPU_PROXY.npu_swiglu(h, dim=-1)
                if clamp_limit is not None and float(clamp_limit) > 0.0:
                    out = out.clamp(min=-float(clamp_limit), max=float(clamp_limit))
                if weight is not None:
                    out = out * weight.to(out.dtype)
                return out

        cann_ns.swiglu_group = _VirtualSwigluOp()
        stack.enter_context(mock_patch.object(torch.ops, "cann_ops_nn", cann_ns, create=True))

        # Enter VirtualNPUShim, FakeHCCLContext, and VirtualDispatchMode (which owns FakeTensorMode)
        # at step=0 so model parameters, buffers, and tokens are constructed in the virtual context.
        stack.enter_context(VirtualNPUShim(tape))
        stack.enter_context(FakeHCCLContext(tape, world_size=n_world))
        stack.enter_context(VirtualDispatchMode(tape))

        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = cfg.build()
        finally:
            torch.set_default_dtype(old_dtype)

        if not isinstance(model, qwen3_model_mod.Qwen3Model):
            raise RuntimeError(f"expected Qwen3Model instance, got {type(model)!r}")

        model.init_states(buffer_device=torch.device("cpu"))
        if model.tok_embeddings.weight is not model.lm_head.weight:
            raise RuntimeError("Qwen3-4B embeddings and lm_head must remain tied")

        remat_recomputed = 0
        if "checkpoint" in active:
            _apply_selective_checkpoint(model)
            for blk in model.layers.values():
                def _count_recompute(_mod: Any, _inp: Any) -> None:
                    nonlocal remat_recomputed
                    if remat.is_recomputing():
                        remat_recomputed += 1

                blk.attention_norm.register_forward_pre_hook(_count_recompute)

        use_chunk_loss = "chunk_loss" in active
        model._skip_lm_head = use_chunk_loss

        # Fixed batch=1 causal next-token stream constructed in step=0.
        token_stream = torch.randint(0, cfg.vocab_size, (n_seq + 1,), dtype=torch.int64)
        tokens = token_stream[:-1]
        labels = token_stream[1:]
        positions = torch.arange(n_seq, dtype=torch.int64)
        attention_metadata = model._get_attention_metadata(positions)

        chunk_calls = 0

        def loss_fn() -> Any:
            nonlocal chunk_calls
            out = model(tokens, positions, attention_metadata)
            if use_chunk_loss:
                chunk_calls += 1
                return chunked_loss(
                    out,
                    model.lm_head.weight,
                    model.lm_head.bias,
                    labels,
                    chunks=min(4, n_seq),
                )
            return F.cross_entropy(out.float(), labels, ignore_index=-100)

        train_step(
            model,
            loss_fn,
            overlap=("overlap" in active),
            world_size=n_world,
            tape=tape,
        )

        param_count = int(sum(p.numel() for p in model.parameters()))
        applied = _verify_applied_virtual_patches(
            model=model,
            tape=tape,
            active=active,
            rms_mod=rms_mod,
            rope_mod=rope_mod,
            swiglu_mod=swiglu_mod,
            chunk_calls=chunk_calls,
            remat_recomputed=remat_recomputed,
            VirtualOpEvent=VirtualOpEvent,
            VirtualCommEvent=VirtualCommEvent,
        )

    # Ensure zero artificial graph credit on tape.info.
    if tape.info.get("graph"):
        raise RuntimeError("unexpected graph discount")

    record_events = sum(
        isinstance(ev, VirtualOpEvent)
        and ev.step >= 1
        and ev.name.startswith("profiler._record_function_")
        for ev in tape.events
    )

    info_dict: Dict[str, Any] = {
        "framework": "torchtitan_npu",
        "model_module": type(model).__module__,
        "model_class": type(model).__name__,
        "param_count": param_count,
        "layers": n_layers,
        "seq_len": n_seq,
        "world_size": n_world,
        "patches": list(active),
        "applied": list(applied),
        "tied_embeddings": True,
        "batch_size": 1,
        "dtype": "bfloat16",
        "hidden_size": int(cfg.dim),
        "intermediate_size": int(_QWEN3_4B_SPEC["intermediate_size"]),
        "num_heads": int(_QWEN3_4B_SPEC["num_heads"]),
        "num_kv_heads": int(_QWEN3_4B_SPEC["num_kv_heads"]),
        "head_dim": int(_QWEN3_4B_SPEC["head_dim"]),
        "vocab_size": int(cfg.vocab_size),
        "record_function_regions": list(marked_regions),
        "record_function_events": int(record_events),
        "dependencies": dict(_REQUIRED_DEPS),
    }
    return tape, info_dict


@contextmanager
def _scoped_cpu_fp64_npu_references() -> Iterator[Dict[str, int]]:
    """Install honest CPU FP64 mathematical references for NPU-only operators during tiny_gate."""
    import torch
    import torch.nn.functional as F

    call_counts = {"npu_rms_norm": 0, "npu_rotary_mul": 0, "swiglu_group": 0}

    cpu_npu = ModuleType("torch_npu")
    cpu_npu.__spec__ = importlib.machinery.ModuleSpec("torch_npu", loader=None)
    cpu_sub = ModuleType("torch_npu.npu")
    cpu_sub.is_available = lambda: False
    cpu_sub.current_device = lambda: 0
    cpu_npu.npu = cpu_sub

    def _ref_npu_rms_norm(x: Any, gamma: Any, epsilon: float = 1e-6) -> Tuple[Any, Any]:
        call_counts["npu_rms_norm"] += 1
        x64 = x.to(torch.float64)
        rstd = torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + float(epsilon))
        out = (x64 * rstd * gamma.to(torch.float64)).to(x.dtype)
        return out, rstd.to(torch.float32)

    def _ref_npu_rotary_mul(
        x: Any,
        cos: Any,
        sin: Any,
        rotary_mode: str = "half",
    ) -> Any:
        call_counts["npu_rotary_mul"] += 1
        # Match upstream tensor compute dtype (AscCosSinRoPE upcasts activations via x.float()
        # while CosSinRoPE rotates query.float() against fp32 cos/sin tables).
        c = cos.to(x.dtype)
        s = sin.to(x.dtype)
        if rotary_mode == "interleave":
            rotated = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
        elif rotary_mode == "half":
            half = x.shape[-1] // 2
            rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        else:
            raise ValueError(f"unsupported rotary_mode: {rotary_mode!r}")
        return x * c + rotated * s

    cpu_npu.npu_rms_norm = _ref_npu_rms_norm
    cpu_npu.npu_rotary_mul = _ref_npu_rotary_mul

    cann_ns = ModuleType("cann_ops_nn")

    class _CpuSwigluRef:
        @staticmethod
        def default(
            h: Any,
            weight: Optional[Any] = None,
            group_index: Optional[Any] = None,
            clamp_limit: float = -1.0,
        ) -> Any:
            del group_index
            call_counts["swiglu_group"] += 1
            gate, up = h.chunk(2, dim=-1)
            if clamp_limit is not None and float(clamp_limit) > 0.0:
                lim = float(clamp_limit)
                gate = gate.clamp(max=lim)
                up = up.clamp(min=-lim, max=lim)
            out = F.silu(gate) * up
            if weight is not None:
                out = out * weight.to(out.dtype)
            return out

    cann_ns.swiglu_group = _CpuSwigluRef()

    with ExitStack() as stack:
        sentinel = object()
        prev_npu = sys.modules.get("torch_npu", sentinel)
        if prev_npu is sentinel:
            stack.callback(sys.modules.pop, "torch_npu", None)
        else:
            stack.callback(sys.modules.__setitem__, "torch_npu", prev_npu)
        sys.modules["torch_npu"] = cpu_npu
        stack.enter_context(mock_patch.object(torch.ops, "cann_ops_nn", cann_ns, create=True))
        yield call_counts


def _build_tiny_qwen3_config(qwen3_model_mod: Any, qwen3_flavors: Any) -> Any:
    """Build a compact 2-layer real Qwen3Model.Config with tied embeddings for CPU FP64 verification."""
    from torchtitan.models.common import CosSinRoPE, Linear, VocabParallelEmbedding
    from torchtitan.models.common.decoder_sharding import (
        lm_head_sharding_config,
        norm_sharding_config,
        token_embedding_sharding_config,
    )

    dim = 64
    head_dim = 16
    n_layers = 2
    vocab_size = 128
    seq_len = 32
    return qwen3_model_mod.Qwen3Model.Config(
        max_context_length=seq_len,
        vocab_size=vocab_size,
        dim=dim,
        norm=qwen3_flavors._qwen3_norm(
            dim,
            sharding_config=norm_sharding_config(enable_sp=False),
        ),
        enable_weight_tying=True,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=qwen3_flavors._EMBEDDING_SKIP_INIT,
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=qwen3_flavors._LINEAR_INIT,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=qwen3_flavors._build_qwen3_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=4,
            n_kv_heads=2,
            head_dim=head_dim,
            hidden_dim=128,
            attn_backend="flex",
            rope=CosSinRoPE.Config(
                dim=head_dim,
                max_context_length=seq_len,
                theta=1000000.0,
            ),
            enable_sp=False,
        ),
    )


def tiny_gate(
    patches: Iterable[str] = (),
    *,
    corrupt: bool = False,
) -> Dict[str, Any]:
    """Independently execute CPU FP64 forward, backward, and AdamW equivalence gate on real Qwen3Model."""
    if not isinstance(corrupt, bool):
        raise ValueError(f"corrupt must be bool, got {corrupt!r}")
    active = _normalize_patches(patches)

    import torch
    import torch.nn.functional as F
    import torch_remat as remat

    from .upstream_training import chunked_loss

    (qwen3_model_mod, qwen3_flavors), rms_mod, rope_mod, swiglu_mod = _load_upstream_modules()

    with ExitStack() as stack:
        stack.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(29)
        stack.callback(rope_mod._INTERLEAVED_CACHE_POOL.clear)
        call_counts = stack.enter_context(_scoped_cpu_fp64_npu_references())

        base_cfg = _build_tiny_qwen3_config(qwen3_model_mod, qwen3_flavors)
        stack.enter_context(_scoped_record_function_regions(base_cfg.local_compile.regions))

        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            # 1. Baseline unpatched real Qwen3Model in FP64
            base_model = base_cfg.build()
            base_model.init_states(buffer_device=torch.device("cpu"))
            initial_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

            token_stream = torch.randint(0, base_cfg.vocab_size, (33,), dtype=torch.int64)
            tokens = token_stream[:-1]
            labels = token_stream[1:]
            positions = torch.arange(32, dtype=torch.int64)

            base_meta = base_model._get_attention_metadata(positions)
            base_opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3, foreach=False)
            base_opt.zero_grad(set_to_none=True)
            base_logits = base_model(tokens, positions, base_meta)
            base_loss = F.cross_entropy(base_logits, labels, ignore_index=-100)
            base_loss.backward()
            base_grads = [p.grad.detach().clone() for p in base_model.parameters()]
            base_opt.step()
            base_updated = [p.detach().clone() for p in base_model.parameters()]

            # 2. Candidate patched real Qwen3Model in FP64 from identical weights
            cand_cfg = _build_tiny_qwen3_config(qwen3_model_mod, qwen3_flavors)
            _apply_config_patches(
                cfg=cand_cfg,
                active=active,
                swiglu_mod=swiglu_mod,
                stack=stack,
                allow_missing_cann=True,
            )
            cand_model = cand_cfg.build()
            cand_model.init_states(buffer_device=torch.device("cpu"))
            cand_model.load_state_dict(initial_state)

            remat_recomputed = 0
            if "checkpoint" in active:
                _apply_selective_checkpoint(cand_model)
                for blk in cand_model.layers.values():
                    def _count_recompute(_mod: Any, _inp: Any) -> None:
                        nonlocal remat_recomputed
                        if remat.is_recomputing():
                            remat_recomputed += 1

                    blk.attention_norm.register_forward_pre_hook(_count_recompute)

            use_chunk_loss = "chunk_loss" in active
            cand_model._skip_lm_head = use_chunk_loss
            cand_meta = cand_model._get_attention_metadata(positions)
            cand_model.zero_grad(set_to_none=True)

            cand_out = cand_model(tokens, positions, cand_meta)
            if corrupt:
                # Deliberate numerical corruption affecting loss, every parameter gradient, and update.
                cand_out = cand_out * -0.5 + 0.25

            if use_chunk_loss:
                cand_loss = chunked_loss(
                    cand_out,
                    cand_model.lm_head.weight,
                    cand_model.lm_head.bias,
                    labels,
                    chunks=4,
                )
            else:
                cand_loss = F.cross_entropy(cand_out, labels, ignore_index=-100)

            cand_loss.backward()
            cand_grads = [p.grad.detach().clone() for p in cand_model.parameters()]

            sharded_update_used = False
            if "overlap" in active:
                # CPU single-rank partitioned AdamW equivalence (no fake communication).
                partitions = 4
                for p in cand_model.parameters():
                    shards = []
                    for s_data, s_grad in zip(
                        p.detach().view(partitions, -1),
                        p.grad.detach().view(partitions, -1),
                    ):
                        sp = torch.nn.Parameter(s_data.clone())
                        sp.grad = s_grad.clone()
                        shard_opt = torch.optim.AdamW([sp], lr=1e-3, foreach=False)
                        shard_opt.step()
                        shards.append(sp.detach())
                    p.data.copy_(torch.cat(shards, dim=0).view_as(p))
                sharded_update_used = True
            else:
                cand_opt = torch.optim.AdamW(cand_model.parameters(), lr=1e-3, foreach=False)
                cand_opt.step()

            cand_updated = [p.detach().clone() for p in cand_model.parameters()]
        finally:
            torch.set_default_dtype(old_dtype)

    loss_diff = float(abs(base_loss.item() - cand_loss.item()))
    grad_diff = float(
        max((a - b).abs().max().item() for a, b in zip(base_grads, cand_grads))
    )
    update_diff = float(
        max((a - b).abs().max().item() for a, b in zip(base_updated, cand_updated))
    )

    applied: List[str] = []
    if "rmsnorm" in active and isinstance(cand_model.norm, rms_mod.AscRMSNorm) and call_counts["npu_rms_norm"] > 0:
        applied.append("rmsnorm")
    if "rope" in active and call_counts["npu_rotary_mul"] > 0:
        applied.append("rope")
    if "swiglu" in active and call_counts["swiglu_group"] > 0:
        applied.append("swiglu")
    if "chunk_loss" in active and bool(cand_model._skip_lm_head):
        applied.append("chunk_loss")
    if "overlap" in active and sharded_update_used:
        applied.append("overlap")
    if "checkpoint" in active and remat_recomputed >= len(cand_model.layers):
        applied.append("checkpoint")

    tol = 1e-10
    passed = bool(set(active) == set(applied) and loss_diff <= tol and grad_diff <= tol and update_diff <= tol)

    return {
        "passed": passed,
        "loss_diff": loss_diff,
        "grad_diff": grad_diff,
        "update_diff": update_diff,
        "tolerance": tol,
        "corrupt": bool(corrupt),
        "patches": list(active),
        "applied": applied,
        "dtype": "float64",
        "scope": "cpu_fp64_single_rank_equivalent",
        "communication": "none_cpu_independent_adamw",
        "verified_npu": False,
        "model_module": type(cand_model).__module__,
        "model_class": type(cand_model).__name__,
        "npu_operator_references": {
            "rmsnorm": "cpu_fp64_math_reference_for_torch_npu.npu_rms_norm",
            "rope": "cpu_fp64_math_reference_for_torch_npu.npu_rotary_mul",
            "swiglu": "cpu_fp64_math_reference_for_cann_ops_nn.swiglu_group",
        },
    }


__all__ = [
    "PATCHES",
    "available",
    "deployment",
    "hardware_patches",
    "hardware_step",
    "run_step",
    "tiny_gate",
]
