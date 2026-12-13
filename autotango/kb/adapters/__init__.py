"""Backend Projection Adapters: CanonicalScheduleIR -> TileLang / Triton / AscendNPU-IR."""
from __future__ import annotations

from typing import Dict, Type

from autotango.kb.adapters.ascend_npu_ir_adapter import AscendNPUIRAdapter
from autotango.kb.adapters.base import BackendAdapter, ProjectedArtifact
from autotango.kb.adapters.tilelang_adapter import TileLangAdapter
from autotango.kb.adapters.triton_adapter import TritonAdapter

ADAPTER_REGISTRY: Dict[str, Type[BackendAdapter]] = {
    "tilelang": TileLangAdapter,
    "tl": TileLangAdapter,
    "triton": TritonAdapter,
    "ascend_npu_ir": AscendNPUIRAdapter,
    "bishengir": AscendNPUIRAdapter,
}


def get_backend_adapter(backend: str) -> BackendAdapter:
    key = backend.strip().lower()
    if key not in ADAPTER_REGISTRY:
        raise KeyError(
            f"Unsupported backend '{backend}'. Choose from: ['tilelang', 'triton', 'ascend_npu_ir']"
        )
    return ADAPTER_REGISTRY[key]()


__all__ = [
    "BackendAdapter",
    "ProjectedArtifact",
    "TileLangAdapter",
    "TritonAdapter",
    "AscendNPUIRAdapter",
    "get_backend_adapter",
]
