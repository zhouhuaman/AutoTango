"""Optional V1.5 virtual profiling. Importing this package never initializes torch."""
from importlib import import_module

from .contracts import (BottleneckAttribution, EventTape, EvolutionFeedbackHints,
                        MemoryReport, RuntimeConfig, TinyNumericalReport, V15VerificationResult,
                        VirtualAllocEvent, VirtualCommEvent, VirtualOpEvent,
                        VirtualProfileReport, VirtualSyncEvent)

_MODULES = {
    "VirtualNPUShim": "npu_shim", "VirtualDispatchMode": "dispatch_interceptor",
    "FakeHCCLContext": "fake_hccl", "NPUCachingAllocatorReplay": "allocator_replay",
    "VirtualAscendProfiler": "virtual_profiler", "RealFrameworkVirtualRunner": "framework_runner",
    "TinyNumericalGate": "tiny_numerical_gate", "HardwareOpLUT": "op_lut",
    "V15VirtualRuntimeVerifier": "v15_verifier",
}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    return getattr(import_module("." + _MODULES[name], __name__), name)
