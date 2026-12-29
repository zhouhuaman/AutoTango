"""Typed online-RL plans. Rank IDs are local ordinals, never host identifiers."""

from dataclasses import dataclass, replace

from autotango.serving.contracts import task_metadata


@dataclass(frozen=True)
class RLWorkloadSpec:
    code: str
    framework: str
    model: str
    npus: int
    scope: str
    algorithm: str
    actor_b: float
    critic_b: float
    updates: int = 8
    groups: int = 8
    responses: int = 4
    prompt_tokens: int = 256
    response_lengths: tuple[int, ...] = ()

    @property
    def batch_size(self):
        return self.groups * self.responses

    @classmethod
    def for_task(cls, code):
        if code not in ("R01", "R02", "R03", "R04", "R05"):
            raise ValueError("not an RL task")
        t = task_metadata(code)
        ppo = code == "R03"
        return cls(
            code,
            t["framework"],
            t["model"],
            t["npus"],
            t["scope"],
            "PPO" if ppo else "GRPO",
            {"R01": 0.6, "R04": 1.2}.get(code, 1.7),
            0.6 if ppo else 0,
            groups=32 if ppo else 8,
            responses=1 if ppo else 4,
        )


@dataclass(frozen=True)
class RolePlacementIR:
    actor: tuple[int, ...] = (0,)
    rollout: tuple[int, ...] = (0,)
    ref: tuple[int, ...] = (0,)
    critic: tuple[int, ...] = ()
    rm: tuple[int, ...] = ()

    @property
    def colocated(self):
        return bool(set(self.actor).intersection(self.rollout))


@dataclass(frozen=True)
class WeightRefitIR:
    transport: str = "ray"
    refresh_every: int = 1

    def __post_init__(self):
        if self.transport not in ("ray", "hybrid3d", "hccl", "ipc"):
            raise ValueError("unknown weight transport")
        if self.refresh_every < 1:
            raise ValueError("invalid refresh interval")


@dataclass(frozen=True)
class RolloutEngineIR:
    backend: str = "vllm_ascend"
    tp: int = 1
    lpt: bool = False
    lanes: int = 8

    def __post_init__(self):
        if (
            self.backend not in ("vllm_ascend", "ascend_decoder")
            or self.tp not in (1, 2)
            or self.lanes < 1
        ):
            raise ValueError("invalid rollout engine")


@dataclass(frozen=True)
class TrainUpdateIR:
    fsdp2: bool = True
    packed_rmpad: bool = False
    fused_gae_kl: bool = False
    fused_optimizer: bool = False
    reset_conv_state: bool = True


@dataclass(frozen=True)
class MemoryLifecycleIR:
    sleep_kv: bool = True
    optimizer_offload: bool = False


@dataclass(frozen=True)
class RLFSIR:
    placement: RolePlacementIR = RolePlacementIR()
    refit: WeightRefitIR = WeightRefitIR()
    rollout: RolloutEngineIR = RolloutEngineIR()
    train: TrainUpdateIR = TrainUpdateIR()
    memory: MemoryLifecycleIR = MemoryLifecycleIR()

    @classmethod
    def baseline(cls, code):
        spec = RLWorkloadSpec.for_task(code)
        ranks = tuple(range(spec.npus))
        extra = ranks if spec.critic_b else ()
        return cls(
            RolePlacementIR(ranks, ranks, ranks, extra, extra),
            rollout=RolloutEngineIR(
                "ascend_decoder" if code == "R05" else "vllm_ascend", tp=2 if code == "R04" else 1
            ),
        )

    def validate(self, spec):
        p = self.placement
        # Trace substitution may change prompt/response lengths only.
        if replace(spec, response_lengths=(), prompt_tokens=256) != RLWorkloadSpec.for_task(
            spec.code
        ):
            raise ValueError("locked workload")
        if spec.prompt_tokens <= 0 or (
            spec.response_lengths
            and (
                len(spec.response_lengths) != spec.batch_size * spec.updates
                or any(type(n) is not int or n <= 0 for n in spec.response_lengths)
            )
        ):
            raise ValueError("invalid response trace")
        for name in ("actor", "rollout", "ref", "critic", "rm"):
            ranks = getattr(p, name)
            needed = name in ("actor", "rollout", "ref") or bool(spec.critic_b)
            if (
                bool(ranks) != needed
                or len(set(ranks)) != len(ranks)
                or any(i not in range(spec.npus) for i in ranks)
            ):
                raise ValueError("invalid role " + name)
        if len(p.rollout) % self.rollout.tp:
            raise ValueError("incomplete TP group")
        if spec.code in ("R01", "R04"):
            locked = RLFSIR.baseline(spec.code)
            if (
                p != locked.placement
                or self.rollout.tp != locked.rollout.tp
                or self.rollout.backend != locked.rollout.backend
                or not self.train.fsdp2
            ):
                raise ValueError("locked placement or engine")
        if spec.code == "R05" and self.rollout.backend != "ascend_decoder":
            raise ValueError("OpenBuild requires standalone decoder")
        if self.refit.transport == "ipc" and set(p.actor) != set(p.rollout):
            raise ValueError("IPC requires matching ranks")
