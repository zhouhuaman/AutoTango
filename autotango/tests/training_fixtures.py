"""Architecture §2.2 reference vector."""
import json
from autotango.training.contracts import *
from autotango.training.ports import *

PAIR = json.loads("""{
  "schema": "autotango.fsir.v1",
  "phase": "train",
  "framework": "mindspeed",
  "revision": "b2d2e775865c",
  "profile": "synthetic2",
  "topology_id": "pair",
  "workload": {"model":"tiny","layers":1,"hidden":16,"heads":1,"experts":0,"top_k":0,"seq_len":8,"step_tokens":16,"useful_flops":12000},
  "sched": {"schedule":"serial","micro_tokens":8,"accum":1,"recompute":"none","optimizer":"adamw","dtype":"bf16","pipeline_stages":[[0]]},
  "parallel": {"world_size":2,"dp_shard":1,"dp_replicate":2,"tp":1,"pp":1,"cp":1,"ep":1,"etp":1,"fsdp":"none","mesh":"dense","rank_order":[0,1],"groups":[{"id":"dp0","axis":"dp","ranks":[0,1]}]},
  "graph": {"mode":"eager","backend":"none","passes":[],"ep_overlap":"off","cp_overlap":false,"nodes":[{"id":"f","phase":"forward","stage":0,"stream":"compute","ref":"kf","repeat":"step","deps":[]},
    {"id":"b","phase":"backward","stage":0,"stream":"compute","ref":"kb","repeat":"step","deps":["f"]},
    {"id":"r","phase":"backward","stage":0,"stream":"comm","ref":"ar","repeat":"step","deps":["b"]},
    {"id":"u","phase":"update","stage":0,"stream":"compute","ref":"ku","repeat":"step","deps":["r"]}]},
  "comm": {"dispatcher":"none","ops":[{"id":"ar","group":"dp0","kind":"allreduce","dtype":"bf16","reduce":"sum","bytes":100,"matrix":[],"algorithm":"ring","engine":"AI_CPU","netlayers":[0],"chunks":1}]},
  "kir": [{"id":"kf","op":"linear_fwd","atoms":[],"asir":null,"flops":2000,"hbm_bytes":100,"workspace_bytes":0,"internal_comm":[]},
    {"id":"kb","op":"linear_bwd","atoms":[],"asir":null,"flops":4000,"hbm_bytes":100,"workspace_bytes":0,"internal_comm":[]},
    {"id":"ku","op":"adamw","atoms":[],"asir":null,"flops":1000,"hbm_bytes":100,"workspace_bytes":0,"internal_comm":[]}],
  "edges": [{"src":"r","dst":"dp0","kind":"binds","rule":"domain"}],
  "options": {}
}""")


def pair():
    f = decode(FSIR, PAIR)
    t = Topology("autotango.topology.v1", "pair", "950DT", 2, 10**9, 10**11, 10**10,
                 (Plane(0, "nd_fullmesh", (2,), 2, 5, 10**10, "directed_link", ()),))
    profile = Profile("synthetic2", "950DT", "pair", f.revision, "tiny", "tiny", "adamw",
                      "bf16", 0.001, 0.001, (), (), (Shape(0, 0, 0, 0, 0, 0, 8, 0),),
                      1, 1, 0, 0, tuple(Resource(k.op, 1, 0, 1.0, 0, 0) for k in f.kir))
    return f, RunContext("pair", "t0", digest([profile, t]), profile, t,
                         Calibration("raw", {}, None), 17, "python")


def sample_result():
    f, c = pair()
    return Result("autotango.result.v1", c.run_id, c.trial_id, "g0", fsir_id(f), c.context_id,
                  "V1", "python", "pass", Metrics(2/3, 90, 0, 0, 2/9), (), None, None,
                  None, VM("skip", "skip", "skip", (), None))


def fake_services():
    from dataclasses import replace

    class FixtureServices:
        def __init__(self):
            self.episodes = []

        def new_trial(self, ctx, slot):
            return replace(ctx, trial_id="t" + str(slot))

        def simulate(self, candidate, ctx):
            return Simulation(replace(sample_result(), run_id=ctx.run_id, trial_id=ctx.trial_id,
                                      genome_id=candidate.genome.genome_id,
                                      fsir_id=fsir_id(candidate.fsir), context_id=ctx.context_id), ())

        def validate(self, candidate, ctx):
            return replace(self.simulate(candidate, ctx).result, level="V0", backend="static", metrics=None)

        def record(self, episode):
            self.episodes.append(episode)

        def retrieve(self, query, ctx):
            return Retrieval(query, (), (), 0, 0)

        def rebuild(self, fsir, dirty, ctx):
            return Change(fsir, (), "test", tuple(dirty))

        def transfer(self, fsir, target):
            return Change(replace(fsir, profile=target.id), (), "transfer", ("parallel",))

        def lower(self, fsir, ctx):
            return Patch("test", fsir_id(fsir), fsir.framework, fsir.revision, "ready",
                         (), (), (), (), None, (), False)

        def freeze(self, generation, archive):
            self.archive = archive
    return FixtureServices()
