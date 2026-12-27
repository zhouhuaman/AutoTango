# 01 · AutoTango 系统总体设计

本文档从架构哲学、全栈分层、五层昇腾亲和中间表示（`Tango-FSIR`）、四大核心子系统、模块边界与零敏感信息治理等方面，完整阐述 `AutoTango v4.3` 的系统总体设计。

---

## 一、设计动机与架构演进

在大模型昇腾生态落地过程中，性能优化横跨五个紧密耦合的层次：**训练/推理调度 → 多维分布式并行 → 编译与图模式 → 集合通信（HCCL）→ 底层算子核函数（Kernel / Megakernel）**。传统手工调优或单层自动化工具面临四个根源性矛盾：

1. **跨层耦合与局部次优**：单独把某一个算子做快 30%，可能因为没有与 `ReduceScatter / AllGather` 重叠而被通信完全淹没；单独增大 Micro-Batch 提高计算强度，又可能因为 `NPUCachingAllocator` 段圆整碎片触发 OOM。
2. **框架碎片化与经验难迁移**：`MindSpeed / MindSpeed-LLM`、`TorchTitan-NPU`、`Megatron-Core`、`DeepSeek-V3/V4`、`verl`、`SGLang/vLLM` 各有独立配置体系与补丁机制，GPU 社区的先进技术（如 DualPipe、FSDP2、THD 拼包、DeepEP）难以直接映射到昇腾 910B / 950DT 物理约束（UB 248KB、Cube/Vector 分离、HCCS/RoCE-UBoE 分层带宽）。
3. **验证周期长、试错成本高**：每次改动都上 8 卡甚至 64 卡昇腾集群实跑，编译、拉起、通信初始化与 Profiling 动辄数十分钟，无法支撑 Agent 进行几十到上百次递归自我改进（RSI）迭代。
4. **纯解析仿真与真实框架之间存在 Gap**：仅靠静态公式仿真无法发现框架运行时 monkey-patch 冲突、算子静默回退（eager fallback）、隐式 `.item()` 同步打断重叠以及真实 Autograd 保存张量生命周期引发的碎片峰值。

**AutoTango 的架构回答**：用**统一的五层昇腾亲和 IR（`Tango-FSIR`）**承接跨框架、跨生态的知识表达与高层结构变异，再用**「V1 解析粗筛 → V1.5 无卡全真框架算子拦截沙箱 → V2 真机成对校准」三层金字塔验证闭环**消除 Sim2Real Gap，把进化结果反映射为可直接在真机落地的框架补丁与配方。

---

## 二、总体分层架构

```mermaid
flowchart TB
    subgraph S1["L1 · 交互与编排层 (CLI / Studio / Multi-Agent)"]
        U_CLI["CLI 统一入口\nautotango/cli.py\nautotango/training/commands.py"]
        U_STU["Studio v4 驾驶舱\nautotango/studio/server.py\ntraining_http.py & web/v4/"]
        U_SWM["Swarm 协作编排\nautotango/swarm/\nharness / handoff / router"]
    end

    subgraph S2["L2 · 全栈抽象与知识层 (Tango-FSIR / Tango-KIR / KB)"]
        FSIR_CORE["Tango-FSIR 5 层全栈 IR\nautotango/training/fsir.py\nSched / Parallel / Graph / Comm / KIR"]
        STRUCT["Structural Lowering 反映射\nstructural_lowering.py\nframework_adapters.py"]
        KB_ALL["统一知识库与检索引擎\nTrainingIngestor + GPUEcosystemIngestor\nTrainingHGR (图谱+词法+语义混合检索)"]
    end

    subgraph S3["L3 · 进化控制与记忆治理层 (EvoTrain / Memory)"]
        EVO_ENG["EvoTrain 多目标进化引擎\nevolution.py + archive.py + credit.py\n5 维 Pareto MAP-Elites + AOS"]
        UP_RSI["真实上游 Profiling 驱动 RSI 环\nvirtual_runtime/upstream_rsi_loop.py"]
        MEM_GOV["约束与记忆治理\nconstraints.py + memory.py + evidence.py\nOOM/死锁/同步/回退否决 + 教训沉淀"]
    end

    subgraph S4["L4 · 三层验证标尺层 (严禁作弊的冻结评测底座)"]
        V1_SIM["V1 解析仿真器\nvirtual_env.py + hccl_vm_ext.py\n+ topology.py (秒级千候粗筛)"]
        V15_VR["V1.5 全真算子/通信拦截运行时\nvirtual_runtime/\nnpu_shim + dispatch_interceptor + fake_hccl\nallocator_replay + virtual_profiler + op_lut\ntiny_numerical_gate + v15_verifier"]
        V2_CAL["V2 真机成对校准与回执系统\ncalibration.py + evidence.py\nAscendInfraBenchRunner (24 题双轨)"]
    end

    subgraph S5["L5 · 真实上游框架与硬件执行目标"]
        T_MS["MindSpeed / MindSpeed-LLM\nupstream_mindspeed_llm.py\nQwen3ForCausalLM + MindSpeedPatchesManager"]
        T_TT["TorchTitan + TorchTitan-NPU\nupstream_torchtitan_npu.py\nQwen3Model + torchtitan_npu.override.common"]
        T_HW["昇腾真机 910B / 950DT\nupstream_launch.py (torchrun + msprof)\nHCCL Tuner + TileLang / Triton / BiShengIR"]
    end

    U_CLI & U_STU & U_SWM --> EVO_ENG
    U_CLI & U_STU --> UP_RSI
    KB_ALL --> EVO_ENG & UP_RSI
    MEM_GOV --> EVO_ENG & UP_RSI
    EVO_ENG <--> FSIR_CORE --> STRUCT
    STRUCT --> V1_SIM
    V1_SIM -->|"Top-K 晋级"| V15_VR
    UP_RSI --> T_MS & T_TT
    T_MS & T_TT -->|"真实前反向派发拦截"| V15_VR
    V15_VR -->|"热点/暴露通信/告警反哺"| EVO_ENG & UP_RSI
    STRUCT & UP_RSI -->|"framework_patch.zip"| T_HW
    T_HW -->|"只读配对回执"| V2_CAL
    V2_CAL -->|"校准 LUT & Sim2Real 参数"| V15_VR & V1_SIM
```

---

## 三、五层昇腾亲和全栈中间表示（`Tango-FSIR`）

为了让 Agent 和进化算法能够在不同框架（`MindSpeed`、`TorchTitan-NPU`、`Megatron-Core`、`verl`、`SGLang/vLLM`）之间统一表达、检索、变异和反映射优化策略，AutoTango 在 `autotango/training/fsir.py` 中定义了 **5 层正交又可联动的 `Tango-FSIR`**（每份 IR 具备内容寻址哈希 `fsir_id`，保证可复现、可回溯、可做差分补丁）：

```mermaid
classDiagram
    class TangoFSIR {
        +str fsir_id
        +str framework
        +str model_family
        +WorkloadSpec workload
        +SchedIR sched
        +ParallelIR parallel
        +GraphIR graph
        +CommIR comm
        +KirBindingsIR kir
        +dict~str, Any~ metadata
        +canonical_hash() str
    }

    class SchedIR {
        +str pipeline_schedule
        +int micro_batches
        +int global_batch_size
        +str recompute_policy
        +bool activation_offload
        +bool varlen_thd_packing
        +bool overlap_grad_reduce
        +bool overlap_param_gather
        +bool virtual_optimizer
    }

    class ParallelIR {
        +int world_size
        +int dp
        +int tp
        +int pp
        +int cp
        +int ep
        +int vpp
        +bool sequence_parallel
        +bool fsdp2_per_param
        +str device_mesh_layout
    }

    class GraphIR {
        +str execution_mode
        +bool torch_compile_regional
        +bool aclgraph_capture
        +bool graph_auto_ep_overlap
        +bool chunked_ce_loss
        +list~str~ capture_regions
    }

    class CommIR {
        +str hccl_algo_allreduce
        +str hccl_algo_allgather
        +str hccl_algo_reducescatter
        +str hccl_algo_alltoall
        +bool mc2_comm_compute_fusion
        +int bucket_size_mb
        +int comm_streams
        +bool dual_stream_prefetch
    }

    class KirBindingsIR {
        +bool fused_rmsnorm
        +bool fused_rope
        +bool fused_swiglu
        +bool fused_flash_attention
        +bool fused_grouped_gemm
        +list~str~ kir_atom_ids
        +str target_arch
    }

    TangoFSIR *-- SchedIR : L1 调度层
    TangoFSIR *-- ParallelIR : L2 并行层
    TangoFSIR *-- GraphIR : L3 图与编译层
    TangoFSIR *-- CommIR : L4 集合通信层
    TangoFSIR *-- KirBindingsIR : L5 算子核绑定层
```

### 各层语义与昇腾亲和约束

| 层级 | 核心职责 | 典型昇腾亲和约束（由 `constraints.py` 自动校验） |
|---|---|---|
| **L1 `SchedIR`** | 流水编排（1F1B / Interleaved / DualPipe / ZeroBubble）、Micro-Batch 拆分、梯度/参数异步重叠、选择性重算与 `varlen/THD` 拼包 | 拼包必须绑定 `cu_seqlens` 防跨文档注意力/卷积泄漏；重算需避开低收益算子防止步时反升 |
| **L2 `ParallelIR`** | 多维 Device Mesh（`DP × TP × PP × CP × EP`）、Sequence Parallel、FSDP2 逐参数分片 | `DP*TP*PP*CP <= world_size`；TP 优先限制在单机 8 卡 HCCS 高速域内；`num_experts % EP == 0` |
| **L3 `GraphIR`** | Eager / TorchAir / ACLGraph / 区域 `torch.compile`、GraphTrainer Auto-EP 重叠、分块 Cross-Entropy | 动态形状（如变长 THD）开启静态图捕获时须分桶或走区域编译，防止重复重编译抖动 |
| **L4 `CommIR`** | HCCL 集合算法选择（Ring / Halving-Doubling / Pairwise / Mesh / NHR）、MC2 通算融合、分桶与多流并发 | 910B2 与 950DT 机内 HCCS 与机间 RoCE/UBoE 带宽非对称；MC2 需与 TP+SP 布局严格匹配 |
| **L5 `KirBindingsIR`** | 绑定底层昇腾融合算子与 v3 `Tango-KIR` 原子（`npu_rms_norm` / `npu_rotary_mul` / `npu_swiglu` / `npu_fusion_attention` / `npu_grouped_matmul`） | 严格校验 dtype（BF16/FP16）、head_dim、layout（`BNSD`/`TND`），防止静默退化回 eager 小算子链 |

---

## 四、四大核心子系统协作数据流

AutoTango 的核心运行哲学是 **“知识引导变异 → 标尺客观裁决 → 瓶颈归因反哺 → 记忆持续沉淀”** 的闭环递归自我改进（RSI）：

```mermaid
sequenceDiagram
    autonumber
    participant KB as 全栈知识库 (TrainingHGR)
    participant EVO as 进化控制器 (EvoTrain / UpstreamRSI)
    participant ADJ as 框架反映射 (Lowering / UpstreamBridge)
    participant V1 as V1 解析仿真 (HCCL-VM + Uni3Sim)
    participant V15 as V1.5 拦截沙箱 (Shim+FakeTensor+Profiler)
    participant GATE as Tiny 数值门禁 & 约束检查
    participant MEM as 分层记忆 & 帕累托归档

    EVO->>KB: 传入当前硬件画像 + 上一代 Profiling 热点/暴露通信
    KB-->>EVO: 召回昇腾+GPU 生态 Top-K 知识原子与 LL-XXX 强制教训
    EVO->>ADJ: 生成多候选结构变异 / 框架补丁提案
    ADJ->>V1: 毫秒级解析评估 (步时/HBM/通信/拓扑合法性)
    V1-->>EVO: 淘汰明显 OOM/死锁/劣质候选，晋级 Top-K
    EVO->>ADJ: 对 Top-K 真实挂载框架补丁 (MindSpeed / TorchTitan-NPU)
    ADJ->>V15: 在冻结虚拟层真实执行 Forward + Backward + AdamW
    V15-->>GATE: 提交拦截事件流 (Op/Comm/Sync/Alloc) + Chrome Trace
    GATE->>GATE: 检查 OOM / 隐式同步 / 静默回退 / CPU FP64 数值等价
    alt 任一硬门禁失败
        GATE-->>MEM: 记录否决原因与反模式教训 (SessionTaboo / LL)
        MEM-->>EVO: 降权该变异算子 (AOS Credit Penalty)
    else 全部门禁通过
        GATE-->>MEM: 提交 5 维指标进入 Pareto MAP-Elites 归档
        V15-->>EVO: 反哺新热点算子、未重叠通信段与显存峰值归因
        MEM-->>KB: 突破性有效模式沉淀为新经验条目
    end
```

---

## 五、代码模块布局与零依赖边界设计

为兼顾“**纯 Python 3.9 标准库即可独立离线运行核心 SDK 与 209+ 项测试**”和“**挂载 Python 3.12 + PyTorch 2.16 + 真实上游仓运行全真框架 RSI**”，系统采用严格的**双运行态隔离与动态探测架构**：

```mermaid
flowchart LR
    subgraph CORE_PKG["autotango/ 核心发布包 (零上游源码拷贝 · Zero-Secret)"]
        direction TB
        M_V3["v3 算子 RSI 底座\nkb/ · evolution/ · verification/\nmemory/ · swarm/ · studio/"]
        M_V4["v4.0-v4.1 训练底座\ntraining/{fsir,virtual_env,hccl_vm_ext,\nstructural_lowering,evolution,archive,\nascend_infra_bench,evidence,calibration}.py"]
        M_V15["v4.2 V1.5 虚拟运行时\ntraining/virtual_runtime/\n{contracts,npu_shim,dispatch_interceptor,\nfake_hccl,allocator_replay,virtual_profiler,\nop_lut,tiny_numerical_gate,v15_verifier}.py"]
        M_UP["v4.3 动态上游桥接\ntraining/virtual_runtime/\n{upstream_training,upstream_mindspeed_llm,\nupstream_torchtitan_npu,upstream_rsi_loop}.py\ntraining/upstream_launch.py"]
    end

    subgraph ENV1["运行态 A · 系统 Python 3.9+ (轻量/离线/CI)"]
        E1_DESC["零必需三方依赖 (可选 torch 运行 V1.5)\navailable() 探测无上游仓时优雅跳过\n219 项回归: 209 PASS + 10 预期跳过"]
    end

    subgraph ENV2["运行态 B · 隔离 Python 3.12 + 真实上游仓"]
        E2_DESC["PyTorch 2.16 + Transformers 5.27\nPYTHONPATH 挂载 refs_v4/{MindSpeed,\nMindSpeed-LLM,torchtitan,torchtitan-npu}\n真实跑通 36 层 Qwen3-4B (4.02B 参数)\n23/23 上游专项测试 PASS"]
    end

    subgraph ENV3["运行态 C · 真实昇腾 910B / 950DT 8 卡集群"]
        E3_DESC["解压 framework_patch.zip\ntorchrun --nproc-per-node=8\n-m autotango.training.upstream_launch\n零虚拟层导入 · 直接运行真机 CANN/HCCL"]
    end

    CORE_PKG --> ENV1
    M_V15 & M_UP --> ENV2
    M_UP -->|"导出独立真机补丁包"| ENV3
```

---

## 六、冻结标尺与安全治理设计

AutoTango 把**“防止 Agent 自我欺骗（Reward Hacking）”**与**“防止敏感资产外泄”**写进了系统级代码护栏：

```mermaid
flowchart TD
    subgraph GUARD1["防作弊与科学诚实护栏 (E2 / E5 / Frozen Ruler)"]
        G1A["1. 冻结标尺哈希校验 (ruler.sha256)\n锁定 14 个虚拟运行时核心模块\n严禁在进化期间改写 LUT / Profiler / 通信计价"]
        G1B["2. 双轨成绩硬隔离 (V1 / V1.5 vs V2)\n任何无外部只读配对回执的跑分\n严禁写入 V2 字段或冒充真机榜单"]
        G1C["3. 硬件画像严防张冠李戴\n910B2 (64 GiB) 与 950DT (96 GiB) 独立建档\n绝不将 950DT 测量伪装为 910B2 回执"]
        G1D["4. 负例探针常驻回归\n隐式 .item() 同步 / 非法布局回退 / 跨文档泄漏\n必须被门禁 100% 检出并一票否决"]
    end

    subgraph GUARD2["开源发布与零敏感治理 (Zero-Secret / Zero-Copy)"]
        G2A["1. Zero-Secret / Zero-PII 全包扫描\n覆盖源码、内容寻址解压对象、ZIP 与报告\n拦截 Token / SSH 密钥 / 内网 IP / 私人绝对路径"]
        G2B["2. 零上游源码拷贝检测\n对 MindSpeed / TorchTitan 等 30,497 个上游文件\n检测连续 10 行 (>=180 字符) 重合 -> 严格 0 命中"]
        G2C["3. 本地工作区与开源发布仓解耦\n通过 sync_from_workspace.sh 单向脱敏同步\n自动复跑全量单测后方允许发布"]
    end
```

---

## 七、Storage 与内容寻址持久化设计

`autotango/training/storage.py` 采用**确定性内容寻址存储（Content-Addressed TrainingStore）**管理所有实验、FSIR、回放轨迹、帕累托档案与 V1.5/V2 摘要：

```mermaid
erDiagram
    TRAINING_STORE ||--o{ RUN_RECORD : contains
    TRAINING_STORE ||--o{ FSIR_OBJECT : stores_by_sha256
    TRAINING_STORE ||--o{ RECEIPT_REF : verifies_readonly
    TRAINING_STORE ||--o{ UPSTREAM_RSI_SUMMARY : indexes_by_framework
    RUN_RECORD ||--|{ TRIAL_RECORD : evolves
    TRIAL_RECORD ||--|| FSIR_OBJECT : references
    TRIAL_RECORD ||--o| V1_PROFILE : has_analytic
    TRIAL_RECORD ||--o| V15_PROFILE : has_intercepted
    TRIAL_RECORD ||--o| TINY_GATE : has_numerical_check
    TRIAL_RECORD ||--o| EXPORT_BUNDLE : lowers_to
```

- **离线种子只读**：随包自带的离线知识原子、教训、24 题规范与影子示例位于 `autotango/assets/training/seeds/`，用户通过 `--store <dir>` 指定本地运行目录，永远不会污染只读种子。
- **可复现性保证**：固定随机种子与只读输入索引后，重复运行 V1 与 V1.5 产生的算子计数、融合命中率、显存分配峰值、补丁摘要与门禁结论完全确定性一致。
