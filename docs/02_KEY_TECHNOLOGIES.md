# 02 · 核心关键技术详解

本文档深入拆解 `AutoTango v4.3` 的五大核心关键技术：**跨层结构化 Lowering**、**昇腾 + GPU 跨生态知识蒸馏与图谱检索**、**V1/V1.5/V2 三层验证闭环与全真算子拦截运行时**、**Profiling 驱动多目标帕累托进化引擎**，以及 **AscendInfraBench 24 题评测对齐与 Studio v4 可视化**。

---

## 一、关键技术 1：5 层 `Tango-FSIR` 与跨层 Structural Lowering

### 1.1 为什么必须从“参数微调”升级为“结构级跨层转换”？

早期实验（v4.0）发现，仅微调分桶大小、Micro-Batch 或重算开关等标量超参，V1 加速比容易停滞在 `1.0003× ~ 1.003×` 的平台期；而大模型训练的真正大跨度收益（`1.3× ~ 2.4×+`）全部来自**跨层结构重构**——例如把同步 AllReduce 改成异步梯度分桶 + 参数预取重叠，把带 Padding 的等长 BSND 注意力改成无 Padding 的 TND 变长拼包，或者把 10+ 个零散逐元素算子替换成昇腾原生融合核。

为此，AutoTango 在 `autotango/training/structural_lowering.py` 中抽象出 **6 大跨层结构转换算子（Structural Transforms）**，每个转换原子性地联动修改多个 FSIR 层，并生成可回读校验的真实框架补丁与配置：

```mermaid
flowchart LR
    subgraph TRANS["6 大跨层结构转换算子 (structural_lowering.py)"]
        T1["1. enable_dist_opt_overlap\n分布式优化器梯度规约 + 参数聚合重叠\n联动: Sched + Parallel + Comm"]
        T2["2. enable_varlen_thd_packing\n变长拼包 THD/TND 去 Padding + 边界清零\n联动: Sched + Graph + KIR"]
        T3["3. enable_fused_ascend_kernels\nRMSNorm + RoPE + SwiGLU + FA + GroupedGEMM\n联动: Graph + KIR"]
        T4["4. enable_graph_auto_ep_overlap\n图级 Auto-EP 重叠 / MoE FB-Overlap + MC2\n联动: Parallel + Graph + Comm"]
        T5["5. enable_selective_recompute_and_vopt\n选择性激活重算 + 虚拟优化器降峰值\n联动: Sched + Parallel + Graph"]
        T6["6. enable_rl_actor_rollout_disagg\nRL Actor/Rollout 分离异步流水模板\n联动: Sched + Parallel + Comm"]
    end

    subgraph ARTIFACTS["框架级反映射产物 (Read-Back Checked)"]
        A1["MindSpeed / MindSpeed-LLM\nlaunch.json · mindspeed_patches.json\nstructural_patch.json · MindSpeedPatchesManager"]
        A2["TorchTitan-NPU\nrecipe.toml · torchtitan_npu_overrides.json\nGraphTrainer / FSDP2 钩子配方"]
        A3["HCCL & 底层运行配置\nhccl_tuner_config.json\nframework_patch.zip (独立真机启动器)"]
    end

    T1 & T2 & T3 & T4 & T5 & T6 --> A1 & A2 & A3
```

### 1.2 反映射回读校验机制（Read-Back Verification）

每个导出包在写入磁盘前，必须经过 `exports.py` 与 `structural_hooks.py` 的**三道静态回读校验**：
1. **符号与源码锚点核验**：校验目标补丁对应的上游模块/函数路径与 hook 签名是否有效；
2. **摘要一致性锁定**：对 `structural_patch.json` 计算 SHA-256 摘要写入 `bundle.json`，供后续 V2 真机回执校验“跑在真机上的代码就是当前评估的候选补丁”；
3. **无冲突规则检查**：拦截互相排斥的配置组合（如同时开启冲突的通信算法、非法 `TP/EP` 整除关系、未附带边界掩码的拼包）。

---

## 二、关键技术 2：昇腾 + GPU 六大生态知识蒸馏与 `TrainingHGR` 检索

### 2.1 GPU → 昇腾跨生态知识蒸馏架构

GPU 生态在分布式训练与推理框架上迭代极快，但大量 CUDA 技巧直接照搬到昇腾会踩坑（如依赖 FP8 TensorCore 特定格式、假定 NVLink 全对等拓扑、或调用 CUDA Graph 不支持的动态同步）。AutoTango 在 `autotango/kb/gpu_ecosystem_ingestor.py` 中完成了 **6 大主流 GPU 框架的系统化蒸馏**，并为每条原子显式标定 **昇腾 910B / 950DT 迁移约束与反模式护栏**：

```mermaid
flowchart TB
    subgraph SRC["多源全栈知识输入"]
        S_ASC["昇腾生态底座\nMindSpeed · TorchTitan-NPU\nHCCL · 16 大昇腾算子库"]
        S_GPU["GPU 6 大主流生态蒸馏 (52 原子 + 20 教训)"]
        S_AIB["AscendInfraBench 24 题画像\nT01-T06 训练 | R01-R05 RL | S01-S13 推理"]
    end

    subgraph GPU_BREAK["GPU 6 大生态知识分布"]
        G1["Megatron-Core / TE (9 原子)\nDualPipe · ZeroBubble · Async-TP\nDistOpt 重叠 · THD FA · FP8 缩放"]
        G2["DeepSeek-V3/V4 Infra (8 原子)\nDualPipeV · DeepEP HCCS/UBoE 分层路由\n无辅损 MoE 均衡 · MTP"]
        G3["TorchTitan GPU->NPU (8 原子)\nFSDP2 逐参数分片 · DTensor 多维 Mesh\n区域 compile + ACLGraph"]
        G4["DeepSpeed ZeRO++ (5 原子)\nhpZ 分层切分 · qZ/qwZ 通信与权重量化"]
        G5["verl / OpenRLHF (10 原子)\n3D-HybridEngine · Actor-Rollout 异构分离\n睡眠权重同步 · 拼包卷积边界清零"]
        G6["SGLang / vLLM (12 原子)\nRadixAttention · Chunked Prefill\nPD 分离 · EPLB · TBO · 分段图捕获"]
    end

    subgraph HGR["TrainingHGR 混合图谱检索引擎 (training_hgr.py)"]
        R1["瓶颈标签匹配\n(hot_ops / exposed_comm / memory_peak)"]
        R2["跨层依赖图谱游走\n(Sched <-> Parallel <-> Comm <-> KIR)"]
        R3["昇腾架构护栏过滤\n(910B2 / 950DT 约束与 LL 强制教训注入)"]
        R4["多维度重排与去重\n(离线 75 原子+28 教训 / 源码模式 129 原子)"]
    end

    S_GPU --> G1 & G2 & G3 & G4 & G5 & G6
    S_ASC & G1 & G2 & G3 & G4 & G5 & G6 & S_AIB --> R1 & R2
    R1 & R2 --> R3 --> R4
```

- **离线检索精度验证**：内置 24 道 `AscendInfraBench` 题号（`T01..T06`, `R01..R05`, `S01..S13`）全部通过 **24/24 Top-1 精准命中检索**。
- **与进化闭环联动**：每一代 RSI 结束后，系统将真实 Profiler 测出的 `hot_ops`、`exposed_comm_ms`、`fragmentation_ratio` 转化为结构化查询词输入 `TrainingHGR`，自动召回下一代最对症的昇腾/GPU 迁移原子与反模式教训。

---

## 三、关键技术 3：V1 / V1.5 / V2 三层验证闭环与 V1.5 全真算子拦截运行时

这是 AutoTango v4.2 → v4.3 最具突破性的核心技术：用 **三层金字塔验证闭环** 同时兼顾“搜索速度”、“框架真实性”和“真机可信度”。

```mermaid
flowchart TB
    CAND["进化引擎生成候选池 (100+ 候选 / 轮)"]

    subgraph L_V1["第一层 · V1 毫秒级解析仿真 (virtual_env.py + hccl_vm_ext.py)"]
        V1_1["5 层 FSIR 静态约束检查 (拓扑/整除/OOM 预判)"]
        V1_2["扩展 HCCL-VM 通信代价引擎\n(Ring/HD/Pairwise/Mesh/NHR + HCCS/RoCE-UBoE 分层)"]
        V1_3["Uni3Sim 风格 Host-Device 共享时间线估算\n单候选 <10 ms，快速淘汰 90% 劣质候选"]
    end

    subgraph L_V15["第二层 · V1.5 无卡全真框架算子拦截运行时 (virtual_runtime/)"]
        V15_1["真实挂载 MindSpeed-LLM / TorchTitan-NPU 模型代码"]
        V15_2["VirtualNPUShim + FakeTensorMode + FakeHCCL\n真实执行 Forward + Backward + AdamW (0 NPU / 0 物理显存)"]
        V15_3["VirtualAscendProfiler + NPUCachingAllocator 回放\n输出 Chrome Trace + 热点 + 暴露通信 + 同步/回退告警"]
        V15_4["TinyNumericalGate (2 层真实模型 CPU FP64)\n校验 Loss/Grad/参数等价 + 零跨文档泄漏"]
    end

    subgraph L_V2["第三层 · V2 昇腾真机成对实测与 Sim2Real 校准 (910B / 950DT)"]
        V2_1["解压 framework_patch.zip 执行 torchrun + msprof"]
        V2_2["AB/BA/AB 三组配对协议 (每组 >=35 步去前 5 步)"]
        V2_3["外部只读回执验签 -> 反哺校准 HardwareOpLUT 与通信系数"]
    end

    CAND --> L_V1
    L_V1 -->|"Top-K 晋级 (秒级)"| L_V15
    L_V15 -->|"瓶颈归因与否决教训\n反哺下一代进化"| CAND
    L_V15 -->|"帕累托优胜者导出补丁包"| L_V2
    L_V2 -->|"真实算子/HCCL 耗时回填 LUT"| L_V15
    L_V2 -->|"整步 Sim2Real 校准"| L_V1
```

### 3.1 V1.5 全真算子/通信拦截运行时的内部工作流

V1.5 的精髓在于：**不改写真实框架的 Python 业务代码和控制流，仅在 PyTorch Dispatcher、虚拟 `torch_npu` 垫片与 `torch.distributed` 边界进行透明拦截**，实现单机 CPU 运行高达 **36 层 4.02B 参数真实 Qwen3 模型** 的完整前反向与优化器步。

```mermaid
sequenceDiagram
    participant FW as 真实框架模型\n(MindSpeed-LLM Qwen3 /\nTorchTitan-NPU Qwen3)
    participant SHIM as VirtualNPUShim\n(torch_npu / Stream / Event)
    participant DISP as VirtualDispatchMode\n(FakeTensorMode + 元数据透传)
    participant HCCL as FakeHCCLContext\n(FakeProcessGroup + hccl_vm_ext)
    participant TAPE as EventTape\n(Op/Comm/Sync/Alloc DAG)
    participant PROF as VirtualAscendProfiler\n(LUT + 多流重放 + Allocator)

    FW->>DISP: 输入小整型元数据 (input_ids / cu_seqlens)
    Note over DISP: 元数据透传: 小整型张量在 CPU 真实执行\n保证动态分支 / .tolist() / 拼包边界不崩!
    FW->>SHIM: 调用 torch_npu.npu_rms_norm / npu_rotary_mul / npu_swiglu / npu_fusion_attention
    SHIM->>SHIM: 校验 shape/dtype/layout 合法性\n(合法 -> fused_hit; 非法 -> silent_eager_fallback)
    SHIM->>TAPE: 记录自定义 autograd.Function 前向/反向融合事件 (无重复拆解计数)
    FW->>DISP: 派发标准 ATen 算子 (aten.mm / aten.add / AdamW 等)
    DISP->>DISP: FakeTensor 仅推导 shape/dtype (0 物理显存分配)\n注册 weakref.finalize 追踪张量真实生命周期
    DISP->>TAPE: 写入 VirtualOpEvent + AllocEvent / ViewEvent / FreeEvent
    Note over DISP: 若对非元数据 FakeTensor 误调 .item()/.cpu()\n立即写入 implicit=True 的 VirtualSyncEvent 告警!
    FW->>HCCL: 发起 dist.reduce_scatter_tensor / all_gather_into_tensor (async_op=True)
    HCCL->>TAPE: 在 comm 流记录 VirtualCommEvent 与 Event Wait 依赖边
    FW->>HCCL: 调用 work.wait()
    HCCL->>TAPE: 在 compute 流写入同步依赖边 (精确刻画重叠区间!)
    TAPE->>PROF: 提交完整 2 步事件流
    PROF->>PROF: 1) HardwareOpLUT (910B2/950DT) + Roofline 估时\n2) Compute/Comm 多流 DAG 调度重放\n3) NPUCachingAllocator O(N log N) 块合并碎片回放
    PROF-->>FW: 输出 VirtualProfileReport + Chrome Trace JSON + EvolutionFeedbackHints
```

### 3.2 V1.5 关键机制深潜

1. **元数据透传（Metadata Passthrough）**：大模型训练中 `input_ids`、`position_ids`、`cu_seqlens` 等控制流张量体积很小，但会被框架调用 `.tolist()`、索引切片或条件分支。`VirtualDispatchMode` 自动放行 `numel <= 65536` 的真实整型/布尔元数据张量，只拦截大模型权重、激活与梯度 `FakeTensor`，从而让真实的 `transformers` / `MindSpeed-LLM` / `TorchTitan` 动态逻辑丝滑跑通。
2. **自定义融合算子可微 Meta Schema 与防重复计数**：`VirtualNPUShim` 通过自定义 `torch.autograd.Function` 注册昇腾常用融合核（`npu_fusion_attention` 支持 `BNSD/TND`、`npu_rms_norm`、`npu_rotary_mul`、`npu_swiglu`、`npu_grouped_matmul`、MC2 系列 `npu_matmul_all_reduce` / `npu_all_gather_base_mm` / `npu_mm_reduce_scatter_base`、`npu_moe_token_permute/unpermute`），前向与反向均由真实 Autograd 回调触发事件，并开启 `tape.fusing` 标记避免内部空张量构造被重复记账。
3. **隐式同步与静默回退实时捕获**：
   - 只要候选代码误在训练热路径插入 `.item()`、`.cpu()` 或冗余 `torch.npu.synchronize()`，`VirtualDispatchMode` 与 `VirtualNPUShim` 立即打上 `implicit=True, blocking=True` 同步点，破坏多流并行度并在瓶颈报告中精确点名阶段（如 `item [phase=forward]`）。
   - 只要传入融合算子的 dtype / shape / layout 不满足昇腾硬件约束，立即标记 `silent_eager_fallback` 并由门禁一票否决。
4. **`NPUCachingAllocatorReplay` 双指标显存回放**：基于 `weakref.finalize` 收集到的真实存储生命周期流（区分 `alloc` / `view` / `free`，只有最后一个别名视图释放后才触发底层存储释放），在 `allocator_replay.py` 中按段圆整（Segment Rounding）与 O(N log N) 块级合并算法重放，输出 `peak_allocated_bytes`、`peak_reserved_bytes`、`fragmentation_ratio` 与分阶段（`setup / forward / backward / optimizer`）峰值归因。
5. **双通道 `TinyNumericalGate` 补齐 FakeTensor 数值盲区**：FakeTensor 不算真实浮点数值，因此 V1.5 强制配套 `TinyNumericalGate`——对同一真实上游模型类的 2 层微缩版，在真实 CPU FP64 下使用**相同初始权重、相同输入与相同 AdamW 超参**对比基线与候选：
   - 校验 `loss_diff`、`grad_max_diff`、`update_max_diff` 严格小于阈值（如 `1e-10`）；
   - 对变长拼包（`varlen/TND`）执行**零跨文档泄漏探针**：扰动第 2 篇文档的输入 token，强制断言第 1 篇文档的输出差与梯度差严格为 **`0.0`**！

---

## 四、关键技术 4：Profiling 驱动多目标进化（`EvoTrain` & `UpstreamRSI`）

AutoTango 不做“只看单一步时的盲目贪心搜索”，而是采用 **5 维 Pareto MAP-Elites + 自适应算子信用分配（AOS）+ Profiling 热点引导变异** 的进化状态机：

```mermaid
stateDiagram-v2
    [*] --> Gen0_Baseline : 加载真实模型 / FSIR 切片
    Gen0_Baseline --> VirtualProfile : V1 / V1.5 拦截执行
    VirtualProfile --> HardGate : 产出热点 / 暴露通信 / 峰值 / Trace

    state HardGate {
        [*] --> CheckOOM : 显存是否 OOM?
        CheckOOM --> CheckSync : 无 OOM -> 检查隐式同步与回退
        CheckSync --> CheckNum : 无告警 -> Tiny CPU FP64 数值门禁
        CheckNum --> GatePass : Loss/Grad/零泄漏全部通过
        CheckOOM --> GateVeto : OOM 一票否决
        CheckSync --> GateVeto : 隐式同步/回退一票否决
        CheckNum --> GateVeto : 数值偏差/泄漏一票否决
    }

    GateVeto --> RecordLesson : 写入拒绝记录与禁忌教训\nAOS 惩罚对应变异算子
    GatePass --> ParetoArchive : 5 维 Pareto MAP-Elites 评估\n(步时 · 显存峰值 · 暴露通信 · 碎片率 · 复杂度)

    ParetoArchive --> StopCheck : 更新超体积 (Hypervolume)\n判断代数是否达上限
    RecordLesson --> StopCheck

    StopCheck --> KBQuery : 未达上限 -> 依据最优解最新热点\n查询 TrainingHGR 知识库
    KBQuery --> Mutate : 生成下一代多候选补丁\n(融合/重叠/拼包/分块CE/重算/消融)
    Mutate --> VirtualProfile

    StopCheck --> FullDepthSmoke : 达到上限 -> 选出最优解\n执行 36 层全深度无卡部署验证
    FullDepthSmoke --> ExportBundle : 导出 Chrome Trace + framework_patch.zip\n+ HCCL Tuner + 报告摘要
    ExportBundle --> [*]
```

### 为什么这套进化循环具备“真实工程判断力”？

在 v4.3 真实 4B Qwen3 调优实录中可以看到一个极佳案例：
- 系统在 Gen 2 / Gen 3 主动尝试了 `chunk_loss`（真实 `LMHead(loss_ctx)` 分块交叉熵）和 `checkpoint`（选择性重算）。
- Profiler 如实测出 `chunk_loss` 让前向显存骤降 `1.16 GiB`，但因额外分块投影让步时增加了约 `14 ms`；`checkpoint` 则带来额外前向重算耗时。
- 帕累托进化引擎既没有盲目把所有开关全打开（“开关堆砌反模式”），也没有误删显存优化知识，而是自动淘汰无净加速的叠加组合，将真正兼顾步时与显存最优的组合推上主线胜出位！

---

## 五、关键技术 5：AscendInfraBench 24 题对齐计分与 Studio v4 观测台

### 5.1 官方 24 题基准对齐（`ascend_infra_bench.py`）

AutoTango 将 `AscendInfraBench` 全部 24 题（`T01–T06` 预训练、`R01–R05` 强化学习、`S01–S13` 推理服务）脱敏固化为离线规范 `autotango/assets/training/seeds/ascendinfrabench_24.json`，精确复现官方 `conditional_geomean`、`stage_gm`、`scope_gm`、`coverage_1.1`、`coverage_2` 计分公式（与官网 216 条轨迹逐一核对一致），并严格拆分 **V1 虚拟影子轨** 与 **V2 真机实测轨**。

### 5.2 V2 真机回执验签与 LUT 校准协议（`evidence.py` + `calibration.py` + `op_lut.py`）

```mermaid
flowchart LR
    HW["昇腾 910B / 950DT 真机\n独立可信执行器\nAB/BA/AB 3x35 步配对"]
    DIR["外部只读回执目录\nAUTOTANGO_RECEIPTS\n(baseline.json + candidate.json)"]
    VER["Evidence 严苛校验器\n1. baseline_id 配对匹配\n2. structural_patch_digest 一致\n3. 3 组稳态比值均 >1 且中位数 >=1.02\n4. 数值/检查点/文档零泄漏探针全绿"]
    CAL1["整步校准\nCalibrationEngine\n修正 V1 Sim2Real 偏差"]
    CAL2["单算子/HCCL 校准\nHardwareOpLUT.calibrate_from_real_measurements\n回填 V1.5 910B2 / 950DT 耗时表"]
    BOARD["AscendInfraBench V2 轨\n与 Studio v4 真机面板"]

    HW --> DIR --> VER
    VER -->|"通过验签"| CAL1 & CAL2 & BOARD
    VER -.->|"裸分/未配对/补丁不符/重复导入"| REJ["直接拒绝写入"]
```

### 5.3 Studio v4 统一可观测性架构

`AutoTango Studio`（`autotango/studio/`）采用**零外部 CDN 的原生前端 + 轻量内置 HTTP 服务**，同时向后兼容 v3 算子驾驶舱（`/`、`/api/autotango/v3`）与 v4 全栈训练驾驶舱（`/v4`、`/api/autotango/v4/training`），在一屏内聚合展示：
- **5 层 `Tango-FSIR` 拓扑与演化树**
- **GPU 6 生态 + 昇腾知识库命中统计**
- **AscendInfraBench 24 题双轨（V1 影子 vs V2 真机）计分板**
- **V1.5 全真拦截 Profiling 卡片（融合命中率、暴露通信占比、隐式同步/回退告警、显存峰值、Tiny 数值门禁）**
- **v4.3 真实上游 `MindSpeed-LLM` / `TorchTitan-NPU` 进化轨迹摘要**
