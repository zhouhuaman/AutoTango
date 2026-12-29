# AutoTango v5.0 Wave 1 · Serving 与在线 RL 的 RSI 底座

## 1. 扩展边界

Wave 1 在 CPU 上重放给定工作量，比较候选执行计划，输出可追溯的分项指标、否决原因和 Pareto 前沿。入口为 `autotango.serving` 和 `autotango.rl`。全部依赖为 Python 3.9 标准库、包内路径常量和只读 JSON。既有训练 FSIR、KB、启动器和设备环境保持独立。实跑结果见 [18 题 V1 基线与一代搜索](../agents/v50_serving_rl/reports/WAVE1_ARCH_AND_V1_SUMMARY.md)。

预训练常以固定 batch、固定序列长、重复优化步构建算子 DAG。在 vLLM-Ascend、SGLang、verl 和 MindSpeed-RL 的场景里，相同算子耗时可以对应完全不同的系统结果。

|预训练抽象缺少的信息|实际后果|V5 的表示和观测量|
|---|---|---|
|请求何时到达、哪个槽位何时释放|长提示占用迭代，后到请求在计算前已耗尽时限|到达与完成事件、等待队列、每请求首 token 和末 token 时刻|
|开放到达与闭环饱和的区别|闭环客户端会随服务变慢而降载，掩盖固定速率下的积压|分别重放并发补位与绝对时间到达，单独核算达标吞吐|
|前缀身份和可见时刻|相同长度的上下文可能共享整个主干，也可能完全独立|压缩 Radix 树、已发布块、活跃引用、留存上限|
|按 token 变化的批和专家负载|小批 Decode 受主机发射与权重读取影响，MoE 的最忙专家决定等待|图捕获、逐次批量、投机验证、域偏斜和并行拓扑|
|在线策略的版本和角色归属|过期策略能缩短同步时间，同时改变训练分布|Actor、Rollout、Ref、Critic、RM 的 rank 集、每步版本账本|
|训练与采样交替的常驻状态|释放 KV、迁移优化器或复用本地权重会改变阶段峰值与总时长|逐阶段逐卡 HBM、水位否决、迁移和 refit 计时|

**闭环**　锁定题规及输入 → 生成不可变计划 → 事件或阶段仿真 → 正确性与资源检查 → 方向归一化及硬护栏 → 保留非支配候选 → 局部变异 → 同输入复测。模型分数只用于挑选上板候选。独立板测、原始输出、逐项门禁和运行上下文共同决定能否晋级。

## 2. 数据来源与校准

- `autotango/assets/training/seeds/ascendinfrabench_24.json` 中的 task_catalog 提供题号、模型、框架、卡数、范围和自然语言题规。代码把题规编为 Profile、Objective 和 RLWorkloadSpec。九组 configurations 仅作背景，未修改起点表中 S12、S13、R04、R05 标为 unavailable。
- `refs_v4/ascendinfrabench/rl_serving_best_runs/summary.json` 的 18 份文件结构摘要提示了图回放、调度、QKV 预处理、短卷积、投机、常驻角色、策略迁移与自建 decoder 等方向。文件名无法证明单项因果或给出时延。实现独立编写，运行不依赖 refs 目录。
- `autotango/assets/training/calibration/ascend910b2_v2_lut.json` 提供 86 条样本对应的倍率与集合通信定点。两个包共享 `Calibration910B2`，缺文件或架构错误时停止。使用 mm、融合注意力、RMSNorm、RoPE、卷积的 op_scales。HCCL 按操作及 world 分曲线，2 卡与 4 卡各自插值。小于最小点时从 0.015 ms 假设截距插入，超过最大点按末端有效带宽外推。单卡通信取零。测试逐点复核全部 comm_fixed_ms。18 题最多两卡，四卡点只用于校准接口检查。
- 计算上限取 320 BF16 TFLOP/s、带宽 1.6 TB/s、单卡容量默认 64 GiB。计算效率、有效显存带宽、宽度层数近似、运行时常驻量、主机时间、通信外推、路由、投机和角色搬运均为模型参数。LUT 没有测得完整在线业务时延。禁止把 V1 倍数当作真机排名依据。

## 3. ServingFSIR 与事件机

|契约|决策|框架对接位置|
|---|---|---|
|RequestSchedIR|连续补位、chunk_tokens、短优先、批 token 预算及最大槽位|SGLang scheduler / schedule policy，vLLM 请求调度与批组装|
|BatchGraphIR|eager、ACLGraph、piecewise、草稿长度和接受概率|NPU graph runner、动态 shape 回放、draft/verify|
|KVCacheIR|Radix、保留条数和卷积状态缓存|前缀索引、KV 分配、LFM2.5 序列状态|
|ParallelMoEIR|single、DP2、TP2、EP2、四域负载偏斜及专家均衡|部署计划、张量分片、专家分发与合并|
|ServingKirIR|qkv_rmsnorm_rope 融合|QKV 预处理和后端融合算子|

固定题只允许单卡仿真，EP2 仅对 S11 开放。S10/S11 默认 TP2。固定题的变异代表框架内部实现假设，Wave 2 落地时要保留锁定启动参数。OpenBuild 的部署还要满足离线启动、依赖、文件及 HTTP 契约。

### 3.1 事件、批和缓存

1. 最小堆保存毫秒时刻、事件类别、稳定序号和载荷。在同一时刻排空全部到达和批完成后统一派发，避免同一时间戳按插入顺序意外拆批。请求带到达、已消费输入、已生成输出、首 token 与结束时刻。
2. 离线一次提交，饱和负载在完成时补一条，混合波次在整波完成后再启动。固定到达按第 i 条的 `1000*i/rate` 产生事件。即使并发满载，到达时刻也保留，等待计入 TTFT 和 E2E。DP2 有两个独立执行器和缓存，共用入口并发上限。TP2/EP2 为协同执行的一组设备。
3. 连续批按空槽补位，静态批等整批排空。运行中的 Decode 先取得迭代额度。Prefill 可按请求长度排序、按 token 分块。未分块且单提示超过预算时，允许独占一个迭代，避免死锁。最后一个 Prefill 块完成产生首 token。Decode 草稿逐个接受，首次拒绝停止，保留目标模型的一枚 token，并按剩余长度截断。
4. Radix 边承载连续的符号块，最长公共前缀出现分叉时拆边。仅完成 Prefill 的路径可见，同批并发冷启动不会读到未来结果。每块 128 token，S06 共享 16 块或按 8+4+4 分成公共根、4 个分支和 64 个叶，尾部 256 token 私有。独立流每条路径唯一。默认留存 64 条，活跃匹配分支固定，按发布顺序回收旧路径并重建索引。容量是可回收路径上限，瞬时峰值可包含新旧路径。
5. 每批时长近似为主机发射、矩阵乘、注意力、向量操作、卷积、通信和草稿开销之和。矩阵乘取 FLOPs 时间和权重读取时间的较大值。分块注意力计入已有上下文与当前块因果三角区域。ACLGraph 降低纯 Decode 发射成本，piecewise 同时覆盖部分动态批。融合减少向量读写。TP2 采用分层 all-reduce，EP2 用 all-gather 近似专家通信，域偏斜放大关键路径。尚未测量专家 all-to-all。
6. 每批结束在回收前记录单卡峰值，包含 BF16 权重、基础运行时、捕获和草稿预留、去重 KV、活跃私有后缀、卷积状态与临时区。LFM2.5 的缓存路径按活跃序列分配短历史，未缓存时按上下文追加重算成本。仿真记录状态占用和代价，卷积数值隔离另由 R04 标量探针检查。

### 3.2 题规、方向和分母

下表 i/o 为输入和输出 token，c 为并发。延迟公开单位为秒。数值越小越好的指标取 baseline/candidate，吞吐取 candidate/baseline。各项权重进入 `exp(sum(w * log(ratio)))`。S09 按先组内、后六组等权的几何聚合实现，S13 用加权几何聚合。对于题录只给权重的复合题，聚合方式待官方执行器复核。

|题号|固定工作量|计分和硬护栏|
|---|---|---|
|S01|0.6B，离线各 160 条，384/256 与 768/128|输出 tok/s 各半，两项守线|
|S02|0.6B，c8 2048/64、c32 512/256、c32 128/512|输出 tok/s 各三分之一，三项守线|
|S03|0.6B，c8，256/32 每秒 5 条、1024/32 每秒 3 条|中位 TTFT 各半，两项反向守线|
|S04|0.6B，c64，每秒 10 条，输出 128，300 预热与 1200 计分|E2E ≤ 3.2 秒的请求数除以计分窗口|
|S05|8 波 c8，每波 1 条 16384/64 和 64 条 512/128|全部 512 条短请求的 P90 TTFT，短 req/s、短 P95 E2E、长 max E2E 仅守线|
|S06|三组各 1024 条，c32，2304/16|shared、tree 输出各半，independent 仅守线|
|S07 / S08|8B，分别运行 SGLang 与 vLLM-Ascend，c32/64/64，448/640/512 条，长度同 S02|三档输出 tok/s 等权|
|S09|同一计划运行 S01–S06，共 12 个场景|六组各 1/6，11 项计分加 4 项控制，15 项逐一守线|
|S10|14B，c32，128 对 2048/64 与 128/512 交错，另 256 条 512/256|两组 req/s 各半|
|S11|30B-A3B，c64 384 条 128/512，c32 四域各 192 条 2048/64|稳态输出占一半，每域各 1/8|
|S12|LFM2.5，c16 96 条 2048/64，c32 192 条 128/512|两档输出各半|
|S13|8B，自建服务，单条 2048/32 与 128/512，三档饱和及 c64 512/128 SLO|单条各 1/4，饱和各 1/12，SLO 占 1/4|

**统计定义**　TTFT 为首 token 完成减到达，E2E 为末 token 完成减到达。P90/P95 用有序样本的 `(n-1)q` 位置线性插值。速率以累计完成数量除以实际窗口，含末批排空。S04 从第一个计分请求到达开始，预热产生的积压继续影响服务。S05 的 req_s 和延迟分位数只取短请求，时间分母包含完整八波，max_long_e2e 单列。输出 token 总数仍包含长请求。

**否决**　门槛为题规的 ≥0.95×，严格覆盖每个受保护子项。零权重不影响加权得分。缺项、非正分母、非有限值、不同工作量或 OOM 都不能晋级。比较原始映射时调用方应另附同一工作量和显存证明。S05 的短优先策略将短 P90 从约 213 ms 降至 22 ms，同时长请求最大 E2E 从约 0.486 s 升到 4.294 s，因此被拒绝。S09 也不能用其他组的提升抵消该失败。

### 3.3 V1 的输入假设

题录未提供完整请求文件。S02 每档用 64/128/128 条，S03 每流 64 条，S04 输入 512。S06 采用上述合成树。S11 的四域偏斜为 0.06、0.22、0.43、0.68。S13 两个单请求场景和三档饱和按输出 tok/s，饱和长度与条数复用 S07，SLO 暂按 128 条、每秒 2 条、3.2 秒。投机接受概率默认 0.7，随机种子 9102。V1 从 eager、连续批、原子提示、无前缀复用、无卷积缓存、无投机开始。S04 默认全部达标，S06 默认三种流成本相同，这两个假设会明显影响候选相对收益。

## 4. RLFSIR、角色和同步

verl 的工作进程边界与 MindSpeed-RL 风格混合引擎可以映射到同一份角色和通信描述。角色名说明职责，rank 集决定共享资源。Ray 序列化、3D HybridEngine 的重排与直接 HCCL/IPC 分开核算。V1 未导入这些框架或调用设备。

|题号|算法和模型|放置约束|
|---|---|---|
|R01|0.6B GRPO/RLVR|单卡共置，FSDP2 Actor 和 TP1 vLLM|
|R02|1.7B GRPO/RLVR|最多两卡，允许调整 Actor、Rollout 和 Ref 的放置|
|R03|1.7B Actor/Ref 与 0.6B Critic/RM 的 PPO|最多两卡，必须有 Critic、冻结 Ref 与 RM|
|R04|LFM2.5-1.2B GRPO|双卡共置、两个 FSDP2 rank 和一个 TP2 vLLM 实例|
|R05|1.7B 自建 GRPO|最多两卡，独立 Ascend decoder，BF16 与 FP32 AdamW，每次更新同步|

每题 8 次更新。GRPO 每步 8 组 × 4 回复，PPO 每步 32 条轨迹。V1 使用 256 token 提示和固定种子 9102 的 32 至 384 均匀整数响应长度，所有候选使用同一轨迹。可提供 256 个正整数替代长度。默认角色共置，双卡除 R04 外按两组 TP1 建模。

### 4.1 一次更新的依赖顺序

```text
Actor v(t) == Rollout v(t)
    → rollout → sleep → ref_rm_logprob → actor_critic_update
    → weight_refit v(t+1) → wake → 下一次采样
```

- **RolePlacementIR** 指定 Actor、Rollout、Ref、Critic、RM 的本地 rank 元组。各阶段设栅栏，阶段内相交 rank 串行，独立 rank 可重叠，结束取最晚时刻。Ref 与 RM 只执行前向。V1 不跨更新流水，以保护策略新鲜度。
- **RolloutEngineIR** 控制 vLLM-Ascend 或自建 Ascend decoder、TP 和并行生成槽。按最早释放槽补入变长回复。LPT 先分长回复，尾差等于最大槽负载减平均负载再乘 Decode 步时。尾差包含在 rollout_ms。利用已知长度排序是离线可达收益估计，在线需要独立的长度预测器，不能读取未来输出。
- **TrainUpdateIR** 控制 FSDP2、packed rmpad、融合 GAE/KL、融合优化器和拼包清零。非 packed 按批内最长回复补齐。训练近似前向加双倍反向，FSDP2 计入权重收集与梯度 reduce-scatter。Ref/RM、行为策略 logprob 和 Critic 估值计入 ref_rm_logprob_ms。
- **WeightRefitIR** 以 BF16 策略大小估算迁移。Ray 路径含双向主机序列化与集合通信，hybrid3d 计入重排和通信，hccl 直接传输，ipc 要求同 rank 集，分片转 TP1 仍需聚合。每步记录更新前、采样、更新后、安装四个版本，必须逐条等于 `(t,t,t+1,t+1)`，末步也检查。缩减同步频次的负例可仿真并会被否决。
- **MemoryLifecycleIR** 决定采样后是否释放 KV 以及是否迁移优化器。按角色累加 BF16 权重、FP32 主副本与 Adam 一二阶状态、梯度、激活、KV 池、refit 缓冲和运行时预留。每阶段保存每卡 GiB，任一卡超过容量即在 oom_stages 标记该阶段。睡眠和唤醒计时包含迁移，保留 KV 时训练阶段仍记该内存。容量模型不含真实分配器碎片。

池化速率为 `1000 * sum(response_tokens) / elapsed_ms`，分母覆盖所有更新的 rollout_ms、weight_refit_ms、ref_rm_logprob_ms、actor_critic_update_ms、sleep_wake_ms。先累加再相除，排除提示和 padding。吞吐不能代替版本检查。

### 4.2 数值门禁

- GRPO 按提示分组。每个奖励减组均值，再除以样本标准差加 1e-6，等值组返回零。重排生成结果时须先恢复原分组顺序。
- PPO 从后向前递推。令 d 为终止标志，δ 为 `r + γ(1-d)V_next - V`，优势为 `δ + γλ(1-d)A_next`，γ=1.0、λ=0.95。终止标志切断跨轨迹传播，截断轨迹可另给末值。
- KL 使用分类分布 `sum(p * (log p - log q))`，方向为当前策略到冻结参考。p 为零时该项为零，q 为零但 p 为正时为无穷，门禁拒绝非有限观测。
- R04 用三抽头因果卷积的两段短序列检验拼包边界，上一段末尾故意非零。段首清历史，比较整段输出。关闭 packed 清零时直接拒绝。
- `probe` 计算标量例题，独立展开的期望值由 `_oracle` 提供。默认逐元素绝对误差 ≤1e-6。可传入 `NumericalReplay` 比较板测和参考。标量见证只覆盖上述语义，实际模型仍要做 token logprob、奖励、Actor/Critic loss、优化器和重启重算。模拟版本账本也需由板上采样版本与实际权重安装记录复核。

## 5. 搜索接口与 Wave 2 交接

两个引擎共享有界父代、确定性的局部变异和全局非支配档案。相同目标向量只保留一个代表。Serving 最大化加权分和最差分项比，最小化最坏 P95 E2E 及峰值 HBM。RL 最大化池化响应吞吐，最小化峰值、尾差及同步时间。排序第一项强调吞吐或任务分，部署方可在前沿中按显存预算挑选。若没有可行解则返回空元组。

```python
from dataclasses import replace
from autotango.serving import ServingWorkloadSpec, simulate_serving, check_guardrails
from autotango.rl import RLWorkloadSpec, simulate_rl, check_equivalence

spec = ServingWorkloadSpec.for_task("S06")
base = simulate_serving(spec)
plan = replace(base.plan, kv=replace(base.plan.kv, radix=True))
trial = simulate_serving(spec, plan)
print(trial.profiles["tree"].prefix_hit_tokens, check_guardrails(spec, base, trial))

rl = RLWorkloadSpec.for_task("R03")
result = simulate_rl(rl)
print(result.versions, result.stage_peaks, check_equivalence(result))
```

1. 同时替换基线与候选的输入。用 `replace(spec, profiles=...)` 回填场景长度、速率与条数，任务身份和指标清单保持锁定。用 `replace(rl, response_lengths=tuple(lengths))` 回填轨迹。真实非周期到达与任意前缀文本需要后续 trace 适配器。
2. 通过 `evolve_serving` 和 `evolve_rl` 取前沿，保留完整计划、场景明细和容量。将板测特征回填成本参数前先检查 holdout 上的绝对误差和候选排序。分别记录主机回放、首批编译、HCCL 尺寸、专家负载与各阶段内存。
3. Serving 可用 `check_guardrails(code, baseline_map, candidate_map)` 比较与 `result.values` 同键的实测向量。板上另验贪婪解码、logprob、流式协议和输出 token 数。RL 的 `evolve_rl(replay=...)` 接受 `(plan, spec)` 回调，返回固定见证的 NumericalReplay。外部证据缺失时回调返回 None，候选会被丢弃。
4. 上板前将知识建议映射为合法 IR 变更，独立核查 Fixed、Joint、Adapt 和 OpenBuild 的可改范围。框架代码生成、KB 合并、真机提交和榜单发布均属于后续工作。Wave 1 产物不持有连接信息或主机路径。

验收命令为 `python3 -B -m unittest autotango/tests/test_v50_serving_rl_core.py`。
