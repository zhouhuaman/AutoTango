# 4.4 虚拟运行时与 Sim2Real 校准

一条通信操作在微基准里耗时 3 ms，插入训练后未必使步时增加 3 ms。要知道它拖慢了哪一步，需要沿时间线找到发送就绪点、并行计算区间和首次等待位置。AutoTango 把事件采集、耗时建模和硬件测量分开，便于在同一轨迹上比较两套估时方法。

![V0-V3 证据隔离与 Sim2Real 校准阶梯](../assets/svg/evidence-ladder-sim2real.svg)

## 证据等级与防作弊标尺

| 证据 | 运行了什么 | 可以回答的问题 |
|---|---|---|
| V0 | `ConstraintEngine.check` 等静态检查 | 工作量、并行域、依赖和框架约束是否成立 |
| V1 | `VirtualTrainingEnv.simulate`、`simulate_serving` 或 `simulate_rl` | 给定模型假设时，时间或容量瓶颈在哪里 |
| V1.5 | PyTorch 执行拦截、事件回放和可选 CPU 数值检查 | 实际触发了哪些操作，是否有隐式同步、回退或分配风险 |
| V2 | 独立硬件测量，本书基准为单机 Ascend 910B2 | 本地配方在指定设备、负载与时间窗中的表现 |
| V3 | 更大规模的硬件回执 | 在回执覆盖的实际拓扑和物理平面上的表现 |

### V1.5 记录与验证边界

V1.5 记录使用 `V15VerificationResult`，默认 `verified_npu=False`。训练 `Result` 和 `Posterior` 的等级枚举不包含 V1.5。`integration.py` 通过快照和试验关联拦截结果，保留原来的 V1 预测。使用真机样本拟合过的查找表仍然产生预测。官方认证取决于独立评测流程，不由等级字段决定。

### Frozen Ruler 冻结标尺

上游回放实验用 `ruler.sha256` 核对 14 个既有虚拟运行时模块。复现实验时要让基线和候选共用一版 LUT、通信计价和分析器。升级标尺后应成对重放，避免把计时变化算成候选收益。

## 训练时间线与调用拦截

### V1 依赖与资源排程

V1 从 FSIR 构造计算和通信任务。`training/virtual_env.py` 中的 `RankMemoryLedger` 记录各 rank 的分配与释放，调度器按依赖和资源状态推进任务。`train-sim` 的 `step_ns` 以纳秒计，`--trace` 输出完整事件序列。默认只展示前 10 个事件。

### V1.5 框架执行路径

V1.5 让框架适配器在 PyTorch 中走过执行路径。通用 `train-v15-profile` 使用代表性的 rank 0 适配器，对基线和候选各运行 2 步。它与 [T01–T06 的全深度专用实验](../06-benchmarks/02-pretraining-t01-t06.md) 覆盖范围不同。

```mermaid
flowchart TB
    A["PyTorch 执行路径"] --> B["算子与存储事件"]
    A --> C["通信与同步事件"]
    B --> D["单个 rank 的事件带"]
    C --> D
    D --> E["分配器回放"]
    D --> F["按流和依赖排程"]
    E --> G["容量与步时报告"]
    F --> G
    H["CPU 数值对照"] --> I["候选判定"]
    G --> I
```

### VirtualNPUShim 接口

下列模块位于 `autotango/training/virtual_runtime/`。`VirtualNPUShim` 提供虚拟流、事件和融合算子接口。进入上下文时临时安装 `torch.npu` 和 `torch_npu` 接口，退出时恢复先前的模块状态。

### FakeTensor 算子拦截

`VirtualDispatchMode` 在 `FakeTensorMode` 下拦截 ATen 调用。虚拟张量提供形状与存储信息，无法提供模型计算后的真实数值。

#### 虚拟算子分派与元数据

`dispatch_interceptor.py` 对几类操作采用不同路径。

- 输入张量全部为真实 CPU 零维张量时，临时关闭调度模式执行，允许非捕获式 AdamW 的主机计数器正常推进。
- 输入全为真实的小型 int32、int64 或 bool 张量，且每个不超过 65,536 个元素时，计入 `metadata_reads` 并直接执行。`metadata(values)` 另把显式元数据转为 CPU int32。
- 其余路径遇到 `aten._local_scalar_dense.default` 时，发出阻塞的隐式 `VirtualSyncEvent`，名称为 `item`，返回占位值 `0.0`。把这个值用于分支选择会改变执行路径。遇到此类分支，应把控制条件改为可验证的主机元数据，或用真实输入单独核验。

#### 事件编号与计时单位

`EventTape.emit` 从 1 开始编号，每条依赖只能引用更早的事件。`host_ns` 是主机计时偏移，设备耗时按毫秒建模。记录到调用并不表示执行过对应 NPU 内核。

## 集合通信与性能分析

### FakeHCCL 集合通信

`FakeHCCLContext` 提供集合通信和点对点接口，`FakeWork` 表示异步工作。`validate_collectives` 可检查集合通信记录。估时应沿依赖看等待落在哪条流上，不能仅凭 `async_op=True` 判断通信已经隐藏。

### 虚拟分析器的区间合并

`VirtualAscendProfiler.profile` 先按流和依赖排程。在存在正式训练步时，步骤 0 作为准备阶段处理。对每个训练步分别合并计算区间和通信区间，再裁剪到该步窗口。

#### 重叠、暴露与气泡指标

| 指标 | 计算方法 |
|---|---|
| `overlapped_comm_ms` | 通信与计算区间交集的时长 |
| `exposed_comm_ms` | 通信区间扣除计算区间后的时长 |
| `bubble_ms` | 步时减计算和暴露通信时长，最低为零 |
| `host_bound_ms` | 设备空闲且受主机下发限制的时间，最多计到气泡时长 |
| `comm_overlap_ratio` | 平均重叠通信除以平均总通信，通信为零时取零 |

#### 等待窗口的逐段计算

例如计算占据第 0 至 5 ms，通信占据第 3 至 6 ms，下一项在第 7 ms 才开始。该窗口内重叠通信为 2 ms，暴露通信为 1 ms，气泡为 1 ms。只有证据表明下发受限时，才能把最后 1 ms 归给主机。

### Chrome Trace 导出

`VirtualAscendProfiler.build_chrome_trace(tape)` 返回含 `traceEvents` 的轨迹。也可向 `profile` 传入 `export_trace` 写出文件。对照两条轨迹时，先找同一步的通信开始位置，再看计算结束后还剩多少等待。

## 显存重放与数值门禁

### 共享存储与视图生命周期

`VirtualDispatchMode._track` 按底层存储标识区分 `alloc` 与 `view`，在最后一个相关引用释放时发出 `free`。把每个视图都算成新张量会高估显存，过早释放共享存储则会低估峰值。

### 缓存分配器重放

`NPUCachingAllocatorReplay.replay` 默认容量为 64 GiB，按 512 字节对齐。对齐后不超过 1 MiB 的请求走小池，默认申请 2 MiB 段。大池在 20 MiB 以内申请 20 MiB 段，更大的请求向上取整至 2 MiB 的倍数。空闲块按大小与地址索引，支持拆分和相邻合并。

#### 活跃分配与预留峰值

峰值分配表示活跃分配的高水位，峰值预留还包括缓存段。两者相减不能直接定位碎片。判断可持续运行时至少要跨过首次优化器更新，检查第二步峰值和常驻状态。T04 的反例见 [6.2](../06-benchmarks/02-pretraining-t01-t06.md)。

### TinyNumericalGate

`V15VirtualRuntimeVerifier.verify` 要求无模拟 OOM、算子数大于零且步时为有限正值。启用 `tiny` 时还要通过 `TinyNumericalGate.check`，报告包括损失、梯度、参数更新和文档相关差异。微型数值检查与全尺寸 BF16 训练的逐元素一致性是不同问题。

### 流式分块交叉熵推导

流式分块线性投影与交叉熵（StreamingChunkedLinearCE）在源码中由 `streaming_chunked_loss` 内的 `StreamingCE` 实现。设有效标签数为 $M>0$，一块隐藏状态为 $X$，投影权重为 $W$。对有效行，logits 的梯度为 $G=(P-Y)/M$，其中 $P$ 是 softmax 概率，$Y$ 是独热标签。忽略行的梯度置零。各块独立写入输入梯度 $GW$，再把 $G^\top X$ 累加到同一份权重梯度中。

#### 三次矩阵乘与梯度限制

`upstream_training.py` 的 `chunked_loss` 通过 checkpoint 限制活跃 logits。`streaming_chunked_loss` 在前向逐块计算损失和一阶梯度，用 `addmm_` 累积权重梯度，反向只按上游梯度缩放。设有效计算矩阵有 N 行，隐藏宽 H，词表宽 V，投影、输入梯度和权重梯度三个矩阵乘各约 2NHV FLOPs，合计约 6NHV，不含 softmax 等向量操作。实现按 `-100` 忽略标签，要求标签已对齐，且不支持二阶梯度。

## 两个独立的 V1 模拟器

### Serving DES 请求事件

`serving/des_simulator.py` 的 `_simulate_profile` 用最小堆安排到达和完成事件。同一时间戳的事件全部处理后再派发批次。固定速率模式按到达率预排请求，其他模式先填到并发上限，再随请求完成补位。`ramp` 中的请求消耗资源，但不计入最终请求集合。

#### 解码优先与前缀复用

`_batch` 先为已生成过 token 的请求分配解码预算，再处理预填充。`chunk_tokens=0` 保持提示整体处理。`RadixTree` 以符号块表示共享前缀，首次产生输出后才发布可复用路径。淘汰时保留活跃请求仍依赖的匹配路径。内部时钟用 ms，对外的首 token 与端到端时延用秒。`ServingResult.values` 只提取任务目标，`profiles` 保留每档的请求数、前缀命中量和峰值。

### RL 五阶段与六条事件

`rl/rl_simulator.py` 每次更新依次追加六条 `Stage`。`RLResult.sleep_wake_ms` 合并休眠和唤醒，因而可按五类时间分析。实际回执若只计四段，应明确休眠与唤醒是否发生及计入位置。

| 顺序 | 事件 | 汇总属性 |
|---|---|---|
| 1 | `rollout` | `rollout_ms` |
| 2、6 | `sleep`、`wake` | `sleep_wake_ms` |
| 3 | `ref_rm_logprob` | `ref_rm_logprob_ms` |
| 4 | `actor_critic_update` | `actor_critic_update_ms` |
| 5 | `weight_refit` | `weight_refit_ms` |

#### 响应轨迹与有效吞吐

未提供轨迹时，模拟器用种子 9102 生成 32 至 384 的整数响应长度。去填充时按长度求和，否则按批内最大长度补齐。吞吐始终按有效响应 token 总数乘 1000 再除以 `elapsed_ms`。模拟器可以生成过期策略的时间线，是否接受由 `check_equivalence` 决定。[R01–R05](../06-benchmarks/03-rl-r01-r05.md) 回放使用实测长度，不能用默认随机轨迹复算该表。

## 三条校准路径

### 910B2 的 86 样本查找表

`HardwareOpLUT.for_arch("Ascend910B2")` 默认返回解析先验。显式传入 `calibrated=True` 才加载随包提供的 910B2 校准表。`contracts.py` 中的同名类型是协议，实例化要从 `op_lut.py` 导入。

```bash
python3 -B - <<'PY'
from autotango.training.virtual_runtime.contracts import VirtualCommEvent
from autotango.training.virtual_runtime.op_lut import HardwareOpLUT

event = VirtualCommEvent(name="all_reduce", ranks=(0, 1), nbytes=64 << 20)
for calibrated in (False, True):
    lut = HardwareOpLUT.for_arch("Ascend910B2", calibrated=calibrated)
    print(lut.to_dict()["calibrated_samples"], round(lut.comm_ms(event), 4))
PY
```

#### 算子回退与通信插值

第二行应得到 86 和 3.4431，后者是双卡 64 MiB AllReduce 的中位毫秒数。`estimate_ms` 对没有工作量和形状的定点可直接返回固定值。常规计算先查算子及工作量桶，再退到算子倍率、族倍率和解析值。通信命中同一原语和组大小时，区间内线性插值，区间外沿用最近端点的有效速率。这样可以避免把另一种解析先验的倍率重复乘在拓扑耗时上。

### 服务与 RL 的共享定点

`serving.des_simulator.calibration()` 缓存 `Calibration910B2`，两个模拟器共用它。它直接读取 `op_scales` 和 `comm_fixed_ms`。小于第一个定点的非零消息从 0 字节、0.015 ms 的锚点插值，单卡或零字节直接返回零。该小消息规则与 `HardwareOpLUT.comm_ms` 的端点等速外推不同。

### 会话级配对回执

`train-calibrate` 按注册 ID 查找配对回执，`TrainingSession.import_receipt` 对通过项建立端到端桶，交给 `Sim2RealCalibrationMemory.fit`。`integration.make_verifier` 另查运行存储中的 `hardware/v15/` 表。只有配对证据中提供独立算子测量时才有更新算子表的依据。不能从整步时间倒推出每个算子都加速了相同比例。

#### V2 与 V3 回执要求

`training/evidence.py` 对通用 V2 回执检查 8 卡，对专项任务按题目卡数检查。V3 路径要求至少 16 个 rank 和物理平面证据，专项基准分支另限定 V2。导入还核对三组样本、每组至少 35 步以及配对顺序等条件。书中本地短窗口实验有独立协议，不能直接把报告 JSON 当成注册回执。

## 校准误差与候选排序

### HCCL 留出误差

[6.1 的留出实验](../06-benchmarks/01-operator-rsi-and-910b2-calibration.md) 中，通信 MAPE 从 72.1318% 降到 10.7646%。

### 全深训练 MAPE 与排序

22 个训练配置的 MAPE 从 17.2737% 降到 13.3831%，Spearman 却从 0.9526 降到 0.9198。若候选排序改变，先核对通信重叠和实际拓扑，再复测排序相邻的方案。平均误差无法单独说明哪一个候选值得部署。
