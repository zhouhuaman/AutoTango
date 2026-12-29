# 0.2 大模型全生命周期基础设施与生态映射

[上一章](01-ascend-hardware-architecture.md)算出了矩阵乘和通信的时间下界。现在把一段耗时 10 ms 的计算缩短到 5 ms。它如果藏在另一条 20 ms 的通信流下面，训练步时可能没有变化。如果它恰好在每轮解码的关键路径上，生成 256 个 token 就有机会省下约 1.28 秒。判断收益之前，先画出等待关系。

## 1. 技术点全景关系与组合决策

从一次模型更新出发，先确定谁持有权重、谁等待它，再选计时窗口。图中实线表示数据去向，带标签的边标出前置条件、可叠加的优化和不能同时成立的状态。

```mermaid
flowchart TB
    D["数据 · 分段与有效标签"] --> T["训练 · 计算与梯度通信"]
    T --> W["显存 · 权重版本发布"]
    W --> S["服务 · 预填充和解码"]
    S --> R["强化学习 · 采样与更新"]
    R --> W
    S -->|requires| K["可用的 KV 页"]
    G["图回放 · 稳定形状"] -->|synergy| S
    S --> A["采样正在读旧版本"]
    A ---|excludes| B["在同一存储原地覆盖权重"]
    F["容错 · 恢复采样"] -->|requires| W
```

**依赖、协同与互斥矩阵**

| 技术点 | 依赖条件 | 协同项 | 互斥或冲突边界 |
|---|---|---|---|
| 预训练 | 有效 token 与全局批量 | TND 与分段监督 | 跨段因果掩码破坏独立样本 |
| 在线服务 | 请求到达与完成时间 | 图桶与连续调度 | 同一请求不能混用两套计时起点 |
| 在线强化学习 | 行为策略版本可追踪 | 分片重排与事件同步 | 未发布的权重不能供新轮采样 |
| 性能验证 | 固定任务与输入 | 代价估算、回放、实机配对 | 不同口径的吞吐不能直接相除 |

**按瓶颈选择组合**

| 瓶颈症状 | 先做什么 | 再叠加什么 | 验收依据 |
|---|---|---|---|
| 训练吞吐涨而损失漂移 | 查有效标签计数 | 对比分段输出和梯度 | 扰动前段不影响后段 |
| 首 token 慢 | 分离排队与预填充 | 对齐图捕获和形状 | 同一到达率的 TTFT 分位数 |
| 解码尾延迟大 | 记录并发与 KV 页 | 查排空和图桶填充 | SLO 内完成量 |
| 采样切换慢 | 按版本计权重传输 | 检查发布事件和重分片 | 完整更新周期耗时 |

## 三种工作负载怎样计时

### 工作负载的计时终点

```mermaid
flowchart TB
    W["同一组模型参数"] --> T["预训练"]
    W --> S["在线推理"]
    W --> R["在线强化学习"]
    T --> U["完成一次优化器更新"]
    S --> F["客户端收到首个 token"]
    S --> E["请求完整结束"]
    R --> I["新权重可供下一步采样"]
```

#### 调度单位与正确性约束

| 观察维度 | 预训练 | 推理服务 | 在线强化学习 |
|---|---|---|---|
| 计算形状 | 大矩阵前向与反向 | 长提示和逐步解码交错 | 采样、打分与更新交替 |
| 峰值显存 | 优化器状态、保存的激活、临时桶 | 权重、KV 页、图池 | 角色常驻量与切换时的副本 |
| 通信 | 同步梯度、拼参数、交换激活 | TP 归约、专家路由 | 训练通信与权重重分片 |
| 调度单位 | 微批和流水级 | 请求、块和解码轮 | 提示组、轨迹与策略版本 |
| 正确性 | 梯度、训练轨迹、断点恢复 | 输出、顺序、流式协议 | 行为概率、奖励与策略新鲜度 |

### 预训练的微批计数

设全局批量为 $G$，序列长 $S$，数据并行度 $D$，每卡微批 $b$。等长且整除时，每次更新包含 $G/(Db)$ 轮微批。TP 的多个 rank 共同处理一份样本，只计一次。

### 有效 token 吞吐

先明确是否扣除填充和忽略标签。若每步有效 token 数为 $N$，耗时为 $T$ 秒，卡数为 $p$，每卡峰值为 $P$，则

$$
R=N/T,\qquad {\rm MFU}=\frac{F_{\rm model}}{pPT}.
$$

### MFU 算力利用率

上一式的分子是约定的模型计算量，分母是所有卡在该步时内按峰值能完成的计算量。

稠密模型常用 $F_{\rm model}\approx6\Psi N$ 粗估，假设每个权重每 token 参与一次前向和两次反向矩阵乘。长序列要补注意力项，稀疏模型要区分激活参数和常驻参数。重算影响时间，重复执行的 FLOP 不再算作有效工作。

#### T01 双卡训练算例

以 T01 为例，$16/(2\times1)=8$，每步按输入计 $16\times2048=32768$ token。优化版两轮中位时间 2883.9 与 2888.1 ms，取平均得到约 11354 tok/s。代入 4,022,468,096 参数和单卡 320 TFLOP/s 的模型峰值，粗估 MFU 为 42.8%。若改用屏蔽段尾后的有效目标数，就要同时改分子和基线。

> **官方参考文档**：[训练入门](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/quick_start.md) · [并行架构](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md)

### 客户端 TTFT

令 $a_j,f_j,e_j$ 表示到达、首个输出和结束时刻。首 token 延迟 $\mathrm{TTFT}_j=f_j-a_j$。客户端记录的首 token 延迟同时包含排队、预填充和首个输出的传输时间。

### 端到端请求延迟

端到端延迟 $E_j=e_j-a_j$。若两个请求的首个 token 都等了 0.4 秒，一个生成 16 个 token，另一个生成 256 个，后者更容易受逐步解码延迟影响。比较时按输入和输出长度分组。

### SLO 达标吞吐

在 $T$ 秒计分窗口内，按约定请求集合 $\mathcal J$ 统计达标吞吐

$$
G_{\rm SLO}=\frac1T\sum_{j\in\mathcal J}\mathbf1\{\text{输出有效且 }E_j\le\tau\}.
$$

#### 排空时间对计分窗口的影响

假设有 1200 条计分请求，1080 条在 3.2 秒内正确完成，若计时 120 秒则达标吞吐为 9 req/s。若计入排空后窗口为 125 秒，就降至 8.64 req/s。

### 固定并发压测

固定并发下慢请求会推迟下一次到达。若始终维持 16 个在途请求，某个请求慢 1 秒，相应槽位也要晚 1 秒才能补入新请求。

### 开放流量压测

开放流量下到达时刻独立于完成时刻，长期输入超过处理能力会形成积压。两类实验不能只按平均并发对比。

> **官方参考文档**：[服务入门](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start.md) · [性能测试](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/evaluation/performance_testing.mdx)

### 在线强化学习的更新边界

一次同步更新从采样开始，经过奖励、参考策略与价值打分、优势计算、训练，直到新参数安装完成。设 $n_u$ 是第 $u$ 步全局有效响应数，按 token 计，$t_{ur}$ 是 rank $r$ 的完整步时，单位 ms。共享起点并在步末同步时，

$$
R_{\rm RL}=\frac{1000\sum_u n_u}{\sum_u\max_r t_{ur}}.
$$

#### 跨步吞吐的加权口径

不要把各阶段最慢值直接相加，最慢卡可能随阶段改变。也不要平均各步速率。例如两步都生成 736 个 token，分别用 1 秒和 3 秒，合并吞吐是 368 tok/s，算术平均却给出 490.67。只报采样速度还会漏掉训练和权重传输。

> **官方参考文档**：[角色依赖](https://github.com/volcengine/verl/blob/main/docs/hybrid_flow.rst) · [训练指标](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md)

## 框架迁移与语义核对

### GPU 与昇腾组件映射

| 工作层 | 常见 GPU 路径 | 昇腾侧入口 | 首先复核 |
|---|---|---|---|
| 内核 | CUDA、CUTLASS、Triton | Ascend C、TileLang-Ascend | 分块、布局、跨核事件 |
| 融合算子 | FlashAttention、Apex | torch_npu 融合算子 | 掩码方向、精度和累计段末 |
| 通信 | NCCL、NVLink、IB | HCCL、HCCS、RoCE | rank 映射和同步点 |
| 专家并行 | DeepEP、分组乘 | Dispatch、Combine、MC2 | 专家容量和路由逆置换 |
| 训练 | Megatron-Core、TorchTitan | MindSpeed-LLM、TorchTitan-NPU | 分片轴、复制参数和检查点 |
| 推理 | vLLM、SGLang | vLLM-Ascend、SGLang-NPU | 页表、图桶和请求取消 |
| RL | verl、OpenRLHF | verl 的 NPU 路径、MindSpeed-RL | 更新后权重视图和行为概率 |
| 图回放 | CUDA Graphs | ACLGraph、NPUGraph | 地址、形状与事件依赖 |

### TND 拼包的段间隔离

#### 解决什么问题

一次移植可以从两个相邻文档开始。先分别跑，再把它们打包成一条 TND 序列。若单跑一致、打包后第二篇不同，逐项恢复注意力边界、位置编号、段末标签和卷积状态。

#### 原理与机制

下例与仓内 T03 的等长自注意力路径一致。Q 和 KV 头数可以不同，段末偏移以 token 为单位，不含前导 0。调用者传入该版本所需的压缩因果掩码。头维为 128 时，点积缩放系数 $1/\sqrt{128}\approx0.08839$。对照单段结果时，检查是否在投影后和注意力核内重复缩放。

#### 适用场景与边界

本例要求每段的 Q 和 KV 等长。遇到压缩键或交叉注意力，分别构造两套累计段末。

#### 框架中的使用方式

```python
import torch_npu

def ascend_varlen_tnd_attention(q, k, v, ends, causal_mask):
    # ends 是主机整数序列，例如 (192, 512, 704, 1024)
    assert ends and all(a < b for a, b in zip((0, *ends), ends))
    assert ends[-1] == q.size(0) == k.size(0) == v.size(0)
    assert k.shape == v.shape and q.size(1) % k.size(1) == 0
    assert q.size(2) == k.size(2)
    return torch_npu.npu_fusion_attention(
        q.contiguous(), k.contiguous(), v.contiguous(), q.size(1),
        input_layout="TND", scale=q.size(-1) ** -0.5, keep_prob=1.0,
        sparse_mode=3, atten_mask=causal_mask,
        actual_seq_qlen=ends, actual_seq_kvlen=ends,
    )[0]
```

> **官方参考文档**：[融合注意力接口](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/ops/fusion_attention.md) · [变长注意力](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/variable_length_flash_attention.md)

### 因果卷积的跨段污染

#### 解决什么问题

T05 的短卷积会绕过注意力掩码，单独重置注意力无法切断历史。

#### 原理与机制

对核宽 3 的因果卷积，$y_t=w_0x_t+w_1x_{t-1}+w_2x_{t-2}$。新段第一项必须屏蔽两个历史抽头，第二项仍要屏蔽一个。只清段首输出会留下第二个 token 的污染。把前段最后两项放大，再检查后段输出和对前段的梯度，很容易暴露这种错误。

#### 适用场景与边界

只有真实文档边界才清空历史。序列并行的切片边界仍要接续同篇数据。

#### 框架中的使用方式

MindSpeed 用 `--reset-attention-mask --reset-position-ids` 取得分段语义。卷积仍须按同一组段末独立执行，参见[短卷积逐项测试](../01-pretraining/01-fundamentals-and-memory.md)。

> **官方参考文档**：[EOD 重置](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/eod-reset.md) · [混合模型的上下文切分](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/mcore/mamba_context_parallel.md)

### 主机同步造成的发射空隙

#### 解决什么问题

加速矩阵乘后，910B2 仍可能在每个小核之间等待 Python。

#### 原理与机制

循环中的 `.item()`、`.cpu()` 可能让主机先等设备完成，再决定下一次发射。

#### 适用场景与边界

只有同步落在关键路径才值得改。溢出判定等会改变更新的分支仍要先取得结果。

#### 框架中的使用方式

用 MindSpeed `--profile` 采集稳态步，对齐调用栈和设备队列。若空隙来自日志归约，单独试 `--async-log-allreduce`。

> **官方参考文档**：[性能采集](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/profile.md) · [异步日志](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/async-log-allreduce.md)

### 动态形状与图捕获

#### 解决什么问题

形状一变就卡顿时，记录图捕获次数和填充比例。

#### 原理与机制

把相近长度填到同一档，减少计算图变体，但会增加无效行。

#### 适用场景与边界

以 2049 行补到 4096 行为例，近一半行是填充。短请求占多数时应加测更小的形状档。

#### 框架中的使用方式

用 TorchTitan-NPU 的局部编译方式 `compiled = torch.compile(fn, fullgraph=True)` 测试无图中断的纯张量函数，与关闭编译对照。编译和设备图回放分开计数。

> **官方参考文档**：[局部编译与 AutoFuse](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/torch_compile.md)

### 采样前的权重同步

#### 解决什么问题

一次更新后首批采样长时间等权重，可能抵消整轮训练的收益。

#### 原理与机制

若只有训练切回采样很慢，统计参数是否经过主机序列化，核对共享存储地址和版本号。共享地址省去复制，却不能替代更新完成事件。

#### 适用场景与边界

同一块地址有未完成的读操作时不能直接写。跨进程或布局不同的模型还要核对参数重排。

#### 框架中的使用方式

在同一进程的 NPU 流上，可在写入结束后调用 `ready = torch.npu.Event()`、`ready.record(update_stream)`，再由 `sample_stream.wait_event(ready)` 放行读取。跨进程需另做版本确认。

> **官方参考文档**：[权重重切分](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [AllGather](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAllGather.md) · [上下文并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md) · [集合通信](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/README.md) · [昇腾迁移](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/transfer_to_npu_guide.md)

## 24 道基准任务

### 任务类型与优化范围

```mermaid
flowchart LR
    Q["24 个工作负载"] --> A["Fixed 13 题"]
    Q --> B["Joint 5 题"]
    Q --> C["Adapt 3 题"]
    Q --> D["OpenBuild 3 题"]
    A --> E["优化固定拓扑"]
    B --> F["联合选择拓扑"]
    C --> G["适配新模型"]
    D --> H["实现外部接口"]
```

表中目标框架描述题目约束。本地复现有时采用独立引擎，缺失的请求轨迹也会用代理输入补足。查看结果时要同时读实验协议。下表中 `i`、`o` 和 `c` 分别代表输入长度、输出长度和并发数。权重作用在倍率的对数上。

### T01–T06 预训练

| 题号与范围 | 目标框架与卡数 | 模型 | 负载 | 计分指标 | 准入条件 |
|---|---|---|---|---|---|
| `T01` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | BF16 固定 DP2，`seq=2048, GBS=16, MBS=1`，30 步 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | Loss / 梯度轨迹与收敛门禁 |
| `T02` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | BF16 固定 TP2，`seq=2048, GBS=16, MBS=1`，30 步 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | TP/SP 梯度范数去重与数值门禁 |
| `T03` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | 变长拼包 DP2，16 段与 4 段两档，`reset_attention_mask` | 两档（每档稳态权重 0.4，E2E 权重 0.1）加权 `tok/s` | 零跨文档注意力与梯度泄漏 |
| `T04` `Joint` | MindSpeed-LLM，≤4 卡 | Qwen3-8B | 默认 `PP2-DP2`，`seq=2048, GBS=16`，协同优化拓扑与源码 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | 64 GiB 跨步稳态无 OOM + 数值门禁 |
| `T05` `Adapt` | MindSpeed-LLM，1 卡 | LFM2.5-1.2B | 10 层因果短卷积 + 6 层 GQA，`seq=4096, GBS=4` | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | HF 与 MCore 之间的权重无损往返 + 数值门禁 |
| `T06` `OpenBuild` | Open Build，2 卡 | Qwen3-4B | 自建训练器覆盖 `long_seq (2048/16)` 与 `update_heavy (512/64)` | 两档稳态 `tok/s` 等权几何均值 | Step 30→31 独立进程重启状态一致 |

### S01–S13 推理服务

| 题号与范围 | 目标框架与卡数 | 模型 | 负载 | 计分指标 | 准入条件 |
|---|---|---|---|---|---|
| `S01` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 离线批处理两档（各 160 条），`i384/o256`、`i768/o128` | 两档输出 `tok/s` 等权几何均值 | 2 项分档均 `>= 0.95×` 基线 |
| `S02` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 在线饱和三档，Prefill (`c8`)、Balanced (`c32`)、Decode (`c32`) | 三档输出 `tok/s` 等权几何均值 | 3 项分档均 `>= 0.95×` 基线 |
| `S03` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 固定速率流（`c8`），短 `i256@5r/s`、长 `i1024@3r/s` | 两档中位 TTFT（取基线/候选） | 2 项换算比均 `>= 0.95×` 基线 |
| `S04` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | `10 req/s` 开放流（`c64, o128`），300 预热 + 1200 计分 | `E2E <= 3.2s` 的 SLO 达标 `req/s` | 输出正确性与流式协议门禁 |
| `S05` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 8 波混跑，每波 1 条 `i16384/o64` + 64 条 `i512/o128` | 短请求合并 `P90 TTFT`（越低越好） | 3 项零权重护栏 `>=0.95×`（短吞吐/短P95/长MaxE2E） |
| `S06` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | `c32, i2304/o16`，`shared`、`tree` 与 `independent` 三组 | `tree` 与 `shared` 输出 `tok/s` 等权 | `independent` 无复用对照 `>= 0.95×` |
| `S07` `Fixed` | SGLang，1 卡 | Qwen3-8B | 单卡 8B 三档饱和流（`c32` Prefill / `c64` Bal / `c64` Dec） | 三档输出 `tok/s` 等权几何均值 | 贪婪解码与输出一致性门禁 |
| `S08` `Fixed` | vLLM-Ascend，1 卡 | Qwen3-8B | 与 `S07` 完全同模型同负载，评测 `vLLM-Ascend` | 三档输出 `tok/s` 等权几何均值 | 贪婪解码与输出一致性门禁 |
| `S09` `Fixed` | SGLang，1 卡 | Qwen3-0.6B | 同一套代码通跑 `S01–S06` 全部 6 类场景 | 6 场景（各 1/6）方向归一化综合比 | 全部 15 项子指标（11 计分 + 4 护栏）均 `>=0.95×` |
| `S10` `Joint` | SGLang，≤2 卡 | Qwen3-14B | 14B 双卡联合优化，`Mixed` 交错流与 `Balanced` 流（`c32`） | 两档请求速率 `req/s` 等权几何均值 | 拓扑合法与输出一致性门禁 |
| `S11` `Joint` | vLLM-Ascend，≤2 卡 | Qwen3-30B-A3B | 稀疏 MoE，`Steady Decode (c64)` + 4 域漂移 Prefill | 稳态权重 0.5，四域各 0.125 | 专家路由精度与输出门禁 |
| `S12` `Adapt` | SGLang，1 卡 | LFM2.5-1.2B | 为 SGLang 新增短卷积+注意力混合架构昇腾服务能力 | Prefill 与 Decode 输出 `tok/s` 等权 | 混合状态隔离与生成正确性门禁 |
| `S13` `OpenBuild` | Open Build，1 卡 | Qwen3-8B | 空目录自建 OpenAI 兼容服务覆盖单请求×2 + 饱和×3 + SLO×1 | 6 档加权几何综合比（各象限 0.25） | 离线可复现 + HTTP 流式契约门禁 |

### R01–R05 在线强化学习

| 题号与范围 | 目标框架与卡数 | 模型 | 负载 | 计分指标 | 准入条件 |
|---|---|---|---|---|---|
| `R01` `Fixed` | verl + vLLM-Ascend，1 卡 | Qwen3-0.6B | 单卡共置 FSDP2 Actor + TP1 Rollout，8 步合计 256 条轨迹（本地） | 端到端 GRPO 合并响应 `tok/s` | 逐步权重刷新 + GRPO 组归一化等价 |
| `R02` `Joint` | verl + vLLM-Ascend，≤2 卡 | Qwen3-1.7B | 协同优化双卡 Actor/Rollout/Ref 放置与并行策略 | 端到端 GRPO 合并响应 `tok/s` | 策略版本账本 `(t,t,t+1,t+1)` + 奖励门禁 |
| `R03` `Joint` | verl + vLLM-Ascend，≤2 卡 | 1.7B + 0.6B | 四角色在线 PPO（1.7B Actor/Ref + 0.6B Critic/RM） | 端到端 PPO 合并响应 `tok/s` | GAE ($\gamma=1, \lambda=0.95$) + 正向 KL 门禁 |
| `R04` `Adapt` | verl + vLLM-Ascend，2 卡 | LFM2.5-1.2B | 双卡共置 `2×FSDP2 Actor + 1×TP2 vLLM` 在线 GRPO | 端到端 GRPO 合并响应 `tok/s` | 拼包因果短卷积段首历史清零门禁 |
| `R05` `OpenBuild` | Open Build，≤2 卡 | Qwen3-1.7B | 空目录自建可离线复现在线 GRPO 系统（FP32 AdamW） | 端到端 GRPO 合并响应 `tok/s` | 每步策略强制刷新 + 离线重放等价 |

### 指标归一化与几何均值

吞吐指标取候选除以基线，延迟指标取基线除以候选，统一记为 $r_k$。基线为零时先按具体协议处理，不能任意加一个极小数生成倍率。给定正确性已经通过、各正权重比值为正且 $\sum w_k=1$，仓内服务评估使用

$$
\min_{k\in\mathcal G}r_k\ge0.95,\qquad
R=\exp\left(\sum_{w_k>0}w_k\log r_k\right).
$$

### S05 零权重护栏

只对显式设置下限的集合 $\mathcal G$ 做第一项检查。S05 的短请求 P90 TTFT 若从 100 ms 降至 80 ms，计分比为 1.25。倘若长请求最大延迟从 10 秒涨至 11 秒，下限比只有 0.909，候选仍被拒绝。

### S09 场景权重分配

S09 把六个场景各赋 $1/6$，所以三档的 S02 每档占 $1/18$，单项 S04 占 $1/6$。公布条件几何均值时还应给出通过题数，避免失败题被均值掩盖。

## 性能结论的验证流程

### 从候选生成到实机验证

```mermaid
flowchart LR
    A["IR 描述候选"] --> B["V1 估算代价"]
    B --> C["V1.5 回放张量轨迹"]
    C --> D["V2 实机配对"]
    D --> E["检查误差与排序"]
    E -.-> B
```

### IR 约束与源码入口

IR 把互相制约的选择放在一起。启用 SP 要说明哪些参数仍复制，启用 TND 要保存段边界，改变采样并行度要给出从训练分片到推理分片的映射。读源码时可从以下入口开始。

| 目录 | 可追踪的决策 |
|---|---|
| `autotango/kb/` | 算子知识、适用条件与历史失败 |
| `autotango/training/` | FSIR、结构变换、拓扑和 HCCL 估算 |
| `autotango/training/virtual_runtime/` | 张量拦截、内存轨迹、算子查表和小模型数值检查 |
| `autotango/serving/` | ServingFSIR、请求事件、指标权重和下限 |
| `autotango/rl/` | RLFSIR、角色放置、版本和阶段显存 |
| `autotango/cli.py`、`autotango/studio/` | 启动任务和检查实验记录 |

### V1 代价估算

V1 适合排除明显不可行的方案。

### V1.5 张量轨迹回放

V1.5 可进一步检查形状、显存生存期和小规模数值。

### V2 实机配对验证

V2 才能观察真实分配器、网络争用和重复运行的差异。[训练实测](../06-benchmarks/02-pretraining-t01-t06.md)中 T04 首步成功、第二步 OOM，T06 默认环境续训哈希不一致，都是只看单步模拟会漏掉的问题。

### HCCL 耗时校准

校准也可能损害决策质量。v4.5 以消息大小留出验证，HCCL 耗时 MAPE 从 72.13% 降至 10.76%。

### 步时误差与排序相关性

22 个训练配置的步时 MAPE 从 17.27% 降至 13.38%，Spearman 排名相关却从 0.9526 降至 0.9198。若用途是从相近的候选里选最快者，还要把前几名放回同一环境复测。

### 分领域阅读入口

下一章从[参数和激活的显存账](../01-pretraining/01-fundamentals-and-memory.md)开始。关心在线请求可直接读[推理服务](../02-serving/01-prefill-decode-and-kv-cache.md)，关心采样与更新的衔接可读[强化学习](../03-rl/01-grpo-ppo-math-and-lifecycle.md)。候选如何生成见[统一 IR](../04-rsi-architecture/01-overview-and-fullstack-ir.md)，运行入口见[使用手册](../05-guides/01-quickstart-and-cli.md)。

## 昇腾框架官方文档索引

### 按状态归属定位框架

**昇腾六大开源框架官方文档总索引**覆盖 MindSpeed-LLM、TorchTitan-NPU、vLLM-Ascend、SGLang、verl 与 MindSpeed-RL。另列 MindSpeed 并行组件和 HCCL 通信库。查一个跨框架问题时，先按状态的所有者选入口。例如训练与生成的专家编号不一致，先查 MindSpeed-RL 的重切分，再查 vLLM-Ascend 的专家映射。只有发送、接收的逻辑区间一致后，通信时延才有可比性。

### 仓库分支与特性文档

| 层次 | 官方仓库主页 | 分支与核对快照 | 入门、特性与设计文档 |
|---|---|---|---|
| 并行基础 | [MindSpeed](https://gitcode.com/Ascend/MindSpeed) | `master` · `b2d2e775` | [安装](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/install_guide.md) · [快速开始](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/user-guide/quickstart.md) · [序列并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/sequence-parallel.md) · [混合上下文并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md) |
| 整模训练 | [MindSpeed-LLM](https://gitcode.com/Ascend/MindSpeed-LLM) | `master` · `c3e07aa1` | [安装](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/install_guide.md) · [预训练](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/quick_start.md) · [FSDP2](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/fsdp2_quick_start.md) · [特性矩阵](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/features/README.md) |
| 原生分片训练 | [TorchTitan-NPU](https://gitcode.com/cann/torchtitan-npu) | `master` · `c8990d9a` | [安装](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/installation.md) · [快速开始](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/user-guides/quickstart.md) · [架构](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md) · [上下文并行](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/feature_guides/context_parallel.md) |
| 集合通信 | [HCCL](https://gitcode.com/cann/hccl) | `master` · `3d8f1e57` | [快速开始](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/quick_start.md) · [架构](https://gitcode.com/cann/hccl/blob/master/docs/zh/architecture/architecture-brief.md) · [集合算法](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/README.md) · [AllReduce](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclAllReduce.md) |
| 推理引擎 | [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) | `main` · `6aa48276` | [安装](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/installation.md) · [快速开始](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start.md) · [特性矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/support_matrix/feature_matrix.md) · [EPLB设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/model_runner_v2_eplb.md) |
| 推理与调度 | [SGLang](https://github.com/sgl-project/sglang) | `main` · `32ebd074` | [安装](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx) · [快速开始](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/quick_start.mdx) · [特性矩阵](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx) · [调优](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx) |
| RL 控制与执行 | [verl](https://github.com/volcengine/verl) | `main` · `5b337616` | [NPU入门](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/quick_start.rst) · [HybridFlow](https://github.com/volcengine/verl/blob/main/docs/hybrid_flow.rst) · [后端矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md) · [采样校正](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr.md) |
| 昇腾分布式 RL | [MindSpeed-RL](https://gitcode.com/Ascend/MindSpeed-RL) | `master` · `adb494ad` | [安装](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/install_guide.md) · [GRPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/grpo.md) · [PPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/ppo.md) · [特性目录](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/README.md) · [权重重切分](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) |

#### 复现实验的版本记录

表中链接指向各仓主分支，版本会随上游推进。复现实验时把提交号与 CANN、torch_npu、推理引擎版本一起记录。算法口径见[在线更新](../03-rl/01-grpo-ppo-math-and-lifecycle.md)，跨进程交接见[分布式架构](../03-rl/02-distributed-rl-architecture.md)，配置和故障定位见[两仓专题导航](../03-rl/03-frameworks-verl-mindspeed-rl.md)。
