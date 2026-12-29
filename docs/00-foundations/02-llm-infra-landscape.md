# 0.2 大模型全生命周期基础设施与生态映射

[上一章](01-ascend-hardware-architecture.md)算出了矩阵乘和通信的时间下界。现在把一段耗时 10 ms 的计算缩短到 5 ms。它如果藏在另一条 20 ms 的通信流下面，训练步时可能没有变化。如果它恰好在每轮解码的关键路径上，生成 256 个 token 就有机会省下约 1.28 秒。判断收益之前，先画出等待关系。

## 三种工作负载怎样计时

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

| 观察维度 | 预训练 | 推理服务 | 在线强化学习 |
|---|---|---|---|
| 计算形状 | 大矩阵前向与反向 | 长提示和逐步解码交错 | 采样、打分与更新交替 |
| 峰值显存 | 优化器状态、保存的激活、临时桶 | 权重、KV 页、图池 | 角色常驻量与切换时的副本 |
| 通信 | 同步梯度、拼参数、交换激活 | TP 归约、专家路由 | 训练通信与权重重分片 |
| 调度单位 | 微批和流水级 | 请求、块和解码轮 | 提示组、轨迹与策略版本 |
| 正确性 | 梯度、训练轨迹、断点恢复 | 输出、顺序、流式协议 | 行为概率、奖励与策略新鲜度 |

### 训练以更新为边界

设全局批量为 $G$，序列长 $S$，数据并行度 $D$，每卡微批 $b$。等长且整除时，每次更新包含 $G/(Db)$ 轮微批。TP 的多个 rank 共同处理一份样本，只计一次。若每步有效 token 数为 $N$，耗时为 $T$ 秒，卡数为 $p$，每卡峰值为 $P$，则

$$
R=N/T,\qquad {\rm MFU}=\frac{F_{\rm model}}{pPT}.
$$

稠密模型常用 $F_{\rm model}\approx6\Psi N$ 粗估，假设每个权重每 token 参与一次前向和两次反向矩阵乘。长序列要补注意力项，稀疏模型要区分激活参数和常驻参数。重算影响时间，重复执行的 FLOP 不再算作有效工作。

以 T01 为例，$16/(2\times1)=8$，每步按输入计 $16\times2048=32768$ token。优化版两轮中位时间 2883.9 与 2888.1 ms，取平均得到约 11354 tok/s。代入 4,022,468,096 参数和单卡 320 TFLOP/s 的模型峰值，粗估 MFU 为 42.8%。若改用屏蔽段尾后的有效目标数，就要同时改分子和基线。

> **官方参考文档**：[训练入门](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/training/quick_start.md) · [并行架构](https://gitcode.com/cann/torchtitan-npu/blob/master/docs/architecture.md)

### 服务以客户端为边界

令 $a_j,f_j,e_j$ 表示到达、首个输出和结束时刻。首 token 延迟 $\mathrm{TTFT}_j=f_j-a_j$，端到端延迟 $E_j=e_j-a_j$。在 $T$ 秒计分窗口内，按约定请求集合 $\mathcal J$ 统计达标吞吐

$$
G_{\rm SLO}=\frac1T\sum_{j\in\mathcal J}\mathbf1\{\text{输出有效且 }E_j\le\tau\}.
$$

假设有 1200 条计分请求，1080 条在 3.2 秒内正确完成，若计时 120 秒则达标吞吐为 9 req/s。若计入排空后窗口为 125 秒，就降至 8.64 req/s。固定并发下慢请求会推迟下一次到达，开放流量下到达时刻独立于完成时刻，长期输入超过处理能力会形成积压。两类实验不能只按平均并发对比。

> **官方参考文档**：[服务入门](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start.md) · [性能测试](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/evaluation/performance_testing.mdx)

### 在线强化学习要等新权重可用

一次同步更新从采样开始，经过奖励、参考策略与价值打分、优势计算、训练，直到新参数安装完成。设 $n_u$ 是第 $u$ 步全局有效响应数，按 token 计，$t_{ur}$ 是 rank $r$ 的完整步时，单位 ms。共享起点并在步末同步时，

$$
R_{\rm RL}=\frac{1000\sum_u n_u}{\sum_u\max_r t_{ur}}.
$$

不要把各阶段最慢值直接相加，最慢卡可能随阶段改变。也不要平均各步速率。例如两步都生成 736 个 token，分别用 1 秒和 3 秒，合并吞吐是 368 tok/s，算术平均却给出 490.67。只报采样速度还会漏掉训练和权重传输。

> **官方参考文档**：[角色依赖](https://github.com/volcengine/verl/blob/main/docs/hybrid_flow.rst) · [训练指标](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md)

## 迁移框架时，先核对张量和同步语义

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

一次移植可以从两个相邻文档开始。先分别跑，再把它们打包成一条 TND 序列。若单跑一致、打包后第二篇不同，逐项恢复注意力边界、位置编号、段末标签和卷积状态。下例与仓内 T03 的等长自注意力路径一致。Q 和 KV 头数可以不同，段末偏移以 token 为单位，不含前导 0。调用者传入该版本所需的压缩因果掩码。头维为 128 时，点积缩放系数 $1/\sqrt{128}\approx0.08839$。对照单段结果时，检查是否在投影后和注意力核内重复缩放。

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

对核宽 3 的因果卷积，$y_t=w_0x_t+w_1x_{t-1}+w_2x_{t-2}$。新段第一项必须屏蔽两个历史抽头，第二项仍要屏蔽一个。只清段首输出会留下第二个 token 的污染。把前段最后两项放大，再检查后段输出和对前段的梯度，很容易暴露这种错误。

若数值一致但吞吐下降，分别查三处。时间线上小核之间有空洞时，先查循环内的 `.item()`、`.cpu()` 和 Python 分支。形状一变就卡顿时，记录图捕获次数和填充比例。若只有训练切回采样很慢，统计参数是否经过主机序列化，核对共享存储地址和版本号。共享地址省去复制，却不能替代更新完成事件。

> **官方参考文档**：[上下文并行](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/zh/features/hybrid-context-parallel.md) · [集合通信](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/coll_algo_intro/README.md) · [昇腾迁移](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/transfer_to_npu_guide.md)

## 24 道题怎样读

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

### 预训练

| 题号与范围 | 目标框架与卡数 | 模型 | 负载 | 计分指标 | 准入条件 |
|---|---|---|---|---|---|
| `T01` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | BF16 固定 DP2，`seq=2048, GBS=16, MBS=1`，30 步 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | Loss / 梯度轨迹与收敛门禁 |
| `T02` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | BF16 固定 TP2，`seq=2048, GBS=16, MBS=1`，30 步 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | TP/SP 梯度范数去重与数值门禁 |
| `T03` `Fixed` | MindSpeed-LLM，2 卡 | Qwen3-4B | 变长拼包 DP2，16 段与 4 段两档，`reset_attention_mask` | 两档（每档稳态权重 0.4，E2E 权重 0.1）加权 `tok/s` | 零跨文档注意力与梯度泄漏 |
| `T04` `Joint` | MindSpeed-LLM，≤4 卡 | Qwen3-8B | 默认 `PP2-DP2`，`seq=2048, GBS=16`，协同优化拓扑与源码 | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | 64 GiB 跨步稳态无 OOM + 数值门禁 |
| `T05` `Adapt` | MindSpeed-LLM，1 卡 | LFM2.5-1.2B | 10 层因果短卷积 + 6 层 GQA，`seq=4096, GBS=4` | 训练 `tok/s`（稳态权重 0.8，E2E 权重 0.2） | HF 与 MCore 之间的权重无损往返 + 数值门禁 |
| `T06` `OpenBuild` | Open Build，2 卡 | Qwen3-4B | 自建训练器覆盖 `long_seq (2048/16)` 与 `update_heavy (512/64)` | 两档稳态 `tok/s` 等权几何均值 | Step 30→31 独立进程重启状态一致 |

### 在线与离线推理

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

### 强化学习

| 题号与范围 | 目标框架与卡数 | 模型 | 负载 | 计分指标 | 准入条件 |
|---|---|---|---|---|---|
| `R01` `Fixed` | verl + vLLM-Ascend，1 卡 | Qwen3-0.6B | 单卡共置 FSDP2 Actor + TP1 Rollout，8 步合计 256 条轨迹（本地） | 端到端 GRPO 合并响应 `tok/s` | 逐步权重刷新 + GRPO 组归一化等价 |
| `R02` `Joint` | verl + vLLM-Ascend，≤2 卡 | Qwen3-1.7B | 协同优化双卡 Actor/Rollout/Ref 放置与并行策略 | 端到端 GRPO 合并响应 `tok/s` | 策略版本账本 `(t,t,t+1,t+1)` + 奖励门禁 |
| `R03` `Joint` | verl + vLLM-Ascend，≤2 卡 | 1.7B + 0.6B | 四角色在线 PPO（1.7B Actor/Ref + 0.6B Critic/RM） | 端到端 PPO 合并响应 `tok/s` | GAE ($\gamma=1, \lambda=0.95$) + 正向 KL 门禁 |
| `R04` `Adapt` | verl + vLLM-Ascend，2 卡 | LFM2.5-1.2B | 双卡共置 `2×FSDP2 Actor + 1×TP2 vLLM` 在线 GRPO | 端到端 GRPO 合并响应 `tok/s` | 拼包因果短卷积段首历史清零门禁 |
| `R05` `OpenBuild` | Open Build，≤2 卡 | Qwen3-1.7B | 空目录自建可离线复现在线 GRPO 系统（FP32 AdamW） | 端到端 GRPO 合并响应 `tok/s` | 每步策略强制刷新 + 离线重放等价 |

### 有权重的指标和必须过线的指标

吞吐指标取候选除以基线，延迟指标取基线除以候选，统一记为 $r_k$。基线为零时先按具体协议处理，不能任意加一个极小数生成倍率。给定正确性已经通过、各正权重比值为正且 $\sum w_k=1$，仓内服务评估使用

$$
\min_{k\in\mathcal G}r_k\ge0.95,\qquad
R=\exp\left(\sum_{w_k>0}w_k\log r_k\right).
$$

只对显式设置下限的集合 $\mathcal G$ 做第一项检查。S05 的短请求 P90 TTFT 若从 100 ms 降至 80 ms，计分比为 1.25。倘若长请求最大延迟从 10 秒涨至 11 秒，下限比只有 0.909，候选仍被拒绝。S09 把六个场景各赋 $1/6$，所以三档的 S02 每档占 $1/18$，单项 S04 占 $1/6$。公布条件几何均值时还应给出通过题数，避免失败题被均值掩盖。

## 一个性能结论需要哪些证据

```mermaid
flowchart LR
    A["IR 描述候选"] --> B["V1 估算代价"]
    B --> C["V1.5 回放张量轨迹"]
    C --> D["V2 实机配对"]
    D --> E["检查误差与排序"]
    E -.-> B
```

IR 把互相制约的选择放在一起。启用 SP 要说明哪些参数仍复制，启用 TND 要保存段边界，改变采样并行度要给出从训练分片到推理分片的映射。读源码时可从以下入口开始。

| 目录 | 可追踪的决策 |
|---|---|
| `autotango/kb/` | 算子知识、适用条件与历史失败 |
| `autotango/training/` | FSIR、结构变换、拓扑和 HCCL 估算 |
| `autotango/training/virtual_runtime/` | 张量拦截、内存轨迹、算子查表和小模型数值检查 |
| `autotango/serving/` | ServingFSIR、请求事件、指标权重和下限 |
| `autotango/rl/` | RLFSIR、角色放置、版本和阶段显存 |
| `autotango/cli.py`、`autotango/studio/` | 启动任务和检查实验记录 |

V1 适合排除明显不可行的方案。V1.5 可进一步检查形状、显存生存期和小规模数值。V2 才能观察真实分配器、网络争用和重复运行的差异。[训练实测](../06-benchmarks/02-pretraining-t01-t06.md)中 T04 首步成功、第二步 OOM，T06 默认环境续训哈希不一致，都是只看单步模拟会漏掉的问题。

校准也可能损害决策质量。v4.5 以消息大小留出验证，HCCL 耗时 MAPE 从 72.13% 降至 10.76%。22 个训练配置的步时 MAPE 从 17.27% 降至 13.38%，Spearman 排名相关却从 0.9526 降至 0.9198。若用途是从相近的候选里选最快者，还要把前几名放回同一环境复测。

下一章从[参数和激活的显存账](../01-pretraining/01-fundamentals-and-memory.md)开始。关心在线请求可直接读[推理服务](../02-serving/01-prefill-decode-and-kv-cache.md)，关心采样与更新的衔接可读[强化学习](../03-rl/01-grpo-ppo-math-and-lifecycle.md)。候选如何生成见[统一 IR](../04-rsi-architecture/01-overview-and-fullstack-ir.md)，运行入口见[使用手册](../05-guides/01-quickstart-and-cli.md)。

## 昇腾全栈主流框架官方仓库与文档总索引

**昇腾六大开源框架官方文档总索引**覆盖 MindSpeed-LLM、TorchTitan-NPU、vLLM-Ascend、SGLang、verl 与 MindSpeed-RL。另列 MindSpeed 并行组件和 HCCL 通信库。查一个跨框架问题时，先按状态的所有者选入口。例如训练与生成的专家编号不一致，先查 MindSpeed-RL 的重切分，再查 vLLM-Ascend 的专家映射。只有发送、接收的逻辑区间一致后，通信时延才有可比性。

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

表中链接指向各仓主分支，版本会随上游推进。复现实验时把提交号与 CANN、torch_npu、推理引擎版本一起记录。算法口径见[在线更新](../03-rl/01-grpo-ppo-math-and-lifecycle.md)，跨进程交接见[分布式架构](../03-rl/02-distributed-rl-architecture.md)，配置和故障定位见[两仓专题导航](../03-rl/03-frameworks-verl-mindspeed-rl.md)。
