# 3.2 在线 RL 算法演进：DAPO、IS 与 LoRA

承接 [3.1 PPO/GRPO 数学、GAE/KL 与显存潮汐](01-grpo-ppo-math-and-lifecycle.md)，本章系统梳理 verl 与 MindSpeed-RL 已落地的在线 RL 算法演进：DAPO 非对称裁剪与动态采样、Rollout Correction 重要性采样、RLOO/OPO/GPG 谱系及 LoRA RL 微调。

## 在线 RL 算法演进

### DAPO 非对称裁剪

#### 解决什么问题

假设四个回答长短悬殊，同时出现全对组和全错组。此时需要分别决定哪些组进入训练、长回答占多少梯度、靠近长度上限怎样打分，以及正优势动作可以放大多少。四个选择可以独立消融。

#### 原理与机制

```mermaid
flowchart TB
    P["按提示采样 G 条"] --> V["验证器输出原始分数与长度"]
    V --> F["按指定指标统计组内方差"]
    F -->|"方差为零且开启过滤"| P
    F -->|"保留完整组"| S["计算含长度惩罚的奖励与优势"]
    S --> C["按优势符号做非对称裁剪"]
    C --> D["全局有效 token 加权"]
```

| 选择 | 目标或判据 | 在 910B2 上复算的小例子 |
|---|---|---|
| PPO | 逐步 $A_t$ 来自 GAE，价值目标为 $A_t+V_t$ | 上文末步 $A=2$，需保存 Critic 输出 |
| GRPO / RLVR | 可验证分数 $R_i$，组内 $(R_i-\mu)/(s+\varepsilon)$ | 全对组策略项为零，固定预算仍占 4 条 |
| Clip-Higher | $C=\min(\rho A,\operatorname{clip}(\rho,1-\epsilon_{\rm low},1+\epsilon_{\rm high})A)$ | 取 0.20、0.28，正优势 2、比率 1.4 时收益从 2.40 变 2.56。负优势 −2、比率 0.6 时仍取 −1.60 |
| Dynamic Sampling | 保留 $\operatorname{std}_g(f)>0$ 的多样本组 | 8 组中 3 组等值，只留下 20 条，目标 32 条还差 3 个完整组 |
| Token-Level Policy Gradient Loss | $L=-\sum_{it}m_{it}C_{it}/\sum_{it}m_{it}$ | 长 2、6 的两条逐位收益为 1、0，token 均值 0.25，逐条均值再平均为 0.5 |
| Overlong Reward Shaping | 硬上限 $H$、缓冲 $b$、强度 $a$，在 $L\le H$ 时加 $-a\max(0,L-H+b)/b$ | $H=20480,b=4096,a=1$，长 16384、18432、20480 分别扣 0、0.5、1 |

#### 适用场景与边界

增大上界只放宽正优势侧的限制。若有效组太少，先拆开报告每组贡献与生成成本。

#### 框架中的使用方式

在 verl 专用配方下先保留 `actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28`，固定样本比较两侧裁剪比例。

> **官方参考文档**：[verl·四项改动](https://github.com/volcengine/verl/blob/main/docs/algo/dapo.md)

### 动态采样与长度惩罚

#### 解决什么问题

8 组训练数据中若有 4 组全等，固定采样可能只有半数提示提供组内排序信号。

#### 原理与机制

```mermaid
flowchart TB
    S["同组两条都答对，长短不同"] --> F{"按什么过滤？"}
    F -->|准确率| A["两条均为 1"]
    F -->|最终奖励| L["先按超长程度扣分"]
    A --> Z["组内全等"]
    L -->|同分| Z
    L -->|异分| K["保留组内排序信号"]
    Z --> B{"还有补采预算？"}
    B -->|有| R["换提示补采"]
    B -->|无| E["记录不足批"]
```

过滤指标 $f$ 决定了操作顺序。用原始准确率时，两条都答对、长度不同仍可能被过滤。用最终奖励时应先做长度塑形，方差可能已非零。补采会改变训练样本的难度分布，也会消耗额外生成时间。应同时报生成总数、保留组数、截断率和有效训练 token/s。全等组比例接近 1 时必须限制补采轮数并记录不足批的处理方式。

#### 适用场景与边界

verl 文档的过滤和奖励缓冲由专用 recipe 消费，直接传给通用 PPO 入口前应确认配置树和奖励管理器。MindSpeed-RL 原例的 Actor 资源为 64 卡，表中长响应仅用于算分。若把 32 条都推到 20480，按 112 KiB/位置估算，仅响应 KV 就达 70 GiB，单卡需降低同时在途数。R01–R05 不引入补采。

#### 框架中的使用方式

```yaml
# verl 的 DAPO recipe 配置层级，缩小提示批量
data: {gen_batch_size: 12, train_batch_size: 8, max_response_length: 20480}
algorithm:
  adv_estimator: grpo
  filter_groups: {enable: true, metric: acc, max_num_gen_batches: 10}
actor_rollout_ref:
  rollout: {n: 4}
  actor: {clip_ratio_low: 0.2, clip_ratio_high: 0.28, loss_agg_mode: token-mean}
reward_model:
  overlong_buffer: {enable: true, len: 4096, penalty_factor: 1.0}
```

```yaml
# MindSpeed-RL 的 A2 20k 配方节选，显式打开原例关闭的过滤
rl_config:
  token_level_loss: true
  clip_higher_enable: true
  clip_ratio_low: 0.2
  clip_ratio_high: 0.28
  overlong_buffer_enable: true
  rollout_max_tokens: 20480
  overlong_buffer: 4096
  overlong_buffer_penalty_factor: 1.0
  filter_groups_enable: true
  filter_groups_metric: acc_for_dapo
  filter_groups_train_batch_size: 32
  filter_groups_max_batches: 10
```

> **官方参考文档**：[verl·四项改动](https://github.com/volcengine/verl/blob/main/docs/algo/dapo.md) · [MindSpeed-RL·训练流程](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/dapo.md) · [A2原始配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/dapo_qwen25_32b_A2_20k.yaml)

### 采样失配与重要性修正

#### 解决什么问题

前文以行为策略兼作旧策略。异步更新、不同算子精度、采样截断都可能破坏这一等式。现在显式区分生成分布 $\mu$、训练侧冻结快照 $p_0$、可求导的当前分布 $p_\theta$。Ref 仍单独用于正则。对同一状态、同一已选动作有

#### 原理与机制

$$
w_t=\exp(\log p_0-\log\mu),\quad
\rho_t=\exp(\log p_\theta-\log p_0),\quad
w_t\rho_t=p_\theta/\mu.
$$

```mermaid
flowchart LR
    B["生成器保存行为概率"] --> W["旧快照除以行为概率"]
    O["训练器冻结旧快照"] --> W
    O --> R["当前概率除以旧快照"]
    P["当前 Actor"] --> R
    W --> T["停止梯度并截权或拒绝"]
    R --> C["PPO clip"]
    T --> L["加权有效目标"]
    C --> L
```

在 $p_0$ 的支持被 $\mu$ 覆盖时，固定状态下 $\mathbb E_\mu[w f]=\sum_y p_0(y)f(y)$。分离模式可用 $-\operatorname{mean}_m[\operatorname{stopgrad}(w)C(\rho,A)]$。若三项概率依次为 0.10、0.15、0.18，得到 1.5 和 1.2。对 $A=1$，先裁策略再乘权得到 1.8，直接把乘积裁到 1.2 会削弱校正。Top-k 把某动作概率置零后，样本中已经没有该动作，放大其他动作也无法恢复它。

序列比率要沿有效动作累加对数差再取指数。连续 32 个 1.1 会累乘到 21.11。逐 token 权重只校正给定状态的动作分布，无法完整修复前缀分布漂移。TIS 将权重限制在上界，拒绝采样或区间掩码会舍弃部分位置，两者都要说明引入的偏差。对权重 $[1,1,1,5]$，有效样本量 $(\sum w)^2/\sum w^2=64/28$，截到 2 后为 $25/7$。记录截断前后两值、被拒比例及按长度分桶的尾部分位数。

#### 适用场景与边界

旁路模式 `bypass_mode: true` 省去旧快照前向，直接用生成概率作旧概率。PPO 的当前对行为比已经包含失配，不能再机械乘一次同样的比率。先在零滞后小批上分离引擎误差，再放开版本窗口。R04 的单步 MAE 不能直接取指数当作 IS 权重，绝对值和平均都丢失了逐位置方向。

#### 框架中的使用方式

用 verl Rollout Correction 分开记录校正比和策略比。

```yaml
algorithm:
  rollout_correction:
    bypass_mode: false
    rollout_is: token
    rollout_is_threshold: 2.0
    rollout_is_batch_normalize: false
    rollout_rs: null
actor_rollout_ref:
  rollout: {calculate_log_probs: true}
```

> **官方参考文档**：[校正配置与诊断](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr.md) · [IS与拒绝采样](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr_math.md) · [权重及掩码实现](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/rollout_corr_helper.py)

### RLOO 留一基线

#### 解决什么问题

若用包含自身的组均值，当前分数也参与扣减。

#### 原理与机制

对 $G>1$，把其他 $G-1$ 条的均值作基线，$A_i=G(R_i-\bar R)/(G-1)$。四条分数为 0、0、1、1 时，优势为正负 $2/3$。

```mermaid
flowchart TB
    B["锁定数据和评测预算"] --> A["比较优势基线"]
    A --> O["严格同策略且长度不均用 OPO"]
    A --> G["仅有组分数时对照 GPG"]
    B --> E["跟踪条件熵与高协方差位置"]
    B --> S["生成与训练分布不合时检查 score"]
```

#### 适用场景与边界

单例没有可留出的对照。当前实现保留单例得分，不能据此解释组内差异。

#### 框架中的使用方式

verl 设 `algorithm.adv_estimator=rloo actor_rollout_ref.rollout.n=4`，以同题索引分组，核对非单例组的优势和。

> **官方参考文档**：[基准表](https://github.com/volcengine/verl/blob/main/docs/algo/baseline.md) · [留一实现](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py)

### OPO 长度加权

#### 解决什么问题

短答和长答同权的基线，未必能使所有动作上的优势加和为零。

#### 原理与机制

```mermaid
flowchart LR
    S["短答 2 个动作，得分 1"] --> B["基线 (2 × 1 + 6 × 0) / 8 = 0.25"]
    L["长答 6 个动作，得分 0"] --> B
    B --> A["短答优势 0.75"]
    B --> C["长答优势 −0.25"]
    A -->|乘 2| X["贡献 1.5"]
    C -->|乘 6| Y["贡献 −1.5"]
    X & Y --> T["动作优势之和为 0"]
```

让每个动作对基线贡献一次。两条响应分别长 2 和 6 时，较长一条对基线的影响是较短一条的三倍。下表将它和同一批数据可用的其他处理方式并列。

| 入口 | 数学对象与选型 | 手算与检查 |
|---|---|---|
| Baseline | 上游是数据集、模型与方法的对照表。策略梯度的基线则是 $R-b(s)$，与动作无关的基线在同策略期望下不改变梯度 | 固定同一组 8 题、同一解码预算，6 题通过为 75%。改变采样次数后需另列指标 |
| Entropy | $H=-\sum p\log p$，最小化损失时可加 $-cH$。Clip-Cov 屏蔽选中项，KL-Cov 对高协方差位置增加偏离代价 | 二元分布从 0.5/0.5 到 0.9/0.1，熵从 0.693 降到 0.325 nat。同步看通过率与长度，防止把收敛当作坍缩 |
| OPO | 组内 $b=\sum_i L_iR_i/\sum_iL_i$，$A_i=R_i-b$。每批一次更新，禁止跨版复用 | 长度 2、6，分数 1、0，基线 0.25，优势 0.75、−0.25，长度加权和为零 |
| GPG | 当前实现对多样本组用 $A_i=(R_i-\bar R_g)B/(\max(1,M)f_{\rm norm})$，$M$ 为批内得分非零的响应数，$B$ 为响应数 | 一组 0、0、1、1，默认 $f_{\rm norm}=1$，优势为 −1、−1、1、1。分数整体平移可能改变 $M$ |
| Score Centering | 对 $g(y)=\nabla_\theta\log p_\theta(y\mid s)$ 扣除 $\mathbb E_\mu g$，处理行为分布下 score 均值漂移 | 若某维 score 为 1、−1，行为概率 0.6、0.4，扣 0.2 后为 0.8、−1.2。奖励保持原值 |

#### 适用场景与边界

OPO 要求同一批只做一次策略更新。若混入旧版轨迹，加权和为零也不能保证同策略。

#### 框架中的使用方式

OPO 在 verl 中设 `algorithm.adv_estimator=opo`，令 `data.train_batch_size` 与 `actor_rollout_ref.actor.ppo_mini_batch_size` 同为 8，`ppo_epochs=1`，熵系数和 KL 关闭。改测 GPG 时同时改 `algorithm.adv_estimator=gpg` 和 `actor_rollout_ref.actor.policy_loss.loss_mode=gpg`。测熵干预时单独选择 `clip_cov` 或 `kl_cov`。对照组每次只改一个机制。

> **官方参考文档**：[OPO](https://github.com/volcengine/verl/blob/main/docs/algo/opo.md)

### GPG 稀疏奖励缩放

#### 解决什么问题

奖励非零的响应只有少数时，按整批平均会稀释信号。

#### 原理与机制

```mermaid
flowchart LR
    subgraph A["示例批次仅含一组"]
        R["得分 0、0、1、1"] --> C["减均值 0.5"]
        R --> M["4 条响应，2 条非零"]
    end
    C --> D["中心化后为 ±0.5"]
    M --> F["默认倍率 4 / 2 = 2"]
    D & F --> Y["优势 −1、−1、1、1"]
    Z["若全零，分母下限为 1"] --> O["中心化后仍全零"]
```

上表中的 $B/M$ 随有效回答数变化。32 条中仅 4 条非零，默认缩放为 8。全部为零时分母下限为 1，中心化优势仍为零。

#### 适用场景与边界

奖励整体加常数会改变非零计数。与组内标准化对照时先固定奖励零点。

#### 框架中的使用方式

verl 组合 `algorithm.adv_estimator=gpg actor_rollout_ref.actor.policy_loss.loss_mode=gpg`，同时记录批内非零数与梯度范数。

> **官方参考文档**：[GPG](https://github.com/volcengine/verl/blob/main/docs/algo/gpg.md)

### 熵与协方差干预

#### 解决什么问题

二元分布从均匀变为 0.9 对 0.1 后，熵从 0.693 降到 0.325 nat，采样多样性可能不足。

#### 原理与机制

```mermaid
flowchart LR
    A["有效动作"] --> E["熵从 0.693 降至 0.325 nat"]
    A --> V["估计优势与对数概率的协方差"]
    V --> S{"选中高影响位置？"}
    S -->|否| K["保留原目标"]
    S -->|选用 Clip-Cov| C["屏蔽该项"]
    S -->|选用 KL-Cov| L["增加该位置偏离代价"]
    E -.-> M["结合通过率和长度判断多样性"]
```

先记录有效动作的熵，再观察优势与对数概率的协方差。Clip-Cov 屏蔽选中的高影响项，KL-Cov 对相应位置增加偏离代价。

#### 适用场景与边界

若低熵伴随通过率上升，先确认是否已学会任务。保持生成温度、长度上限与提示集合不变。

#### 框架中的使用方式

在 verl 对照轮分别用 `actor_rollout_ref.actor.policy_loss.loss_mode=clip_cov` 和 `actor_rollout_ref.actor.policy_loss.loss_mode=kl_cov`，比较响应长度、熵与通过率。

> **官方参考文档**：[熵干预](https://github.com/volcengine/verl/blob/main/docs/algo/entropy.md)

### 分数函数中心化

#### 解决什么问题

生成分布和训练分布不一致时，行为分布下的 score 均值可能漂移。

#### 原理与机制

```mermaid
flowchart LR
    subgraph S["同一状态下的一维梯度"]
        A["动作甲，梯度 1"] -->|概率 0.6| M["行为均值 0.2"]
        B["动作乙，梯度 −1"] -->|概率 0.4| M
    end
    M --> X["甲减均值得 0.8"]
    M --> Y["乙减均值得 −1.2"]
    X & Y --> T["加权均值回到 0"]
    R["原奖励"] -.->|保持不变| G["与中心化梯度配合"]
    X & Y --> G
```

将每个动作的对数概率梯度减去行为分布下的条件期望。比较前表的熵和梯度均值，可以分开诊断分布收缩与均值偏移。

#### 适用场景与边界

下例的 128 是要返回的概率项数，独立于采样时允许的候选数。对 736 个位置，每项按 FP32 概率和 int32 ID 估算，额外列为 736 KiB。须核对后端是否能提供该列、截断支持及尾部估计。仅记录选中 token 的 logprob 不足以恢复条件期望。

#### 框架中的使用方式

```yaml
# verl，独立的旁路实验
algorithm:
  adv_estimator: rloo
  rollout_correction:
    bypass_mode: true
    loss_type: reinforce
    score_centering: true
    rollout_is: null
actor_rollout_ref:
  actor:
    policy_loss: {loss_mode: bypass_mode}
  rollout: {n: 4, calculate_log_probs: true, logprobs_mode: processed_logprobs, topk_log_probs: 128}
```

> **官方参考文档**：[基准表](https://github.com/volcengine/verl/blob/main/docs/algo/baseline.md) · [熵干预](https://github.com/volcengine/verl/blob/main/docs/algo/entropy.md) · [OPO](https://github.com/volcengine/verl/blob/main/docs/algo/opo.md) · [GPG](https://github.com/volcengine/verl/blob/main/docs/algo/gpg.md) · [Score-Centering](https://github.com/volcengine/verl/blob/main/docs/algo/score_centering.md) · [尾部估计](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/score_centering.py)

### 逐位置最优基线

#### 解决什么问题

同一条响应里不同动作的梯度能量不同，统一减一个组均值会忽略差异。

#### 原理与机制

```mermaid
flowchart TB
    S["手头的数据"] -->|"只有偏好对"| D["DPO"]
    S -->|"可迭代产生对手样本"| P["SPIN 或 SPPO"]
    S -->|"学生轨迹可由教师逐位评分"| O["OPD"]
    S -->|"有行为概率与回报"| V["检查方差和策略偏离"]
    V -->|"基线方差大"| T["OTB"]
    V -->|"比率掩码不合适"| R["DPPO 或 DRO"]
    V -->|"偏差集中于局部片段"| G["TRIAGE"]
```

| 方法 | 变化与数值检查 | 接入位置 |
|---|---|---|
| OTB | 同一位置的回报按累计梯度能量代理加权，$b_t=\sum_i W_{it}G_{it}/(\sum_i W_{it}+\varepsilon)$。权重 1、3，回报 1、0，基线约 0.25 | `adv_estimator: optimal_token_baseline`，还需逐位概率平方和 |
| DPPO | 用已选动作与其余动作的二元散度构造掩码。概率 0.01 到 0.02、0.4 到 0.8 的比率同为 2，二元 TV 却分别为 0.01、0.4 | `policy_loss.loss_mode` 选 `dppo_tv` 或 `dppo_kl` |
| DRO | 单项损失为 $-A\log p_\theta+\beta(\log p_\theta-\log p_0)^2/2$。对数差 0.2、系数 0.5 时惩罚 0.01 | `loss_mode: dro` 配正的 `dro_beta`，优势按该目标另构造 |
| TRIAGE | 负优势段门控，正优势段修复。默认 64 位置负优势段若均差 −0.2 且无极端值，负差位置归一化前权重为 0.3 | `loss_mode: triage` 并回传生成概率，另查 128 位置修复段 |
| DPO | 令 $d$ 为偏好回答与次选回答的策略对参考对数比之差，损失 $-\log\sigma(\beta d)$。若 $d=0$，损失为 0.693 | MindSpeed-RL 成对输入，省去在线采样 |
| SPIN / SPPO | SPIN 用更新后的对手生成下一轮对照样本，SPPO 以自博弈的偏好反馈更新。4 个候选做无序两两比较有 6 对 | 单列比较次数、对手版本、裁判成本，按各自 recipe 运行 |
| OPD | 学生先采样，教师在学生访问过的状态上给密集信号。32 条各 128 个动作，需对齐 4096 个预测位置 | `distillation.enabled: true`，教师与学生的分词和词表必须一致 |

#### 适用场景与边界

在 64 GiB 设备上，OTB 每个位置只多存一个 FP32 平方和，4096 个位置仅 16 KiB。但若计算时临时物化 151936 列 FP32 logits，就需要约 2.32 GiB。应按[词表投影的峰值](05-verl-ascend-deep-dive.md)重新选微批。以上方法的上游入口覆盖多种硬件，未在 R01–R05 中比较收敛效果。

#### 框架中的使用方式

```yaml
# verl 的 OTB 实验，按指南关闭不能返回所需统计量的融合路径
algorithm: {adv_estimator: optimal_token_baseline}
actor_rollout_ref:
  model: {use_fused_kernels: false}
  actor: {calculate_sum_pi_squared: true}
  rollout: {n: 4}
```

> **官方参考文档**：[OTB](https://github.com/volcengine/verl/blob/main/docs/algo/otb.md) · [DPPO](https://github.com/volcengine/verl/blob/main/docs/algo/dppo.md) · [DRO](https://github.com/volcengine/verl/blob/main/docs/algo/dro.md) · [TRIAGE](https://github.com/volcengine/verl/blob/main/docs/algo/triage.md) · [DPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/dpo.md) · [成对配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/dpo_qwen3_30b_a3b_A3.yaml) · [SPIN](https://github.com/volcengine/verl/blob/main/docs/algo/spin.md) · [SPPO](https://github.com/volcengine/verl/blob/main/docs/algo/sppo.md) · [OPD](https://github.com/volcengine/verl/blob/main/docs/algo/opd.md)

### 离线偏好与 DPO

#### 解决什么问题

只有偏好对、没有在线采样与逐项奖励时，无法直接恢复同策略轨迹。

#### 原理与机制

```mermaid
flowchart LR
    P["同一提示"] --> A["优选回答掩码"]
    P --> B["次选回答掩码"]
    subgraph D["只累加各自有效响应位置"]
        A --> X["优选 log π − log πref"]
        B --> Y["次选 log π − log πref"]
    end
    X & Y --> M["优选对数比减次选对数比"]
    M -->|差为零| T["损失 log 2"]
    M -->|正温度系数下差值增大| L["偏好损失下降"]
```

对每个提示分别求优选、次选回答相对于参考模型的对数比，再求差。两者相同时二分类损失为 $\log 2$。

#### 适用场景与边界

提示必须相同，响应掩码分别构造。OPD 还需在线学生轨迹，不能用成对数据替代。

#### 框架中的使用方式

```yaml
# MindSpeed-RL 的离线 DPO 入口
megatron_training:
  stage: dpo
  is_pairwise_dataset: true
  dpo_loss_type: sigmoid
```

> **官方参考文档**：[DPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/dpo.md) · [成对配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/dpo_qwen3_30b_a3b_A3.yaml)

### LoRA 策略微调

#### 解决什么问题

全参优化器和每轮整模刷新可能比可训练增量大几个数量级。

#### 原理与机制

令冻结投影为 $W_0\in\mathbb R^{d_o\times d_i}$，训练 $A\in\mathbb R^{r\times d_i},B\in\mathbb R^{d_o\times r}$，推理读 $W_0+(\alpha/r)BA$。保持原基座可让 Ref 在关闭适配器时复用它，前提是 Ref 定义确实等于该基座。若参考策略还含初始适配器，就要冻结那一版。

```mermaid
flowchart LR
    W["冻结基座"] --> F["Ref 视图"]
    W --> M["按目标布局一次合并"]
    A["训练 A 和 B"] --> M
    A --> D["只发适配器与版本"]
    D --> R["已持有基座的 Rollout"]
    M --> R
```

以 28 个 $2048\times2048$ 投影、秩 16 为例，单层可训练参数从 4194304 降到 65536。单卡未分片时，按每个可训练参数 FP32 主权重和两矩 12 B，合计从 1344 MiB 降至 21 MiB，少 1323 MiB。原 BF16 基座 224 MiB 仍需保存，适配器约 3.5 MiB。梯度、激活、合并临时区与 KV 另计。这个比例只针对选中的方阵。

#### 适用场景与边界

verl 的 SGLang 路径按该版说明需 `merge: true`，Megatron 走 Bridge 的 `model.lora` 子树。MindSpeed-RL 在训练到推理转换中合并，示例配置使用 `megatron_training`，与说明页的 `megatron_config` 写法有别。合并前对齐 QKV 通道与分片轴，每次从干净基座构造，避免在上一步已合并权重上再次相加。固定输入对比未合并、合并、关闭适配器三路输出，再测同步字节数与峰值。

#### 框架中的使用方式

```yaml
# verl FSDP2 与原生适配器加载路径
actor_rollout_ref:
  actor: {strategy: fsdp2}
  model:
    lora_rank: 16
    lora_alpha: 32
    target_modules: [q_proj]
    lora: {merge: false}
  rollout: {name: vllm, layered_summon: true}
```

```yaml
# MindSpeed-RL，按 A2 训练文件的字段层级
megatron_training:
  lora_r: 128
  lora_alpha: 128
  lora_target_modules: [linear_qkv, linear_proj, linear_fc1, linear_fc2]
  lora_ckpt_filter: true
rl_config: {share_backbone: true}
```

> **官方参考文档**：[verl·LoRA](https://github.com/volcengine/verl/blob/main/docs/advance/ppo_lora.rst) · [GRPO-LoRA](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/grpo_lora.md) · [A2配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_lora_qwen25_32b_A2.yaml)
