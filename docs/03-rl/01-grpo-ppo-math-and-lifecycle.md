# 3.1 PPO、GRPO 与一次在线更新

[推理服务](../02-serving/03-frameworks-vllm-sglang-moe.md)通常在发出最后一个 token 后结束请求。在线强化学习还要留下证据，说明这个 token 是哪个策略、在什么上下文下、按多大概率选出来的。若只保留生成文本，下一次前向可能因权重、分词或采样设置变化而无法还原行为概率。

本章的算例分两类。R01–R05 保留本地 910B2 实验的采样预算、损失和计时口径。其余算例用小张量手算，或按每卡 64 GiB 做容量预算。YAML 是对应仓的局部覆盖项，需叠加到同版本的模型、数据和启动配置中。

## 技术点全景关系与组合决策

沿一次更新跟踪三个概率来源。Rollout 记录行为概率，更新前冻结旧策略，参考策略用于约束偏离。先核对每个动作的身份和终止位置，再决定优势与损失。

```mermaid
flowchart TB
    A["Rollout 采样"] --> B["奖励与终止判定"] --> C["优势估计"] --> D["策略与价值更新"] --> E["发布下一版"]
    B -.->|"依赖 requires"| X00["真实动作掩码"]
    B -.->|"协同 synergy"| X01["末项规则分数"]
    B -.->|"互斥 excludes"| X02["把填充当 EOS"]
    C -.->|"依赖 requires"| X10["同组齐全或旧价值"]
    C -.->|"协同 synergy"| X11["组内归一或 GAE"]
    C -.->|"互斥 excludes"| X12["同一优势重复套两种估计"]
    D -.->|"依赖 requires"| X20["冻结旧概率"]
    D -.->|"协同 synergy"| X21["全局有效行归约"]
    D -.->|"互斥 excludes"| X22["旁路后重复乘校正比"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| 奖励与终止判定 | 真实动作掩码 | 末项规则分数 | 把填充当 EOS |
| 优势估计 | 同组齐全或旧价值 | 组内归一或 GAE | 同一优势重复套两种估计 |
| 策略与价值更新 | 冻结旧概率 | 全局有效行归约 | 旁路后重复乘校正比 |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 逐步信用分配 | 四角色 PPO、GAE、价值裁剪 | 先查末项奖励和跨段泄漏 |
| 可验证答案且 Critic 太大 | GRPO、组内标准化、零方差检查 | 同题重排后优势应不变 |
| 长回复与全等组过多 | DAPO、长度塑形、有限补采 | 固定轨迹基准不许替换样本 |
| 采样与训练概率不符 | FP32 对照、版本审计、重要性校正 | 先排除错位与错版，再分析权重尾部 |

## 四角色 PPO 与轨迹边界

### 四角色与规则奖励

#### 解决什么问题

生成、评分、参考概率和价值预测来自不同状态，混用会让同一条轨迹出现两套训练目标。

#### 原理与机制

提示为 $x$，响应为 $y_0,\dots,y_{T-1}$。在动作 $y_t$ 之前，状态为 $s_t=(x,y_{<t})$。行为策略 $\pi_{\rm old}$ 负责生成，当前 Actor $\pi_\theta$ 对同一动作重算概率，Ref 是冻结的 $\pi_{\rm ref}$。行为策略可以由采样时保存的概率和版本表示，无需永远常驻第三份策略权重。

```mermaid
flowchart TB
    A["Actor 采样"] --> T["轨迹和行为 logprob"]
    T --> R["Ref 计算参考概率"]
    T --> M["RM 给出末端分数"]
    T --> C["Critic 估计旧价值"]
    R --> G["奖励与优势"]
    M --> G
    C --> G
    G --> U["更新 Actor 和 Critic"]
```

| 角色 | 读入 | 输出 | R03 中是否更新 |
|---|---|---|---|
| Actor | 状态与候选动作 | 采样动作、行为及重算 logprob | 更新 |
| Ref | 相同状态和动作 | 参考 logprob | 冻结 |
| Critic | 动作前状态 | 标量价值 | 更新 |
| RM | 完整提示与响应 | 序列分数 | 冻结 |

离线 SFT 的目标来自数据集，通常只对响应位置求监督损失。在线 PPO 的动作来自策略本身，分数决定提高还是降低该动作的概率。GRPO 用同一提示的多条响应相互比较，省去 Critic。可验证奖励训练（RLVR）描述奖励来源，规则验证器和优势估计方法是两项独立选择。

#### 适用场景与边界

以一组四个乘法答案为例，规则验证器先解析最终答案，逐条返回 `[0, 1, 1, 0]`。可以把这个分数放在末动作上交给 GAE，也可以直接在组内标准化。前者的 Critic 会看到不同前缀，后者的同一条响应共享一个优势。解析失败、超时、算错应分列统计。若一轮 256 条里有 16 条验证器超时，把它们都记成错误会让成功率最多少 6.25 个百分点。

#### 框架中的使用方式

在 MindSpeed-RL PPO 配方中用 `rl_config: {adv_estimator: gae, rule_reward: true}` 对照规则奖励。测冻结 RM 时沿用对应模型配方，单列打分耗时。

> **官方参考文档**：[verl·PPO](https://github.com/volcengine/verl/blob/main/docs/algo/ppo.md) · [MindSpeed-RL·PPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/ppo.md) · [规则奖励](https://github.com/volcengine/verl/blob/main/docs/preparation/reward_function.rst)

### EOS 与响应掩码

#### 解决什么问题

EOS 与填充共用 ID 时，简单比较相等会漏掉最后一个真实动作。

#### 原理与机制

令 $m_t$ 表示有效响应位置，$d_t$ 表示该动作使轨迹终止。普通 EOS 早停包括首个 EOS，之后的位置无效。没有 EOS 时仍按真实长度屏蔽右填充。提示参与模型前向但不计入响应目标。如果 padding ID 和 EOS 相同，必须保留真实生成长度。

```mermaid
flowchart LR
    P["提示参与前向"] --> A["首个响应 m=1"]
    A --> E["第一个 EOS 也计入损失"]
    E --> T["后续位置 m=0 且禁止自举"]
```

#### 适用场景与边界

R03 本地实验固定响应预算，不以 EOS 提前停止。末个预算位置按终点处理，后继价值取零。时间限制截断但任务仍继续时，最后一步可使用额外估计的 $V(s_{t+1})$ 自举，同时停止跨片段传递优势。以下递推使用终点价值为零的约定。

#### 框架中的使用方式

以 `eos_id=2`、右填充也为 2 为例，响应数组 `[7,2,2,2]` 真实长度为 2，掩码为 `[1,1,0,0]`。若按 `ids != 2` 生成掩码，验证器的终局奖励就会错放在 7 上。

用 verl 的 `actor_rollout_ref.rollout.calculate_log_probs=true` 导出行为概率，对照每行实际响应长度检查首末项。

> **官方参考文档**：[PPO计算流程](https://github.com/volcengine/verl/blob/main/docs/algo/ppo.md) · [PPO数据与启动](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/ppo.md)

### GAE 反向递推

#### 解决什么问题

只有末项拿到奖励，前面的动作仍需按时间传播信用。

#### 原理与机制

令 $e_t$ 仅在最后一个有效动作上为 1，序列分数为 $R_\psi$。R03 从逐 token 奖励中扣除行为策略相对 Ref 的 KL 估计，系数 $\beta=0.01$。估计器 $k_3$ 稍后推导。

$$
r_t=m_t\left[e_tR_\psi-\beta k_3(\log\pi_{\rm ref}-\log\pi_{\rm old})\right].
$$

令 $V_t$ 为冻结的旧 Critic 估计，$c_t=(1-d_t)m_{t+1}$，边界外 $m_T=0$。从后往前计算

$$
\begin{aligned}
\delta_t &=m_t(r_t+\gamma c_t V_{t+1}-V_t),\\
A_t &=m_t(\delta_t+\gamma\lambda c_t A_{t+1}),\\
\hat R_t&=m_t(A_t+V_t).
\end{aligned}
$$

后一条轨迹的起点可能紧跟前一条末端，两个位置都有效，只有 $d_t$ 能切断递推。取 $r=(1,2,0,3)$、$V=(0.5,1,2,1)$、$d=(0,1,0,1)$、$\gamma=1,\lambda=0.95$，四个位置均有效。

| 反向顺序 | 允许接续 | $\delta_t$ | $A_t$ | $\hat R_t$ |
|---|---|---:|---:|---:|
| 3 | 否 | 2 | 2 | 3 |
| 2 | 是 | −1 | −1 + 0.95 × 2 = 0.90 | 2.90 |
| 1 | 否 | 1 | 1 | 2 |
| 0 | 是 | 1.5 | 1.5 + 0.95 × 1 = 2.45 | 2.95 |

为了同时发现掩码和下标错误，可以把第 2 个位置（从零编号）的价值改成 200。前两项优势仍应为 2.45 和 1。再把 padding 写成 NaN。无效位必须在参与运算前被替换，因为 NaN 乘零仍是 NaN。

```python
import torch

def build_strict_eos_response_mask(ids, lengths, eos_id):
    # 每行一条右填充响应，lengths 不含填充，空响应长度为 0。
    valid = torch.arange(ids.size(1), device=ids.device) < lengths[:, None]
    eos = (ids.eq(eos_id) & valid).long()
    return valid & (eos.cumsum(1) - eos == 0)

@torch.no_grad()
def compute_fp32_gae_and_returns(rewards, values, valid, done,
                                 gamma=1.0, lam=0.95, whiten=False):
    assert rewards.shape == values.shape == valid.shape == done.shape
    m = valid.bool()
    r = torch.where(m, rewards.float(), 0.0)
    v = torch.where(m, values.float(), 0.0)
    a = torch.zeros_like(v)
    carry = v.new_zeros(v.size(0))
    next_v = torch.zeros_like(carry)
    next_valid = torch.zeros_like(carry, dtype=torch.bool)
    for t in reversed(range(v.size(1))):
        cont = m[:, t] & ~done[:, t].bool() & next_valid
        delta = r[:, t] - v[:, t] + gamma * torch.where(cont, next_v, 0.0)
        carry = delta + gamma * lam * torch.where(cont, carry, 0.0)
        a[:, t] = carry
        next_v, next_valid = v[:, t], m[:, t]
    returns = a + v
    if whiten:
        n = m.sum().clamp_min(1)
        centered = torch.where(m, a - a.sum() / n, 0.0)
        a = centered * torch.rsqrt(centered.square().sum() / n + 1e-8)
    return a, returns
```

`whiten` 只影响策略使用的优势，价值目标用白化前的值。示例白化范围是输入张量，跨卡全局白化需同步有效计数、一阶和二阶统计量。R03 本地实现不做这一步。对单行单轨迹短响应，令 $M_{jk}=(\gamma\lambda)^{k-j}$ 当 $k\ge j$，否则为零，则 $A=\delta M^\top$。多轨迹要构造块对角矩阵。矩阵法时间与存储随长度平方增长，长序列可用分段反向扫描。

```mermaid
flowchart RL
    D["位置 3 EOS A=2"] --> C["位置 2 A=0.90"]
    C -->|"终止边界截断"| X["下一项贡献为零"]
    X --> B["位置 1 EOS A=1"]
    B --> A["位置 0 A=2.45"]
```

#### 适用场景与边界

**两个上游实现的边界。** verl 的 `compute_gae_advantage_return` 在观察位置保留下一有效价值与递推量，先算回报，再对优势做掩码白化。MindSpeed-RL 同名函数按相邻列取下一价值，在递推结束后用 `eos_mask` 白化。前者可跨过工具观察，后者需要检查上游传入的值和奖励是否已正确处理。两者都不能从一串连续的 1 推断中间有两条独立轨迹。拼包后应先恢复轨迹维度，或按显式段界分段扫描。

#### 框架中的使用方式

```yaml
# verl 的 GAE 与奖励项，复现这里的系数
algorithm:
  adv_estimator: gae
  gamma: 1.0
  lam: 0.95
  use_kl_in_reward: true
  kl_penalty: low_var_kl
  kl_ctrl: {type: fixed, kl_coef: 0.01}
actor_rollout_ref:
  actor: {use_kl_loss: false}
```

这组键指定估计器、递推系数与 KL 位置。对齐 R03 还要核对框架是否白化优势、是否允许提前终止、长序列是否裁剪指数输入。用上表比较**白化前**的回报目标，能把递推误差和归一化差异分开。

> **官方参考文档**：[优势估计](https://github.com/volcengine/verl/blob/main/docs/algo/ppo.md) · [GAE与KL实现](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py) · [MindSpeed-RL优势实现](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/trainer/utils/compute_utils.py) · [训练配置](https://github.com/volcengine/verl/blob/main/verl/trainer/config/ppo_trainer.yaml)

### PPO 策略裁剪

#### 解决什么问题

优势符号相反时，同一个 1.4 倍概率比应触发不同侧的限制。

#### 原理与机制

$$
\rho_{i,t}(\theta) = \exp\!\left(\log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t}) - \log \pi_{\theta_{\text{old}}}(y_{i,t} \mid x_i, y_{i,<t})\right)
$$

记 $N=\sum_{i,t}m_{i,t}$，为本次更新全局有效响应位置数。固定旧概率、优势和回报目标，省略样本下标，令 $C(\rho,A)=\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)$。策略损失为 $-\sum m C/N$。

同样是 $\rho=1.4$，若 $A=2$，取 $\min(2.8,2.4)=2.4$。若 $A=-2$，取 $\min(-2.8,-2.4)=-2.8$。先截断全部比率再乘优势会把第二种情况也截掉，丢失纠正信号。

#### 适用场景与边界

先排除熵和额外 KL 的贡献，再看超出区间的正负优势各有多少。

#### 框架中的使用方式

在 verl Actor 子树用 `actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.2`，固定旧概率复算目标。

> **官方参考文档**：[PPO参数分域](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/ppo_yaml.md) · [策略与价值损失](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py) · [Actor 字段](https://github.com/volcengine/verl/blob/main/verl/trainer/config/actor/actor.yaml)

### 价值函数裁剪

#### 解决什么问题

一个批次里价值预测跳动过大，下一轮优势基线也会变化。

#### 原理与机制

价值函数的裁剪以旧预测为中心。记 $v_{it}=V_\phi(s_{i,t})$，$\bar v_{it}$ 为采样时保存的旧预测。对每个有效位置取两种平方误差中较大的一项，仍用全局有效位置数 $N$ 归一化。

$$
v^c_{it}=\bar v_{it}+\operatorname{clip}(v_{it}-\bar v_{it},-\epsilon_v,\epsilon_v).
$$

$$
L_{\rm Critic}=\frac{1}{2N}\sum_{i,t}m_{it}
\max\!\left((v_{it}-\hat R_{it})^2,(v^c_{it}-\hat R_{it})^2\right).
$$

R03 取 $\epsilon_v=0.2$。例如旧价值 1、当前 1.5、目标 2，裁剪值为 1.2，平方误差取 $\max(0.25,0.64)=0.64$。Actor 和 Critic 参数独立时可合并损失反向，各自裁剪梯度并更新。若共享主干，要明确两种损失如何合并到共享梯度。

```mermaid
flowchart TB
    O["冻结旧快照"] --> P["旧 logprob 与当前 logprob 求比"]
    O --> V["旧价值限定新价值变化"]
    P --> M["取较小的代理收益再取负"]
    V --> E["取较大的回归误差"]
    M --> A["Actor 梯度裁剪"]
    E --> C["Critic 梯度裁剪"]
```

#### 适用场景与边界

`clip_ratio` 限制策略代理目标，`cliprange_value` 限制价值预测，优化器前的梯度范数裁剪约束整个更新向量。用同一个数字配置这三处没有数学依据。对齐最小算例时另查框架的负优势双重裁剪分支和熵项。

#### 框架中的使用方式

在 verl PPO 入口设 `critic.cliprange_value=0.2`，对照未裁剪和裁剪后的两个平方误差，检查实际取较大者。

> **官方参考文档**：[PPO参数分域](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/ppo_yaml.md) · [策略与价值损失](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py) · [Critic 字段](https://github.com/volcengine/verl/blob/main/verl/trainer/config/critic/critic.yaml)

## 组相对优势与精度

### GRPO 零方差保护

#### 解决什么问题

32 条响应按错顺序分组，原本全等的奖励也能产生虚假优势。

#### 原理与机制

```mermaid
flowchart LR
    A["同一提示的四条响应"] --> R["四个标量奖励"]
    R --> G["恢复原始组序"]
    G --> S["组内中心化和缩放"]
    S --> T["广播到响应位置"]
    T --> L["带掩码的策略损失"]
```

R01、R02、R04 和 R05 每步 8 个提示，每个提示生成 $G=4$ 条响应。乘法任务的示例奖励为前三位答案逐位正确率、全对加 1、不同数字个数乘 0.01 三项之和。先按全局轨迹 ID 恢复组序，再对每组计算

$$
\mu_g = \frac{1}{G} \sum_{j=1}^{G} r_{g,j}, \qquad s_g = \sqrt{\frac{1}{G - 1} \sum_{j=1}^{G} \left(r_{g,j} - \mu_g\right)^2}
$$

$$
\hat{A}_{g,j} = \frac{r_{g,j} - \mu_g}{s_g + \varepsilon}, \qquad \varepsilon = 10^{-6}
$$

分母 $G-1$ 在独立同分布抽样下使**样本方差**无偏，开方后的标准差通常有偏。$G=1$ 时该定义不可用。稳定项加在标准差外，改成 $\sqrt{s_g^2+\varepsilon}$ 会明显改变低方差组。

以 $(0,0,1,1)$ 为例，均值 0.5，离差平方和 1，样本方差 $1/3$。忽略微小稳定项，优势为 $(-0.8660,-0.8660,0.8660,0.8660)$。四项的样本方差为 1，总体方差为 $3/4$。保留稳定项时，标准化后的样本方差是 $s_g^2/(s_g+\varepsilon)^2$。等值组的优势为零。固定轨迹预算下仍保留该组，不能删掉再采。KL、权重衰减和历史动量仍可能影响参数更新。

#### 适用场景与边界

对齐框架时，先把两组奖励交错为 `[A0,B0,A1,B1,A2,B2,A3,B3]` 做一次负例测试。verl 的 `compute_grpo_outcome_advantage` 按 `index` 分组。MindSpeed-RL 的 `compute_group_norm_advantage_return` 将分数升为 FP64 后按组长 reshape，归一化后转 FP32 乘响应掩码，调用者必须先保证同组连续。若 A 组全 0、B 组全 1，正确结果全零。交错行未经还原就 reshape 会制造两组虚假优势，增加统计精度也无法纠正。

#### 框架中的使用方式

```yaml
# verl，按提示分组，同一提示重复四次
algorithm:
  adv_estimator: grpo
  norm_adv_by_std_in_grpo: true
  use_kl_in_reward: false
actor_rollout_ref:
  rollout: {n: 4}
  actor:
    use_kl_loss: true
    kl_loss_type: low_var_kl
    kl_loss_coef: 0.01
    loss_agg_mode: token-mean
```

> **官方参考文档**：[verl·GRPO](https://github.com/volcengine/verl/blob/main/docs/algo/grpo.md) · [MindSpeed-RL·GRPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/grpo.md) · [采样与奖励参数](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/grpo_yaml.md) · [MindSpeed-RL优势实现](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/trainer/utils/compute_utils.py)

### k3 非负 KL 估计

#### 解决什么问题

单个动作的对数比可为负，直接把负值当成实现错误会误判。

#### 原理与机制

对固定状态，记策略分布为 $p$，参考为 $q$，$\Delta=\log q(y)-\log p(y)$。有

$$
k_1=-\Delta,\qquad k_3=e^\Delta-1-\Delta.
$$

指数函数满足 $e^\Delta\ge1+\Delta$，所以 $k_3$ 逐项非负。$k_1$ 可以为负，单个负样本本身没有错误。若两分布有相同支持且 $y\sim p$，

$$
\mathbb E_p[k_3]=\sum_y q(y)-1+\sum_y p(y)\log\frac{p(y)}{q(y)}
=D_{\rm KL}(p\Vert q).
$$

例如 $p=(0.8,0.2),q=(0.5,0.5)$。两项 $k_3$ 约为 0.0950 和 0.5837，按 $p$ 加权为 0.1927 nat。反转对数差会改变估计方向。接近零时 $k_3=\Delta^2/2+O(\Delta^3)$，用 `expm1(delta) - delta` 可减少相消。遇到极端比率应先查概率、截断支持与掩码，不能随意截断后仍宣称无偏。

#### 适用场景与边界

上式是未裁剪的数学估计器。此快照 verl 的 `low_var_kl` / `k3` 分支将对数差限制在 $[-20,20]$，再把结果限制在 $[-10,10]$。例如 $\Delta=3$ 时，原值约 16.09，代码返回 10。比较 FP64 参考值时分别统计“同一公式的舍入误差”和“保护分支改变的目标”，不要用前者的容差约束后者。

#### 框架中的使用方式

在 verl 用 `actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.use_kl_loss=true`。下式中的 $k_3$ 放在损失侧，另设 `algorithm.use_kl_in_reward=false`。

R03 的 $p$ 是实际采样策略。GRPO 本地损失则用当前 $p=\pi_\theta$，而样本来自 $\pi_{\rm old}$。两者变化后，未经校正的样本均值不再满足上式的采样条件。估计值的无偏性也不自动推出对固定样本求导得到无偏策略梯度。本地目标按 token 加权，

$$
L_{\rm GRPO}=\frac1N\sum_{i,t}m_{it}
\left[-C(\rho_{it},\hat A_i)+0.01\,k_3(\log\pi_{\rm ref}-\log\pi_\theta)\right].
$$

这是具体实现选用的长度权重。先对每条响应求均值再对响应平均，会给短响应中的每个 token 更大权重。两种目标有不同含义。

```mermaid
flowchart LR
    R["冻结 Ref"] --> S["减去行为 logprob"]
    S --> F["固定奖励再做 GAE"]
    R --> T["减去当前 logprob"]
    T --> L["可微 KL 加入 Actor 损失"]
```

> **官方参考文档**：[KL估计器与梯度](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py) · [分布失配推导](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr_math.md)

### 全局有效 Token 归一

#### 解决什么问题

两个 rank 的有效 token 数为 200 和 600，局部均值会让短批每项多占三倍权重。

#### 原理与机制

两卡分别有 200 与 600 个有效位置。若各自做均值再平均梯度，每个位置的系数分别为 $1/400$ 与 $1/1200$，相差三倍。若通信后端对 $D$ 个副本的梯度求平均，本地求和乘 $D/N$ 后再归约，才得到每个位置 $1/N$。后端若做 SUM，就只乘 $1/N$。TP 副本不能重复计数。

下例假定每个 DP rank 持有相同轨迹条数，每行计一次。`inv_perm` 将按 rank 收集的奖励还原为原组顺序，`local_rows` 把优势放回本卡。一次调用覆盖完整更新。梯度累积时要在切微批前确定全局分母和组统计量。

```mermaid
flowchart LR
    A["卡 0 有效 200"] --> N["全局 N=800"]
    B["卡 1 有效 600"] --> N
    N --> D["本地损失和乘 2/800"]
    D --> G["DP 平均后每项系数 1/800"]
```

#### 适用场景与边界

上层要检查全局计数是否为零，若为零则各卡一致跳过优化器更新。分母钳位仅防止除零。BF16 在 1 以上相邻数间距为 $2^{-7}=0.0078125$，接近 1 的比率变化可能被抹掉。保留 FP32 对数概率、GAE、归约与主权重，尤其要在相减前升精度。已经舍入的 BF16 logprob 转回 FP32 无法恢复丢失的信息。

#### 框架中的使用方式

verl 以 `actor_rollout_ref.actor.loss_agg_mode=token-mean` 为起点。用以下代码核验全局分母与后端缩放，避免优化器再除一次。

```python
import torch
import torch.distributed as dist

def distributed_grpo_loss(lp, old, ref, rewards, mask, inv_perm, local_rows,
                          group_size=4, clip_eps=0.2, beta=0.01, dp_group=None):
    world = dist.get_world_size(dp_group) if dist.is_initialized() else 1
    assert group_size > 1 and inv_perm.numel() % group_size == 0
    assert rewards.ndim == 1 and rewards.numel() * world == inv_perm.numel()
    valid = mask.bool()
    count = valid.sum()
    all_r = rewards.detach().float().contiguous()
    if world > 1:
        buf = all_r.new_empty(inv_perm.numel())
        dist.all_gather_into_tensor(buf, all_r, group=dp_group)
        all_r = buf
        dist.all_reduce(count, group=dp_group)
    groups = all_r.index_select(0, inv_perm).reshape(-1, group_size)
    centered = groups - groups.mean(1, keepdim=True)
    norm = groups.std(1, unbiased=True, keepdim=True) + 1e-6
    adv = (centered / norm).flatten().index_select(0, local_rows)[:, None]
    current = torch.where(valid, lp.float(), 0.0)
    behavior = torch.where(valid, old.detach().float(), 0.0)
    frozen = torch.where(valid, ref.detach().float(), 0.0)
    ratio = (current - behavior).exp()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    policy = -torch.minimum(ratio * adv, clipped * adv)
    delta = frozen - current
    loss = policy + beta * (torch.expm1(delta) - delta)
    return torch.where(valid, loss, 0.0).sum() * world / count.clamp_min(1)
```

> **官方参考文档**：[损失聚合](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py) · [组优势](https://github.com/volcengine/verl/blob/main/docs/algo/grpo.md)

### FP32 精度与 ULP

#### 解决什么问题

在 1 附近，策略比率从 1 增到 1.001，转 BF16 可能仍是 1。

#### 原理与机制

正的规格化浮点数落在 $[2^e,2^{e+1})$ 时，若有效位数含隐含位为 $p$，则 $\mathrm{ULP}=2^{e-p+1}$。在 1 的右侧，BF16 的 $p=8$，FP32 的 $p=24$，后者步长约 $1.19\times10^{-7}$。先升精度再相减，最后取指数。

| 任务 | 实际优势对 FP64 最大绝差 | 采样 KL 对 FP64 最大绝差 | 重算与生成 logprob 的最大单步 MAE |
|---|---:|---:|---:|
| R01 | 3.58e-5 | 1.39e-7 | 0.02854 |
| R02 | 3.58e-5 | 1.41e-7 | 0.01953 |
| R03 | 5.35e-7 | 1.45e-7 | 0.01974 |
| R04 | 1.38e-6 | 6.15e-7 | 0.11354 |
| R05 | 3.58e-5 | 1.41e-7 | 0.01953 |

#### 适用场景与边界

前两列的本地阈值为 $10^{-4}$。最后一列比较不同执行路径，不能套用前两列的结论。若同输入公式通过而行为概率差大，先查位置偏移、采样处理与状态恢复。若版本相同仍有偏差，保留生成时的行为概率，不用训练重算值覆盖它。

#### 框架中的使用方式

在 verl 打分后用 `ratio = (new_logp.float() - old_logp.float()).exp()` 检查有效位置，再对同一输入做 FP64 复算。若源值已量化，另从 logits 重算。

> **官方参考文档**：[昇腾精度对齐](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/precision_analysis/precision_alignment.md) · [精度排查](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/msprobe.md)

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

在 64 GiB 设备上，OTB 每个位置只多存一个 FP32 平方和，4096 个位置仅 16 KiB。但若计算时临时物化 151936 列 FP32 logits，就需要约 2.32 GiB。应按[词表投影的峰值](03-frameworks-verl-mindspeed-rl.md)重新选微批。以上方法的上游入口覆盖多种硬件，未在 R01–R05 中比较收敛效果。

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

## 训练生命周期与显存潮汐

### 五阶段与四段计时

#### 解决什么问题

采样、打分、优势、更新、发布有五个逻辑阶段，实验回执却只有四段时间。

#### 原理与机制

生成器交付带版本的响应，冻结角色补分数和参考概率，控制器组装优势，训练器完成更新。所有推理分片装好后，下一轮才读取新版。

```mermaid
flowchart LR
    A["采样版本 t"] --> B["奖励与参考打分"]
    B --> C["优势和回报"]
    C --> D["训练更新"]
    D --> E["安装版本 t 加 1"]
```

#### 适用场景与边界

[本地 910B2 实验](../06-benchmarks/03-rl-r01-r05.md)将打分和优势合并计入 `ref_rm_ms`。每步 32 条，提示均长 64，响应预算 $(32,30,27,24,22,19,16,14)$ 各四条，总计 $4\times184=736$ 个响应位置。每轮 8 步合计 256 条轨迹、5888 个有效响应 token。奇偶步颠倒预算次序，输入为合成乘法任务。R03 的冻结 RM 未经偏好训练，实验检验执行与公式，不评价回答质量。

#### 框架中的使用方式

用 verl `actor_rollout_ref.rollout.n=4 data.train_batch_size=8` 对齐轨迹数，按 736 个有效动作逐步验账，别把打分时间重复计入优势。

> **官方参考文档**：[训练阶段](https://github.com/volcengine/verl/blob/main/docs/examples/ppo_code_architecture.rst) · [计时与指标](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md)

### 64 GiB 显存潮汐

#### 解决什么问题

64 GiB 设备能单独容纳每个阶段，切换时却可能超出 8 GiB。

#### 原理与机制

在每个阶段，先把同时驻留的权重、优化器分片、KV、激活、临时桶和图工作区相加，再沿时间轴取峰值。共享的 Actor 和采样视图只计一次。以 R05 双卡为例，Actor 有 1720574976 个参数，每卡一份 BF16 权重 3.205 GiB，一份 Ref 约 3.205 GiB，FP32 主权重及两矩均分后每卡约 9.614 GiB。三项共约 16.02 GiB，未计完整梯度和通信临时区。R03 另有 596049920 参数级别的 Critic 与 RM，各自 BF16 主干约 1.11 GiB，Critic 还要训练。

| 本地配置 | 每卡峰值分配 GiB | 每卡峰值预留 GiB | 采样状态 |
|---|---:|---:|---|
| R01 A | 20.37 | 30.52 | 独立副本 |
| R01 B | 15.45 | 25.37 | 共享 Actor |
| R02 B | 22.24 | 32.85 | FSDP2 聚合 |
| R03 S | 38.36 | 50.81 | 四角色常驻，另有采样副本 |
| R03 B | 29.12 | 41.63 | 四角色常驻，共享 Actor |
| R04 B | 16.81 | 25.43 | TP2 混合状态 |
| R05 B | 24.24 | 29.98 | 六桶常驻 |

这些是分配器跨 rank 峰值，未含驱动自身和框架外分配。不能用实测总数减去权重后，把剩余字节全部归给 KV。R01 的 32 条轨迹即使每条预留 96 个位置，理想 KV 也只有 $32\times96\times112$ KiB，即 336 MiB。

下面沿一张 64 GiB 的 910B2 画显存潮汐。为便于复算，统一用 16 GiB 常驻量近似上面的 16.02 GiB，临时区为假设值。横轴按事件排序，不能从曲线反推每个阶段实际持续时间。

```mermaid
xychart-beta
    title "910B2 单卡显存潮汐示例（GiB）"
    x-axis ["驻留","生成","打分","反向","刷新","再生成"]
    y-axis "GiB" 0 --> 64
    bar [16,36,24,52,28,36]
    line [64,64,64,64,64,64]
```

#### 适用场景与边界

生成增加 20 GiB 页池，打分增加 8 GiB 工作区，反向增加 36 GiB 激活和梯度，刷新增加 12 GiB 临时桶。分阶段释放时峰值 52 GiB。若页池一直保留到反向，峰值为 72 GiB，超过物理预算 8 GiB。还要另留驱动、通信和碎片余量。用设备空闲量与分配器两套计数检查最后一个引用何时释放。

#### 框架中的使用方式

在 verl 的 vLLM 采样配方试 `actor_rollout_ref.rollout.free_cache_engine=true`，记录休眠前后与反向峰值。

> **官方参考文档**：[角色卸载](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md) · [KV生命周期](https://github.com/volcengine/verl/blob/main/docs/perf/rollout_kv_offload.md)

[下一章](02-distributed-rl-architecture.md)把这条时间线放到双卡上，追踪采样参数的地址、版本和最后一个读者。
