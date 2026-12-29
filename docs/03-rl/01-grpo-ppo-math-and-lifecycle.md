# 3.1 PPO、GRPO 与一次在线更新

[推理服务](../02-serving/03-frameworks-vllm-sglang-moe.md)通常在发出最后一个 token 后结束请求。在线强化学习还要留下证据，说明这个 token 是哪个策略、在什么上下文下、按多大概率选出来的。若只保留生成文本，下一次前向可能因权重、分词或采样设置变化而无法还原行为概率。

本章以 [PPO](https://arxiv.org/abs/1707.06347)、[GAE](https://arxiv.org/abs/1506.02438) 和 [GRPO](https://arxiv.org/abs/2402.03300) 的基本构造为起点。损失归一化、标准差、KL 所在位置和截断规则按仓内 R01–R05 实验具体说明，其他实现可能不同。

## 从一条轨迹辨认四个角色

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

## PPO 的边界从掩码开始

令 $m_t$ 表示有效响应位置，$d_t$ 表示该动作使轨迹终止。普通 EOS 早停包括首个 EOS，之后的位置无效。没有 EOS 时仍按真实长度屏蔽右填充。提示参与模型前向但不计入响应目标。如果 padding ID 和 EOS 相同，必须保留真实生成长度。

R03 本地实验固定响应预算，不以 EOS 提前停止。末个预算位置按终点处理，后继价值取零。时间限制截断但任务仍继续时，最后一步可使用额外估计的 $V(s_{t+1})$ 自举，同时停止跨片段传递优势。以下递推使用终点价值为零的约定。

### 奖励和反向递推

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

### 策略与价值分别裁剪

$$
\rho_{i,t}(\theta) = \exp\!\left(\log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t}) - \log \pi_{\theta_{\text{old}}}(y_{i,t} \mid x_i, y_{i,<t})\right)
$$

记 $N=\sum_{i,t}m_{i,t}$，为本次更新全局有效响应位置数。固定旧概率、优势和回报目标，省略样本下标，令 $C(\rho,A)=\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)$。策略损失为 $-\sum m C/N$。

同样是 $\rho=1.4$，若 $A=2$，取 $\min(2.8,2.4)=2.4$。若 $A=-2$，取 $\min(-2.8,-2.4)=-2.8$。先截断全部比率再乘优势会把第二种情况也截掉，丢失纠正信号。

价值函数的裁剪以旧预测为中心。记 $v_{it}=V_\phi(s_{i,t})$，$\bar v_{it}$ 为采样时保存的旧预测。对每个有效位置取两种平方误差中较大的一项，仍用全局有效位置数 $N$ 归一化。

$$
v^c_{it}=\bar v_{it}+\operatorname{clip}(v_{it}-\bar v_{it},-\epsilon_v,\epsilon_v).
$$

$$
L_{\rm Critic}=\frac{1}{2N}\sum_{i,t}m_{it}
\max\!\left((v_{it}-\hat R_{it})^2,(v^c_{it}-\hat R_{it})^2\right).
$$

R03 取 $\epsilon_v=0.2$。例如旧价值 1、当前 1.5、目标 2，裁剪值为 1.2，平方误差取 $\max(0.25,0.64)=0.64$。Actor 和 Critic 参数独立时可合并损失反向，各自裁剪梯度并更新。若共享主干，要明确两种损失如何合并到共享梯度。

## GRPO 的组内统计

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

### $k_3$ 在什么条件下估计 KL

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

R03 的 $p$ 是实际采样策略。GRPO 本地损失则用当前 $p=\pi_\theta$，而样本来自 $\pi_{\rm old}$。两者变化后，未经校正的样本均值不再满足上式的采样条件。估计值的无偏性也不自动推出对固定样本求导得到无偏策略梯度。本地目标按 token 加权，

$$
L_{\rm GRPO}=\frac1N\sum_{i,t}m_{it}
\left[-C(\rho_{it},\hat A_i)+0.01\,k_3(\log\pi_{\rm ref}-\log\pi_\theta)\right].
$$

这是具体实现选用的长度权重。先对每条响应求均值再对响应平均，会给短响应中的每个 token 更大权重。两种目标有不同含义。

### 为什么跨卡缩放要乘 DP 度

两卡分别有 200 与 600 个有效位置。若各自做均值再平均梯度，每个位置的系数分别为 $1/400$ 与 $1/1200$，相差三倍。若通信后端对 $D$ 个副本的梯度求平均，本地求和乘 $D/N$ 后再归约，才得到每个位置 $1/N$。后端若做 SUM，就只乘 $1/N$。TP 副本不能重复计数。

下例假定每个 DP rank 持有相同轨迹条数，每行计一次。`inv_perm` 将按 rank 收集的奖励还原为原组顺序，`local_rows` 把优势放回本卡。一次调用覆盖完整更新。梯度累积时要在切微批前确定全局分母和组统计量。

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

上层要检查全局计数是否为零，若为零则各卡一致跳过优化器更新。分母钳位仅防止除零。BF16 在 1 以上相邻数间距为 $2^{-7}=0.0078125$，接近 1 的比率变化可能被抹掉。保留 FP32 对数概率、GAE、归约与主权重，尤其要在相减前升精度。已经舍入的 BF16 logprob 转回 FP32 无法恢复丢失的信息。

## 从五个逻辑阶段读四段实测

```mermaid
flowchart LR
    A["采样版本 t"] --> B["奖励与参考打分"]
    B --> C["优势和回报"]
    C --> D["训练更新"]
    D --> E["安装版本 t 加 1"]
```

[本地 910B2 实验](../06-benchmarks/03-rl-r01-r05.md)将打分和优势合并计入 `ref_rm_ms`。每步 32 条，提示均长 64，响应预算 $(32,30,27,24,22,19,16,14)$ 各四条，总计 $4\times184=736$ 个响应位置。每轮 8 步合计 256 条轨迹、5888 个有效响应 token。奇偶步颠倒预算次序，输入为合成乘法任务。R03 的冻结 RM 未经偏好训练，实验检验执行与公式，不评价回答质量。

### 哪些内存同时存在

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

### 数值误差如何判读

| 任务 | 实际优势对 FP64 最大绝差 | 采样 KL 对 FP64 最大绝差 | 重算与生成 logprob 的最大单步 MAE |
|---|---:|---:|---:|
| R01 | 3.58e-5 | 1.39e-7 | 0.02854 |
| R02 | 3.58e-5 | 1.41e-7 | 0.01953 |
| R03 | 5.35e-7 | 1.45e-7 | 0.01974 |
| R04 | 1.38e-6 | 6.15e-7 | 0.11354 |
| R05 | 3.58e-5 | 1.41e-7 | 0.01953 |

前两列的本地阈值为 $10^{-4}$。最后一列比较不同执行路径，不能套用前两列的结论。若同输入公式通过而行为概率差大，先查位置偏移、采样处理与状态恢复。若版本相同仍有偏差，保留生成时的行为概率，不用训练重算值覆盖它。

[下一章](02-distributed-rl-architecture.md)把这条时间线放到双卡上，追踪采样参数的地址、版本和最后一个读者。
