# 3.3 在 verl 与 MindSpeed-RL 中对齐采样和训练

一个常见的故障是采样结果看起来正常，训练重算出来的 logprob 却和生成记录对不上。[策略损失](01-grpo-ppo-math-and-lifecycle.md)里这个差值要取指数。即便只错了一行，也可能改变整个提示组的更新方向。定位时先固定一条轨迹，逐项检查行为版本、预测位置、有效掩码和分片顺序。

本章用 verl 与 MindSpeed-RL 说明实现路径。类名是查找仓内适配资料和对应源码时的线索，功能与可用配置要以具体版本为准。文中 R01–R05 数据来自[本地 PyTorch、torch_npu 和 HCCL 引擎](../06-benchmarks/03-rl-r01-r05.md)，没有直接运行 verl、vLLM 或 MindSpeed-RL 的端到端基准。

## 先找状态的所有者

| 要追踪的对象 | verl 常见路径 | MindSpeed-RL 常见路径 |
|---|---|---|
| 角色调度 | HybridFlow 控制器和 Worker 组 | 控制器和 IntegratedWorker |
| 训练参数 | FSDP2 的 DTensor 分片，也可接其他训练后端 | Megatron 并行组与分布式优化器 |
| 采样引擎 | 共置或分离的 vLLM-Ascend 实例 | 推理 Worker 和并行状态管理 |
| 权重切换 | 混合引擎或分桶 CheckpointEngine | ShardingManager 与 WeightAdaptor |
| 经验数据 | 按轨迹组织的批数据 | TransferDock 的按行按列消费 |
| 变长计算 | 去填充、TND、响应位置恢复 | SP 对齐、分箱、还原索引 |
| 卸载 | 分组预取和双缓冲 | MegatronOffLoader 等角色切换组件 |

先在小规模上记录每个角色的进程、rank、设备、参数版本和张量地址。共置只说明角色共享部分设备，不能据此断定共享进程或物理存储。若两个对象地址相同，也要核对它们是否属于同一地址空间和同一代分配。

## verl 路径中的角色切换

```mermaid
sequenceDiagram
    participant C as 控制器
    participant R as 采样器
    participant S as 打分角色
    participant A as 训练器
    C->>R: 核对策略版本与缓存
    R->>S: 轨迹和采样概率
    R-->>C: 最后一个设备读者完成
    S->>A: 交付奖励和参考概率
    A->>A: 算优势并更新分片
    A->>R: 安装新权重
    R-->>C: 旧缓存失效且新版本就绪
```

### 休眠、唤醒与状态失效

在支持的配置中，可把 `VLLM_SLEEP_LEVEL=1` 作为一个待测选项。先弄清具体引擎对权重、KV 和图池做的是释放、换出、保留还是仅重置元数据。不能根据一个环境变量推断设备内存已经归还。分别在采样结束、休眠后、训练峰值和唤醒后读取设备空闲量及框架分配量。

如果采样池始终常驻，训练也要承担这份容量。若休眠释放 KV 而保留权重，应把重建页表与重新捕获图的时间计入下一次采样。定义 $M_0$ 为不释放的部分，$M_r,M_t$ 为两个阶段各自额外需要的空间，$M_s$ 为切换中同时存在的临时副本，则在三者互斥时

$$
M_{\rm peak}=M_0+\max(M_r,M_t,M_s).
$$

若异步预取让训练激活与采样工作区部分重叠，要对重叠区单独求和。唤醒后校验 BF16 策略版本、图指针和页池代次。旧策略计算的前缀 KV 即使 token 完全相同也可能失效，卷积历史同理。Ref 仍使用冻结权重，不能和已更新的 Actor 混用同一缓存键。

### 去填充时保留预测位置

设一条序列由 3 个提示 token 和 2 个响应 token 组成，位置从 0 开始。位置 2 的 hidden 预测第一个响应，位置 3 预测第二个。若直接按响应所在位置 3、4 取 hidden，两个标签全部错一位。

| 拼接后位置 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 输入 | 提示 A | 提示 B | 提示 C | 响应 X | 响应 Y |
| 被选中的预测目标 | 忽略 | 忽略 | X | Y | 忽略 |

将非填充 token 展平，保存每条轨迹的起点、真实长度和恢复索引。若第 $i$ 条起点为 $c_i$、提示长度为 $p_i$、响应长度为 $r_i$，则预测行是 $c_i+p_i-1+j$，标签行是 $c_i+p_i+j$，其中 $0\le j<r_i$。空提示需先补合法起始符。提示中间行虽然不参加损失计算，仍参与注意力前向。

以下示例按本地 `scripts/net.py` 的等长 Q/K 自注意力使用 TND 与 `sparse_mode=2`。`cos`、`sin` 为按段内位置查好的 $[T,1,d_h]$ 张量，Q 与 K 已做头归一化。累计段末不含前导 0。

```python
# TND 自注意力示例
import torch
import torch_npu

def tnd_varlen_flash_attn(q, k, v, cos, sin, cu_seqlens_ends, compressed_causal_mask, num_q_heads, head_dim):
    # q: [N_total, num_q_heads, head_dim], k/v: [N_total, num_kv_heads, head_dim]
    q = torch_npu.npu_rotary_mul(q.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0))[0]
    k = torch_npu.npu_rotary_mul(k.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0))[0]

    # input_layout='TND' 按 actual_seq_qlen / actual_seq_kvlen 精确切分文档边界，零跨文档注意力泄漏
    attn_out = torch_npu.npu_fusion_attention(
        q, k, v,
        head_num=num_q_heads,
        input_layout="TND",
        scale=head_dim ** -0.5,
        atten_mask=compressed_causal_mask,  # [2048, 2048] triu(1) bool 张量
        sparse_mode=2, keep_prob=1.0,
        actual_seq_qlen=cu_seqlens_ends,
        actual_seq_kvlen=cu_seqlens_ends,
    )[0]
    return attn_out.reshape(q.size(0), -1)
```

这里传入的是该路径所需的压缩因果掩码。T03 训练示例使用 mode 3。等长段的两个因果三角形可以重合，非等长 Extend 的左上和右下对齐会给出不同的可见键集合。用一个已缓存 3 行、本轮查询 2 行的例子检查第一行能否看到前 4 个键。

R02 的 S 和 B 平均每轮 `ref_rm_ms` 分别为 2089.4 和 297.7 ms。这个计时段还包括打包、归一化与 KL，B 同时更换多个算子。7.02 倍的阶段时间比不能作为 TND 单项加速比。

### 只对有效预测行计算词表概率

对 8192 行、151936 列，单份 FP32 logits 需要 $8192\times151936\times4=4978638848$ B，即 4.637 GiB。若只需要已选 token 的 logprob，可先按上表抽取预测行，再每次投影 512 行。单块 FP32 logits 占 296.75 MiB。与全词表硬截断不同，这种切分保留每行完整的归一化分母。

$$
z=Wh/\tau,\qquad \log\pi(y\mid h)=z_y-
\left[m+\log\sum_v\exp(z_v-m)\right],\qquad m=\max_v z_v.
$$

下面假定温度 $\tau>0$、无词表分片、只用温度变换，所有目标下标都在词表内。若采样有 TopP、TopK 或重复惩罚，按实际所需的行为分布和训练分布分别复现处理步骤。不能把温度为零的贪婪选择直接代入除法。

```python
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def _chunk_online_lse_logprob(
    hidden_chunk: torch.Tensor,      # [C, d], BF16
    lm_head_weight: torch.Tensor,    # [V, d], BF16 (可与 embed_tokens 共享权重)
    labels_chunk: torch.Tensor,      # [C], int64 预移位目标 token ID (只移位一次)
    inv_temperature: float,
) -> torch.Tensor:
    # 仅物化当前分块 [C, V] 的局部 logits，立即升至 FP32 减少归约舍入误差
    logits_f32 = F.linear(hidden_chunk, lm_head_weight).float()
    if inv_temperature != 1.0:
        logits_f32 = logits_f32 * inv_temperature
    # 在线稳定 LogSumExp: log ∑ exp(z_v) = m + log ∑ exp(z_v - m)
    lse_f32 = torch.logsumexp(logits_f32, dim=-1)
    target_z_f32 = logits_f32.gather(dim=-1, index=labels_chunk.unsqueeze(-1)).squeeze(-1)
    return target_z_f32 - lse_f32

def selective_chunked_lm_head_logprob(
    packed_hidden: torch.Tensor,       # [N_total, d], 1D TND 主干输出隐藏态
    valid_resp_indices: torch.Tensor,  # [N_resp], 仅抽取有效响应预测位，剥离全部 Prompt 位
    pre_rolled_labels: torch.Tensor,   # [N_resp], 与 valid_resp_indices 对齐的预移位标签
    lm_head_weight: torch.Tensor,      # [V, d]
    temperature: float = 1.0,
    chunk_size: int = 512,
) -> torch.Tensor:
    """分块提取有效响应位置的 FP32 目标 token 对数概率，避免物化 [N_total, V] 巨型张量。"""
    if temperature <= 0 or chunk_size <= 0:
        raise ValueError("positive temperature and chunk size required")
    assert pre_rolled_labels.shape == valid_resp_indices.shape
    if valid_resp_indices.numel() == 0:
        return packed_hidden[:0, 0].float()
    resp_hidden = packed_hidden.index_select(0, valid_resp_indices)
    inv_temp = 1.0 / temperature
    logprob_chunks = []

    for start in range(0, resp_hidden.size(0), chunk_size):
        end = start + chunk_size
        h_sub = resp_hidden[start:end]
        y_sub = pre_rolled_labels[start:end]
        if torch.is_grad_enabled() and (resp_hidden.requires_grad or lm_head_weight.requires_grad):
            # 反传时逐块重算局部 [C, V] 投影，缩短中间张量的生存期
            lp_sub = checkpoint(_chunk_online_lse_logprob, h_sub, lm_head_weight, y_sub, inv_temp, use_reentrant=False)
        else:
            lp_sub = _chunk_online_lse_logprob(h_sub, lm_head_weight, y_sub, inv_temp)
        logprob_chunks.append(lp_sub)

    return torch.cat(logprob_chunks, dim=0)
```

代码沿行分块，块内使用 `logsumexp`。若词表也要分块，则还需维护行最大值 $m$ 与指数和 $s$。读到新块 $z'$ 时更新

$$
m'=\max(m,\max z'),\qquad
s'=e^{m-m'}s+\sum_v e^{z'_v-m'}.
$$

第一个非空块直接初始化。最终用 $m+\log s$，同时保存目标列的值。词表按 TP 分片时可先 AllReduce MAX 得全局最大值，再归约指数和与目标列贡献。训练路径还要保证反向能把梯度传给所有分片。

checkpoint 在反向重算块内投影。296.75 MiB 仅表示一份 FP32 logits，另有 BF16 输出、梯度、工作区和模型状态。测试时比较分块前后的 logprob、hidden 梯度、绑定词表梯度，再看真实峰值。对本地 32 条轨迹，$32\times64+736=2784$ 个输入位置中只需 736 个预测行，按 512 行切成 512 和 224 两块。

### 优化器只更新拥有的分片

FSDP2 的 DTensor 转成本地视图后，区分全局分片与复制参数。把本地梯度提升到 FP32，按真实分片归约平方范数，裁剪后更新本地主权重和两个矩。聚合 BF16 视图时保持原分片顺序。日志中的范数采集应尽量放在已有同步边界。若每个参数都调用 `.item()`，检查时间线上的小间隙是否随参数个数增长。

## MindSpeed-RL 的重分片与经验传递

```mermaid
flowchart TB
    T["训练侧并行布局"] --> M["静态分片映射"]
    I["推理侧并行布局"] --> M
    M --> A["模型专用权重转换"]
    A --> B["对齐后的连续缓冲"]
    B --> D["传输并等待完成"]
    D --> V["核对形状与版本"]
```

### 在启动期生成映射

从 `MegatronShardingManager` 和 `MegatronStyleVllmWeightContainer` 一类组件追踪训练 TP、PP、EP、虚拟流水块到推理 rank 的映射。每一项至少记录全局参数名、源分片区间、目标分片区间、转置或置换规则、类型和版本。静态表在拓扑、模型或精度变化后重建。

模型专用 `WeightAdaptor` 处理交错 QKV、GateUp 和专家编号。若某个映射要求 `infer_ep % train_ep == 0`，只在该路径检验这个条件，其他比例需要独立的拆分或合并实现。先用每行都带唯一编号的小矩阵做往返测试，随机权重的整体范数无法发现通道置换。

`ModelWeightBuffer` 将许多小张量放进连续区间。设上一张量末端为 $o$ 字节，当前对齐要求为 $a$，下一个起点为 $a\lceil o/a\rceil$。对齐值还要兼容目标元素字节数。若单张量大于桶容量，预先划分可独立传输的连续片。接收端完成全部片段后才发布新版本。连续分配减少小块管理开销，重建整块仍可能让旧图地址失效。

### SP 对齐后有两套长度

在采用逐段 TP 对齐的 `preprocess_packed_seqs` 路径中，长度 $L_i$ 变成 $L_i'=T\lceil L_i/T\rceil$，其中 $T$ 是 TP 度。每段最多补 $T-1$ 个位置。先用填充后的大小做分箱，再检查每箱总量是否满足 `max_packing_token_size`。

例如真实长度为 5、8、3，TP4 下物理长度为 8、8、4。真实前缀和为 $[0,5,13,16]$，物理前缀和为 $[0,8,16,20]$。第二条的首个 token 在物理位置 8。若把真实偏移 5 直接用于填充后的张量，就会读到上一段的 padding。保留 `cu_seqlens` 和 `cu_seqlens_padded` 的对应关系，按后端接口选择，输出时移除填充并恢复原组序。只要求整批可整除的其他实现可采用不同布局。

### 通信组和列式经验池

固定拓扑下，检查 `initialize_model_parallel_for_vllm` 或 HCCL 权重传输引擎是否复用通信组。支持时可比较 `rebuild_group=False` 的路径。每步重建会重复握手并分配通知资源和缓冲。若看到几十步后延迟上升，同时记录存活进程组数和设备预留量。成员变化、设备异常或重启后则应按新成员一致地重建。

`GRPOTransferDock` 和 `TransferQueueManager` 可以把提示、响应、行为 logprob、参考 logprob、奖励和优势作为分阶段就绪的列。单条响应完成后即可让冻结角色打分。同一提示的四条奖励未齐时，还不能计算该组 GRPO 标准差。每个消费者检查版本、轨迹 ID 和所需列的就绪标记。只有最后一个消费者确认完成后才复用该行。

`IntegratedWorker` 或分组卸载组件可在两块锁页主机缓冲间交替预取。计算第 $k$ 层时准备第 $k+1$ 层，搬运流记录就绪事件，计算流在首次消费前等待。反方向则等最后一次读取完成才能覆盖。若单层搬运比计算慢，增加缓冲数量只能吸收抖动，不能提高持续链路带宽。

## R04 的短卷积边界测试

在 LFM2.5 的十个短卷积层里，$z_t=B_t\odot x_t$，核按 PyTorch 存储顺序从最早历史到当前项。训练时拼入两条轨迹，第二条的首个位置不能读取第一条的最后两项，第二个位置仍需屏蔽一个抽头。下面将越界索引指向同一行零值。它适用于从各段起点完整前向的训练批，续写同一条轨迹时必须保留已有历史。

```python
# 分段卷积的参考实现
import torch

def build_packed_conv_prev_indices(doc_lengths, device="npu"):
    # 生成每个 token 在所属文档内的局部位置 p_i: [0, 1, .., L_1-1, 0, 1, .., L_2-1, ...]
    local_pos = [p for length in doc_lengths for p in range(length)]
    n_total = len(local_pos)
    # 凡越过当前文档起点 (p_i < j) 的回溯访问，一律重定向至末尾第 n_total 号全零哨兵行。
    prev_2 = torch.tensor([i - 2 if p >= 2 else n_total for i, p in enumerate(local_pos)], dtype=torch.long, device=device)
    prev_1 = torch.tensor([i - 1 if p >= 1 else n_total for i, p in enumerate(local_pos)], dtype=torch.long, device=device)
    return prev_2, prev_1

def packed_gated_short_conv_k3(proj_bcx, kernel_h3, prev_2, prev_1):
    # proj_bcx: [N_total, 3 * H_local], kernel_h3: [H_local, 3]
    b_gate, c_gate, u_val = proj_bcx.chunk(3, dim=-1)
    z = b_gate * u_val
    # 追加 1 行全零哨兵 -> [N_total + 1, H_local]
    z_padded = torch.cat((z, torch.zeros_like(z[:1])), dim=0)
    z_minus_2 = z_padded.index_select(0, prev_2)
    z_minus_1 = z_padded.index_select(0, prev_1)
    return c_gate * (z_minus_2 * kernel_h3[:, 0] + z_minus_1 * kernel_h3[:, 1] + z * kernel_h3[:, 2])
```

取段长 $[2,3]$，哨兵索引为 5。前一位置的索引应为 $[5,0,5,2,3]$，前两位置为 $[5,5,5,5,2]$。扰动首段的最后两项，仅对后段输出求损失，检查后段输出不变且首段输入梯度为零。再故意合并两个段，确认测试能发现错误。

### 从 FSDP2 到 TP2

```mermaid
flowchart TB
    P["还原投影权重"] --> B["输入门 B"]
    P --> C["输出门 C"]
    P --> X["输入 x"]
    B --> L["取本卡相同通道区间"]
    C --> L
    X --> L
    L --> K["匹配本地卷积核"]
    K --> O["行切输出投影"]
    O --> A["AllReduce"]
```

输入投影为 $[6144,2048]$。直接从 3072 行对半切，rank 0 得到全部 B、半个 C 和零行 x。正确做法先按 2048 行拆成三组，再各取相同的 1024 行。记 $J_r=[1024r,1024(r+1))$，则

$$
W_{\rm in}^{(r)}=\operatorname{Concat}_0
(W_B[J_r,:],W_C[J_r,:],W_x[J_r,:]).
$$

深度卷积切同一通道区间，输出投影按输入列切，最后归约局部和。[推理章的分片函数](../02-serving/03-frameworks-vllm-sglang-moe.md)可以直接用于小规模往返检查。TP2 均分时，6 层 GQA 的每卡 KV 为每位置 6 KiB，10 层卷积历史每卡每条 40 KiB。若 32 条各预留 96 个位置，每卡逻辑 KV 18 MiB，卷积历史 1.25 MiB。分支采样需独立历史，换策略后一起失效。

本地 R04 B 将 TP2 分片准备移到刷新阶段，采样走带状态缓存的 eager。受测十层后段输出与整模选取的 12 个后段 logprob 在前段扰动后最大差为零。然而默认设置重复运行有 36/48 个对应位置的响应摘要不同，原因未定位。确定性复测两轮为 480.25、512.83 tok/s，16 个对应位置均一致。隔离性和重复性需要分别检验。

## 用同一张表检查五道题

以下为本地有效响应 tok/s。A–B–B–A 和 S–B–B–S 各自先汇总有效 token 和耗时，得到 B1 和 B2。四轮 B 合并列按总量除以总时间计算。每组只有两轮重复，不作统计显著性外推。

| 题 | A | B1 | B1/A | S | B2 | B2/S | 四轮 B 合并 |
|---|---:|---:|---:|---:|---:|---:|---:|
| R01 | 61.64 | 702.34 | 11.394× | 468.98 | 746.22 | 1.591× | 723.61 |
| R02 | 127.39 | 503.01 | 3.949× | 428.77 | 515.55 | 1.202× | 509.20 |
| R03 | 92.51 | 385.64 | 4.169× | 345.59 | 377.68 | 1.093× | 381.62 |
| R04 | 375.44 | 653.52 | 1.741× | 576.33 | 643.97 | 1.117× | 648.71 |
| R05 | 275.02 | 797.84 | 2.901× | 391.04 | 802.41 | 2.052× | 800.12 |

R01 A 每批只生成 4 条，S 和 B 为 32 条。11.394× 包含并发改变，1.591× 更适合讨论相同并发下的系统改动。R05 B 的刷新八步合计 1.3 ms，但分片通信已计入训练。R02 和 R03 后续六桶实验另见[独立配对](02-distributed-rl-architecture.md)，没有并入此表。

### 移植后的十项检查

| 检查对象 | 可执行的核对动作 | 异常时优先排查 |
|---|---|---|
| 休眠与唤醒 | 比较四个阶段的 allocated 和 reserved | 角色仍保留旧引用 |
| 前缀和状态 | 更新后用相同提示冷跑一份 | 旧 KV 或卷积历史 |
| HCCL | 统计两个更新之间的新建组数 | 重复创建或遗漏销毁 |
| SP 打包 | 对比单跑、紧凑和对齐布局 | 物理偏移当成真实偏移 |
| MoE | 将带编号的专家权重往返还原 | 专家编号与扩展规则 |
| 参数池 | 记录图捕获与刷新后的指针 | 视图悬空或代次错误 |
| 热循环 | 将同步点标在时间线上 | 逐张量日志和标量读取 |
| 分桶传输 | 对尾片和超桶大张量做往返 | 类型、对齐或漏片 |
| 经验池 | 延迟同组最后一条奖励 | 过早发布组统计 |
| 异步卸载 | 人为放慢一条拷贝流 | 缺少完成事件或过早复用 |

查阅仓内 `ATOM-RL` 索引时，01、05 对应角色切换，02、16、26 对应打包与负载，03、14 对应概率与优势，04、06、09 对应更新，07、08、27 对应传输，10、12、13 对应版本与角色隔离，11、20–22 对应同进程执行，17–19 对应混合状态，23、24、30 对应轨迹和复现，25、28、29 对应重分片与经验传递。检查项只在对应实现中适用。

检验一次在线更新时，给定同一批轨迹，能否还原每个有效位置的策略版本、预测行、概率、奖励、优势和更新后参数？[下一篇](../04-rsi-architecture/01-overview-and-fullstack-ir.md)讨论如何把这些可验证的约束与性能选择写进中间表示。
