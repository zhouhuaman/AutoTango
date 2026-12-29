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

下文的 YAML 均为覆盖片段。先选定仓内同一版本的运行配方，再修改指定子树。一个能解析的 YAML 并不能证明 Worker 消费了这些字段。启动日志至少要打印合并后的策略名、模型类、进程组和真正选择的算子。

> **官方参考文档**：[verl执行角色](https://github.com/volcengine/verl/blob/main/docs/workers/engine_workers.rst) · [verl昇腾目录](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/README.md) · [特性目录](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/README.md)

## verl-Ascend 的后端选择与环境核验

```mermaid
flowchart TB
    A["确认 SoC 与软件栈"] --> B["模型能否按 HF 结构直接训练"]
    B -->|"能"| F["FSDP2 建立小批基准"]
    F --> X["需要统一 EP 与 CP 网格时评估 FSDP-Turbo"]
    B -->|"需要 MCore 切分"| M["Megatron 与 MindSpeed 适配"]
    M --> L["独立环境验证 Agent Compose 预览"]
    X --> P["首轮更新与权重重载"]
    F --> P
    M --> P
```

| 路径 | 适用条件 | 第一项检查 |
|---|---|---|
| FSDP2 | HF 模型、按模块分片，先验证双卡稠密模型 | 两卡均分 3.205 GiB BF16 参数时静态约 1.60 GiB/卡，聚合和预取另计 |
| FSDP-Turbo | 外部 FSDPTurbo 库，在同一 DeviceMesh 组织 FSDP、EP、CP | Actor 与 Ref 同选 `fsdp_turbo`，规划 `fsdp_config.turbo_config.distributed`。此处 TP 为预留项，保持 1 |
| Megatron | 需要 TP、PP、EP 和模型专用权重转换 | 从 Megatron 训练入口选择 `strategy: megatron`，核对 Bridge 与 MindSpeed 版本。8 卡 TP2、PP2、CP1 时稠密 DP 为 2 |
| Megatron Lite | 文档现名为实验性 Megatron Agent Compose，预览脚本仍有 `mlite` 等旧标识 | 隔离验证模型导入、梯度、首轮同步与重启。不将旧文件名直接当作 910B2 可用的策略键 |

```yaml
# 两卡稠密模型的 FSDP2 对照
actor_rollout_ref:
  actor:
    strategy: fsdp2
    fsdp_config: {param_offload: false, optimizer_offload: false}
  ref: {strategy: fsdp2}
  rollout: {name: vllm, tensor_model_parallel_size: 1}
```

```yaml
# 独立的 Turbo 配置，先把 EP 与 Ulysses 固定为 1
actor_rollout_ref:
  actor:
    strategy: fsdp_turbo
    fsdp_config:
      turbo_config:
        distributed:
          fully_shard_parallel_size: 2
          tensor_parallel_size: 1
          expert_parallel_size: 1
          ulysses_parallel_size: 1
  ref: {strategy: fsdp_turbo}
```

```yaml
# verl 的 Megatron 训练入口，按 8 卡 TP2、PP2、DP2 推演
actor_rollout_ref:
  actor:
    strategy: megatron
    megatron:
      tensor_model_parallel_size: 2
      pipeline_model_parallel_size: 2
      context_parallel_size: 1
      override_transformer_config:
        use_fused_rotary_pos_emb: true
        use_fused_swiglu: true
        recompute_granularity: full
        recompute_method: block
        recompute_num_layers: 2
```

此处以 Megatron 配方为底本。MindSpeed 在导入时通过补丁管理器注册替换，`override_transformer_config` 将字段交给底层模型。若 28 层均分两级，每级 14 层，`block` 的 2 指每级前两层重算。调试时先固定拓扑、关闭两个融合开关，逐个恢复并查看实际算子名和首个偏离的输出，避免把重算和融合一起归因。

```python
import torch
import torch_npu
from importlib.metadata import version

assert torch.npu.is_available()
print(torch.npu.device_count(), torch.npu.get_device_name(0))
print({name: version(name) for name in ("torch", "torch-npu", "verl")})
```

分别在 Driver 和实际 Worker 的运行环境执行。若 Driver 看到两卡、单个 Worker 只看到一张，先核对资源隔离是否符合放置方案。若 Worker 看不到任何卡，再核对容器设备、可见性与 CANN 环境。出现 `q_layernorm.weight` 缺键时先检查模型转换与 MindSpeed 版本。遇到单张量大于桶容量时，先算最大张量的 `numel() * element_size()`，确认传输器是否支持拆片。910B2 按 A2 文档选镜像，950PR/950DT 的驱动、算子包和安装矩阵另列。

> **官方参考文档**：[A2安装](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/install_guidance.rst) · [950安装](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/install_guidance_950.rst) · [NPU排错](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/faq/faq.rst) · [后端矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md) · [FSDP-Turbo](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_turbo_backend.rst) · [Megatron](https://github.com/volcengine/verl/blob/main/docs/advance/megatron_extension.rst) · [Megatron并行参数](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/megatron.yaml) · [Agent-Compose](https://github.com/volcengine/verl/blob/main/docs/advance/megatron_lite_backend.rst)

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

把图中的“就绪”落实到两张卡，至少要有两份安装完成回执和一份共同版本号。若请求已经返回，但某个拷贝流还在读取 KV 页，仍不能把这个页池交给训练分配器。

> **官方参考文档**：[角色切换](https://github.com/volcengine/verl/blob/main/docs/workers/engine_workers.rst) · [资源池](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst)

### 休眠、唤醒与状态失效

当前 verl 的 `vllm_rollout.py` 在 NPU 分支取 `VLLM_SLEEP_LEVEL=1`。这是模块常量，不能靠同名 shell 变量切换。`layered_summon` 分支也会指定一级并提示内存风险。先弄清具体引擎对权重、KV 和图池做的是释放、换出、保留还是仅重置元数据。`free_cache_engine` 控制适配器是否向服务端请求休眠和唤醒。分别在采样结束、休眠后、训练峰值和唤醒后读取设备空闲量及框架分配量。

如果采样池始终常驻，训练也要承担这份容量。若休眠释放 KV 而保留权重，应把重建页表与重新捕获图的时间计入下一次采样。定义 $M_0$ 为不释放的部分，$M_r,M_t$ 为两个阶段各自额外需要的空间，$M_s$ 为切换中同时存在的临时副本，则在三者互斥时

$$
M_{\rm peak}=M_0+\max(M_r,M_t,M_s).
$$

若异步预取让训练激活与采样工作区部分重叠，要对重叠区单独求和。唤醒后校验 BF16 策略版本、图指针和页池代次。旧策略计算的前缀 KV 即使 token 完全相同也可能失效，卷积历史同理。Ref 仍使用冻结权重，不能和已更新的 Actor 混用同一缓存键。

```mermaid
stateDiagram-v2
    state "生成结束并排空请求" as Drain
    state "请求一级休眠" as Sleep
    state "训练及新权重就绪" as Update
    state "唤醒权重并安装" as Weight
    state "恢复 KV 池并废弃旧页" as Cache
    state "首拍核对行为概率" as Probe
    Drain --> Sleep
    Sleep --> Update
    Update --> Weight
    Weight --> Cache
    Cache --> Probe
    Probe --> Drain
```

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    free_cache_engine: true
    gpu_memory_utilization: 0.5
    enforce_eager: true
```

本版 `RolloutConfig.enable_sleep_mode` 默认开启，先确认运行时未覆盖。64 GiB 的 0.5 对应约 32 GiB 的引擎预算，其中还包含模型和运行时开销。假设常驻 18 GiB，生成、训练、切换分别增加 22、34、12 GiB，互斥峰值为 52 GiB。若切换时另有 14 GiB 旧页跨入反向，峰值升至 66 GiB。先用 eager 核对旧页是否释放，再打开图回放，分开记录首次唤醒和稳态成本。

> **官方参考文档**：[休眠级别与调用](https://github.com/volcengine/verl/blob/main/verl/workers/rollout/vllm/vllm_rollout.py) · [vLLM昇腾实践](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_vllm_best_practices.rst) · [NPU高级特性](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/npu_advance_features.md)

### SGLang Worker 与 vLLM 多 P 多 D

两种布局都要把请求关联到正确的采样版本。SGLang Worker 接收生成请求并将 token ID、终止原因和所需概率交回 Agent Loop。多 P 多 D 则把一个 vLLM 副本拆成多个独立的 Prefill 与 Decode 引擎。外层先选副本，副本内再选择可以接收该请求 KV 的解码端。

```mermaid
flowchart TB
    A["Agent Loop"] --> S["SGLang Worker"]
    A --> R["vLLM 副本路由"]
    R --> P0["P0"]
    R --> P1["P1"]
    P0 --> H["Mooncake 交接 KV 和请求标识"]
    P1 --> H
    H --> D0["D0"]
    H --> D1["D1"]
    D0 --> T["按原轨迹 ID 回填"]
    D1 --> T
    S --> T
```

```yaml
# 方案一，使用具备兼容镜像的 SGLang Worker
actor_rollout_ref:
  rollout: {name: sglang, tensor_model_parallel_size: 2, calculate_log_probs: true}
```

```yaml
# 方案二，同一节点内 2P2D，每个引擎两卡
actor_rollout_ref:
  rollout:
    name: vllm
    tensor_model_parallel_size: 2
    data_parallel_size: 1
    pipeline_model_parallel_size: 1
    disaggregation:
      enabled: true
      prefill_replicas: 2
      decode_replicas: 2
      decode_tensor_model_parallel_size: 2
      transfer_backend: mooncake
```

卡数为 $N_P TP_P+N_D TP_D=8$，组内 P0、P1、D0、D1 分别占 0–1、2–3、4–5、6–7。双卡 910B2 预算只能容纳 1P1D 各 TP1 这样的拆法。按 112 KiB/位置，2048 个位置需交接 224 MiB，25 GB/s 时理想串行下界约 9.4 ms。测首拍、队列等待与传输重叠后再决定是否拆分。昇腾 PD 必须显式使用 Mooncake，整组需同节点。

SGLang 入口存在不代表所有镜像覆盖 A2。此快照的构建指南明确排除 SGLang 1.0.0 镜像在 A2 上使用。切换后端前先核对目标硬件、内核包与模型清单，再做同批 logprob 和更新后首拍复测。

> **官方参考文档**：[SGLang-Worker](https://github.com/volcengine/verl/blob/main/docs/workers/sglang_worker.rst) · [昇腾SGLang](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_sglang_best_practices.rst) · [镜像矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/dockerfile_build_guidance.rst) · [多P多D](https://github.com/volcengine/verl/blob/main/docs/advance/vllm_multi_pd.md)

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

```mermaid
flowchart LR
    A["去填充 rmpad"] --> B["保存段末与标签映射"]
    B --> C["序列分片和局部 QKV"]
    C --> D["AllToAll 将序列切分变成头切分"]
    D --> E["TND 段内注意力"]
    E --> F["逆交换并恢复预测行"]
```

```yaml
actor_rollout_ref:
  model: {use_remove_padding: true}
  actor:
    strategy: fsdp2
    fsdp_config: {ulysses_sequence_parallel_size: 2}
  ref:
    strategy: fsdp2
    fsdp_config: {ulysses_sequence_parallel_size: 2}
```

以两张 910B2、2784 个有效位置、16 个 Q 头和 8 个 KV 头为例。Ulysses SP2 的简单均分路径交换前每卡 1392 行全部头，交换后每卡 2784 行、8 个 Q 头和 4 个 KV 头。头维 128 时，每卡 Q 的 BF16 有效载荷均为 5.4375 MiB。交换改变所有权，不减少 Q 的总元素数。奇数长度需要补齐，额外行不进损失。GQA 头数不能均分时先核对实现是否有 KV 复制路径。

> **官方参考文档**：[FSDP序列并行](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/fsdp.yaml) · [注意力实现](https://github.com/volcengine/verl/blob/main/docs/advance/attention_implementation.rst) · [昇腾算子调优](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/perf_tuning_on_ascend.rst)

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

```mermaid
flowchart TB
    H["2784 行隐藏态"] --> I["按预测索引取 736 行"]
    I --> C["参考实现分为 512 与 224 行"]
    I --> F["融合 LM-Head 按块投影与归约"]
    C --> L["逐行目标列减 LogSumExp"]
    F --> L
    L --> T["对比 logprob 与反向梯度"]
```

```yaml
actor_rollout_ref:
  model:
    use_fused_kernels: true
    fused_kernel_options: {impl_backend: auto}
```

```python
# verl 实际融合入口，单卡完整词表，labels 已按预测行对齐
from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy

def fused_response_scores(hidden, weight, labels, temperature=1.0):
    assert hidden.shape[0] == labels.numel() and temperature > 0
    return linear_cross_entropy(hidden, weight, labels, temperature=temperature,
                                reduction="none", impl_backend="auto")
```

上面的 Python 是便于数值核对的分块实现。verl 的融合入口还要匹配模型族、标签形状、温度及词表并行组，可能同时返回熵。昇腾上，`auto` 仅在识别到 950 且 TileLang 可用时选择 TileLang，其余情况回退到 Triton。`entropy_from_logits_chunk_size` 控制从已有 logits 计算熵的分块，不能据此断定投影前已经裁掉提示行。用时间线查最大中间张量是否仍为完整的 $[T,V]$。启用 Liger 或 FSDP-Turbo 时另查 NPU patch 是否应用。

> **官方参考文档**：[融合后端](https://github.com/volcengine/verl/blob/main/verl/trainer/config/model/hf_model.yaml) · [LM-Head入口](https://github.com/volcengine/verl/blob/main/verl/workers/engine/fused_lm_head.py) · [融合内核分派](https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/__init__.py)

### 优化器只更新拥有的分片

FSDP2 的 DTensor 转成本地视图后，区分全局分片与复制参数。把本地梯度提升到 FP32，按真实分片归约平方范数，裁剪后更新本地主权重和两个矩。聚合 BF16 视图时保持原分片顺序。日志中的范数采集应尽量放在已有同步边界。若每个参数都调用 `.item()`，检查时间线上的小间隙是否随参数个数增长。

两个独立梯度分片的范数为 3、4，则全局范数为 5，阈值 1 时两边同乘 0.2。若复制参数在两侧都参与平方和，重复部分会让更新系统性缩小。[六桶实现](02-distributed-rl-architecture.md)给出完整的 FP32 范数归约顺序。

> **官方参考文档**：[FSDP扩展](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_extension.rst) · [卸载与分片](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/fsdp.yaml)

### FP8 与 MXFP8 的训练、导出和重载边界

```mermaid
flowchart LR
    M["主权重"] --> B["BF16 训练基线"]
    M --> F["低精度 GEMM 与缩放"]
    B --> Q["仅导出时量化"]
    F --> Q
    Q --> S["同时发送值与缩放元数据"]
    S --> R["首轮重载与固定动作重算"]
    R --> K["比较 KL 和 IS 尾部"]
```

仅 Rollout 为 FP8 时，训练仍可用 BF16。端到端低精度还要对齐训练矩阵乘、量化范围、分块边界和推理加载器。FP8_BLOCK 示例权重按 $128\times128$ 缩放，激活按 $1\times128$。MXFP8 以每 32 个 E4M3 值附一个 E8M0 标度为例，4096 个值占 4096+128=4224 B，BF16 为 8192 B。只算载荷减少约 48.4%，若仍保留 BF16 主体及导出副本，峰值可能反增。

```yaml
# 上游 Megatron + FP8 Rollout 方案的量化子树
actor_rollout_ref:
  rollout:
    quantization: {linear: FP8_BLOCK, moe: FP8_BLOCK, ignore: []}
```

```yaml
# 昇腾 MXFP8 示例脚本中的训练侧覆盖项，独立于上一段
actor_rollout_ref:
  actor:
    megatron:
      override_transformer_config:
        fp8: e4m3
        fp8_format: e4m3
        fp8_recipe: mxfp8
        fp8_reuse_quantized_weight: false
```

**适用范围。** 通用 MXFP8 指南描述 Blackwell，昇腾支持表将 Qwen3-30B-A3B 的 MXFP8 示例列在 950PR/950DT。对应启动脚本还记录了特定修订首次同步形状不匹配及已验证基线 `18eb23dd`。复现时先比对量化块的形状、缩放张量、转置与专家映射，再验证连续两次刷新。910B2 本章采用 BF16 与 FP32，以上仅作容量推演和移植检查。

> **官方参考文档**：[FP8模式](https://github.com/volcengine/verl/blob/main/docs/low_precision/fp8.md) · [MXFP8格式](https://github.com/volcengine/verl/blob/main/docs/low_precision/mxfp8.md) · [昇腾支持表](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/model_and_algorithm_support.md) · [950脚本与兼容说明](https://github.com/volcengine/verl/blob/main/examples/ascend_extras/low_precision/run_qwen3_30b_mxfp8_megatron.sh)

### 用 verl Profiler 区分算子、通信和等待

```yaml
global_profiler:
  tool: npu
  steps: [2, 4]
  save_path: ./outputs/profile
actor_rollout_ref:
  actor:
    profiler:
      enable: true
      all_ranks: false
      ranks: [0]
      tool_config:
        npu: {level: level0, discrete: true, contents: [npu, cpu]}
```

```mermaid
flowchart LR
    A["对齐两步的轨迹数量"] --> B["主机提交有空洞"]
    A --> C["HCCL 等待长"]
    A --> D["生成后切换慢"]
    B --> E["定位标量同步与小核"]
    C --> F["补采另一 rank 的入组时间"]
    D --> G["分离释放、重载与图捕获"]
```

先在单 rank 采第 2、4 步，定位到等待后再采两卡同一步。若 rank 0 的归约区间为 17 ms，rank 1 晚 12 ms 入组，且同时结束，优先核查上游负载，不能把 17 ms 全计入链路成本。长响应先约束 `actor.ppo_max_token_len_per_gpu`，另调 `ref.log_prob_max_token_len_per_gpu` 和 `rollout.log_prob_max_token_len_per_gpu`。三个子树均在 `actor_rollout_ref` 下，配合各自动态批开关。最终吞吐在关闭采集后复测。

> **官方参考文档**：[采集系统](https://github.com/volcengine/verl/blob/main/docs/perf/verl_profiler_system.md) · [吞吐调优](https://github.com/volcengine/verl/blob/main/docs/perf/perf_tuning.rst) · [NPU采集](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_profiling.rst) · [时间线分析](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_performance_analysis_guide.md)

## MindSpeed-RL 的 GRPO 与 PPO 配置解剖

```mermaid
flowchart TB
    D["defaults 选择模型结构"] --> M["megatron_training 训练公共项"]
    M --> A["actor_config 训练拓扑与微批"]
    M --> C["critic_config 价值网络"]
    G["generate_config 推理拓扑与采样"] --> R["rl_config 编排与优势"]
    A --> R
    C -->|"PPO"| R
    R --> B["检查组数、展开行数与资源"]
```

| 字段 | A2 GRPO 原例 | A3 PPO 原例 | 审核动作 |
|---|---|---|---|
| `megatron_training.stage` | `ray_grpo` | `ray_ppo` | 检查训练入口与算法一致 |
| `global_batch_size` × `n_samples_per_prompt` | 64 × 16 | 128 × 8 | 两例都生成 1024 条，组统计范围不同 |
| `actor_config` 的 TP、PP、微批 | 4、4、2 | 8、1、1 | 先算 DP 再核对累积轮数 |
| `rl_config.adv_estimator` | `group_norm` | `gae` | 前者按提示聚合，后者还要旧价值和回报 |
| `rl_config.mini_batch_size` | 64 | 128 | 均按提示计，打分微批按展开后的行计 |
| `generate_config.infer_tensor_parallel_size` | 2 | 8 | 与训练布局分别校验，不能沿用训练 rank 号 |

```yaml
# GRPO 原例的批量与估计器
megatron_training: {stage: ray_grpo, global_batch_size: 64}
actor_config: {tensor_model_parallel_size: 4, pipeline_model_parallel_size: 4, micro_batch_size: 2}
rl_config:
  adv_estimator: group_norm
  mini_batch_size: 64
  n_samples_per_prompt: 16
  actor_forward_micro_batch_size: 64
  ref_forward_micro_batch_size: 32
generate_config: {infer_tensor_parallel_size: 2}
```

```yaml
# PPO 原例的价值与奖励路径
megatron_training: {stage: ray_ppo, global_batch_size: 128}
critic_config: {tensor_model_parallel_size: 8, pipeline_model_parallel_size: 1, micro_batch_size: 1}
rl_config:
  adv_estimator: gae
  mini_batch_size: 128
  n_samples_per_prompt: 8
  gamma: 1.0
  lam: 1.0
  cliprange_value: 0.5
  use_kl_in_reward: false
  rule_reward: true
```

A2 原例的 16 卡 Actor 以 TP4、PP4、CP1 运行，DP 为 1。静态等长且无动态分箱时，1024 条按训练微批 2 切成 512 个微批，打分按 64 和 32 分别切成 16 和 32 个。PPO 示例启用规则奖励，R03 使用冻结 RM，且 $\lambda=0.95$、价值裁剪 0.2、奖励含 KL。迁移时必须逐一复核这些差异。

> **官方参考文档**：[GRPO字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/grpo_yaml.md) · [PPO字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/ppo_yaml.md) · [A2原例](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_qwen25_32b_A2.yaml) · [A3原例](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/ppo_qwen25_32b_A3.yaml)

### ACLGraph、Chunked Prefill 和前缀缓存

```mermaid
flowchart TB
    A["按策略版本查询前缀块"] -->|"命中"| B["只计算剩余提示"]
    A -->|"冷请求"| C["完整提示"]
    B --> S["调度器预留 Decode 后分配 Prefill"]
    C --> S
    S -->|"提示未完成"| S
    S -->|"可生成"| G["匹配图桶或走 eager"]
    G --> E["返回首个生成动作"]
```

```yaml
generate_config:
  enforce_eager: false
  enable_prefix_caching: true
  max_model_len: 4096
  max_num_batched_tokens: 4096
  max_num_seqs: 32
```

**图回放。** 先以 `enforce_eager: true` 建立同输入基准，再改为 false 并按指南设置 `TASK_QUEUE_ENABLE=1`。这允许引擎选图，仍要统计实际回放。若某图桶为 32，只有 25 个活跃槽，填充占 21.875%。若建图花 240 ms、每拍省 0.4 ms，需要超过 600 拍才能摊平。DeepSeek V3 的 `torchair_graph` 是额外的模型相关选项。

**分块预填充。** 假设一拍预算 4096，32 个在途请求各需 1 个 Decode 位置，余下 4064。两个 3072 的冷提示，第一拍最多处理 3072+992，第二条还差 2080 才能进入生成。只有当调度器采用这种优先级时才有该分配。特性页提到 `enable_chunked_prefill`，本快照的 `GenerateConfig` 未注册同名字段，`BaseConfig.update` 会拒绝未知键。这里按引擎实际调度配置核实是否启用，不能把它硬塞进本节 YAML。verl 的 vLLM 封装则公开 `actor_rollout_ref.rollout.enable_chunked_prefill`。

**前缀复用。** 4 条 3072 token 的提示若共享 2048 个可命中的完整前缀位置，理想 Prefill 从 12288 降到 $2048+4\times1024=6144$。实际收益取决于命中时机、块粒度与淘汰。先比同版冷、热请求，再换版冷跑，确认参数安装后不会错误命中。

> **官方参考文档**：[ACLGraph](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/acl_graph.md) · [分块预填充](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/chunked_prefill.md) · [前缀缓存](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/vLLM_prefix_cache.md) · [任务下发](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/task_queue.md) · [生成参数注册](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/generate_config.py) · [未知键处理](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/base_config.py) · [verl生成配置](https://github.com/volcengine/verl/blob/main/verl/trainer/config/rollout/rollout.yaml)

### 从专家并行到 Rollout EPLB

EP 决定专家权重放在哪里，EPLB 用真实路由计数修正热点。MindSpeed-RL 的专家并行指南将一级通信描述为 AllGather，二级为 AllToAll 与通算融合。不要只根据 EP 度猜测实际通信路径。先按训练与推理网格核对逻辑专家 ID，再看设备上最忙的那一组。

```mermaid
flowchart LR
    R["逐层统计 topk_ids"] --> J["汇集各 rank 的直方图"]
    J --> M["生成冗余专家映射表"]
    M --> P["P2P 重排权重"]
    P --> D["按物理专家分发并逆置换"]
    D --> V["验证输出与最慢 rank"]
    V -->|"提示分布漂移"| R
```

一次采样 1024 个位置、Top2 共 2048 次路由。若两卡分别承担 1536、512 次，最忙卡与均值比为 1.5。将 384 次热点访问转给另一张持有等价副本的卡后，负载为 1152、896，比值变成 1.125。仅按最慢卡计算量估算，上界约 1.33 倍。若为此增加 256 MiB 专家副本，还要扣除权重迁移、每轮刷新和挤占 KV 的代价。

```yaml
# 采集轮，按 A3 EPLB 配方和 GenerateConfig 的字段名
generate_config:
  enable_expert_parallel: true
  infer_expert_parallel_size: 64
  eplb_token_collects: true
  eplb_token_save_path: ./json_file
```

```yaml
# 应用轮，用生成的映射替换收集开关
generate_config:
  enable_expert_parallel: true
  infer_expert_parallel_size: 64
  eplb_token_collects: false
  expert_map_path: mindspeed_rl/workers/eplb/expert_map.json
```

上游示例为 256 卡 A3，训练 EP8、推理 TP4/EP64。配置中的 `generate_config.eplb_token_collects` 与说明页简写 `generate.token_collects` 不同。特性页注明推理仅支持单实例。更新时同一逻辑专家的每个物理副本必须同版，先用固定路由核对输出，再用另一批提示检查负载是否仍平衡。统计对象是采样阶段，训练反向的专家负载需另测。

> **官方参考文档**：[推理大EP](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/expert_parallel.md) · [采集与映射](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/EPLB.md) · [A3专家配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_deepseek_r1_671b_A3_eplb.yaml)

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

以两卡 TP2 合并为 TP1 为例，训练侧每卡持有 8 MiB 切片，推理侧每副本需 16 MiB。检查切片次序时先用行号标注权重，检查通信时再切回真实的 BF16 负载。

> **官方参考文档**：[分桶与格式转换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [经验管理](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md)

### 在启动期生成映射

从 `MegatronShardingManager` 和 `MegatronStyleVllmWeightContainer` 一类组件追踪训练 TP、PP、EP、虚拟流水块到推理 rank 的映射。每一项至少记录全局参数名、源分片区间、目标分片区间、转置或置换规则、类型和版本。静态表在拓扑、模型或精度变化后重建。

模型专用 `WeightAdaptor` 处理交错 QKV、GateUp 和专家编号。若某个映射要求 `infer_ep % train_ep == 0`，只在该路径检验这个条件，其他比例需要独立的拆分或合并实现。先用每行都带唯一编号的小矩阵做往返测试，随机权重的整体范数无法发现通道置换。

`ModelWeightBuffer` 将许多小张量放进连续区间。设上一张量末端为 $o$ 字节，当前对齐要求为 $a$，下一个起点为 $a\lceil o/a\rceil$。对齐值还要兼容目标元素字节数。若单张量大于桶容量，预先划分可独立传输的连续片。接收端完成全部片段后才发布新版本。连续分配减少小块管理开销，重建整块仍可能让旧图地址失效。

例如上一个张量结束于字节 1026，对齐为 512 B，下一个从 1536 起，中间留 510 B。传输头记录实际有效长度与目标偏移，不能把对齐空洞写到下一参数。完整的 TP4 到 TP2 行映射见[静态重切分表](02-distributed-rl-architecture.md)。

> **官方参考文档**：[重切分架构](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [恢复与卸载](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md)

### SP 对齐后有两套长度

在采用逐段 TP 对齐的 `preprocess_packed_seqs` 路径中，长度 $L_i$ 变成 $L_i'=T\lceil L_i/T\rceil$，其中 $T$ 是 TP 度。每段最多补 $T-1$ 个位置。先用填充后的大小做分箱，再检查每箱总量是否满足 `max_packing_token_size`。

例如真实长度为 5、8、3，TP4 下物理长度为 8、8、4。真实前缀和为 $[0,5,13,16]$，物理前缀和为 $[0,8,16,20]$。第二条的首个 token 在物理位置 8。若把真实偏移 5 直接用于填充后的张量，就会读到上一段的 padding。保留 `cu_seqlens` 和 `cu_seqlens_padded` 的对应关系，按后端接口选择，输出时移除填充并恢复原组序。只要求整批可整除的其他实现可采用不同布局。

```mermaid
flowchart LR
    A["真实长度 5、8、3"] --> B["TP4 物理长度 8、8、4"]
    B --> C["按 token 上限和条数分箱"]
    C --> D["段内重置位置与注意力"]
    D --> E["移除对齐行并按 ID 还原"]
```

```yaml
megatron_training:
  no_pad_to_seq_lengths: true
  reset_attention_mask: true
rl_config:
  use_remove_padding: true
  use_dynamic_bsz: true
  actor_max_packing_token_size: 8192
  ref_max_packing_token_size: 8192
  update_max_packing_token_size: 4096
  update_dynamic_max_batch_size: 4
```

两个 3072 和一个 1024 位置在打分时可合为 7168 行，训练时需至少两箱，可分为 4096 和 3072。单条大于更新上限时分箱无法解决。上游打包函数按真实长度从每行开头取值，应先确认输入已右填充。仅统计 mask 之和无法自动修复左填充。当前校验器还排除了多模态与该去填充路径的组合。

> **官方参考文档**：[动态批与长度](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/remove_padding.md) · [打包实现](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/utils/remove_padding.py) · [配置校验](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/validate_config.py)

### Context Parallel 与虚拟流水线

```mermaid
flowchart TB
    A["长上下文"] --> U["Ulysses 交换序列与头"]
    A --> R["Ring 轮转 KV 分块"]
    U --> F["段内因果注意力"]
    R --> F
    F --> P0["物理级 0 层 0 到 3"]
    P0 --> P1["物理级 1 层 4 到 7"]
    P1 --> V0["物理级 0 层 8 到 11"]
    V0 --> V1["物理级 1 层 12 到 15"]
```

```yaml
# 8 卡、16 层模型的拓扑推演
actor_config:
  tensor_model_parallel_size: 2
  pipeline_model_parallel_size: 2
  context_parallel_size: 2
  context_parallel_algo: ulysses_cp_algo
  attention_mask_type: general
  num_layers_per_virtual_pipeline_stage: 4
```

8 卡下 $DP=8/(2\times2\times2)=1$。Ulysses 要求 Q 头数可被 CP×TP 整除，16 头可以，14 头不行。若改用 `megatron_cp_algo` 和 `causal`，Ring 让局部 Q 依次与各块 KV 计算，合并时需统一行最大值和指数和。结合去填充保留段边界，不能让后一条的 Q 看见前一条的 KV。

VPP 让同一物理级轮流承载多个不相邻的层块。上图每级有 $16/(2\times4)=2$ 个虚拟块，微批可以交错推进，但阶段间激活传输次数也会上升。要求 PP 至少 2、层块可整分，权重转换和训练使用相同的虚拟层数。先比较每级空闲时间和在途激活，再决定是否保留。按当前指南不与 Partial Rollout 联用。

> **官方参考文档**：[Ulysses与Ring](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/context_parallel.md) · [虚拟流水线](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/vpp.md) · [组合限制](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/partial_rollout.md)

### 通信组和列式经验池

固定拓扑下，检查 `initialize_model_parallel_for_vllm` 或 HCCL 权重传输引擎是否复用通信组。支持时可比较 `rebuild_group=False` 的路径。每步重建会重复握手并分配通知资源和缓冲。若看到几十步后延迟上升，同时记录存活进程组数和设备预留量。成员变化、设备异常或重启后则应按新成员一致地重建。

`GRPOTransferDock` 和 `TransferQueueManager` 可以把提示、响应、行为 logprob、参考 logprob、奖励和优势作为分阶段就绪的列。单条响应完成后即可让冻结角色打分。同一提示的四条奖励未齐时，还不能计算该组 GRPO 标准差。每个消费者检查版本、轨迹 ID 和所需列的就绪标记。只有最后一个消费者确认完成后才复用该行。

在 `IntegratedWorker` 的角色切换之外，还可设计分组卸载，用两块锁页主机缓冲交替预取。计算第 $k$ 层时准备第 $k+1$ 层，搬运流记录就绪事件，计算流在首次消费前等待。反方向则等最后一次读取完成才能覆盖。若单层搬运比计算慢，增加缓冲数量只能吸收抖动，不能提高持续链路带宽。

> **官方参考文档**：[列式消费](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md) · [一体化进程](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [分片经验通道](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md)

### 先固定顺序，再用 Profiler 和 msProbe 缩小差异

```mermaid
flowchart TB
    I["同一检查点和采样种子"] --> U["比对首个不同轨迹 ID"]
    U --> T["比对动作 token 与终止位置"]
    T --> L["比对逐位 logprob 和 KL"]
    L --> A["比对组优势与全局梯度范数"]
    A --> W["比对更新后分片及采样摘要"]
```

```yaml
megatron_training:
  seed: 1
  no_shuffle: true
  full_shuffle_instruction_dataset: false
  npu_deterministic: true
rl_config:
  guarantee_order: true
  shuffle_mini_batch: false
  filter_groups_enable: false
  partial_rollout_max_split: 1
generate_config:
  sampling_config: {seed: 1}
```

将这些值合入原有采样配置，保留温度和截断支持。`guarantee_order` 在此用于固定消费顺序，当前校验器禁止它与多片续跑并用。比较两轮各 8 步、每步 32 条时，先按 256 个轨迹 ID 对齐，再定位第一个动作差异。若只在断点恢复后出现差异，检查采样器种子、数据游标和恢复的 Actor/Ref 版本。确定性设置可缩小排查范围，无法消除奖励方差。

```yaml
# 性能复跑，只采共卡 Actor 更新阶段
profiler_config:
  integrated:
    profile: true
    stage: actor_update
    profile_step_start: 2
    profile_step_end: 3
    profile_level: level1
    profile_with_memory: true
    profile_save_path: ./profiler_data
```

```yaml
# 精度复跑，先采关键列，再按需缩到层输入输出
msprobe_config:
  msprobe: true
  dump_path: ./msprobe_dump
  key_data_dump: true
  configurations_dump: true
  actor_infer_dump: false
  actor_train_dump: false
  step_start: 2
  step_end: 2
```

两套工具的说明均限定共卡场景，PPO 多进程采集须指定阶段，不能用 `stage: all`。若首个不同位置是生成第 7 个 token，另开小批设置 `actor_infer_dump: true`，将 `token_range_start` 与 `token_range_end` 都设为 6，按零起点检查。以 32 行、2048 隐宽 BF16 为例，单个位置单层张量约 128 KiB，扩展到 2048 个位置便是 256 MiB。只用可公开的合成样本采集，真实提示和完整配置可能随关键数据写出。性能与精度分轮复测，避免混入落盘等待。

> **官方参考文档**：[确定性](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/deterministic_computation.md) · [采集阶段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/profiler.md) · [精度定位](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/msprobe.md) · [日志指标](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md) · [verl复现](https://github.com/volcengine/verl/blob/main/docs/advance/determinism.md)

## R04 的短卷积边界测试

```mermaid
flowchart TB
    A["轨迹 A 最后两项"] --> X["段界丢弃历史"]
    X --> Z["两个零哨兵"]
    Z --> B["轨迹 B 首项只用当前值"]
    B --> C["第二项保留一项历史"]
    C --> D["第三项起使用三个抽头"]
    D --> E["同轨迹续写保留最后两项"]
```

在 LFM2.5-1.2B 的十个短卷积层里，$z_t=B_t\odot x_t$，核按 PyTorch 存储顺序从最早历史到当前项。训练时拼入两条轨迹，第二条的首个位置不能读取第一条的最后两项，第二个位置仍需屏蔽一个抽头。下面将越界索引指向同一行零值。它适用于从各段起点完整前向的训练批，续写同一条轨迹时必须保留已有历史。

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

> **官方参考文档**：[注意力边界](https://github.com/volcengine/verl/blob/main/docs/advance/attention_implementation.rst) · [拼包与还原](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/remove_padding.md)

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

为避免分支别名，再做一次续写测试。将一条前缀复制成两条独立请求，仅推进其中一条，另一条的卷积历史与 KV 长度必须保持原值。按上文每条 40 KiB，四个分支在单卡上的卷积状态共 160 KiB。页式 KV 可以共享只读前缀，原地更新的短卷积环形缓冲必须独立或写时复制。上述 R04 是本地适配案例，下面的上游链接用于核对切片和打包语义。

> **官方参考文档**：[布局转换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [分片模型扩展](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_extension.rst) · [NPU移植](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/transfer_to_npu_guide.md)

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

> **官方参考文档**：[指标口径](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md) · [参数与指标](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/parameter_and_metrics.md)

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

> **官方参考文档**：[昇腾排错](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/faq/faq.rst) · [精度对齐](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/precision_analysis/precision_alignment.md) · [关键列比对](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/msprobe.md)

检验一次在线更新时，给定同一批轨迹，能否还原每个有效位置的策略版本、预测行、概率、奖励、优势和更新后参数？[下一篇](../04-rsi-architecture/01-overview-and-fullstack-ir.md)讨论如何把这些可验证的约束与性能选择写进中间表示。

## 强化学习官方仓库文档导航总表

按排查问题的顺序列出三章引用的文档、配置和实现。主分支可能继续更新，字段有出入时，沿“启动配方、参数注册、实际调用”逐层核对。

| [verl](https://github.com/volcengine/verl) 主题 | 官方文档、示例与源码 |
|---|---|
| 安装与兼容 | [verl昇腾目录](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/README.md) · [NPU入门](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/quick_start.rst) · [A2安装](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/install_guidance.rst) · [950安装](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/install_guidance_950.rst) · [镜像矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/get_start/dockerfile_build_guidance.rst) |
| 昇腾后端 | [后端矩阵](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md) · [NPU高级特性](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/feature_support/npu_advance_features.md) · [昇腾支持表](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/model_and_algorithm_support.md) · [NPU移植](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/transfer_to_npu_guide.md) · [昇腾排错](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/faq/faq.rst) |
| 入门与角色 | [快速开始](https://github.com/volcengine/verl/blob/main/docs/start/quickstart.rst) · [训练阶段](https://github.com/volcengine/verl/blob/main/docs/examples/ppo_code_architecture.rst) · [HybridFlow](https://github.com/volcengine/verl/blob/main/docs/hybrid_flow.rst) · [单控制器](https://github.com/volcengine/verl/blob/main/docs/single_controller.rst) · [角色切换](https://github.com/volcengine/verl/blob/main/docs/workers/engine_workers.rst) · [派发枚举](https://github.com/volcengine/verl/blob/main/verl/single_controller/base/decorator.py) |
| 策略与奖励 | [基准表](https://github.com/volcengine/verl/blob/main/docs/algo/baseline.md) · [PPO](https://github.com/volcengine/verl/blob/main/docs/algo/ppo.md) · [GRPO](https://github.com/volcengine/verl/blob/main/docs/algo/grpo.md) · [DAPO](https://github.com/volcengine/verl/blob/main/docs/algo/dapo.md) · [规则奖励](https://github.com/volcengine/verl/blob/main/docs/preparation/reward_function.rst) · [奖励循环](https://github.com/volcengine/verl/blob/main/docs/advance/reward_loop.rst) |
| 信赖域与基线 | [熵干预](https://github.com/volcengine/verl/blob/main/docs/algo/entropy.md) · [OPO](https://github.com/volcengine/verl/blob/main/docs/algo/opo.md) · [GPG](https://github.com/volcengine/verl/blob/main/docs/algo/gpg.md) · [OTB](https://github.com/volcengine/verl/blob/main/docs/algo/otb.md) · [DPPO](https://github.com/volcengine/verl/blob/main/docs/algo/dppo.md) · [DRO](https://github.com/volcengine/verl/blob/main/docs/algo/dro.md) · [TRIAGE](https://github.com/volcengine/verl/blob/main/docs/algo/triage.md) |
| 失配校正 | [Rollout Correction](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr.md) · [IS与拒绝采样](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr_math.md) · [Score Centering](https://github.com/volcengine/verl/blob/main/docs/algo/score_centering.md) · [权重及掩码实现](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/rollout_corr_helper.py) · [尾部估计](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/score_centering.py) · [策略与优势源码](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py) |
| 自博弈与蒸馏 | [SPIN](https://github.com/volcengine/verl/blob/main/docs/algo/spin.md) · [SPPO](https://github.com/volcengine/verl/blob/main/docs/algo/sppo.md) · [OPD](https://github.com/volcengine/verl/blob/main/docs/algo/opd.md) · [verl·LoRA](https://github.com/volcengine/verl/blob/main/docs/advance/ppo_lora.rst) |
| 模型后端 | [FSDP 扩展](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_extension.rst) · [FSDP-Turbo](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_turbo_backend.rst) · [Megatron](https://github.com/volcengine/verl/blob/main/docs/advance/megatron_extension.rst) · [Megatron Lite 预览](https://github.com/volcengine/verl/blob/main/docs/advance/megatron_lite_backend.rst) · [注意力边界](https://github.com/volcengine/verl/blob/main/docs/advance/attention_implementation.rst) |
| 调度与恢复 | [资源池](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst) · [异步训练](https://github.com/volcengine/verl/blob/main/docs/advance/fully_async.md) · [一步滞后对照](https://github.com/volcengine/verl/blob/main/docs/advance/one_step_off.md) · [V1 异步水位](https://github.com/volcengine/verl/blob/main/docs/advance/v1_async_trainer.md) · [检查点](https://github.com/volcengine/verl/blob/main/docs/advance/checkpoint.rst) · [verl复现](https://github.com/volcengine/verl/blob/main/docs/advance/determinism.md) |
| 数据与参数 | [TransferQueue](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md) · [Karmarkar–Karp实现](https://github.com/volcengine/verl/blob/main/verl/utils/tensor/seqlen_balancing.py) · [分片所有权](https://github.com/volcengine/verl/blob/main/docs/advance/sharded_p2p_weight_sync.md) · [Mooncake配置和模式限制](https://github.com/volcengine/verl/blob/main/docs/perf/rollout_kv_offload.md) |
| 推理接入 | [SGLang Worker](https://github.com/volcengine/verl/blob/main/docs/workers/sglang_worker.rst) · [vLLM 多 P 多 D](https://github.com/volcengine/verl/blob/main/docs/advance/vllm_multi_pd.md) · [vLLM昇腾实践](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_vllm_best_practices.rst) · [昇腾SGLang](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_sglang_best_practices.rst) · [休眠级别与调用](https://github.com/volcengine/verl/blob/main/verl/workers/rollout/vllm/vllm_rollout.py) |
| 智能体与工具 | [Agentic RL](https://github.com/volcengine/verl/blob/main/docs/start/agentic_rl.rst) · [Agent Loop](https://github.com/volcengine/verl/blob/main/docs/advance/agent_loop.rst) · [多轮工具](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/multiturn.rst) · [沙箱接口](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/sandbox_fusion.rst) · [ReTool实例](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_retool_best_practice.rst) · [轨迹追踪](https://github.com/volcengine/verl/blob/main/docs/advance/rollout_trace.rst) |
| 配置入口 | [训练配置](https://github.com/volcengine/verl/blob/main/verl/trainer/config/ppo_trainer.yaml) · [Megatron并行参数](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/megatron.yaml) · [卸载与分片](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/fsdp.yaml) · [融合后端](https://github.com/volcengine/verl/blob/main/verl/trainer/config/model/hf_model.yaml) · [verl生成配置](https://github.com/volcengine/verl/blob/main/verl/trainer/config/rollout/rollout.yaml) |
| 概率与低精度 | [LM-Head入口](https://github.com/volcengine/verl/blob/main/verl/workers/engine/fused_lm_head.py) · [融合内核分派](https://github.com/volcengine/verl/blob/main/verl/workers/kernel/linear_cross_entropy/__init__.py) · [FP8模式](https://github.com/volcengine/verl/blob/main/docs/low_precision/fp8.md) · [MXFP8格式](https://github.com/volcengine/verl/blob/main/docs/low_precision/mxfp8.md) · [950脚本与兼容说明](https://github.com/volcengine/verl/blob/main/examples/ascend_extras/low_precision/run_qwen3_30b_mxfp8_megatron.sh) |
| 性能采集 | [verl Profiler](https://github.com/volcengine/verl/blob/main/docs/perf/verl_profiler_system.md) · [NPU采集](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_profiling.rst) · [时间线分析](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_performance_analysis_guide.md) · [吞吐调优](https://github.com/volcengine/verl/blob/main/docs/perf/perf_tuning.rst) · [昇腾算子调优](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/perf_tuning_on_ascend.rst) |
| 精度与指标 | [精度对齐](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/precision_analysis/precision_alignment.md) · [参数与指标](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/parameter_and_metrics.md) · [DAPO调优](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/dapo_multi_model_optimization_practice.md) |


| [MindSpeed-RL](https://gitcode.com/Ascend/MindSpeed-RL) 主题 | 官方文档、示例与源码 |
|---|---|
| 环境与算法 | [安装](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/install_guide.md) · [特性目录](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/README.md) · [运行环境](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/runtime_env.md) · [GRPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/grpo.md) · [PPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/ppo.md) · [DAPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/dapo.md) · [DPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/algorithms/dpo.md) |
| 训练配置 | [GRPO字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/grpo_yaml.md) · [PPO字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/ppo_yaml.md) · [MindSpeed-RL优势实现](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/trainer/utils/compute_utils.py) · [GRPO-LoRA](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/grpo_lora.md) · [A2 GRPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_qwen25_32b_A2.yaml) · [A3 PPO](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/ppo_qwen25_32b_A3.yaml) |
| 配方样本 | [A2 DAPO 20K](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/dapo_qwen25_32b_A2_20k.yaml) · [A2多轮配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/dapo_qwen25_7b_A2_multi_turn.yaml) · [A2 GRPO-LoRA](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_lora_qwen25_32b_A2.yaml) · [成对配置](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/dpo_qwen3_30b_a3b_A3.yaml) |
| 共卡与数据 | [IntegratedWorker](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/integrated_worker.md) · [静态重切分](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [Partial Rollout](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/partial_rollout.md) · [TD 与 TQ](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/data_module_design.md) · [ReTool](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/multi_turn.md) · [任务下发](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/task_queue.md) |
| 显存调度 | [恢复与卸载](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/offload.md) · [优化器交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_optimizer.md) · [激活交换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/swap_attention.md) · [主权重复用](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/reuse_fp32_param.md) · [重算策略](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/recompute.md) · [Norm重算](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/norm_recompute.md) · [激活函数重算](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/activation_function_recompute.md) |
| 训练并行 | [去填充与动态批](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/remove_padding.md) · [打包实现](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/utils/remove_padding.py) · [Ulysses与Ring](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/context_parallel.md) · [虚拟流水线](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/vpp.md) |
| 生成与专家 | [ACLGraph](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/acl_graph.md) · [分块预填充](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/chunked_prefill.md) · [前缀缓存](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/vLLM_prefix_cache.md) · [推理大EP](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/expert_parallel.md) · [EPLB 映射](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/EPLB.md) · [A3 EPLB](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/configs/grpo_deepseek_r1_671b_A3_eplb.yaml) |
| 复现与观测 | [确定性](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/deterministic_computation.md) · [Profiler](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/profiler.md) · [msProbe](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/msprobe.md) · [指标口径](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md) · [SwanLab](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/logging_swanlab.md) · [WandB与TensorBoard](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/logging_wandb_tensorboard.md) |
| 参数校验 | [未知键处理](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/base_config.py) · [生成参数注册](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/generate_config.py) · [可用训练字段](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/megatron_config.py) · [配置校验](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/mindspeed_rl/config_cls/validate_config.py) |
