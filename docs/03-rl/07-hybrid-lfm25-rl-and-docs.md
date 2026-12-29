# 3.7 LFM2.5 混合架构 RL 与官方文档总表

承接 [3.6 MindSpeed-RL 深度剖析](06-mindspeed-rl-deep-dive.md)，本章剖析混合短卷积架构（LFM2.5-1.2B）在 R04 中的跨轨迹边界零泄漏与 TP2 重切分、五题回执验收，以及 verl 与 MindSpeed-RL 官方仓库文档导航总表。

## R04 混合状态移植

### R04 短卷积段首清零

#### 解决什么问题

LL-RL-001 检查 LFM2.5 拼包后的首两项。仅隔离注意力仍可能从上一段读到卷积历史。

#### 原理与机制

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

#### 适用场景与边界

取段长 $[2,3]$，哨兵索引为 5。前一位置的索引应为 $[5,0,5,2,3]$，前两位置为 $[5,5,5,5,2]$。扰动首段的最后两项，仅对后段输出求损失，检查后段输出不变且首段输入梯度为零。再故意合并两个段，确认测试能发现错误。

#### 框架中的使用方式

在去填充后按真实段界运行以下独立参考，比较输入梯度和后段输出。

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

> **官方参考文档**：[注意力边界](https://github.com/volcengine/verl/blob/main/docs/advance/attention_implementation.rst) · [拼包与还原](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/remove_padding.md)

### TP2 三路反交错重切分

#### 解决什么问题

输入投影含 B、C、x 三组。按 3072 行直接切会让一张卡拿不到 x。

#### 原理与机制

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

深度卷积切同一通道区间，输出投影按输入列切，最后归约局部和。[推理章的分片函数](../02-serving/05-vllm-ascend-and-sglang-arch.md)可以直接用于小规模往返检查。TP2 均分时，6 层 GQA 的每卡 KV 为每位置 6 KiB，10 层卷积历史每卡每条 40 KiB。若 32 条各预留 96 个位置，每卡逻辑 KV 18 MiB，卷积历史 1.25 MiB。分支采样需独立历史，换策略后一起失效。

#### 适用场景与边界

本地 R04 B 将 TP2 分片准备移到刷新阶段，采样走带状态缓存的 eager。受测十层后段输出与整模选取的 12 个后段 logprob 在前段扰动后最大差为零。然而默认设置重复运行有 36/48 个对应位置的响应摘要不同，原因未定位。确定性复测两轮为 480.25、512.83 tok/s，16 个对应位置均一致。隔离性和重复性需要分别检验。

为避免分支别名，再做一次续写测试。将一条前缀复制成两条独立请求，仅推进其中一条，另一条的卷积历史与 KV 长度必须保持原值。按上文每条 40 KiB，四个分支在单卡上的卷积状态共 160 KiB。页式 KV 可以共享只读前缀，原地更新的短卷积环形缓冲必须独立或写时复制。上述 R04 是本地适配案例，下面的上游链接用于核对切片和打包语义。

#### 框架中的使用方式

把 `generate_config: {infer_tensor_parallel_size: 2}` 作为目标布局。先用 `torch.cat([part.chunk(2, 0)[rank] for part in W.chunk(3, 0)], dim=0)` 验证按组存放的权重，再由模型适配器执行转换。

> **官方参考文档**：[布局转换](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/resharding.md) · [分片模型扩展](https://github.com/volcengine/verl/blob/main/docs/advance/fsdp_extension.rst) · [NPU移植](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/transfer_to_npu_guide.md)

## 五题回执与迁移验收

### 同口径有效吞吐

#### 解决什么问题

以下为本地有效响应 tok/s。A–B–B–A 和 S–B–B–S 各自先汇总有效 token 和耗时，得到 B1 和 B2。四轮 B 合并列按总量除以总时间计算。每组只有两轮重复，不作统计显著性外推。

#### 原理与机制

```mermaid
flowchart LR
    subgraph A["R02，先合计有效动作数与全程秒数"]
        X["A B B A"] --> U["B1 为 503.01 tok/s"]
        Y["S B B S"] --> V["B2 为 515.55 tok/s"]
    end
    U -->|只与 A 比| M["3.949 倍"]
    V -->|只与 S 比| N["1.202 倍"]
    U & V -->|四轮按时间加权| Q["合并 509.20 tok/s"]
```

每轮合计实际参与损失的响应动作数，除以包含刷新在内的经过时间。对比先按配对方案合并，再计算倍率，避免把两个实验中的 B 混为一组。

| 题 | A | B1 | B1/A | S | B2 | B2/S | 四轮 B 合并 |
|---|---:|---:|---:|---:|---:|---:|---:|
| R01 | 61.64 | 702.34 | 11.394× | 468.98 | 746.22 | 1.591× | 723.61 |
| R02 | 127.39 | 503.01 | 3.949× | 428.77 | 515.55 | 1.202× | 509.20 |
| R03 | 92.51 | 385.64 | 4.169× | 345.59 | 377.68 | 1.093× | 381.62 |
| R04 | 375.44 | 653.52 | 1.741× | 576.33 | 643.97 | 1.117× | 648.71 |
| R05 | 275.02 | 797.84 | 2.901× | 391.04 | 802.41 | 2.052× | 800.12 |

#### 适用场景与边界

R01 A 每批只生成 4 条，S 和 B 为 32 条。11.394× 包含并发改变，1.591× 更适合讨论相同并发下的系统改动。R05 B 的刷新八步合计 1.3 ms，但分片通信已计入训练。R02 和 R03 后续六桶实验另见[独立配对](03-weight-resharding-and-graph-stability.md)，没有并入此表。

#### 框架中的使用方式

对 verl 固定 `actor_rollout_ref.rollout.n=4`，MindSpeed-RL 对照 `rl_config: {n_samples_per_prompt: 4}`，按有效响应数和最慢 rank 的墙钟时间算速率。

> **官方参考文档**：[指标口径](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/log_metrics.md) · [参数与指标](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/model_dev/parameter_and_metrics.md)

### 移植后的十项检查

#### 解决什么问题

吞吐通过无法证明所有轨迹都有正确的策略版本和参数分片。

#### 原理与机制

```mermaid
flowchart LR
    S["单卡同版，保存参考轨迹"] --> D["每轮只开一种机制"]
    D --> E{"首次异常在哪里？"}
    E -->|动作或版本| A["查唤醒、前缀、SP 打包和经验池"]
    E -->|参数分片| B["查专家编号、参数池与传输尾片"]
    E -->|等待或资源| C["查通信组、热循环与异步卸载"]
    E -->|三项均通过| N["保留配置并测试下一项"]
    N -.-> D
```

从单条、同版、单卡开始，逐次只增加一种并行或复用机制。每次都对照轨迹 ID、首个不同动作和更新后参数，再展开对应行的排查。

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

#### 适用场景与边界

查阅仓内 `ATOM-RL` 索引时，01、05 对应角色切换，02、16、26 对应打包与负载，03、14 对应概率与优势，04、06、09 对应更新，07、08、27 对应传输，10、12、13 对应版本与角色隔离，11、20–22 对应同进程执行，17–19 对应混合状态，23、24、30 对应轨迹和复现，25、28、29 对应重分片与经验传递。检查项只在对应实现中适用。

#### 框架中的使用方式

先用 MindSpeed-RL `rl_config: {guarantee_order: true, partial_rollout_max_split: 1}` 固定顺序，再逐项扰动。

检验一次在线更新时，给定同一批轨迹，能否还原每个有效位置的策略版本、预测行、概率、奖励、优势和更新后参数？[下一篇](../04-rsi-architecture/01-overview-and-fullstack-ir.md)讨论如何把这些可验证的约束与性能选择写进中间表示。

> **官方参考文档**：[昇腾排错](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/faq/faq.rst) · [精度对齐](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/precision_analysis/precision_alignment.md) · [关键列比对](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/features/msprobe.md)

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
| 预览入口 | [预览启动脚本](https://github.com/volcengine/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_megatron_lite.sh) |
| 调度与恢复 | [资源池](https://github.com/volcengine/verl/blob/main/docs/advance/placement.rst) · [异步训练](https://github.com/volcengine/verl/blob/main/docs/advance/fully_async.md) · [一步滞后对照](https://github.com/volcengine/verl/blob/main/docs/advance/one_step_off.md) · [V1 异步水位](https://github.com/volcengine/verl/blob/main/docs/advance/v1_async_trainer.md) · [检查点](https://github.com/volcengine/verl/blob/main/docs/advance/checkpoint.rst) · [verl复现](https://github.com/volcengine/verl/blob/main/docs/advance/determinism.md) |
| 数据与参数 | [TransferQueue](https://github.com/volcengine/verl/blob/main/docs/data/transfer_queue.md) · [Karmarkar–Karp实现](https://github.com/volcengine/verl/blob/main/verl/utils/tensor/seqlen_balancing.py) · [分片所有权](https://github.com/volcengine/verl/blob/main/docs/advance/sharded_p2p_weight_sync.md) · [Mooncake配置和模式限制](https://github.com/volcengine/verl/blob/main/docs/perf/rollout_kv_offload.md) |
| 推理接入 | [SGLang Worker](https://github.com/volcengine/verl/blob/main/docs/workers/sglang_worker.rst) · [vLLM 多 P 多 D](https://github.com/volcengine/verl/blob/main/docs/advance/vllm_multi_pd.md) · [vLLM昇腾实践](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_vllm_best_practices.rst) · [昇腾SGLang](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_sglang_best_practices.rst) · [休眠级别与调用](https://github.com/volcengine/verl/blob/main/verl/workers/rollout/vllm/vllm_rollout.py) |
| 唤醒与缓存复位 | [唤醒与前缀复位](https://github.com/volcengine/verl/blob/main/verl/workers/rollout/vllm/vllm_async_server.py) |
| 智能体与工具 | [Agentic RL](https://github.com/volcengine/verl/blob/main/docs/start/agentic_rl.rst) · [Agent Loop](https://github.com/volcengine/verl/blob/main/docs/advance/agent_loop.rst) · [多轮工具](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/multiturn.rst) · [沙箱接口](https://github.com/volcengine/verl/blob/main/docs/sglang_multiturn/sandbox_fusion.rst) · [ReTool实例](https://github.com/volcengine/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_retool_best_practice.rst) · [轨迹追踪](https://github.com/volcengine/verl/blob/main/docs/advance/rollout_trace.rst) |
| 配置入口 | [训练配置](https://github.com/volcengine/verl/blob/main/verl/trainer/config/ppo_trainer.yaml) · [Megatron并行参数](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/megatron.yaml) · [卸载与分片](https://github.com/volcengine/verl/blob/main/verl/trainer/config/engine/fsdp.yaml) · [融合后端](https://github.com/volcengine/verl/blob/main/verl/trainer/config/model/hf_model.yaml) · [verl生成配置](https://github.com/volcengine/verl/blob/main/verl/trainer/config/rollout/rollout.yaml) |
| 角色字段 | [Actor 字段](https://github.com/volcengine/verl/blob/main/verl/trainer/config/actor/actor.yaml) · [Critic 字段](https://github.com/volcengine/verl/blob/main/verl/trainer/config/critic/critic.yaml) |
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

> [!TIP] 延伸阅读：openPangu 超节点实践
> 面向超节点多轮工具交互的快慢分池长尾轨迹迁移、$O(N)$ 冻结增量轨迹树、`AsyncFlow` / `FlexFetch` 异步多版本权重流，以及十万级五类异构沙箱与 NPU 共享超分池实践，详见 [7.2 Agentic RL 与十万级异构沙箱平台](../07-openpangu/02-openpangu-rl-and-sandbox.md)。
