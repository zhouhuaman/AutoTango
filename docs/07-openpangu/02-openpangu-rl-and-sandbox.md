# 7.2 openPangu Agentic RL 与十万级异构沙箱平台

把视角锁定在同一训练批次中一条尚未结束的多轮轨迹 `R6` 上：当同批其余样本已陆续完成工具交互并收敛出终态奖励时，`R6` 仍在反复调用代码执行器与设备验证环境。此时系统必须在同一条时间线上同时回答四个工程问题：`R6` 的下一轮模型推理应当发往哪组 Prefill/Decode 实例才不会拖垮整批排空时间？它在编辑与编译间隙是否应当一直占住一张物理昇腾 NPU？历经工具重试、上下文压缩或子代理分叉后，哪几段 Token 可以合法计入策略梯度而不放大共享前缀的组基线投票权？当异步训练器已经向前推进了若干个优化步，`R6` 最终回流的采样分布还能在多大的版本窗口内被安全消费？

承接 [3.4 角色摆位、卸载、续跑与多轮沙箱](../03-rl/04-placement-offload-and-multi-turn.md)、[3.5 verl-Ascend 深度剖析](../03-rl/05-verl-ascend-deep-dive.md) 与 [4.2 全栈知识库、Atom 与 7-Slot 护栏](../04-rsi-architecture/02-knowledge-base-and-guards.md)，本章深入拆解 `openPangu-RL-system`（`omni_rl`，上游基线提交 `ae04a9914ff7889c16ffbfb39e20e68e40f4917e`）与 `openPangu-sandbox-system`（`env_sdk` / `controlplane`，上游基线提交 `95ff7d486f4d707fbb8a070b18f4bb7021d64d3c`）面向昇腾 Atlas A3 / 910C 超节点与十万级并发工具环境的全栈协同设计，并给出其在 AutoTango 知识库中的 `ATOM-PANGU-RL-01..16`、`LL-PANGU-RL-001..008`、`guard_pangu_rl_*` 护栏及 `RLFSIR` 投影边界。

---

## 1. 端到端全景架构与全栈协同路线图

单轮数学或代码生成的强化学习主要优化「静态提示词 -> 一次自回归解码 -> 标量规则打分」的闭环；一旦进入多轮 Agentic RL，轨迹在每次模型调用之间都要穿插长短悬殊的外部沙箱执行（从毫秒级 Shell 命令、数十秒的工程编译构建，到跨鸿蒙模拟器、Windows QEMU、轻量 MicroVM 乃至真实昇腾 NPU 算子验证的复杂交互）。如果推理池、训练流水线与沙箱基础设施各自按同构静态配额独立运转，木桶短板会在四个界面上交替引爆：**批次尾部慢轨迹阻塞推理排空**、**多分支重放与异构批次形状污染策略梯度**、**同步权重广播与静态角色切分造成算力空泡**、以及**十万级并发沙箱在 NPU 卡占空比、控制面写入、客户端 `conntrack` 表与镜像推送环节触发雪崩**。

`openPangu-RL-system` 与 `openPangu-sandbox-system` 通过四条正交闭环将上述跨层瓶颈收束为统一的超节点工程体系：

1. **快慢分池与跨轮次信用迁移闭环（Rollout 调度面）**：在 Multi-PD 分离推理底座上划分大批量高吞吐 `Bulk` 池与小批量低时延 `Tail` 快车道；依据「题目 $\times$ Harness 执行流」的历史中位数耗时执行准入排序，并在运行时按「较早批次优先、同批高代价优先」将 `R6` 等长尾轨迹连同路由信用原子迁移至 `Tail` 池，在下一轮 LLM 请求边界无损切流。
2. **多协议网关、$O(N)$ 轨迹树与训推强一致校正闭环（算法与状态面）**：由两级异步多轮 Gateway 统一承接 Anthropic / OpenAI Chat / OpenAI Responses 流式 SSE 请求并支持扣减预算的断点续发；用仅存冻结 Token 增量的 `TrajectoryTree` 实现跨叶共享前缀去重（`loss_mask=0`）、按 `rollout_id` 一票计数的 `grpo_rollout_dedup` 组基线以及按会话有效 Token 占比归一的损失权重；在开启 `batch-invariant` 算子与 `HCCL_DETERMINISTIC=STRICT` 消除同版本执行漂移的基础上，用携带未重归一采样头与残差尾质量的 Top-K Score Centering（`tis_sc`）修正异步策略滞后导致的得分均值偏移。
3. **自适应预算、三路奖励契约与异步版本化权重流闭环（训练控制面）**：通过整批超时率反馈自适应抬升轨迹时限并跳过高截断污染步，配合 K-of-M 超采样（达标即冻结并取消多余在途任务）；统一编排本地规则/Judge、黑盒 `PipelineRunner` 与异构教师池在线策略蒸馏（OPD / `opd_rl_mixed_gspo`）；在底层以 `AsyncFlow` 解耦五类角色，靠 `TransferQueue` 的 `[v-s, v]` 陈旧度窗口、`FlexFetch` 三版本锁页主存缓存（`Mooncake TransferEngine` 跨组拉取 + 组内 HCCL 广播）以及 `Flex-Pool` 库存双阈值弹性角色切换消除同步空等。
4. **十万级五类异构沙箱、NPU 按需绑卡与基础设施背压闭环（环境执行面）**：由 `Env SDK` 统一抽象 Linux/ARM、NPU、鸿蒙模拟器、Windows 与 AgentENV MicroVM 五类运行时并执行真实终端探测；对算子生成等间歇用卡负载采用「显式零扩展资源键 ARM64 工作区常驻 + 验证前按需选空闲卡、验毕即放」的共享超分模式；在控制面、数据面与镜像面分别建立 Pod 感知选址打分、分级令牌桶与共享 `LIST/WATCH`、热池 `resourceVersion` 条件认领、签名直连路由与 `conntrack` 50% 容量预算、`briged-service` / `/ws/tcp` 半关闭隧道以及 BuildKit 滞回背压 + 五节点同机优先本地 Harbor 分发护栏。

```mermaid
flowchart TD
    subgraph RL["openPangu-RL-system (omni_rl @ ae04a9914ff7)"]
        EST["历史耗时估计与 LPT 准入 (prompt_key x Harness 中位数 + Recall@10% 门控)"]
        GW["异步多轮 Agentic Gateway (三协议适配 + 外层哈希/内层Ray最少在途 + SSE续发)"]
        PD["异构 Multi-PD 推理集群 · Bulk 高吞吐池 (384 die, cap 576) + Tail 低时延池 (128 die, cap 64)"]
        MIG["R6 慢轨迹动态迁移 (_maybe_migrate 较早批次优先 + move_billing 原子转帐回滚)"]
        TREE["O(N) 冻结增量轨迹树 (跨叶 loss_mask 去重 + grpo_rollout_dedup + 会话加权)"]
        RWD["三层超时 / K-of-M 取消 + 三路奖励管道 (Timely 规则 / 黑盒 Pipeline / 异构教师池 OPD)"]
        TQ["AsyncFlow 全解耦流水线 (FlowControlQueue 反压 + TransferQueue [v-s, v] 完整组过滤)"]
        ACT["强一致 Megatron Actor 训练 (batch-invariant + HCCL STRICT + Top-K Score Centering)"]
        CKPT["FlexFetch 多版本权重引擎 (3槽锁页 Host Cache + Mooncake 拉取) 与 Flex-Pool 弹性共卡"]
    end

    subgraph SB["openPangu-sandbox-system (env_sdk & controlplane @ 95ff7d486f4d)"]
        SDK["统一 Env SDK (签名直连路由 20% 合并预刷新 + 客户端 conntrack 50% 容量预算)"]
        CP["CRC32 分片控制面 (F/H 选址打分 + 分级令牌桶 + 共享 LIST/WATCH + 热池 CAS + 多平面灰度)"]
        RT["五类异构运行时 (Linux/ARM64 · NPU 算子沙箱 · 鸿蒙模拟器 HDC · Windows QEMU · AgentENV MicroVM)"]
        NPU["NPU 共享超分池 (昇腾资源键显式置0常驻编译 + 外部互斥按需绑卡验证 + 异常回收)"]
        BRG["双向跨网连通 (briged-service frpc出站注册LiteLLM + SDK /ws/tcp 写半关闭排空隧道)"]
        IMG["镜像构建与交付链 (BuildKit P2C/大层亲和 + 待推送双阈值减半背压 + 5节点本地Harbor/Ceph)"]
    end

    EST --> MIG
    MIG --> GW
    GW <--> PD
    GW --> TREE
    GW <-->|"工具调用与环境交互"| SDK
    SDK -->|"创建/续租/关闭"| CP
    SDK <-->|"短期签名直达 NodePort"| RT
    CP --> RT
    RT --> NPU
    RT <--> BRG
    IMG -->|"74.2/68.8 Gbps 推拉与摘要预热"| RT
    TREE --> RWD
    RWD --> TQ
    TQ --> ACT
    ACT --> CKPT
    CKPT -->|"副本独立关准入/清KV/装载新版本"| PD
```

> [!IMPORTANT]
> 阅读本章实测数据时必须严格区分分母、模型规模与控制变量边界（不可跨表将不同基准的百分比或倍数直接连乘，也不可混淆 RL 任务评测集 `Coder Harbor` 与沙箱 OCI 镜像仓库 `Harbor`）：505B 异构分池吞吐增益以**同规模同构 PD + FIFO** 为基线；Score Centering 的 `+10.7%` 峰值奖励观测自 **92B** 特定场景；FlexFetch `+5%` 测自 **Qwen3-30B-A3B-Base** 仅替换权重引擎；沙箱侧「在线近 10 万并发」「模拟集群 20 万活跃控制面记录」与「2 万规划构建槽位」分属三种不同量纲。

**表 1-1：`openPangu-RL-system` 与 `openPangu-sandbox-system` 核心子系统及权威实测指标总览**

| 所属仓库与基线快照 | 核心技术模块 | 实验或生产对照条件 | 上游报告实测结果与量纲边界 |
| :--- | :--- | :--- | :--- |
| `openPangu-RL-system` (`ae04a9914ff7`) | Bulk/Tail 异构 PD + 慢轨迹动态迁移 | 505B，同设备规模对比同构 PD + FIFO；另有 92B @ 910C 先导实验 | 集群生成吞吐：**Coder 混训 +53.1%**、**Skills +49.5%**、**Office +29.5%**；长尾 `Recall@10% >= 70%` 时每步 Rollout 节时 **10%–11.5%**；92B 异步轨迹陈旧度下降 **25.6%** |
| `openPangu-RL-system` (`ae04a9914ff7`) | 强执行一致 + Top-K Score Centering | 92B 异步 RL 对比 DPPO-KL 基线（采样头 `top_k=32`） | DPPO-KL 在第 3 个 epoch 崩溃；Score Centering 稳定运行至第 7 个 epoch，训练奖励峰值相对提高约 **+10.7%** |
| `openPangu-RL-system` (`ae04a9914ff7`) | 自适应轨迹超时 + K-of-M 超采样取消 | 505B CodeQA + WebUI（对比固定 `7,200 s`）；CodeQA `K=16, M=20` | 时限由 `~9,000 s` 逐级自适应升至 `~10,900 s`，平均奖励由 `0.49–0.58` 波动提升至 **`0.52 -> 0.63`**；`16-of-20` 节省 **22.7%** 采样时间 |
| `openPangu-RL-system` (`ae04a9914ff7`) | AsyncFlow 全解耦 + FlexFetch + Flex-Pool | 92B @ 910C `192 die`（及 `->256 die`）；Qwen3-30B `staleness=2`；92B `96 die` 6 步均值 | AsyncFlow 每 die 吞吐：Reasoning **1.8x**、Coder **+31%**（扩容至 256 die 近线性）；FlexFetch 端到端吞吐 **+5%**；Flex-Pool 步均耗时 CodeQA **-27.7%**、HarborQA **-30.4%** |
| `openPangu-sandbox-system` (`95ff7d486f4d`) | 十万级五类异构沙箱与分片控制面 | 多地域生产集群长稳运行；另有 3 套 FakeK8s 模拟集群压测 | 生产长期接近 **10 万并发在线沙箱**、月启动千万级、就绪实例轻量操作毫秒级；模拟集群持续 **20 万活跃记录**（约 `4,000+/min` 创建） |
| `openPangu-sandbox-system` (`95ff7d486f4d`) | NPU 沙箱常驻 + 验证按需绑卡共享超分 | CodeAgent 算子生成业务反馈；另有 Ascend 950DT 8 卡容量核算例 | **在线沙箱驻留超分 `>10x`**，**NPU 利用率提升 `>8x`**（两项独立业务指标）；950DT 8 卡算例承载 **104** 个常驻实例（`13:1` 驻留比） |
| `openPangu-sandbox-system` (`95ff7d486f4d`) | 客户端 `conntrack` 预算 + BuildKit/Harbor | SDK `v1.8.1` `M=262,144` 压测；5 节点 20 OSD 本地 Harbor 500 并发 10 轮推拉 | 1,000 箱 `35–70 s` 间隔 `12.5 h` **80 万轮零失败**（对比 4,000 箱无间隔 `110 s` 满表 **83.5% 失败**）；本地 Harbor 10 轮均值 **Push 74.2 Gbps / Pull 68.8 Gbps** |

**表 1-2：Agentic RL 与异构沙箱核心技术依赖、协同与互斥冲突矩阵**

| 核心技术项 | 前置依赖条件（`requires`） | 协同增效机制（`binds` / `shares`） | 互斥配置或高危误用边界（`excludes` / `negatives`） |
| :--- | :--- | :--- | :--- |
| **Bulk/Tail 异构 PD 分池** | 支持 Multi-PD 的推理后端且可用 `rollout` rank $\ge 2$，`pd_domain_groups` 总 die 等于 rollout world size | 同版本 Prefix Cache（块长 128）、会话级 Prefill 亲和路由 | 单 rank 生成拆分（如双卡最小 `AsyncFlow` 示例）或独立解码器无法开启 Multi-PD；策略更新后未清旧 KV |
| **R6 历史耗时动态迁移** | 已声明带可用额度的 `tail` 路由组及有效 `prompt_key x Harness` 历史表 | Gateway 请求边界优先读取实时 `route_intent`、锁内 `move_billing` 双向回滚 | 仅按输入长度估时；优先救最老单会话而饿死更早训练批次；写意图失败漏回滚信用；续发重复输出已吐 Token |
| **Top-K Score Centering (`tis_sc`)** | 同版本先对齐 `batch-invariant` 与 `HCCL_DETERMINISTIC=STRICT`；`bypass_mode=true` | 轨迹树有效响应 `loss_mask` 与采样头行严格对齐、单次前向稀疏词表求导 | 采样端开启 `top_p < 1` 或重归一 Top-K 抹除残差尾质量；叠加外部 SIS/IS/RS/veto；使用持久化 THD 打包丢失头对齐 |
| **轨迹树去重与会话加权** | Gateway 冻结节点自身生成的 Token ID 并在重试仲裁后唯一提交 | `grpo_rollout_dedup` 同题按 `rollout_id` 一票基线、`single_minibatch_update=true` | 重分词导致前缀漂移；多叶重复训练共享助手前缀；对工具输出算策略损失；按展开行数直接求组基线均值 |
| **K-of-M 超采样与多路奖励** | $M \ge K \ge 2$，达标需 $K$ 个已确认独立终态，额度在真实结算时归还 | 自适应轨迹超时跳过高超时污染步、黑盒流水线异常时确保沙箱 `teardown` | 在 PPO 上开启 $M > K$；与延迟 `multi_reward` 混用；把取消回执当终态；把 Judge 故障 `0` 分当低质量样本训练 |
| **AsyncFlow + FlexFetch + Flex-Pool** | 按就绪列 $\cap$ 未消费完整组 $\cap$ $[v-s, v]$ 计算可消费库存；`ckpt_max_num` 缓存驻留 | 副本关准入 -> 装载 -> 清 KV -> 标版本；回训前先切新流量至固定池并计重 Prefill | 把未凑齐组或已淘汰版本计入可用库存；首次 `Actor Fwd` 惰性建组竞态；未断新流先卸载弹性池推理态 |
| **NPU 沙箱按需绑卡共享超分** | 专用受控可信节点池、ARM64 NPU 镜像、`requests` 与 `limits` 同一昇腾键显式置 `0` | 真实运行端探测就绪后再允许设备验证、超采取消时先回收设备计算再复用卡 | 省略昇腾资源键（默认会被补为 $\ge 1$ 卡独占）；仅改 `required_accelerator_count=0`；与不可信租户或独占任务混部 |
| **沙箱数据面 `conntrack` 与镜像背压** | 按共享跟踪表（主机及出口 NAT）规划 `50%` 新建流预算；本地 Harbor 摘要可拉取校验 | 路由剩余 $\le 20\%$ 按沙箱合并预刷新、`/ws/tcp` 写半关闭排空、待推送归零才恢复构建槽 | 误以为增加同机客户端进程能扩大共享 `conntrack` 表；生产误信模拟网关 `180 s` 过期宽限；把活动推送计入等待阈值 |

**表 1-3：按线上剖析与运行故障症状检索技术组合速查表**

| 观测到的瓶颈或故障症状 | 根因定位方向 | 首选技术组合与参数切入点 | 对应 AutoTango 资产 |
| :--- | :--- | :--- | :--- |
| 聚合解码吞吐看似不低，但每步末尾总被少数多轮工具会话拖住排空 | 同构大并发池让需高频短轮交互的慢轨迹在每轮 Decode 排队；输入长度漏判后续工具轮数 | 划分 `Bulk`（大并发）+ `Tail`（`max-num-seqs=1`）异构池；按 `prompt_key x Harness` 中位数排序并开启较早批次优先的 `R6` 动态迁移 | `ATOM-PANGU-RL-01/02` · `LL-PANGU-RL-001` |
| 异步训练数个 epoch 后 KL/梯度突跳崩溃，或多分叉会话奖励基线失真 | 同权重不同批形状引发浮点漂移；截断 IS 后得分均值非零；分叉叶节点重复投票并重训共享前缀 | 开启 `batch-invariant` + `HCCL_DETERMINISTIC=STRICT`；切换 `tis_sc`（`top_k=32` 未重归一头+尾质量）；启用 `TrajectoryTree` + `grpo_rollout_dedup` + 会话归一权重 | `ATOM-PANGU-RL-03/05` · `LL-PANGU-RL-002` |
| 续发响应超出最大长度、固定时限下长难任务不涨分，或教师/沙箱异常样本混入梯度 | SSE 中断重发未扣已吐 Token；固定死线截断长推理；`skip_reward=0` 与真实低分混淆 | Gateway 续发扣减预算 + `claim` 所有权仲裁；`percentile=95` 自适应时限 + `>5%` 跳过更新；`K-of-M` 终态冻结取消；分离校验流水线 `success` 与 OPD 教师掩码 | `ATOM-PANGU-RL-04/06/10` · `LL-PANGU-RL-003` |
| 队列里看似有很多行但 Trainer 空等，或权重同步时所有推理副本齐步停顿/混用旧 KV | 未按完整提示组和 $[v-s, v]$ 过滤库存；全局 HCCL 同步屏障锁死慢副本；弹性池切换抖动 | `TransferQueue.get_data_usable_set` 严格交集计数；换用 `FlexFetch`（3 版本锁页缓存 + Mooncake 分组拉取）；双阈值滞回 `Flex-Pool` 分进程共卡切换 | `ATOM-PANGU-RL-07/08/09` · `LL-PANGU-RL-004` |
| CodeAgent 大量任务排队等 NPU 卡，但物理卡实际算力利用率极低；或模拟器容器 Running 却执行报错 | 编辑与编译阶段独占整卡；仅看外层 Pod Running 未探测内层 HDC / QEMU Go Agent / MicroVM `envd` | 五类沙箱双层真实终端就绪探测；可信池显式配置昇腾扩展资源键 `requests=0, limits=0` 常驻 CPU 编译，验证前外部协调绑空闲卡、验毕即放 | `ATOM-PANGU-RL-11/12` · `LL-PANGU-RL-005` |
| 大批沙箱并发关闭时事件循环延迟飙升至 `10 s+`，或项目限额 `3` 却放行第 `4` 个实例 | 一次性批量释放超时叠加；各副本异步刷用量滞后且先退配额后清底层运行时 | 滚动窗口 `_release_window`（`256/256/32, 10 s`）；PostgreSQL 项目事务锁活跃预领预算，`target_cleanup_pending` 清零才退配额；热池 `resourceVersion` CAS 认领 | `ATOM-PANGU-RL-13` · `LL-PANGU-RL-006` |
| 控制面零 `5xx`、旧长连接正常，但新建 `/ws/exec` 大面积建连超时；或构建完成却拉不到镜像 | 短连接 `TIME_WAIT` 撑满客户端/NAT 共享 `nf_conntrack` 表；Registry 慢导致已完成构建积压撑爆磁盘 | 按 `50%` `conntrack` 公式节流并打散轮间隔、拒绝过期/旧代次签名路由；BuildKit 待推送达上限即减半构建槽直至归零，经 5 节点本地 Harbor 校验摘要再预热 | `ATOM-PANGU-RL-14/15/16` · `LL-PANGU-RL-007/008` |

---

## 2. 异构 PD 分池与长尾慢轨迹动态调度

### 2.1 Bulk 高吞吐池与 Tail 低时延池异构 PD 架构

#### 解决什么问题

在多轮工具调用场景（如 `Coder` 代码修复、`Skills` 复合工具链与 `Office` 文档自动化）中，单条轨迹往往包含数十轮「模型思考生成 -> 沙箱工具执行 -> 观察回填再生成」的串行往复。若整个 Rollout 集群采用同构的 Prefill/Decode（PD）配比与统一的先进先出（FIFO）大并发解码批上限，就会出现结构性的「吞吐-时延悖论」：为了压榨昇腾超节点在大矩阵乘上的算力效率，常规 Decode 实例需要凑齐较大的并发序列数（例如每 DP 槽 12 条序列、批上限 48 Token）；然而当同一批次末期仅剩少数多轮慢轨迹仍在反复进出工具环境时，它们每一轮发起的短解码请求都必须在大批次池中与新涌入的常规请求同台排队，单轮解码延迟被成倍拉长，进而将几十轮工具交互的尾延迟累加放大为整步 Rollout 的排空长尾。

#### 核心原理

`openPangu-RL-system` 在 Multi-PD 分离架构（`pd_separate.enable = true`）之上引入显式异构域组（`pd_domain_groups`），将推理资源切分为两类（及可选高 Decode 占比池）物理隔离但共享会话路由层的子池：

1. **`Bulk` 高吞吐池**：配置较高的 Prefill 与 Decode 副本配比及较大的 Decode 批并发（高 `max-num-seqs` 与 `max-num-batched-tokens`），默认承接绝大部分常规轨迹（`sample_routing.default_policy = bulk`），负责在批次前中期把集群聚合生成吞吐推至峰值。
2. **`Tail` 低时延快车道池**：配置极小的 Decode 批尺寸（甚至单序列 `max-num-seqs = 1`）与严格受控的会话准入信用额度（`route_capacity`），牺牲该小池自身的批填充率以换取极致的单步 Token 生成低时延，专门服务经历史耗时识别或动态迁移转入的慢轨迹。
3. **跨池布局守恒与亲和传输契约**：Prefill 侧开启会话亲和均衡（`proxy_schedule_algo = header_affinity`、`prefill_route_enable = true`），Prefill 与 Decode 均启用块长为 `128` 的前缀缓存（Prefix Cache），并通过昇腾超节点高速通道 `LLMDataDistConnector`（如 `kv_parallel_size = 2`）传输 KV Cache。`build_pd_layout` 强制校验所有域组的物理 die 总和精确等于 `rollout` world size；`_resolve_route_capacity` 则强制要求每个路由组均配置正整数信用额度、键名与存活代理一一对应，且各池总准入额度满足：

$$
\sum_{g \in \mathcal{G}} \text{route\_capacity}(g) \le \text{execution\_capacity} \times (\text{OMNIRL\_STALENESS} + 1)
$$

以仓库公开可核对的 **505B Coder 512-die 异构配置**（`config_harbor_async_512die_hetero.yaml`）为例，每个 Prefill（P）或 Decode（D）实例副本均占用 `64 die`，必须将**物理资源**、**引擎单步批上限**与**会话准入信用**三本账分开复算：
- **物理 die 守恒**：`Bulk` 池部署 `2` 组 `(2P + 1D)`，占用 $2 \times (2 + 1) \times 64 = \mathbf{384\text{ die}}$；`Tail` 池部署 `1` 组 `(1P + 1D)`，占用 $1 \times (1 + 1) \times 64 = \mathbf{128\text{ die}}$；合计 $384 + 128 = \mathbf{512\text{ die}}$。两池中 P 副本并行度均为 `TP/DP/PP = 64/1/1`（上限 4 序列、`16,384` 批 Token），D 副本并行度均为 `TP/DP/PP = 1/64/1`。
- **Decode 引擎批上限对比**：`Bulk` 池 D 副本设 `max-num-seqs = 12`、`max-num-batched-tokens = 48`（图捕获尺寸 `8, 24, 48`）；`Tail` 池 D 副本压低至 `max-num-seqs = 1`、`max-num-batched-tokens = 4`（图捕获尺寸 `1, 4`），确保快车道内单序列零邻里干扰极速解码。
- **准入额度与超采预算对齐**：该配置设训练批量 `64`、每题保留响应数 $K = 8$（目标保留 $64 \times 8 = 512$ 条）、超采样发起预算 $M = 10$（单轮总预算 $64 \times 10 = 640$ 条）；与此同时，`route_capacity` 设为 `bulk: 576`、`tail: 64`，两者之和 $576 + 64 = \mathbf{640}$ 恰好与一轮超采预算对齐（实际并发发放仍受 `dapo_window` 与各池实时空位共同门控）。

**表 2-1：505B 同设备规模下异构 PD + 慢轨迹调度相对同构 PD + FIFO 的集群生成吞吐增幅与 512-die 域组参数**

| 评测维度 / 域组名称 | 物理拓扑与 die 数 | P 并行 (`TP/DP/PP`) | D 并行 (`TP/DP/PP`) | D `max-num-seqs / batched-tokens` | 图捕获尺寸 | `route_capacity` | 505B 实测吞吐收益（同规模对比） |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | :--- |
| **`bulk` 高吞吐池** | `2 x (2P + 1D) x 64 = 384 die` | `64 / 1 / 1` | `1 / 64 / 1` | `12 / 48` | `8, 24, 48` | `576` | **Coder 混训 +53.1%** |
| **`tail` 低时延池** | `1 x (1P + 1D) x 64 = 128 die` | `64 / 1 / 1` | `1 / 64 / 1` | `1 / 4` | `1, 4` | `64` | **Skills +49.5%** · **Office +29.5%** |

此外，在 92B @ 910C 的先导实验中，部分长尾工具场景下**异构 96 die 甚至比同构 192 die 更早完成首批采样**（该先导对比改变设备规模，与表 2-1 的 505B 同规模同分母实验分开引用）。

```mermaid
flowchart LR
    REQ["多轮会话请求流 (默认 default_policy=bulk)"] --> PXY["域组代理与会话亲和路由 (header_affinity + Prefix Cache 块长128)"]
    PXY -->|"常规大流准入 (route_capacity=576)"| BP["Bulk Prefill (4x64 die, TP64)"]
    BP -->|"LLMDataDistConnector (kv_parallel=2)"| BD["Bulk Decode (2x64 die, DP64, seqs=12/tokens=48, 捕获8/24/48)"]
    PXY -->|"慢轨迹准入或迁移 (route_capacity=64)"| TP["Tail Prefill (1x64 die, TP64)"]
    TP -->|"LLMDataDistConnector (kv_parallel=2)"| TD["Tail Decode (1x64 die, DP64, seqs=1/tokens=4, 捕获1/4)"]
```

#### 适用场景与边界条件

- **适用条件**：包含多轮沙箱工具交互、轨迹轮数方差显著的 Agentic RL 负载，且 `rollout` 角色具备至少 `2` 个可独立编排的推理实例组与支持 Multi-PD 的后端（如 `omni_infer` / 支持 PD 分离的 `vllm_ascend` 适配层）。
- **失效与禁止边界**：
  1. 若给 `Bulk` 与 `Tail` 配置相同的 Decode 批大小，或对 `Tail` 池超发 `route_capacity`，快车道将退化为拥塞队列，失去低时延加速效果；
  2. 声明内部 `prefill_slots` 时必须覆盖全部域组，且禁止将 `route_capacity` 键指向未启动代理（`_start_group_proxies`）的路由类；
  3. 每次策略权重更新（Refit）完成后，必须清空旧版本 KV / Prefix Cache，严禁跨策略版本复用旧前缀缓存；
  4. 在单 rank 生成或固定独立解码器的小规模测试拓扑（如本地基准 `R01`、`R05` 或双卡拆分后仅剩 1 个 rollout rank 的配置）上，禁止强开 `multi_pd`。

#### 在框架与平台中的使用方式

在 `openPangu-RL-system` 训练 YAML 中开启 `pd_separate.enable: true`，通过 `pd_domain_groups` 显式定义 `bulk` 与 `tail` 的 P/D 副本数、并行度与批捕获尺寸，并在数据流池配置中声明对应的 `route_capacity`。在 AutoTango 知识库中，该架构对应系统原子 `ATOM-PANGU-RL-01-BULK-TAIL-HETEROGENEOUS-PD-POOLS`（在 `RLFSIR` 上投影为 `rollout.multi_pd = True` 与 `rollout.prefix_cache = True`）、关联经验教训 `LL-PANGU-RL-001` 及护栏 `guard_pangu_rl_tail_credit_and_turn_boundary`。

> **官方参考文档与源码**：[openPangu 基于昇腾 A3 超节点的 Agentic RL 实践（表 3-1 与图 3-1）](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/agentic-rl-ascend-supernode-practice.md#L82) · [505B Coder 512-die 异构配置示例](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/tests/system_tests/e2e/pangu_505b/coder_harbor_bf16/config_harbor_async_512die_hetero.yaml#L487) · [pd_domain_groups.py (`build_pd_layout`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/verl_adapt/pd_separate/pd_domain_groups.py#L276)

### 2.2 历史耗时预测、LPT 准入与 R6 慢轨迹动态迁移

#### 解决什么问题

有了 `Tail` 快车道之后，紧接着面临「准入排谁」与「中途救谁」两道难题：
1. **静态输入长度无法预测多轮工具长尾**：一条仅有百余字描述的 Bug 修复提示词，可能在沙箱中触发 40 轮编译调试；而一段长达数万 Token 的文档摘要提示词，可能单轮解码即告结束。仅按初始 Prompt 长度做最长处理时间优先（LPT），长尾召回率接近随机猜测。
2. **盲目提拔单条最老会话会饿死更早批次**：在异步多步重叠（Overlapping Steps）采样下，若仅按单条轨迹已运行时间挑选迁移对象，较新批次的大耗时任务可能抢占有限的 `Tail` 信用，导致更早训练批次仅剩的一两条收尾慢轨迹（如开篇的 `R6`）迟迟无法结清，既阻塞旧批提交又抬高异步轨迹的策略陈旧度。
3. **跨池切流存在额度泄漏与重放风险**：如果只修改会话路由标签而不原子划转池间信用，或者写会话意图失败时未反向退回信用，`Tail` 池将发生超卖或额度永久死锁。

#### 核心原理

`openPangu-RL-system` 通过「细粒度历史中位数估时 + 批次优先动态迁移 + 三步原子记账回滚」构建慢轨迹闭环调度：

1. **`prompt_key x Harness` 历史耗时估计与召回率收益拐点**
   离线与准入阶段通过 `scripts/mine_infer_stats.py`（`mine_stats`）与 `infer_stats_table.py`（`prompt_key`、`load_infer_stats`）以「数据来源/Pipeline + 实例 ID（`payload.id` / `payload.task_id`）+ 已选执行框架（`selected_harness`）」为复合键，分别维护端到端耗时 `elapsed_s`（含沙箱工具等待）与纯解码耗时 `decode_time_s`。准入排序取历史中位数，运行期迁移取最近有记录 Step 内的中位数：
   - **冷启动三级兜底**：历史充足但局部缺项时，报告采用输入长度、关键词、Harness、信息量比、工具标签与同流程统计驱动的 CPU 轻量预测模型补分；全新领域冷启动采用限制输出长度的小模型 LLM Judge 估时；代码底座 `lpt_within_route` 在仅当队首属于最大配额类时重排该类已准入候选，缺表或平分时确定性回退至 FIFO（另有默认关闭的 `OfflineTailSchedulingConfig`，要求样本数 $\ge 4$，按均值:标准差:P95 权重 `1:1:0` 打分）。
   - **`Recall@10%` 定量门槛**：上游图 3-3 实测与回放表明，批内前 10% 慢轨迹的召回率（`Recall@10%`）存在显著非线性门槛——随机猜测（`10%`）节时率为 `0%`；低于 `40%` 几乎无收益；召回率 `50.9%` 时每步 Rollout 仅节时 `2.5%`；唯有当 **`Recall@10% >= 70%`** 时，每步 Rollout 节时率才跃升至 **10%–11.5%**（按实测历史均值完美排序上限为 **11.5%**）。

2. **较早批次优先的 `R6` 慢轨迹选优准则（`LocalDataflow._maybe_migrate`）**
   当 `Tail` 池出现空闲信用时触发候选扫描（普通样本释放触发时还须满足负载不对称门控 $\text{active}_{\text{bulk}} > 2 \times \text{active}_{\text{tail}}$，准入补空位阶段则免检该比值）。对仍驻留在 `Bulk` 池的活跃轨迹，严格按以下字典序优先级挑选迁移目标：

   $$
   \text{Priority}(r) = \Big(\text{epoch}(r)\ \uparrow,\quad \text{source\_batch\_idx}(r)\ \uparrow,\quad \widehat{C}_{\text{hist}}(r)\ \downarrow\Big)
   $$

   同时，若 `Tail` 池内仍存留更早批次的任务，后续批次可借用的共享槽位受 `later_step_shared_slots`（如 512-die 配置设为 `64`）约束。用两组具体反例即可核验该序关系：
   - **跨批次反例**：旧批（Batch 10）剩余候选预计耗时 `30 s`，新批（Batch 11）候选预计耗时 `90 s` -> **必须先救旧批 `30 s` 任务**，优先排空旧批以推进训练步（92B 先导实验中，较早批次优先使异步轨迹策略陈旧度下降 **25.6%**）；
   - **同批次反例**：同一批次（Batch 10）内同时存在预计耗时 `30 s` 与 `90 s` 的两条活跃轨迹 -> **必须先救 `90 s` 任务**，压平批内木桶最长板。

3. **三处状态原子变更、反向回滚与跨轮次切流边界**
   选定慢轨迹 `R6` 后，调度器按严格顺序修改三处状态：
   - **第一步**：写入样本级路由覆盖（Sample Route Override）；
   - **第二步**：在互斥锁内调用 `move_billing` 将 1 个计费信用从 `bulk` 划转至 `tail`（若转账失败，立即清除第一步的路由覆盖）；
   - **第三步**：向统一存储写入会话实时路由意图（Session Route Intent；若写存储失败，立即执行**反向转账**退回 `tail -> bulk` 信用并清除路由覆盖，回滚本身若异常则独立记录致命审计日志）。
   在执行边界上，`R6` 默认无需中断当前正在进行的生成或工具调用——当工具返回并由 `HarnessGateway._resolve_session_route` 发起**下一轮 LLM 请求**时，网关优先命中实时路由意图将后续轮次导向 `Tail` 池；若启用了主动轮次中止（`_poke_round_abort`），`agent_rollout_worker.py` 在续发时会清除旧端点与旧池绑定、严格保留已收到的 Token 前缀避免重复输出，并在轨迹最终结束调用 `complete_sample` 时，将信用精确归还给当前实际计费池（`tail`）。

```mermaid
sequenceDiagram
    participant DF as LocalDataflow调度器
    participant BL as 池间计费锁 move_billing
    participant ST as 统一意图存储 SessionStore
    participant GW as HarnessGateway网关
    participant WK as AgentRolloutWorker执行器

    DF->>DF: 检查Tail有空位且普通释放满足 active_bulk大于2倍active_tail
    DF->>DF: 按 epoch升序 源批序号升序 历史代价降序 选中慢轨迹R6
    DF->>BL: 设路由覆盖后请求划转 1 个信用 bulk转至tail
    BL-->>DF: 锁内转账成功
    DF->>ST: 写入R6实时路由意图 target_route=tail
    alt 写意图存储失败
        ST-->>DF: 返回写入异常
        DF->>BL: 执行反向转账 tail退回bulk 并清除路由覆盖
    else 写意图成功
        ST-->>DF: 确认实时意图生效
        WK->>GW: R6完成当前工具调用并发起下一轮LLM请求
        GW->>ST: _resolve_session_route 优先读取实时意图命中tail
        GW->>WK: 路由至Tail低时延池极速完成后续轮次并在结算时归还tail额度
    end
```

#### 适用场景与边界条件

- **适用条件**：同一数据集或评测套件跨 Epoch/Step 持续采样（使 `OMNIRL_INFER_STATS_FILE` 具备高覆盖率），或具备轻量预测器使批内长尾 `Recall@10%` 稳定高于 `50%`（理想区间 $\ge 70\%$）的多步重叠异步 Agentic RL。
- **失效与禁止边界**：
  1. 若所有样本的 `prompt_key` 因字段缺失退化为常量，或忽略 `selected_harness` 将快慢执行框架的历史耗时混在同一键下，`lpt_within_route` 会静默退化为无区分度排序乃至纯 FIFO；
  2. 严禁在 `Tail` 池无空闲信用时强行覆盖路由，否则会破坏 `Tail` 池 `max-num-seqs=1` 的无排队低时延保证；
  3. 采用 `_poke_round_abort` 中途切池续发时，必须核验已输出 Token 不重放且单轨迹总计费信用恒等于 `1`。

#### 在框架与平台中的使用方式

先运行 `python scripts/mine_infer_stats.py` 从历史轨迹日志聚合耗时统计表，通过环境变量 `OMNIRL_INFER_STATS_FILE` 注入训练作业，并在 YAML 中配置 `dynamic_migration` 与 `later_step_shared_slots: 64`。在 AutoTango 中，该技术对应系统原子 `ATOM-PANGU-RL-02-HISTORICAL-COST-LPT-R6-DYNAMIC-MIGRATION`（在 `RLFSIR` 上设置 `rollout.lpt = True` 与 `rollout.multi_pd = True`，通过 `requires` 依赖 `ATOM-PANGU-RL-01`）、经验教训 `LL-PANGU-RL-001` 及护栏 `guard_pangu_rl_tail_credit_and_turn_boundary`。

> **官方参考文档与源码**：[慢轨迹迁移与长尾召回曲线（图 3-2 至 3-4）](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/agentic-rl-ascend-supernode-practice.md#L100) · [infer_stats_table.py (`load_infer_stats`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/timely_agent/common/infer_stats_table.py#L132) · [local_dataflow.py (`move_billing` & `_maybe_migrate`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/timely_agent/timely_data_flow/local_dataflow.py#L182)

---

## 3. 异步多轮 Agentic Gateway、轨迹树与训推精度稳定机制

### 3.1 异步多轮 Agentic Gateway 两级调度与 SSE 断点续发

#### 解决什么问题

真实生产中的各类外部黑盒 Agent 框架（如 Claude Code 风格工具链、OpenAI Chat / Responses SDK 封装的软件工程与网页交互代理）各自讲不同的 HTTP 流式协议，且在数千并发会话同时进行多轮流式生成时面临三大工程痛点：
1. **单进程事件循环 SSE 解析饥饿**：若在单一 Python 主网关事件循环中同时解包数千路逐 Token 返回的 Server-Sent Events（SSE）字节流，JSON 反序列化与事件渲染会迅速卡死协程调度，造成客户端虚假超时；
2. **盲目最少负载调度打碎前缀缓存亲和**：若每次重试或续发都按瞬时全局最少连接随机漂移到新网关或新 Prefill 节点，既有会话积累的 Prefix Cache 将全部失效；
3. **流式中断重试导致预算超发与幽灵写覆盖**：当后端因迁移、抢占或瞬时网络抖动中断半截生成时，若直接重发原请求而不扣减已吐出的 Token 数，拼接后的响应将突破最大长度限制；而客户端超时触发的并发重试若缺乏所有权仲裁，迟到的旧尝试还会覆盖轨迹树上的最新合法叶节点。

#### 核心原理

`omni_rl/gateway/` 采用**四层解耦协议栈**配合**外层会话哈希 + 内层 Ray Actor 最少在途池**的两级调度架构：

1. **四层协议与状态归一栈**
   - **HTTP 接入层与协议适配层**：`omni_rl/gateway/protocol/` 下分别实现独立的 `anthropic.py`、`openai_chat.py` 与 `openai_responses.py` 适配器，流式与非流式共用同一推理内核；
   - **推理状态层与后端传输层**：后端返回的原始分块统一封装为 `RawTokenChunk`（携带 Token ID、逐位置 `logprob` 及可选采样 Top-K 提案头），请求规范化为 `InferenceRequest`，向外统一渲染为 `GenerationEvent`。

2. **两级路由与进程内 SSE 并发槽（`inference_router.py` & `backends.py`）**
   - **外层稳定哈希路由（`_pick_gateway`）**：对按实例标识排序后的存活网关列表，按请求会话身份做确定性稳定散列，保证同一 Agent 会话的多轮请求持续命中同一网关实例；
   - **内层 Ray Worker 池（`VllmHttpBackendPool` / `VllmStreamWorker`）**：每个网关实例内部维护一组 Ray Actor 并发槽（默认配置 `1` 个网关实例、`backend_pool_workers = 8`、`max_concurrent_requests = 4096`；512-die 大规模示例开启 `4` 个网关实例）。网关每次挑选**当前在途请求数最少（Least-Inflight）**的 `VllmStreamWorker`，将繁重的 HTTP 长连接维持与 SSE 逐块解析下沉到各 Worker 独立进程内并行执行。需注意 HTTP `max_concurrent_requests`、Ray Actor 槽位数与 2.1 节的 PD `route_capacity` 是三层彼此独立的并发护栏。

3. **扣减预算的断点续发与重试所有权仲裁**
   - **保亲和扣预算续发**：当流式生成中途被中止且尚未耗尽最大尝试次数（默认 `vllm_abort_max_retries = 3`，**含首次尝试在内共最多 3 次**）时，Worker 将「原始 Prompt Token + 已成功接收并冻结的生成 Token」拼接为续发输入，同时把本次允许的最大生成预算严格扣减已吐出长度：

     $$
     B_{\text{rem}} = B_{\text{max}} - N_{\text{emitted}}
     $$

     只要仍在同一后端池内重试，调度器优先保留原有的 Prefill 端点亲和，直至请求彻底结束才释放端点认领与在途计数。
   - **重复指纹所有权仲裁（`duplicate_tracker.py`）**：`claim` 机制将「相同请求指纹重试时的最新合法所有权归属」与「按训练步清零的可观测重复统计指标」解耦——即便关闭重复请求统计开关，所有权仲裁依然常驻生效，确保旧的滞后重试无法篡改已被新尝试认领的轨迹分支。在落盘入树前，`_traj_tree_finalize` 进一步强制校验生成 Token ID 序列与 `logprob` 序列严格等长，并对齐被截断的工具调用与实际送达 Agent 的消息内容。

```mermaid
flowchart LR
    AG["多协议 Agent 客户端 (Anthropic / OpenAI Chat / OpenAI Responses)"] --> RT["外层路由 _pick_gateway (按会话身份对存活网关稳定散列)"]
    RT --> GW["网关实例 (512-die配置4实例, max_concurrent_requests=4096)"]
    GW --> ARB["duplicate_tracker.claim (重试指纹最新所有权仲裁)"]
    ARB --> POOL["内层 VllmHttpBackendPool (挑选最少在途 Ray VllmStreamWorker 进程内解析SSE)"]
    POOL -->|"正常流式回传 RawTokenChunk"| FIN["_traj_tree_finalize (校验ID与logprob等长及截断工具调用一致)"]
    POOL -->|"中途中断且尝试次数<=3 (含首试)"| RES["拼接已收Token + 扣减剩余预算 B_rem = B_max - N_emitted + 保P亲和续发"]
    RES --> POOL
```

#### 适用场景与边界条件

- **适用条件**：接入原生第三方 Agent 框架（无需侵入修改其 OpenAI / Anthropic SDK 调用代码）、存在长时流式生成或结合 `R6` 跨池抢占续发的异步多轮训练。
- **失效与禁止边界**：
  1. 组件默认配置 `gateway.yaml` 中总开关默认关闭，启用树训练与多协议黑盒代理时必须显式开启网关与轨迹树开关；
  2. 续发时严禁沿用初始全额 `max_tokens`，也严禁在异常退出分支中遗漏 Prefill 端点认领释放（否则会导致端点负载计数永久泄漏）；
  3. 当同时启用 3.3 节的 `tis_sc` 算法时，网关启动器（`launcher.py`）会强制接管采样参数为无截断自由分布（`top_p = 1.0`、`top_k = -1`、`keep_sampling_mask.enable = false`），业务侧不可在请求体中私自覆写截断采样器。

#### 在框架与平台中的使用方式

在训练配置中启用 `gateway` 与 `trajectory_tree`（如 512-die 示例设置 4 个网关实例、每实例 `backend_pool_workers: 8`、`vllm_abort_max_retries: 3`），并将黑盒 Agent 的 `BASE_URL` 指向网关路由地址。在 AutoTango 中，该模块对应系统原子 `ATOM-PANGU-RL-04-ASYNC-MULTI-TURN-GATEWAY-SSE-RESUME`（在 `RLFSIR` 上开启 `train.multi_turn_mask = True` 与 `rollout.prefix_cache = True`）、经验教训 `LL-PANGU-RL-003` 及护栏 `guard_pangu_rl_terminal_reward_and_timeout_budget`。

> **官方参考文档与源码**：[异步多轮网关架构（R 第 2 节 L38–43）](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/agentic-rl-ascend-supernode-practice.md#L38) · [backends.py (`VllmStreamWorker` & `VllmHttpBackendPool`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/gateway/backends.py#L207) · [duplicate_tracker.py (`claim`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/gateway/duplicate_tracker.py#L214)

### 3.2 冻结增量轨迹树、跨叶去重与会话级加权损失

#### 解决什么问题

多轮 Agent 在执行过程中并非总是产生一条单调增长的线性 Token 链：当发生消息重试、工具回传变动、长上下文历史摘要压缩（History Rewrite）或派生子代理（Sub-agent）时，单次 Rollout 会自然裂变为一棵具有共享祖先节点的**分叉轨迹树**。若沿用传统后处理文本拼接再重新分词（Re-tokenization）的线性范式，会同时触发四重训练失真：
1. **重分词前缀漂移**：把历史助手文本与新工具输出拼成字符串再过一次 Tokenizer，边界处的 BPE 合并可能改变原有 Token ID，导致采样时记录的 `logprob` 与训练前向位置的 Token 完全错位；
2. **存储与共享前缀梯度重复放大**：若每条叶节点根叶链各自保存完整副本并对整条链上的助手回复求导，越靠近根部的早期共享助手回复会被每个分叉叶节点重复计算一次策略梯度；
3. **分叉数量绑架 GRPO 组基线**：若同题某次 Rollout 派生出 5 条叶节点链而另一次 Rollout 只有 1 条链，按展开后的张量行数直接求平均会把该题的组奖励基线严重拉向多分支会话；
4. **单会话长分叉主导 Mini-batch 损失权重**：分叉越多的会话在批次中占据越多行，按行平均损失会隐式赋予多分支会话数倍于普通单链会话的梯度步长。

#### 核心原理

`omni_rl/rl/trajectory_manager/trajectory_tree.py` 与训练控制器联合实施 **TITO（Token-In-Token-Out）冻结增量存储 + 跨叶首次认领掩码 + 会话级一票基线与有效 Token 份额加权**：

1. **$O(N)$ 冻结增量节点与跨叶首次认领掩码**
   - `TrajectoryTree` 中的每个 `MessageNode` **仅存储该节点自身新增的冻结 Token 增量**（树态存储复杂度为严格的 $O(N)$，不随分支复用倍增；需区分真实记录树的网关池与仅做线性拼接的普通池 `traj_route.py`）。
   - `system`、`user`、`tool` 消息及助手角色格式头部仅提供注意力上下文，其 `loss_mask` 恒为 `0`。
   - 会话结束按根到叶展开成训练序列行时，**每个有效的助手生成节点仅被首次遍历认领它的那条根叶链标记为 `loss_mask = 1`**；后续兄弟分支链在回放同一共享祖先节点作为上下文时，强制将其置为 **`loss_mask = 0`**。采样端回传的 Top-K 提案头行也严格只跟随 `loss_mask = 1` 的受训 Token（即便某条展开行因全系重放或纯上下文而呈全零掩码，仍可携带终态奖励参与组统计）。

2. **按 `rollout_id` 一票计数的组基线（`grpo_rollout_dedup`）**
   在树训练模式下，`derive_tree_adv_estimator` 自动将组优势估计器切换为 `compute_grpo_rollout_dedup_advantage`（`adv_algos.py`）：先按题目（Prompt）分组，**组内严格按唯一 `rollout_id` 计一票**求取组均值与标准差基线，彻底消除单个多分支 Rollout 因展开行数多而获得多重投票权的偏差。

3. **按会话归一的分段损失权重与 $B/R$ 缩放（`_build_tree_loss_weights`）**
   在 `seq-mean-token-mean` 聚合模式与 `trainer.single_minibatch_update = true` 约束下，设填充后整个批次共有 $B$ 行张量、归属于 $R$ 个有效会话（Session）。对于会话 $s$ 展开的各个分段行 $i \in \mathcal{I}(s)$（设第 $i$ 行去重后的有效受训 Token 数为 $n_i = \sum_t \text{loss\_mask}_{i,t}$），先在**同一会话内部**按有效 Token 份额分配基础权重，再统一乘上 $B / R$ 补偿行均值分母：

   $$
   w_i = \frac{n_i}{\sum_{j \in \mathcal{I}(s)} n_j}, \qquad \widetilde{w}_i = w_i \cdot \frac{B}{R} \quad (\text{Padding 行 }\widetilde{w}_{\text{pad}} = 0)
   $$

   由此，训练器对 $B$ 行取行均值的最终加权损失满足：

   $$
   \mathcal{L} = \frac{1}{B} \sum_{i=1}^{B} \widetilde{w}_i \ell_i = \frac{1}{R} \sum_{s=1}^{R} \sum_{i \in \mathcal{I}(s)} \frac{n_i}{\sum_{j \in \mathcal{I}(s)} n_j} \ell_i
   $$

   每个有效会话对整步梯度的总权重贡献恒等于 $1 / R$，与该会话内部裂变出多少条分支及批次末尾补了多少行 Padding 完全无关。

**表 3-1：分叉轨迹树去重掩码、组基线一票计数与 $B/R$ 会话加权数值演算算例**

| 批次张量行 | 所属会话 (`rollout_id`) | 会话奖励 | 去重后有效受训 Token 数 $n_i$ | 会话内份额 $w_i$ | 缩放后行权重 $\widetilde{w}_i = w_i \cdot (B/R)$ | 按行取均值（$\div B = 4$）后的实际会话总贡献 |
| :--- | :--- | :---: | ---: | :---: | :---: | :--- |
| 第 1 行（主干+叶 1） | 会话甲（`rollout_A`） | `1.0` | `6`（含共享祖先首次认领） | $6 / (6+2) = \mathbf{0.75}$ | $0.75 \times (4/2) = \mathbf{1.50}$ | $(1.50 + 0.50) / 4 = \mathbf{0.50}$（甲合计占一半） |
| 第 2 行（共享前缀置0+叶 2） | 会话甲（`rollout_A`） | `1.0` | `2`（共享祖先 `loss_mask=0`） | $2 / (6+2) = \mathbf{0.25}$ | $0.25 \times (4/2) = \mathbf{0.50}$ | 同上（无重训祖先、无多投票偏差） |
| 第 3 行（单链无分叉） | 会话乙（`rollout_B`） | `0.0` | `5` | $5 / 5 = \mathbf{1.00}$ | $1.00 \times (4/2) = \mathbf{2.00}$ | $2.00 / 4 = \mathbf{0.50}$（乙合计占一半） |
| 第 4 行（批次补齐行） | `padding` | — | `0` | `0.00` | `0.00` | `0.00`（同题 `grpo_rollout_dedup` 基线为 $\frac{1+0}{2} = \mathbf{1/2}$，直接平均前 3 行则会误算为 $2/3$） |

```mermaid
flowchart TD
    ROOT["共享助手回复 A1 (冻结4个Token)"] --> T1["工具回传分支1 (loss_mask=0)"]
    ROOT --> T2["历史重写或子代理分支2 (loss_mask=0)"]
    T1 --> A2["叶1新增助手回复 A2 (冻结2个Token)"]
    T2 --> A3["叶2新增助手回复 A3 (冻结2个Token)"]

    A2 --> R1["展开行1 (会话甲): A1首次认领 mask=1 + A2 mask=1 -> 有效Token n1=6, w1=0.75"]
    A3 --> R2["展开行2 (会话甲): A1重放上下文 mask=0 + A3 mask=1 -> 有效Token n2=2, w2=0.25"]
    R1 --> DEDUP["grpo_rollout_dedup (同题按 rollout_id 一票计基线 1/2) + 乘 B/R 单Mini-batch归一更新"]
    R2 --> DEDUP
```

#### 适用场景与边界条件

- **适用条件**：任何包含上下文压缩改写、工具调用重试分支或主子 Agent 协同的多轮 GRPO / GSPO 训练。
- **失效与禁止边界**：
  1. 多场景树训练构造上述会话归一权重时**必须开启 `trainer.single_minibatch_update = true`**——若拆成多个 Micro-batch / Mini-batch 局部独立归一，跨分片的同一会话分母 $\sum n_j$ 与有效会话数 $R$ 将被割裂；
  2. 严禁把未开启树记录的线性拼接池输出直接当作已去重轨迹树喂给 `grpo_rollout_dedup`；
  3. 逐 Token 级蒸馏优势（如 `opd_vanilla`）与显式 Step 级标注路径走独立分支，不套用组级标量一票基线。

#### 在框架与平台中的使用方式

在网关与 Rollout 配置中开启 `trajectory_tree` 记录，并在训练器配置中设定 `trainer.single_minibatch_update: true`（控制器将自动通过 `derive_tree_adv_estimator` 绑定 `grpo_rollout_dedup`）。在 AutoTango 中，该机制映射为系统原子 `ATOM-PANGU-RL-05-TRAJECTORY-TREE-ROLLOUT-DEDUP-SESSION-LOSS`（设置 `train.multi_turn_mask = True`）、经验教训 `LL-PANGU-RL-002` 及护栏 `guard_pangu_rl_unique_response_and_score_alignment`。

> **官方参考文档与源码**：[trajectory_tree.py (`append_turn` & `get_trajectory`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/trajectory_manager/trajectory_tree.py#L409) · [adv_algos.py (`compute_grpo_rollout_dedup_advantage`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/verl_adapt/adv_algos.py#L185) · [timely_data_flow_trainer.py (`_build_tree_loss_weights`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/timely_agent/controller/timely_data_flow_trainer.py#L4437)

### 3.3 训推执行强一致性与 Top-K 残差尾质量 Score Centering

#### 解决什么问题

在超节点异步强化学习中，采样端的行为分布 $q$ 与训练端的目标策略分布 $p$ 之间同时叠加了两类性质截然不同的偏差：
1. **同版本数值执行漂移（Execution Drift）**：即便加载完全相同的模型权重版本、输入完全相同的上下文 Token，只要推理侧（连续批处理变长形状）与训练侧（Packed/BSHD 固定形状）在矩阵乘 Tiling、FlashAttention 归约顺序、RMSNorm 融合路径或 HCCL 集合通信归约树上存在非确定性差异，重算出的逐 Token $\log p(a_t|s_t)$ 就会偏离 $\log q(a_t|s_t)$。在长达数十万 Token 的多轮轨迹上，微小对数差经重要性比率 $\exp(\log p - \log q)$ 指数放大后会伪装成剧烈的「策略滞后」，误导梯度裁剪。
2. **截断重要性采样的非零得分均值偏差（Algorithmic Bias）**：在真正的跨版本异步采样（$p \neq q$）下，工程上通常采用截断重要性采样（Truncated IS, $\min(c, p/q)$）抑制极端权重方差。然而，单侧截断破坏了策略梯度得分函数在行为分布下的零均值性质：

   $$
   \mathbb{E}_{a \sim q}\!\left[\min\!\left(c, \frac{p(a)}{q(a)}\right) \nabla_\theta \log p(a)\right] = \sum_{a \in \mathcal{V}} \min\big(p(a), c\,q(a)\big) \nabla_\theta \log p(a) \neq \mathbf{0}
   $$

   这一非零期望漂移在多步异步迭代中持续累积，在 92B 某实测场景下导致常规 `DPPO-KL` 基线在第 3 个 epoch 直接发生训练崩溃。

#### 核心原理

`openPangu-RL-system` 遵循「**先对齐同版本物理执行一致性，再用单次前向稀疏词表 Top-K + 残差尾质量做零均值 Score Centering**」的双层治理法则：

1. **训推执行强一致性（Batch-Invariant + 严格确定性集合通信）**
   在验算任何离策略修正算法之前，系统先固定策略版本与输入序列、改变批内邻居与批形状核对逐 Token `log-prob` 零偏差：
   - `initialize_megatron.py`（`_inject_precision_consistency_flags`）对训练侧矩阵乘（MatMul）、注意力（Attention）及特定 RMSNorm 路径强制启用 **Batch-Invariant（批形状无关）** 计算内核并对齐 Tiling；
   - 推理引擎 `omni_infer_engine.py`（`_build_engine_runtime_envs`）与训练端同步注入环境变量 `HCCL_DETERMINISTIC = STRICT`，并通过 `sync_precision_consistency_to_pd_config` 贯通 Prefill 与 Decode 实例配置。

2. **Top-K 头部与残差尾质量耦合的 Score Centering（`tis_token_loss` / `tis_sc`）**
   若要在十余万词表 $\mathcal{V}$ 上精确减去上述截断期望偏移，朴素做法需要保存整个词表的采样概率 $q(\cdot)$，通信与显存开销不可接受；而如果只对采样端返回的 Top-$K$ 概率做局部重归一化，又会彻底丢弃长尾词表概率质量。`omni_rl/utils/score_centering.py` 用**去重未重归一的 Top-$K$ 提案头 $H$（默认 $K = 32$）加上显式残差尾质量**精确闭合全词表概率守恒：
   - **尾部概率质量与尾缩放因子 $\alpha$**：采样端对每个生成位置回传去重后的头部词表索引集合 $H$（$1 \le |H| \le K$）、对应的**未重归一原始概率** $\{q_i\}_{i \in H}$ 以及实际采样动作 $a$ 的独立对数概率 $\log q(a)$。训练端在**同一次 Actor 前向**中利用 `sparse_vocab_log_probs`（在 TP 词表分片下通过全局最大值、分片归属掩码与全局归一化分母直接提取 $\{ \log p_i \}_{i \in H}$，**零额外模型前向开销**）求得当前头部概率 $p_i$，并以极小正数 $\varepsilon$ 兜底计算两侧残差尾质量：

     $$
     q_{\text{tail}} = \max\!\left(\varepsilon,\ 1 - \sum_{i \in H} q_i\right), \qquad p_{\text{tail}} = \max\!\left(\varepsilon,\ 1 - \sum_{i \in H} p_i\right), \qquad \alpha = \min\!\left(1,\ \frac{c \cdot q_{\text{tail}}}{p_{\text{tail}}}\right)
     $$

   - **停止梯度的逐项中心化校正系数**：将尾部统一近似为按比例 $\alpha$ 截断后，利用全词表恒等式 $\sum_{j \notin H} \alpha p_j \nabla \log p_j = -\sum_{i \in H} \alpha p_i \nabla \log p_i$，原本需要遍历全词表 $|\mathcal{V}|$ 的零均值中心化补偿项被严格折叠回仅含 $|H| \le 32$ 项的头部求和！对每个头部索引 $i \in H$，构造停止梯度（`stop_grad`）的校正系数：

     $$
     \beta_i = \operatorname{sg}\!\Big(\min(p_i,\ c \cdot q_i) - \alpha\, p_i\Big)
     $$

     将其乘以当前可微的 $\log p_i$ 对 $i \in H$ 求和后，按优势 $A_t$ 并入截断 IS（上限 $c = \text{clip\_ratio\_c}$）的逐 Token 策略损失：

     $$
     \mathcal{L}_t^{\text{TIS-SC}} = -A_t \left[ \operatorname{sg}\!\left(\min\!\left(c, \frac{p(a_t)}{q(a_t)}\right)\right) \log p(a_t) - \sum_{i \in H_t} \beta_{t,i} \log p_i \right]
     $$

   - **同策略不动点与数值自检**：当 $p = q$ 且 $c \ge 1$ 时，$p_{\text{tail}} = q_{\text{tail}} \implies \alpha = 1$，且对所有 $i \in H$ 有 $\min(p_i, c q_i) = p_i$，从而 $\beta_i \equiv 0$，**校正项精确归零**。运行时要求每个有效位置头部总质量 $\sum_{i \in H} q_i \le 1.0001$，并持续监控 `tis/capped_fraction`、`sc/tail_floor_fraction` 与 `sc/correction_abs_mean`。在报告的 92B 对比实验中，`DPPO-KL` 在第 3 个 epoch 崩溃，而开启 Score Centering 后稳定训练至第 7 个 epoch，**训练奖励峰值相对提高约 +10.7%**。

```mermaid
flowchart LR
    DET["第1步 · 执行强一致性对齐 (batch-invariant MatMul/Attn/RMSNorm + 对齐Tiling + HCCL_DETERMINISTIC=STRICT)"] --> SMP["自由分布采样回传 (top_p=1.0, top_k=-1 -> 去重未重归一Top-32头 q_i + 独立采样 log q(a))"]
    SMP --> FWD["同一次 Megatron Actor 前向 (sparse_vocab_log_probs 跨TP词表分片提取头 log p_i, 零额外前向)"]
    FWD --> TAIL["计算残差尾质量 p_tail, q_tail 与尾截断比 alpha = min(1, c * q_tail / p_tail)"]
    TAIL --> CORR["构造停止梯度系数 beta_i = min(p_i, c * q_i) - alpha * p_i 并入 TIS 逐Token损失 (92B峰值奖励 +10.7%)"]
```

#### 适用场景与边界条件

- **适用条件**：`staleness >= 1` 的异步或半异步多轮策略梯度训练（尤其是长轨迹下微小的得分均值偏移经数千 Token 累加易引发策略熵坍缩或 KL 爆炸的场景）。
- **失效与禁止边界**：
  1. **采样端严禁开启分布截断**：启用 `tis_sc` 时，采样器必须输出真实完整的模型原始分布（网关强制校验 `top_p = 1.0`、`top_k = -1`、`keep_sampling_mask.enable = false`）；注意采样截断参数 `top_k = -1` 与回传提案头宽度 `algorithm.sc.top_k = 32` 是两个完全不同的概念；
  2. **严禁叠床架屋混开其他离策略修正**：`read_proposal_topk_config` 与 `core_algos.py` 要求 `algorithm.rollout_correction.loss_type = tis_sc`、`bypass_mode = true` 且关闭 SIS，严禁再叠加外部 IS、Rejection Sampling（RS）或 Veto；
  3. **张量打包格式约束**：Megatron Actor 允许常规 `BSHD` 路径或支持精确恢复形状的 PanGu 去 Padding 适配，**明确拒绝持久化 `THD` 打包格式**（以免破坏受训有效 Token 与 Top-K 头部行的逐一对齐）；同时注意 2.1 节引用的 505B 512-die 示例 YAML 实际选用的是 `dppo_kl`，不可将该 YAML 误标为 `tis_sc` 的复现脚本。

#### 在框架与平台中的使用方式

在算法配置中设定 `algorithm.rollout_correction.loss_type: tis_sc`、`algorithm.sc.top_k: 32`、`bypass_mode: true`，并开启训练与推理引擎的精度一致性开关（`HCCL_DETERMINISTIC=STRICT`）。在 AutoTango 中，该技术对应系统原子 `ATOM-PANGU-RL-03-STRONG-CONSISTENCY-TOPK-SCORE-CENTERING`（在 `RLFSIR` 上编辑 `train.npu_deterministic = True`、`train.rollout_is_corr = True`、`train.multi_turn_mask = True`，并关联算子层 FP32 累加精度原子 `KIR-GENE-AP02_BF16_FP16_CANCELLATION_FP32_ACCUM`）、经验教训 `LL-PANGU-RL-002` 及护栏 `guard_pangu_rl_unique_response_and_score_alignment`。

> **官方参考文档与源码**：[训推一致性与 Score Centering（R 第 1 节 L11–24）](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/agentic-rl-ascend-supernode-practice.md#L11) · [score_centering.py (`sparse_vocab_log_probs` & `tis_token_loss`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/utils/score_centering.py#L85) · [initialize_megatron.py (`_inject_precision_consistency_flags`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/patches/verl/workers/initialize_megatron.py#L90)

---

## 4. 自适应超时、多路径奖励管道与超节点异步权重流

### 4.1 三层自适应超时预算与 K-of-M 超采样提前取消

#### 解决什么问题

随着 Agentic RL 训练推进，策略模型学会越来越深入地编写测试、阅读代码库和自我纠错，合法求解轨迹的平均轮数与执行时长随之自然增长。若给沙箱会话套死一个固定墙钟时限（例如固定两小时 `7,200 s`），会产生严重的**固定死线截断偏置（Fixed-Deadline Truncation Bias）**：那些正在进行深度验证的高潜力复杂轨迹被成批粗暴腰斩判零分，模型被迫退化回「只做浅层短平快尝试」的局部次优解（在 505B `CodeQA + WebUI` 实验中，固定 `7,200 s` 时限下平均奖励长期卡在 `0.49–0.58` 剧烈震荡）。反之，若无上限放开时限，单组内的个别死循环沙箱任务又会拖住同题整组 `K` 个样本的收敛结算。

#### 核心原理

`openPangu-RL-system` 从**整批统计反馈**、**单轨迹有效计时**与**同题组内 K-of-M 超采抢答**三个粒度协同治理时间预算：

1. **整批自适应超时与污染步跳过更新（`_update_adaptive_trajectory_timeout`）**
   以 `coder_black_box_wrapper.yaml` 默认契约为例，设目标分位数 $P = 95$（对应允许超时率上限 $1 - P/100 = 0.05$）、步进增幅 $\delta = 0.1$、时限上下界 $[T_{\min}, T_{\max}] = [1800\text{ s},\ 14400\text{ s}]$、跳过更新阈值 $\tau_{\text{skip}} = 0.05$。每个批次仅统计实际启用时限的有效样本超时率 $r_{\text{to}}$：
   - **严格大于触发步进扩容**：当且仅当 $r_{\text{to}} > 1 - P/100$ 时，将下一批全局时限更新为：

     $$
     T_{\text{next}} = \min\!\Big(T_{\max},\ \big\lceil T_{\text{curr}} \times (1 + \delta) \big\rceil\Big)
     $$

   - **独立门控跳过本步梯度更新**：当 $r_{\text{to}} > \tau_{\text{skip}}$ 时，判定当前批次因高比例超时截断导致组奖励分布失真，直接**跳过本次参数更新**以免把截断噪声写进权重。
   - **边界数值验算**：设当前预算 $T_{\text{curr}} = 9,000\text{ s}$，100 个有效样本中若超时 **5 个**（$r_{\text{to}} = 0.05$，未严格大于 `0.05`），则**不扩容且正常更新参数**；若超时 **6 个**（$r_{\text{to}} = 0.06 > 0.05$），则预算立即跃迁至 $\lceil 9000 \times 1.1 \rceil = \mathbf{9,900\text{ s}}$ 且**跳过本步参数更新**。在 505B `CodeQA + WebUI` 实测中，自适应时限从约 `9,000 s` 逐级爬升至约 `10,900 s`，平均奖励平稳攀升至 **`0.52 -> 0.63`**。

2. **单轨迹推理暂停免计时的主动预算（`enable_active_timeout`）**
   在 `omni_rl_pipelines` 中显式开启 `enable_active_timeout` 并给定正的 `episode_timeout` 后，计时器从进入 Agent Loop 起算，但在**推理侧因权重同步或调度暂停期间自动冻结预算扣减**，同时将细粒度 `step_timeouts` 下发给单步沙箱命令（声明 `rollout_step` 时允许由全局 episode 时限动态覆盖）。

3. **同题 K-of-M 超采样与终态冻结取消（`OversamplingPolicy` & `freeze_group`）**
   对每道题目并发发起 $M$ 条轨迹（$M \ge K \ge 2$），仅需保留前 $K$ 个有效终态结果（开启奖励异值检查时可等待组内出现不同奖励值以防 GRPO 零方差，或在 $M$ 个全同值终态中按确定性种子抽选 $K$ 个）：
   - 一旦 `freeze_group` 确认收齐 **$K$ 个互异的合法已确认终态**，立即向同组仍在沙箱或网关中运行的剩余 $M - K$ 条多余在途轨迹发出**主动停止/取消指令**；
   - **取消回执与额度结算严格分离**：发出取消或收到取消确认（Cancel Ack）**绝不能提前释放池间在途信用额度**，也绝不能把被取消的半成品计入训练组，必须等底层 Worker 与沙箱真正退出并调用 `complete_sample` 结算时才归还 1 个信用。在 `CodeQA` 上采用 $K = 16, M = 20$ 配置实测节省 **22.7% 采样时间**。

```mermaid
stateDiagram-v2
    state "同题并发发起 M 条轨迹 (如 M=20, 占用 M 个在途额度)" as S_LAUNCH
    state "收集已确认合法终态 (可选检查奖励异值防零方差)" as S_WAIT
    state "freeze_group 冻结前 K 个终态 (如 K=16, 节省22.7%采样时间)" as S_FREEZE
    state "向剩余 M-K 条在途任务发取消指令 (Cancel Ack 不提前释放额度)" as S_CANCEL
    state "complete_sample 真实退出结算归还额度并统计批超时率 r_to" as S_SETTLE
    state "正常执行 Actor 参数更新 (r_to <= 0.05, 时限保持不变)" as S_TRAIN
    state "时限乘 1.1 向上取整封顶 14400s 并跳过本次更新 (r_to > 0.05)" as S_SKIP

    [*] --> S_LAUNCH
    S_LAUNCH --> S_WAIT
    S_WAIT --> S_FREEZE : 收齐 K 个独立终态
    S_FREEZE --> S_CANCEL
    S_CANCEL --> S_SETTLE
    S_SETTLE --> S_TRAIN : 100样本中超时不超过5个
    S_SETTLE --> S_SKIP : 100样本中超时达6个及以上时由9000s升至9900s
```

#### 适用场景与边界条件

- **适用条件**：基于组内相对优势（GRPO / GSPO / DAPO）且单题多次采样耗时呈重尾分布的代码、网页与多工具沙箱训练。
- **失效与禁止边界**：
  1. `_resolve_sampling` 强制校验：标准 PPO 算法要求严格同分布无偏采样（**必须满足 $M = K$**，禁止开启 K-of-M 截断先到优先选择，否则会向短耗时轨迹引入系统性选择偏置）；
  2. **超采样或 DAPO 窗口过滤严禁与延迟 `multi_reward`（如训练前统一批算教师蒸馏）混用**，分布式 `dist_dataflow.py` 路径亦有独立校验约束。

#### 在框架与平台中的使用方式

在 Agent 包装器 YAML 中配置 `adaptive_trajectory_timeout`（`percentile: 95`、`ratio_increment: 0.1`、`min_timeout: 1800`、`max_timeout: 14400`、`skip_update_threshold: 0.05`），并在数据流配置中设定 `oversampling`（如 `n: 8` 配合预算 `10`，或 `16` 配合 `20`）。在 AutoTango 中，该机制映射为系统原子 `ATOM-PANGU-RL-06-ADAPTIVE-TIMEOUT-OVERSAMPLING-CANCEL`（编辑 `train.multi_turn_mask = True` 与 `train.sandbox_fusion = True`）、经验教训 `LL-PANGU-RL-003` 及护栏 `guard_pangu_rl_terminal_reward_and_timeout_budget`。

> **官方参考文档与源码**：[自适应超时与超采样收益（表 2-1 L54–63）](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/agentic-rl-ascend-supernode-practice.md#L54) · [timely_data_flow_trainer.py (`_update_adaptive_trajectory_timeout`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/timely_agent/controller/timely_data_flow_trainer.py#L2151) · [pool.py (`freeze_group`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/timely_agent/data_pool/pool.py#L669)

### 4.2 三路异构奖励契约与多教师池在线策略蒸馏（OPD）

#### 解决什么问题

多领域混训的盘古大模型需要在同一个训练步内同时消化三类形态迥异的监督信号：数学与结构化指令走**本地规则或外部 Rubric Judge 标量分**；真实软件工程与终端任务走**远端沙箱黑盒流水线（编译+单测+交付物评判）标量分**；而复杂通用推理与工具泛化能力则需要由**不同参数规模的领域教师模型（如 92B 专才教师与 505B 全能教师）提供逐 Token 在线策略蒸馏（On-Policy Distillation, OPD）张量信号**。如果缺乏严格的路由契约，极易发生三类严重事故：一条样本命中多个非空奖励标签引发重复计分、沙箱基础设施故障抛出的默认 `0` 分被当作「模型答错了」写进负优势梯度、或者把教师模型经 DP 补齐后的逐 Token `log-prob` 张量按错误行序写回甚至直接与任务成败标量相加。

#### 核心原理

`openPangu-RL-system` 为三路奖励通道设计了彼此隔离的数据契约，并在损失层统一收敛至 `opd_rl_mixed_gspo`：

1. **路径一：Timely 标签路由规则与外部 Judge（`reward_computer.py` & `aggregation.py`）**
   数据集样本通过 `meta.tags` 经 `tag_to_reward` 映射至 `chain`、`rubric`、`math` 等评分器。`_build_reward_task` 先滤除所有值为 `None` 的标签项，**若剩余非空评分项超过 1 个则立即报错阻断，若为 0 个则不创建本地评分任务**；多子项聚合由 `WeightedSumRewardAggregator` 按首个满足条件的聚合器加权（缺省权重项默认填 `1`，空集返回 `0`）。

2. **路径二：黑盒沙箱评测流水线（`PipelineRunner` & `TaskPipeline`）**
   `third_party/omni_rl_pipelines/` 下的 `TaskPipeline` 按「准备任务包 -> 驱动 Agent 交互 -> 收集沙箱交付物 -> 提交 Judge -> 提取分数」五步标准生命周期运行（支持按 `sample_id` 固定、按 `repeat_idx` 确定性抽样或轮转选择成员环境，跨仓调用链路为 `SandboxRuntime -> SandboxManager -> ExecutionClient`）。
   - **清理链与故障零分隔离**：`BasePipeline` 严格区分普通步骤失败（继续执行 `teardown` 与 `terminate` 回收沙箱）、主动取消（尝试关闭资源后再向上抛出取消异常）与预处理期未入链异常；当设置了 `skip_reward` 或环境故障导致返回分数强制为 `0` 时，训练侧**必须联合核查返回体中的 `success`、`steps` 与错误码**，严禁把基础设施失活的异常样本直接当作合法零分样本送入优势计算。

3. **路径三：异构教师池 OPD 与 RL 混合训练（`_compute_multi_reward` & `policy_algos.py`）**
   - **异构教师独立资源池**：不同尺寸的教师模型拥有各自独立的 Megatron 并行拓扑。以公开配置 `omni_rl/config/multi_reward/505b/mix_teachers/multi_reward.yaml` 为例：**92B 教师池**占用 $6 \times 16 = \mathbf{96\text{ die}}$（`TP/PP/CP = 4/3/8`，`DP = 1`），**505B 教师池**占用 $32 \times 16 = \mathbf{512\text{ die}}$（`TP/PP/CP = 4/8/16`，`DP = 1`），开启 `background_load = true` 可将权重加载等待推迟至首次前向。`validate_heterogeneous_pools` 强制校验同进程内模型结构一致且每池总 die 数整除 `TP x PP x CP x DP`。
   - **按 `teacher_map` 分桶与去补齐散射写回**：`_compute_multi_reward` 按每行样本绑定的 `teacher_map` 分组发往对应教师池（显式 `train_mode` 优先；标记为 `rl_teacher` 或无教师的行归为纯 RL 行并跳过教师前向；OPD 行则跳过规则标量奖励），算完后**严格剥离 DP 补齐（Unpadding）、核验序列响应形状，并按原始行下标精确散射写回逐 Token 教师对数概率 $\log \pi_{\text{teacher}}(a_t|s_t)$**。
   - **OPD 与混合策略损失族**：`policy_algos.py` 分别支持 `vanilla OPD`（逐 Token 优势取 $\log \pi_{\text{teacher}}(a_t|s_t) - \operatorname{sg}(\log \pi_\theta(a_t|s_t))$）、`DeltaOPD`（引入参考教师基准差值）以及 `ExOPD`（按系数 $\lambda$ 插值混合教师与参考模型 `log-prob`）；在 `compute_policy_loss_opd_rl_mixed_gspo` 中，RL 行消费组归一化标量优势，OPD 行消费有效响应掩码对齐的教师逐 Token 分布引导信号，**两者按样本模式分流求损，绝不直接做张量-标量混加**。

```mermaid
flowchart TD
    BATCH["混合训练批次样本 (携带 meta.tags / pipeline_group / teacher_map)"] --> MODE["模式判定 (显式 train_mode 优先, rl_teacher或无教师走RL, 其余走OPD)"]
    MODE -->|"RL · 本地规则/Judge"| R1["_build_reward_task (校验至多1个非None标签 -> WeightedSum 聚合标量分)"]
    MODE -->|"RL · 沙箱黑盒评测"| R2["PipelineRunner -> SandboxRuntime (五步评测 + teardown保底 + 校验success防故障0分污染)"]
    MODE -->|"OPD · 异构教师池蒸馏"| R3["_compute_multi_reward 按 teacher_map 分桶 (如 92B池96 die TP4/PP3/CP8 + 505B池512 die TP4/PP8/CP16)"]
    R3 --> UNPAD["剥离 DP Padding + 校验响应掩码形状 + 按原始行下标写回逐Token教师 log-prob"]
    R1 --> LOSS["compute_policy_loss_opd_rl_mixed_gspo (RL行算组标量优势, OPD行算逐Token蒸馏引导)"]
    R2 --> LOSS
    UNPAD --> LOSS
```

#### 适用场景与边界条件

- **适用条件**：代码、工具、数学与通用推理多能力联合后训练，或利用多个垂域专才模型向单一旗舰基座（如 505B）做同批次混合 RL + 在线策略蒸馏。
- **失效与禁止边界**：
  1. 启用混合训练时，`validate_mixed_rl_config` 要求 `algorithm.opd_mixed`、`multi_reward.enable`、已注册的 `rl_teacher` 占位符以及损失类型 `opd_rl_mixed_gspo` 四项严格对齐；
  2. 跨不同架构家族的教师池必须人工预先核对 Tokenizer 词表与特殊控制符完全同构；注意 `multi_reward.yaml` 中的 `prune_opd_topk` 控制的是蒸馏 Top-K 裁剪（示例设为 `0` 关闭），切勿与 3.3 节 Score Centering 的采样提案头 `algorithm.sc.top_k` 混淆；
  3. 注意仓库中 `omni_rl/rl/timely_agent/sandbox/` 目录仅为轻量本地子进程工具隔离，不能看见该同名目录就误判远端十万级沙箱或 NPU 按需绑卡已经启用（远端沙箱走 `SandboxRuntime -> SandboxManager -> ExecutionClient`）。

#### 在框架与平台中的使用方式

在训练配置中加载异构教师池定义（如 `omni_rl/config/multi_reward/505b/mix_teachers/multi_reward.yaml`），为数据集中各子任务正确标注 `meta.tags` 或 `teacher_map`，并设置损失函数为 `opd_rl_mixed_gspo`。在 AutoTango 中，该模块对应系统原子 `ATOM-PANGU-RL-10-MULTI-REWARD-PIPELINE-OPD-TEACHER-POOLS`（编辑 `train.sandbox_fusion = True` 与 `train.multi_turn_mask = True`）、经验教训 `LL-PANGU-RL-003` 及护栏 `guard_pangu_rl_terminal_reward_and_timeout_budget`。

> **官方参考文档与源码**：[505B 异构混合教师池配置](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/config/multi_reward/505b/mix_teachers/multi_reward.yaml#L1) · [timely_data_flow_trainer.py (`_compute_multi_reward`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/timely_agent/controller/timely_data_flow_trainer.py#L4713) · [policy_algos.py (`compute_policy_loss_opd_rl_mixed_gspo`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/verl_adapt/policy_algos.py#L625)

### 4.3 AsyncFlow 全解耦角色流水线与 FlexFetch 多版本权重同步

#### 解决什么问题

在超节点百卡至五百卡规模下，传统「训练与推理全员共卡同步屏障」架构面临双重扩展性瓶颈：
1. **共卡同步空泡与虚假队列库存饥饿**：多轮 Agent 轨迹耗时跨度极大，共卡模式必须等最慢一条轨迹跑完并切回训练态才能启动反向传播；而一旦拆成异步分离流水线，若简单按队列里的总行数统计库存，大量「尚缺参考模型 `log-prob` 列」「落在允许策略陈旧度窗口之外」或「同题尚未凑齐整组 $n$ 个有效响应」的半成品行会制造虚假充裕假象，导致 `Actor Train` 被唤醒后无合法整组可吃。
2. **全局 HCCL 权重广播锁死全部推理副本**：每次 `Actor Train` 完成一步参数更新，若采用传统全局 HCCL 同步广播（`HCCLCheckpointEngine`），Trainer 必须停下等待**所有** Rollout 副本与 `Actor Forward` 同时排空或暂停当前请求、集体建组收完数千兆字节权重后才能进入下一训练步——哪怕只有一个多轮慢副本尚未到达安全点，整个超节点的训练与推理都会被一道全局栅栏齐步卡死。

#### 核心原理

`omni_rl/rl/async_flow/` 将强化学习数据流与权重流彻底解耦为**五角色异步流水线（`AsyncFlow`）**与**主存多版本拉取式权重引擎（`FlexFetch`）**：

1. **按需裁剪的五角色拓扑与两级容量反压**
   系统将计算划分为 `Rollout`（采样生成）、`Actor Forward`（当前策略重算前向，`bypass` 模式且采样回传旧 `log-prob` 时可省去）、`Reference Forward`（仅开启 KL 正则时启用）、`Reward / Advantage`（运行于 CPU）与 `Actor Train`（梯度更新，启用 GAE 或显式价值网络时另配 `Critic`）。
   - **反压席位公式**：`FlowControlQueue` 将全局在途样本席位上限严格封顶在（设最大允许陈旧度为 $s = \text{staleness}$，默认 `0`）：

     $$
     C_{\text{seat}} = (s + 1) \times \text{train\_batch\_size} \times \text{rollout.n}
     $$

     `Async Timely` 控制器的在途执行配额则独立按 $(s + 1) \times \text{execution\_capacity}$ 核算（K-of-M 超采下执行配额与最终入队席位分开记账），且 `Actor Train` 在优化步边界更新策略版本号 $v$ 后会**延迟到新权重快照正式提交给权重管理器后**才释放上一轮席位。
   - **真正可消费样本集交集公式（`TransferQueue.get_data_usable_set`）**：分片存储 `TransferQueueShard` 按列异步就绪，消费者查询可用样本时必须依次取四重严格交集：

     $$
     \mathcal{U}(c, v) = \operatorname{CompleteGroups}\!\left( \left(\bigcap_{k \in \mathcal{K}_c} \mathcal{I}_{\text{ready}}(k)\right) \setminus \mathcal{I}_{\text{consumed}}(c)\ \cap\ \Big\{ i \,\Big|\, v_i \in [v - s,\ v] \Big\} \right)
     $$

     **数值验算示例**：设当前训练策略版本 $v = 12$、陈旧度容限 $s = 2$、每题组大小 $n = 4$，则仅版本属于闭区间 $[10, 12]$（即版本 `10, 11, 12`）的样本合法，版本 `9`（过期淘汰）与版本 `13`（异常超前）均被剔除；若某道题的 4 条响应中已有 3 条全部列就绪但第 4 条仍在沙箱运行，组模式下该题对 `Actor Train` 的**可消费样本数仍严格为 `0`**（DAPO 动态过滤则按该题实际有效 $n$ 判定整组，绝不把预留空索引充作就绪样本）。

2. **全局双缓冲 HCCL 与 FlexFetch 多版本锁页缓存对比**
   `CheckpointEngineConfig` 默认将单桶尺寸 `update_weights_bucket_megabytes` 设为 `2048 MiB`：
   - **全局 HCCL 路径（`HCCLCheckpointEngine`）**：主发送方按桶打包参数（单个张量不得超过桶大小，双设备缓冲约占 $2 \times 2048\text{ MiB} = \mathbf{4\text{ GiB}}$ 显存），元数据走 ZeroMQ，张量走全局 HCCL 广播，所有接收副本同步停机对齐。
   - **FlexFetch 异步分组拉取路径（`FlexFetchCheckpointEngine`）**：训练完成一步后，各训练 Rank 按桶序号分散将新版本权重 D2H 写入**对齐并注册的锁页主存多版本环形缓存（Host Cache，该基线提交固定 `ckpt_max_num = 3`，版本 0 一次性分配注册，后续按 FIFO 轮转复用槽位）**，写完主存后 **`Actor Train` 立即无阻塞推进下一训练步**！各推理副本组（Replica Group）与 `Actor Forward` 组各自在到达安全间隙时独立触发本地更新：由接收组 `Rank 0` 通过 **`Mooncake TransferEngine`** 按所需具体版本号从各训练 Rank 的锁页主存拉取参数桶，再在**副本组内部执行局部 HCCL 广播**。
   - **七步严格副本切换顺序**：单副本更新严格遵循 `关闭新请求准入 (pause_generation) -> 建立/确认通信组 -> 拉取驻留完整版本并装载 -> finalize -> 清空旧 KV Cache -> 标记本地新版本号 -> 恢复准入`。为防止首次前向与惰性通信组初始化产生死锁竞态，**首次 `Actor Forward` 初始化强制串行等待完成**，后续步骤在 `on_process_begin` 前按组内待更新版本自检加载；同时注意缓存槽位数 `ckpt_max_num = 3` 与陈旧度 $s$ 是独立参数——若慢副本请求的版本已被环形缓存淘汰或传输失败，必须阻断版本发布并保持暂停态。

**表 4-1：AsyncFlow 与 FlexFetch 超节点对照实验及 A3（每节点 16 die）生产部署并行参数矩阵**

| 对照实验 / 部署示例 | 设备规模与角色切分 | 全局批量与序列上限（输入 / 响应） | Actor 并行 (`TP/PP/EP/CP`) 与 Hyper FSDP2 (`普通/专家`) | 上游报告实测收益或工程口径 |
| :--- | :--- | :--- | :--- | :--- |
| **92B Reasoning（共卡 vs AsyncFlow）** | 910C `192 die`（`Rollout/Train/Fwd/Ref = 96/64/16/16`） | 同规模对照 | — | 每 die 吞吐达共卡基线的 **1.8 倍** |
| **92B Coder（共卡 vs AsyncFlow 及扩容）** | 910C `192 die` -> 扩容至 `256 die`（新增 64 die 给推理） | `GBS 32 -> 64`，`12k + 192k` | — | 192 die 每 die 吞吐 **+31%**；扩至 256 die 每 die 吞吐保持 **~1.0x**（总吞吐近线性增长） |
| **Qwen3-30B-A3B（HCCL vs FlexFetch）** | `128 die`（`Rollout/Ref/Fwd/Trainer = 80/8/8/32`, `s=2`） | `DAPO-math-17k` 仅换权重引擎 | — | 端到端 `perf/throughput` 提升约 **+5%** |
| **A3 部署指南 · 92B General 强一致性** | A3 `96 die`（6 节点） | `48 x 8`，`65,536 / 16,384` | `4 / 1 / 4 / 8` · FSDP2 `8 / 2` | 官方 `deploy.md` GSPO 强一致基准拓扑 |
| **A3 部署指南 · 505B Coder Harbor BF16** | A3 `512 die`（32 节点） | `64 x 8`，`32,768 / 186,368` | `4 / 1 / 16 / 32` · FSDP2 `128 / 8` | 超长响应（`186k` Token）大规模代码智能体拓扑 |
| **A3 部署指南 · 505B Skills Tool / OPD** | A3 `512 die`（OPD 为 `256 + 256`） | Skills `32 x 16` (`245k/16k`) · OPD `512 x 1` (`131k/71k`) | Skills `4/1/16/32` (`128/8`) · OPD `4/1/16/16` (`64/4`) | 超长工具上下文（`245k` Token）与双池在线蒸馏拓扑 |

```mermaid
sequenceDiagram
    participant TR as ActorTrain训练组
    participant HC as 锁页主存缓存 HostCache_3槽
    participant R1 as Rollout副本组1
    participant R2 as Rollout副本组2与ActorFwd
    participant TQ as TransferQueue分片队列

    TR->>HC: 版本v参数按2048MiB分桶 D2H写入环形锁页主存槽
    TR->>TR: 无需等推理副本 立即推进第v+1步反向更新
    R1->>R1: pause_generation 关闭新准入并排空当前步
    R1->>HC: 组Rank0经 Mooncake TransferEngine 拉取驻留版本v
    R1->>R1: 组内HCCL广播后执行 finalize 清空旧KV 标版本v 恢复服务
    R1->>TQ: 写入带版本戳样本列
    R2->>HC: 各自到达安全间隙后独立拉取版本v并清KV装载
    TQ->>TR: get_data_usable_set 求就绪列与版本闭区间v-s至v及完整组交集供消费
```

#### 适用场景与边界条件

- **适用条件**：百卡至千卡超节点上的长序列、多轮次、各副本排空节奏高度异步的 GRPO / GSPO / DAPO 训练。
- **失效与禁止边界**：
  1. `async_flow` 前端契约明确拒绝 Timely AsyncFlow 的 R3 回放模式，单轮前端亦不支持 SIS 与显式 Critic；角色各自的 `experience_count` 必须整除单步总样本数，且 Advantage 角色单次拉取量须为每题响应数 `rollout.n` 的整数倍；
  2. `AgentLoop` 对跨版本拼接块按最旧样本打版本戳，而 Timely 接收侧记录的是接收时刻的同步版本快照——若算法要求严格的逐 Token 零滞后同策略证明，必须显式设 `staleness = 0` 并核查各副本本地装载完成日志；
  3. 持久化的故障恢复 Checkpoint 与在线权重分发 `CheckpointEngine` 是两条独立通道，不可混为一谈。

#### 在框架与平台中的使用方式

在 `async_flow` 配置中按算法分配各角色 die 数、设置 `staleness`（如 `1` 或 `2`），并将 `actor_rollout_ref.rollout.checkpoint_engine.backend` 设为 `flexfetch`（`update_weights_bucket_megabytes: 2048`）。在 AutoTango 中，上述机制分别对应系统原子 `ATOM-PANGU-RL-07-ASYNCFLOW-TQ-STALENESS-ROLE-PLACEMENT` 与 `ATOM-PANGU-RL-08-FLEXFETCH-MULTIVERSION-CHECKPOINT-ENGINE`（在 `RLFSIR` 上将角色拆分至独立 Rank 并设置 `refit.transport = "hccl"`、`refit.bucket_count = 2`）、经验教训 `LL-PANGU-RL-004` 及护栏 `guard_pangu_rl_versioned_refit_and_pool_ownership`。

> **官方参考文档与源码**：[AsyncFlow 与 FlexFetch 架构及实验（表 4-1 与图 4-1、4-2）](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/agentic-rl-ascend-supernode-practice.md#L152) · [tq_mgr.py (`get_data_usable_set`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/async_flow/utils/transfer_queue/tq_mgr.py#L1505) · [flexfetch_checkpoint_engine.py (`FlexFetchCheckpointEngine`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/async_flow/utils/checkpoint_engine/flexfetch_checkpoint_engine.py#L59) · [A3 部署并行参数表 (`deploy.md`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/deploy.md#L17)

### 4.4 Flex-Pool 库存驱动的训推分进程共卡弹性切换

#### 解决什么问题

在完全静态划分的 `AsyncFlow` 独立资源池中，训练池与推理池的物理卡比例在启动时即被焊死。然而多轮 Agentic RL 的生产速率随训练阶段剧烈波动：当大批复杂样本集中陷入慢速沙箱编译或由于超时过滤/DAPO 筛除导致有效完结组骤降时，`TransferQueue` 中的可消费样本迅速见底，占总卡数过半的 `Actor Train` 集群只能干等空转；反之，当大批短轨迹瞬间涌入队列时，固定推理池又成为吞吐瓶颈。

#### 核心原理

`Flex-Pool` 将集群划分为**常驻固定推理池（Permanent Rollout Pool）**与**训推分进程共卡的可变弹性池（Elastic Shared-NPU Pool）**，以 `TransferQueue.get_data_usable_set` 算出的**真实可消费整组样本库存 $I_{\text{usable}}$** 相对于全局批量（GBS）的双阈值滞回区间 $(r_1 \cdot \text{GBS},\ r_2 \cdot \text{GBS})$（$r_1 < r_2$，留出滞回死区防高频乒乓抖动）驱动角色切换：

1. **低库存借卡转推理（Train -> Rollout，在权重版本更新边界触发判定）**
   当同步完最新权重后检测到可消费库存低于下水位 $I_{\text{usable}} < r_1 \cdot \text{GBS}$ 时，弹性池按严格四步切换助推采样：
   - **释放训练态显存**：调用 `offload_megatron_optimizer_states`（`optimizer_state.py`）将庞大的优化器状态卸载至主存（保留主权重分片以加速后续回训）；
   - **唤醒推理进程**：调用分进程共卡控制器的 `wake_up`（`colocated.py`）恢复弹性池上的推理引擎进程内存空间；
   - **装载并核验最新策略版本**：在对外暴露端口前，先通过 `CheckpointEngine` 完成当前最新策略权重的装载与版本号校验；
   - **挂载双池路由**：调用 `add_replicas` 更新代理绑定（逻辑 Worker 编号保持原位不变，将弹性 Worker 切入活跃代理池），开放固定池 + 弹性池双池并行采样。

2. **高库存收卡回训练（Rollout -> Train，按 1 s 周期扫描库存触发）**
   当扫描发现可消费库存积累达到回训上水位 $I_{\text{usable}} \ge r_2 \cdot \text{GBS}$ 时，必须先断新流再清在途，严禁直接杀进程丢弃半截轨迹：
   - **切流至常驻池**：先调用 `remove_replicas` 把所有后续新到达的 LLM 请求全部引向**常驻固定推理池**；
   - **排空或中止迁移在途请求**：中断弹性池上尚未结束的在途生成请求，将其安全转交常驻固定池续跑（此时常驻池需承担该部分会话的**重新 Prefill 预填充开销**，工程核算必须将该重算 Token 计入切换成本）；
   - **休眠推理态并恢复训练**：弹性池推理进程调用 `sleep` 彻底释放 KV Cache 与推理工作区显存，随后训练进程迁回优化器状态，全量卡投入反向传播更新。
   在报告的 **92B @ 96 die** 对照实验（初始训练 / 推理 = `64 / 32 die`，`staleness = 1`）中，对比静态固定分池，`Flex-Pool` 使 6 个训练步的平均耗时在 **CodeQA 下降 27.7%**，在 **HarborQA 下降 30.4%**。

```mermaid
stateDiagram-v2
    state "训练态 · 弹性池参与 Actor Train (每版本更新后检查可消费库存 I_usable)" as S_TR
    state "转推理过渡 · offload优化器状态 -> wake_up唤醒推理进程 -> 装载核验最新权重" as S_TO_RO
    state "助推采样态 · add_replicas 开放固定池+弹性池双池路由 (每 1s 扫描 I_usable)" as S_RO
    state "回训排空过渡 · remove_replicas 新流全切固定池 -> 中止迁移在途并重新Prefill -> sleep释显存" as S_TO_TR

    [*] --> S_TR
    S_TR --> S_TO_RO : 可消费库存低于下水位 r1 乘 GBS
    S_TO_RO --> S_RO : 权重版本就绪后开放双池路由
    S_RO --> S_TO_TR : 可消费库存达到回训上水位 r2 乘 GBS
    S_TO_TR --> S_TR : 迁回优化器状态恢复全卡训练
```

#### 适用场景与边界条件

- **适用条件**：推理耗时长短波动剧烈、存在常驻固定推理池承接切换期间连续多轮请求的中大规模超节点 Agentic RL 训练。
- **失效与禁止边界**：
  1. **严禁单阈值无回差切换或用未过滤的原始队列行数触发切换**：若 $r_1 \approx r_2$，每次优化器状态 H2D/D2H 搬运与固定池重做 Prefill 的开销会彻底吞噬弹性收益；
  2. **代码仓提交核对边界**：在基线快照 `ae04a9914ff7` 中，`CheckpointEngineBase` 的 `add_replicas` / `remove_replicas`、共卡 `colocated.py` 的 `wake_up` / `sleep` 以及 `optimizer_state.py` 的 `offload_megatron_optimizer_states`（仅卸载优化器状态、保留主权重分片）均已就位可核对，但尚未开源包含完整 $(r_1, r_2)$ 自动库存闭环控制器的 `InferenceWorkerRouter` 一键脚本——工程集成时切勿以为单独调用 `add_replicas` 就已自动完成了进程唤醒、权重装载与流量切分。

#### 在框架与平台中的使用方式

基于 `colocated.py` 分进程共卡部署弹性 Worker 组，结合 `offload_megatron_optimizer_states` 与 `TransferQueue.get_data_usable_set` 编排库存监控与路由重绑定。在 AutoTango 中，该技术对应系统原子 `ATOM-PANGU-RL-09-FLEX-POOL-INVENTORY-ELASTIC-SWITCH`（在 `RLFSIR` 上开启 `memory.optimizer_offload = True`，通过 `requires` 同时依赖 `ATOM-PANGU-RL-07` 与 `ATOM-PANGU-RL-08`）、经验教训 `LL-PANGU-RL-004` 及护栏 `guard_pangu_rl_versioned_refit_and_pool_ownership`。

> **官方参考文档与源码**：[Flex-Pool 弹性资源池时间线与绑定（图 4-3、4-4 及 L193–213）](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/agentic-rl-ascend-supernode-practice.md#L193) · [colocated.py (`wake_up` & `sleep`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/workers/rollout/colocated.py#L49) · [optimizer_state.py (`offload_megatron_optimizer_states`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/engines/train/optimizer_state.py#L59)

---

## 5. 十万级并发五类异构沙箱与 NPU 共享超分架构

### 5.1 十万级并发五类异构沙箱统一抽象与双层就绪探测

#### 解决什么问题

当盘古大模型在同一个多任务 Agentic RL 训练步内并发探索代码工程、桌面办公软件、移动端原生应用、微虚拟机安全隔离执行以及昇腾底层算子开发（参见 [7.4 openPangu-op 昇腾核心算子重写与 Tango-KIR 映射](04-openpangu-ascend-ops.md)）时，底层工具执行环境横跨五种截然不同的虚拟化与硬件形态。工程上最致命的两类误区是：
1. **将外层容器 `Pod Running` 等同于真实业务执行端就绪**：在嵌套 KVM 鸿蒙模拟器、QEMU Windows 虚拟机或 Firecracker MicroVM 中，外层 Kubernetes Pod 进入 `Running` 状态后的数十秒内，内层来宾操作系统、HDC 调试桥或 Guest Agent 往往尚未启动完毕；若此时盲目下发首条评测指令，会导致大批合法的 Agent 调用因瞬时连接拒绝而被误判为工具执行失败。
2. **混淆控制面、并发在线数与构建槽位三种规模量纲**：`openPangu-sandbox-system` 多地域生产集群长期维持接近 **10 万并发在线沙箱**（每月启动千万量级，已就绪实例上的轻量命令与文件读写为毫秒级响应），这与控制面压测的「模拟集群 20 万活跃记录」及镜像面的「2 万规划构建槽位」分属三个独立子系统的容量指标，不能相乘外推模型采样吞吐。

#### 核心原理

`openPangu-sandbox-system` 通过 **`Env SDK` 统一会话句柄抽象**屏蔽异构差异，并在数据面入口强制实施**按运行时定制的双层真实终端就绪探测**：

1. **统一生命周期与句柄契约（`src/env_sdk/controlplane.py` & `lease.py`）**
   所有五类环境共享同一套 `create_sandbox -> wait_until_ready -> exec / read_file / write_file -> renew_lease -> close_sandbox` 接口：
   - `create_sandbox` 接收预置模板或原始资源请求，**默认 `wait_until_ready = False`**（立即返回异步分配句柄，避免创建请求阻塞网关协程；需要同步阻塞就绪时须显式传 `True`）；
   - 返回的 `RuntimeExecutionClient` 完整封装 `sandbox_id`、底层后端 `target_ref`、服务平面 `plane_id`、逻辑分片号、短期签名数据面路由与租约句柄。工程实践中，训练 Worker 侧还应将该实例句柄与 `(session_id, turn_idx, tool_call_id, workspace_revision)` 绑定记录，以便在 4.1 节 K-of-M 超采取消或网关重试时精准回收与归因。

2. **五类异构运行时的架构交付与真实终端探测契约**

**表 5-1：`openPangu-sandbox-system` 五类异构沙箱运行时架构、选址约束与真实就绪判据对照**

| 运行时类别 | 底层虚拟化与交付机制 | 选址与请求硬约束 | 真实执行端就绪探测判据（超越外层 `Pod Running`） |
| :--- | :--- | :--- | :--- |
| **Linux / ARM64 原生容器** | 原生容器共享宿主机 ARM64 内核，直通 Pod 内 Go 执行端 | 节点架构、OCI 镜像平台、容器内执行端二进制**三者同为 ARM64**；纯 ARM 任务在常规池高水位时可按策略**借用 NPU 集群富余 CPU/内存/Pod 槽位**（绝不声明 NPU 资源） | `async_probe_dataplane_ready` 经数据面签名路由实跑 `/bin/true`，要求退出码为 `0` 且无传输错误 |
| **NPU 算子验证沙箱** | ARM64 容器挂载昇腾驱动、CANN 工具链与设备节点（支持独占或显式 `0` 卡共享超分） | 匹配昇腾硬件型号资源键（如 `huawei.com/ascend-1980`）与专用可信节点池标签 | 数据面探测通过 + 实际验证前核验目标物理 NPU 卡空闲、HBM 余量充足且最小设备上下文可用 |
| **鸿蒙模拟器（HarmonyOS）** | 裸金属 / KVM 节点运行外层 Linux Agent，内层拉起手机或 PC 鸿蒙模拟器镜像 | 具备 `/dev/kvm` 硬件虚拟化能力的异构节点池 | **三道递进检查**：外层 Linux Agent 可执行 -> `hdc_dual_probe_ok`（HDC 目标存在、设备列表非空、设备内 Shell 回显精确包含预期文本）-> HAP 安装拉起与 UI 交互回传 |
| **Windows QEMU 虚拟机** | 基础系统盘随运行时分发；平台执行端由 `initContainer` 注入共享卷，Guest 计划任务拉起 Go Agent | 支持镜像盘、已有启动 PVC 或共享存储卷；关闭时**仅释放本次新建启动卷，严格保留预存共享卷独立生命周期** | 经 QEMU 端口转发直探内层 Windows Go Agent `health / refresh_ready`；开启刷新标记时额外核对来宾进程 `boot_id` 防止命中重启前残影 |
| **AgentENV MicroVM** | Firecracker 微虚拟机；两级调度（平台选子集群 -> `AgentENV Scheduler` 结合心跳/余量/在途创建量选物理机），挂载共享只读 OCI 层 + 实例独立可写层 | `_validate_agentenv_runtime` 强制要求 **`required_runtime = microvm`** 且 `cluster_labels` 含 **`sandbox.provider = agentenv`**（另有原生 K8s MicroVM 路径） | 平台获原生实例 ID 后，经 Ingress -> 网关 -> Node Proxy 直达微虚机内部 **Guest `envd`** 执行 `/bin/true` 零退出码探测 |

```mermaid
flowchart TD
    SDK["统一 Env SDK · create_sandbox (默认 wait_until_ready=False) -> RuntimeExecutionClient (sandbox_id / target_ref / plane_id / lease)"]
    SDK --> R1["Linux / ARM64 容器 (节点+镜像+Agent三端ARM64对齐, 高水位可零NPU借用NPU池CPU与槽位)"]
    SDK --> R2["NPU 算子验证沙箱 (ARM64 + CANN镜像, 区分K8s Device Plugin独占与显式0键共享超分)"]
    SDK --> R3["鸿蒙模拟器沙箱 (KVM节点外层Agent + hdc_dual_probe_ok 枚举与回显双探 + HAP交互)"]
    SDK --> R4["Windows QEMU 沙箱 (initContainer注入Go Agent + QEMU转发核验 boot_id + 保护已有共享PVC)"]
    SDK --> R5["AgentENV MicroVM (required_runtime=microvm + provider=agentenv 两级调度共享只读OCI层 -> Guest envd)"]

    R1 --> PRB["双层数据面真实就绪门禁 (实跑 /bin/true 退出码0 或 专属Guest/HDC协议握手通过后才放行工具调用)"]
    R2 --> PRB
    R3 --> PRB
    R4 --> PRB
    R5 --> PRB
```

#### 适用场景与边界条件

- **适用条件**：跨操作系统（Linux / HarmonyOS / Windows）、跨隔离级别（容器 / Firecracker MicroVM / QEMU 全虚拟化）与跨算力芯片（ARM CPU / 昇腾 NPU）的统一 Agentic RL 工具调用与在线评测。
- **失效与禁止边界**：
  1. **参数误传直接拒绝**：在创建 AgentENV 微虚机时，若直接把 `required_runtime` 填成 `"agentenv"`（而非 `"microvm"` 配合 `sandbox.provider=agentenv` 标签），`workload_factory.py` 会直接拒绝请求；
  2. **架构错配静默崩溃**：将 x86_64 编译的辅助二进制打入 ARM64 沙箱镜像，或仅见 HDC 枚举出设备名却未校验设备内回显文本就下发 HAP 安装，均会导致运行期伪随机失败；
  3. **创建等待失败必须闭环清理**：当显式等待就绪超时失败时，调用方必须衔接失败关闭流程（默认超时 `30 s`）并核验底层清理状态，防止残留孤儿虚机侵占配额。

#### 在框架与平台中的使用方式

在 RL 评测流水线或 Agent 工具层通过 `Env SDK` 调用 `create_sandbox` 创建对应模板实例，显式调用等待探测接口确认真实终端就绪后执行命令与文件交互，结束或异常时在 `finally` 块中调用 `close_sandbox`。在 AutoTango 中，该底座对应系统原子 `ATOM-PANGU-RL-11-100K-FIVE-CLASS-HETEROGENEOUS-SANDBOX`（在 `RLFSIR` 上开启 `train.sandbox_fusion = True` 与 `train.multi_turn_mask = True`）、经验教训 `LL-PANGU-RL-005` 及护栏 `guard_pangu_rl_runtime_readiness_and_npu_release`。

> **官方参考文档与源码**：[沙箱平台五类运行时总览（S 第 1–3 节及图 3-1 至 3-6）](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/openPangu_sandbox_platform.md#L5) · [controlplane.py (`create_sandbox` & `RuntimeExecutionClient`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/env_sdk/controlplane.py#L165) · [openharmony.py (`hdc_dual_probe_ok`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/sdk/examples/harmony-emulator/openharmony.py#L355) · [workload_factory.py (`_validate_agentenv_runtime`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/sandbox/workload_factory.py#L236)

### 5.2 NPU 沙箱「实例常驻 + 验证按需绑卡」共享超分机制

#### 解决什么问题

在 `CodeAgent` 昇腾算子自动生成与性能优化强化学习场景中，单条 Agent 轨迹的典型时间线由「阅读工程与构思代码 -> 编辑 AscendC / PyPTO / Triton 源码 -> 调用毕昇/Host 编译器构建算子包 -> 上卡运行精度与 `msprof` 性能验证 -> 根据报错继续修改重编」多轮交替组成。其中**代码编辑、LLM 思考等待与 CPU 编译构建占据了整个会话 `90%+` 的墙钟时间**，真正需要启动 NPU 核函数的算子验证仅呈短促脉冲式出现。

若沿用常规 Kubernetes `Device Plugin` **独占绑卡模式**（每个沙箱 Pod 申请 `huawei.com/ascend-*: 1`），物理 NPU 从沙箱创建那一秒起直到多轮会话彻底关闭，全程被该 Pod 静态锁死——一面是集群 NPU 配额瞬间耗尽、成百上千条并发 Rollout 排队等卡，另一面却是已被锁定的物理昇腾卡在漫长的文本编辑与 CPU 编译期间处于零算力空转状态。

#### 核心原理

`openPangu-sandbox-system` 将**开发工作区驻留生命周期（CPU/内存/文件系统）**与**物理 NPU 计算占用生命周期**彻底解耦，建立「**显式零扩展资源键常驻 + 验证前按需选卡、验毕即放**」的共享超分两本账体系：

1. **显式零值昇腾资源键的精妙选址与免扣费契约**
   在共享超分模式下，沙箱请求指定 `ARM64` 架构、匹配的 NPU 工具链镜像，并在容器 `resources.requests` 与 `resources.limits` 中**对同一个昇腾扩展资源键显式声明为 `0`**（以 `npu-sandbox-shared-card-guide.md` 中的 Atlas A5 示例为准，键名为 `huawei.com/ascend-1980: 0`，同时配置 CPU `requests: 2 / limits: 8`、内存 `requests: 4Gi / limits: 32Gi`）：
   - **保留硬件节点池选址亲和**：控制面 `infer_required_accelerator`、`infer_required_accelerator_resource` 与 `placement.py` 的 `_accelerator_issue` 通过扫描该资源键名，识别出该沙箱需要落入挂载了对应型号昇腾硬件驱动与设备的**专用共享 NPU 节点池**；
   - **绕过默认补 `1` 卡陷阱并免扣 K8s/项目卡配额**：`with_default_accelerator_resources` 检测到用户已显式写出昇腾资源键时，原样保留 `0` 值（反之，**如果只声明需要 NPU 加速器类型却省略了具体扩展资源键，工厂函数会自动将其默认补全为至少 `1` 张独占卡**，单改 `required_accelerator_count = 0` 无法达成共享超分！）；随后 `auth_quota.py` 中的 `normalize_requested_resources` 自动略过非正数的扩展设备资源，使 Kubernetes 调度器与项目配额账本**仅扣减实例个数、CPU 与内存预算，NPU 卡扣费严格为 `0`**。

2. **Ascend 950DT 单机 8 卡承载 104 常驻沙箱容量核算与占空比约束**
   依照上游图 3-4 给出的 **Ascend 950DT 8 卡节点**容量规划算例，扣除宿主系统与守护组件开销后，单节点为 `104` 个常驻共享沙箱预留的净宿主资源预算为：

   $$
   \begin{aligned}
   \text{CPU 净预算} &= 104 \times 2\text{ vCPU} = \mathbf{208\text{ vCPU}}, \\
   \text{内存净预算} &= 104 \times 4\text{ GiB} = \mathbf{416\text{ GiB}}, \\
   \text{Pod 槽位与每卡驻留比} &= \mathbf{104\text{ 个可用槽位}}, \qquad \frac{104}{8} = \mathbf{13 : 1\text{（每张物理卡对应 13 个常驻工作区）}}
   \end{aligned}
   $$

   在动态用卡层面，若每次算子验证需瞬时独享一张空闲卡以保证性能测量不受邻里干扰，设单个常驻沙箱在整个会话周期内的平均验证占卡时间比例（占空比）为 $d$，则 104 个实例的平均并发用卡需求为 $104\,d$ 张卡。要使稳态平均需求不超过物理上限 `8` 张卡，必须满足理想化必要条件：

   $$
   104 \cdot d \le 8 \implies d \le \frac{8}{104} \approx \mathbf{7.69\%}
   $$

   （注：该不等式仅为均值必要条件，多条轨迹恰好在同一秒突发进入验证阶段时仍需通过选卡队列串行化排队；且 `13:1` 衡量的是工作区驻留超分比，不能等同于算力加速 `13` 倍）。

3. **按需绑卡、验毕即放与业务实测收益**
   在编辑、编译与报错修订阶段，Agent 仅消耗上述 ARM64 CPU 与本地工程目录；**直到编译通过、即将拉起算子验证进程前一刻**，业务协调层才从本机可见物理卡中互斥挑选一张当前空闲且 HBM 显存余量充足的物理卡绑定执行；验证脚本一退出**立即释放本次设备占用**，而沙箱容器与编译产物缓存继续原地常驻供下一轮迭代秒级复用。在 `CodeAgent` 算子生成实际业务中，该方案实现**在线沙箱驻留超分 `10` 倍以上（`>10x`），物理 NPU 利用率提升 `8` 倍以上（`>8x`）**。

**表 5-2：NPU 沙箱「K8s Device Plugin 独占模式」与「显式零键共享超分模式」全维度对比**

| 工程维度 | 独占模式（Exclusive Mode） | 共享超分模式（Shared Oversubscription Mode） |
| :--- | :--- | :--- |
| **资源请求声明** | 昇腾扩展资源键设为正整数（如 `1`、`2`、`8`） | `ARM64` + 匹配 NPU 镜像，同一昇腾键在 `requests` 与 `limits` **均显式设为 `0`** |
| **设备分配与配额归属** | kubelet + Ascend Device Plugin 静态分配，计入项目 NPU 卡限额 | 落入专用共享节点池（特权/hostPath 可见整机设备），K8s 不记卡账，计入 CPU/内存/实例配额 |
| **物理卡占用时间窗** | 贯穿沙箱创建至 Pod 销毁全生命周期（含编辑与 CPU 编译空转期） | **仅算子上卡验证窗口瞬时占用**，验毕即放，下一轮复用常驻工程目录 |
| **隔离与治理边界** | 硬件设备级隔离，适合持续满载训练/长稳压测或强多租户隔离负载 | **仅限受信任内部/评测环境**，必须与独占任务物理分池，由业务侧外部协调互斥与异常清卡 |

```mermaid
sequenceDiagram
    participant AG as CodeAgent轨迹R6
    participant SB as 常驻ARM64零卡工作区
    participant CO as 业务侧外部选卡协调器
    participant NPU as 专用共享池物理昇腾卡

    AG->>SB: 阶段1 写入AscendC或PyPTO源码并在ARM64 CPU上执行编译构建且零占卡
    SB-->>AG: 返回编译产物就绪
    AG->>CO: 阶段2 算子验证前申请1张空闲且HBM充足的物理卡租约
    CO->>NPU: 核验无在途冲突及无残留异常进程后锁定目标卡ID
    CO-->>SB: 授予目标卡环境变量与互斥凭证
    SB->>NPU: 执行算子精度校验与msprof性能采集
    NPU-->>SB: 返回验证指标与退出码
    SB->>CO: 阶段3 验证结束立即释放卡占用 超时取消则先确认核函数已停且HBM已回收
    AG->>SB: 阶段4 保留同一工作区目录继续下一轮修订 在线超分超10倍且卡利用率超8倍
```

#### 适用场景与边界条件

- **适用条件**：受信任的内部 Agentic RL 算子开发（如 AutoTango 算子进化闭环）、代码单元测试上卡冒烟等「长 CPU 准备 + 短脉冲 NPU 验证」负载。
- **失效与禁止边界**：
  1. **严禁仅凭设备可见或最小 MatMul 冒烟通过就认定并发安全**：在特权容器或 `hostPath` 挂载下，同一节点上的所有共享沙箱都能看见全机物理卡，**仓库控制面本身并不内置跨业务全局互斥选卡守护服务**——业务接入方必须自行实现选卡互斥锁、HBM 余量检查与进程清理；
  2. **超时与取消的清卡红线**：当两条轨迹争抢最后一张空闲卡且获准者发生超时或被 4.1 节 K-of-M 取消时，**绝不允许在收到进程退出信号瞬间就把该卡重新分给下一位等待者**，必须先确认设备端计算流已彻底停止、显存已回收且重复退出通知只执行一次幂等释放；
  3. **严禁混部**：共享超分池绝不可与申请正数卡的独占任务共节点混部，也绝不可向不受信任的外部多租户开放整机设备可见权限。

#### 在框架与平台中的使用方式

在 `create_sandbox` 请求模板中指定 `arm64` NPU 镜像与专用共享池标签，并显式写入对称零卡资源声明：

```yaml
resources:
  requests:
    cpu: "2"
    memory: "4Gi"
    huawei.com/ascend-1980: "0"
  limits:
    cpu: "8"
    memory: "32Gi"
    huawei.com/ascend-1980: "0"
```

在验证脚本入口接入业务侧选卡互斥锁（并在 `trap` / `finally` 中绑定设备空闲确认后释放）。在 AutoTango 中，该技术映射为系统原子 `ATOM-PANGU-RL-12-NPU-SHARED-OVERSUBSCRIPTION-ON-DEMAND-BINDING`（开启 `train.sandbox_fusion = True`，通过 `requires` 依赖 `ATOM-PANGU-RL-11`）、经验教训 `LL-PANGU-RL-005` 及护栏 `guard_pangu_rl_runtime_readiness_and_npu_release`。

> **官方参考文档与源码**：[NPU 独占与共享超分模式及 950DT 算例（S L59–79 与图 3-3、3-4）](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/openPangu_sandbox_platform.md#L59) · [NPU 沙箱共享卡接入与治理指南](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/reference/sdk/npu-sandbox-shared-card-guide.md#L140) · [workload_factory.py (`with_default_accelerator_resources`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/sandbox/workload_factory.py#L336) · [auth_quota.py (`normalize_requested_resources`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/services/auth_quota.py#L918)

---

## 6. 沙箱控制面、连接跟踪容量与桥接镜像工程护栏

### 6.1 分片控制面、分级限流、热池原子认领与多平面灰度

#### 解决什么问题

当上千个 RL Rollout Worker 在批次边界同步发起数万次沙箱创建、就绪等待与批量销毁时，朴素的单体控制面会在五个薄弱点发生级联故障：
1. **碎片化集群选址与 API Server 写打爆**：只看集群总剩余 CPU/内存而不折算可装入整 Pod 份数会选出无法调度的碎片集群；每个沙箱独立开一条 K8s `WATCH` 流或忽视多副本令牌桶倍率会瞬间压垮 kube-apiserver；
2. **关闭洪峰拖死异步事件循环**：在 `204,800` 总量、`102,400` 并发的长稳压测中，当 `00:40–00:45` 窗口涌入 `9,916` 次集中关闭时，旧版一次性提交 `512` 项批释放导致超时任务与续排任务叠加，产生 **`317` 项超时延期**，关闭排队最大飙至 **`10,523.9 ms`**、事件循环最大延迟飙至 **`11,042 ms`**；
3. **跨副本并发抢配额超卖与提前退费**：若仅依赖异步落库的用量统计或刚收到关闭请求就退还配额，曾出现项目 `sandbox.count` 限额设为 `3` 时跨副本并发创建**误放行第 `4` 个实例**的竞态反例；
4. **热池并发双绑与漏计空池需求**：两个控制面进程同时相中同一个预热就绪 Pod 时可能发生双绑污染，而自动扩缩容若只统计成功认领数、漏掉「热池已空被迫转冷启动」的未命中请求，会在突发波峰严重低估目标水位；
5. **控制面升级切断存量长会话**：滚动重启或重映射控制面平面时，若强行迁移正在运行数小时训练的存量沙箱路由平面，会导致续租与关闭失联。

#### 核心原理

`openPangu-sandbox-system` 构建了由 **Pod 感知选址、五阶段隔离限流、CRC32 代次分片 + PG 事务配额、热池 `resourceVersion` CAS 认领与 `X-Omni-Plane-Id` 多平面灰度**组成的控制面状态机：

1. **Pod 感知选址打分与上游图 4-1 精确复算（`src/controlplane/domain/placement.py`）**
   选址先过滤地域、架构、运行时、Provider、设备、存储卷与节点硬约束，再对同规格请求计算当前可装入整份数 $F$ 与相对充裕度 $H$（仅对正数资源请求做整除，设空载满池可放份数为 $F_0$，所有候选池当前最大可放份数为 $F_{\max}$）：

   $$
   F = \min\!\left(\left\lfloor\frac{\text{CPU}_{\text{avail}}}{\text{CPU}_{\text{req}}}\right\rfloor,\ \left\lfloor\frac{\text{Mem}_{\text{avail}}}{\text{Mem}_{\text{req}}}\right\rfloor,\ \text{Slots}_{\text{avail}}\right), \qquad H = \frac{1}{2}\!\left(\frac{F}{F_0} + \frac{F}{F_{\max}}\right)
   $$

   综合选址得分定义为：

   $$
   \text{Score} = 0.35 \cdot S_{\text{role}} + 0.30 \cdot H + 0.15 \cdot R_{\text{cpu\_after}} + 0.15 \cdot R_{\text{mem\_after}} + 0.05 \cdot S_{\text{fresh}}
   $$

   **复算图 4-1 两池竞选算例**：设两套 ARM 资源池空载容量均为 `100 vCPU / 160 GiB / 40 Pod 槽`，单次沙箱请求 `2 vCPU / 4 GiB / 1 槽`，则两池空载基准均为 $F_0 = \min(50, 40, 40) = \mathbf{40}$，图中角色分与新鲜度均取 `1.0`：
   - **池 A**（余量 `20 核 / 52 GiB / 12 槽`）：$F_A = \min(10, 13, 12) = \mathbf{10}$；放入 1 个实例后 CPU 比 $(20-2)/100 = 0.18$、内存比 $(52-4)/160 = 0.30$；因 $F_{\max} = \max(10, 14) = 14$，故 $H_A = (10/40 + 10/14)/2 \approx \mathbf{0.482}$，总分 $= 0.35 + 0.30(0.482) + 0.15(0.18) + 0.15(0.30) + 0.05 = \mathbf{0.617}$。
   - **池 B**（余量 `38 核 / 56 GiB / 24 槽`）：$F_B = \min(19, 14, 24) = \mathbf{14}$（受内存木桶限制）；放入后 CPU 比 $36/100 = 0.36$、内存比 $52/160 = 0.325$；$H_B = (14/40 + 14/14)/2 = \mathbf{0.675}$，总分 $= 0.35 + 0.30(0.675) + 0.15(0.36) + 0.15(0.325) + 0.05 = \mathbf{0.705}$ -> **池 B 胜出**（带路由键且多池分差在 $\max(1\% \cdot |\text{Score}_{\max}|,\ 0.001)$ 近优容限内时，依次按 $F$、槽位、CPU、内存与稳定哈希决选；失败反馈默认 TTL `180 s`）。

2. **创建、等待与滚动清理五级解耦限流**

**表 6-1：控制面五阶段解耦并发队列、令牌桶与滚动排空快照参数（`deploy/config/controlplane/example.yaml`）**

| 生命周期阶段 | 快照配置参数 | 核心防雪崩机制与核对要点 |
| :--- | :--- | :--- |
| **HTTP 接入队列** | 创建：`192` 并发 / `5,120` 排队；关闭：`128` 并发 / `4,096` 排队 | `asgi_server.py` 物理隔离创建与关闭执行池，防止关闭洪峰饿死新建或新建洪峰阻塞回收 |
| **集群级创建限流** | 每进程每目标集群 `32/s`（突发 `64`，等待上限 `120 s`） | `ClusterCreateRateLimiter` 由**各进程独立维护**——如 `3` 个控制面副本对同一目标集群的聚合上限为 $3 \times 32 = \mathbf{96/\text{s}}$，容量规划须乘副本倍率 |
| **K8s 底层写限流** | `create/apply: 10/s`，`close/delete: 24/s`（突发各 `8`） | `KubernetesWriteRateLimitConfig` 保护底层 API Server（PVC 等附加写操作另计） |
| **共享就绪观察器** | 在途等待上限 `8,192`，收尾 Worker `64`，队列 `16,384` | `launcher_ready_observer.py` 按 `(cluster, namespace)` 共享单条 `LIST`（取 `resourceVersion`）转 `WATCH` 流按目标唤醒，遇到 **HTTP `410 Gone` 自动触发重 `LIST`** |
| **滚动窗口清理排空** | `batch_size=256`, `release_limit=256`, `release_workers=32`, 批期限 `10 s` | `runtime_cleanup_drain.py`（`_release_window`）改为**每完成一项才递补提交下一项的滚动窗口**，根治批超时后在途同步释放叠压事件循环的毛刺 |

   在三套 FakeK8s 模拟集群（每套约 `66.6k`、合计 **`200k` 活跃控制面记录**，每分钟创建 `4,000+` 即约 `67/s`）的五分钟稳态监控窗口中，创建与关闭成功率均维持 `100%`、网关错误 `0 ops/s`、`DB Waiting = 0`。

3. **CRC32 分片代次、PG 事务配额与 `target_cleanup_pending` 退费门禁**
   - `compute_partition_id` 优先解析显式分区标记，缺省按规范化 ID 的 `CRC32` 取模映射至逻辑分片，再对活跃控制面副本数取模分配生命周期归属，归属迁移时递增 `owner_epoch`；
   - `claim_replica_budget` 在 PostgreSQL **项目级事务锁**内同时核查持久化用量与各副本尚未到期的预领活跃预算块（避免高频逐次写库的同时杜绝 `3+1` 跨副本超卖）；
   - `finalize_closed_record` 受 **`target_cleanup_pending` 标志强约束**：收到用户关闭请求仅标记回收中，**唯有底层 Pod / VM 目标真正清理完毕后才向项目退还配额名额**。

4. **三级预热、热池 `resourceVersion` CAS 认领与多平面灰度**
   - **冷启动 / 镜像预热 / 实例热池**：`ImagePrewarmService` 按集群能力下发 OpenKruise `ImagePullJob`（按目标节点实际 **Digest 命中**而非仅按 Tag 核验）；实例热池（`launcher_runtime_pool.py`）则筛选非删除态、`Running`、有 IP 且 `Ready` 的空闲 Pod，通过**单次 JSON Patch 原子校验 `resourceVersion`、受管标签、池名、平面、路由版本与原属 Deployment** 后改写归属标签与 `sandbox_id`（CAS 冲突立即重选，网络回包不明时先执行认领恢复查询防双绑；补池一律从干净原模板拉起全新 Pod，绝不把上一条轨迹污染过的文件系统交给新任务）。
   - **纳入空池未命中的动态水位公式（`AutoscalerConfig`）**：评估周期 `60 s`（短窗 `120 s` 驱动扩容，长窗 `300 s` 与 `600 s` 启动保护控制缩容），需求速率必须同时计入**成功认领数 $N_{\text{claim}}$ 与热池已空请求数 $N_{\text{empty}}$**：

     $$
     N_{\text{target}} = \operatorname{clamp}\!\left(\left\lceil \frac{N_{\text{claim}} + N_{\text{empty}}}{W_{\text{short}}} \times T_{\text{startup\_p95}} \right\rceil,\ N_{\min},\ N_{\max}\right)
     $$

     （启动时间优先实测正 P95，回退均值或默认 Linux `4 s` / Windows `30 s`）。**算例核验**：短窗 $W_{\text{short}} = 120\text{ s}$ 内有 `100` 次成功认领与 `20` 次空池未命中，启动 P95 为 `12 s`，则正确目标空闲数为 $\lceil (100 + 20) / 120 \times 12 \rceil = \mathbf{12}$ 个（若漏计空池请求则会误算为 `10` 个）。注意 Helm `values.yaml` 默认 `runtimePoolAutoscaler.enabled = false` 且 **`dryRun = true`**（试算模式仅打日志不改副本数），上线动态扩缩前必须双核对这两个开关！
   - **`X-Omni-Plane-Id` 多平面无损灰度**：OpenResty 网关（`access.lua`）仅对未显式指定平面的**新建请求**按 `0% -> 10% -> 50% -> 100%` 权重灰切至新控制平面，一旦创建成功，`plane_id` 即终身绑定该实例——存量沙箱的续租、查询与关闭始终回到原平面直至自然排空，最后再切换稳定 NodePort。

```mermaid
flowchart TD
    IN["OpenResty 接入层 (新建请求按 0%->10%->50%->100% 灰度分配 X-Omni-Plane-Id, 存量实例固定原平面)"]
    IN --> SHD["CRC32 分片控制面 (owner_epoch 归属跟踪 + 创建192/关闭128独立HTTP队列)"]
    SHD --> QT["PostgreSQL 项目事务配额 (claim_replica_budget 锁活跃预领块, target_cleanup_pending清零才退费)"]
    QT --> FIT["Pod 感知选址打分 (硬能力过滤 -> 计算整份数F与充裕度H -> 图4-1 池B 0.705胜池A 0.617)"]
    FIT -->|"命中实例热池"| CAS["JSON Patch 原子认领 (CAS校验 resourceVersion/标签/Deployment + 含空池请求的短窗P95扩缩)"]
    FIT -->|"冷启动或镜像预热"| K8S["分级令牌桶写K8s (每进程32/s集群限流 + 共享LIST转WATCH 410自动重列)"]
    CAS --> DRN["到期或主动关闭 -> _release_window (256/256/32, 10s 滚动窗口排空防事件循环毛刺)"]
    K8S --> DRN
```

#### 适用场景与边界条件

- **适用条件**：万级至十万级并发沙箱的多集群联合调度、RL 批次同步创建/销毁洪峰吸收与控制面零停机版本演进。
- **失效与禁止边界**：
  1. 切勿把选址能力快照当作硬预留锁（并发波峰仍靠后端节点真实资源兜底），也切勿忘记将每进程令牌桶速率乘上控制面副本数核算 kube-apiserver 总写压；
  2. 热池 `Autoscaler` 处于 `dryRun: true` 时不会实际修改 Deployment 副本数，压测前必须显式关闭 `dryRun` 并核对最大副本上限；
  3. 分片重平衡（`owner_epoch` 递增）只移交后台生命周期巡检责任，**严禁在控制面升级期间重映射存量运行中沙箱的 `plane_id`**。

#### 在框架与平台中的使用方式

在控制面配置中启用 `PlacementPolicy`、五级速率限制与滚动清理窗口（`256/256/32`），对高频标准镜像配置 OpenKruise `ImagePullJob` 预热与热池 Deployment（确认 `runtimePoolAutoscaler.enabled=true, dryRun=false`），升级时通过 OpenResty 按 `X-Omni-Plane-Id` 阶梯切流。在 AutoTango 中，该体系对应系统原子 `ATOM-PANGU-RL-13-SHARDED-CONTROL-PLANE-QUOTA-WATCH-WARM-CLAIM`（开启 `train.sandbox_fusion = True`）、经验教训 `LL-PANGU-RL-006` 及护栏 `guard_pangu_rl_shard_epoch_and_claim_ownership`。

> **官方参考文档与源码**：[多集群选址、限流、热池与灰度（S 第 4、7、9 节）](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/openPangu_sandbox_platform.md#L121) · [placement.py (`_request_fit_count` & `_score_snapshot`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/domain/placement.py#L712) · [204,800 沙箱关闭波峰分析报告](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/reports/performance/controlplane-create-close-concurrency-analysis.md#L14486) · [launcher_runtime_pool.py (`_runtime_pool_claim_patch`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/integrations/launcher_runtime_pool.py#L832)

### 6.2 签名直连数据面、客户端 conntrack 容量预算与双向桥接隧道

#### 解决什么问题

一旦数千个并发沙箱进入高频工具交互期，如果每一次 `exec` 命令或文件读写都绕经中心控制面查库转发，主集群数据库与网关将瞬间成为带宽瓶颈；但改为客户端直连工作集群后，工程现场又暴露出三类极具迷惑性的跨网故障：
1. **「老连接一切正常、控制面零 `5xx`，唯独新建命令大面积建连超时」的幽灵断网**：在 SDK `v1.8.1` 的 `4,000` 沙箱无轮间停顿压测中，启动约 **`110 s`** 后高达 **`83.5%` 的操作轮次失败**，然而此时既有长连接与控制面健康检查却毫发无损——根源在于每次 `/ws/exec` 都会新建一条独立短生命周期 WebSocket/TCP 流，关闭后在 Linux 内核或共享出口 NAT 的连接跟踪表（`nf_conntrack`）中留存约 `120 s`，瞬间撑爆整机共享表上限，且盲目立即重试只会进一步加剧满表丢包！
2. **四个独立时钟混淆与路由刷新风暴**：把命令超时延长误当作已经续了实例租约，或者在模拟环境习惯了 `180 s` 路由过期宽限、上线生产 Cluster Ingress 后却因到期零宽限与代次替换被当场拒之门外；
3. **跨网模型回调与本地端口隧道的生命周期泄漏及半关闭截断**：内网沙箱需要回调训练侧动态拉起的临时判分/辅助模型，开发评测机也需要安全访问沙箱内回环端口；若中继端口未通就提前向 `LiteLLM` 注册模型，或在 TCP 隧道收到客户端请求 `EOF` 时粗暴双向全关连接，会导致流式响应尾包被直接腰斩。

#### 核心原理

`openPangu-sandbox-system` 通过**短期签名直连数据面（四时钟解耦）+ 共享 `conntrack` 50% 容量规划方程 + 一出一入两套对称桥接隧道**彻底理顺跨集群数据流：

1. **短期签名直连数据面与四把独立时钟（`runtime_routes.py` & `cluster-ingress/files/access.lua`）**
   创建就绪后，控制面签发携带目标地址、到期时间 `expires_at` 与路由代次的短期签名凭证，SDK 携凭证**直连工作集群 NodePort -> Cluster Ingress -> Sandbox Agent**，彻底绕开中心控制面数据库：
   - **四时钟严格解耦**：创建/就绪时钟（默认创建等待 `300 s`、单等就绪 `120 s`、数据面探测 `2 s`、正常关闭 `60 s`、失败关闭 `30 s`）；实例租约时钟（默认 `0.5` 比例续租、`30 s` 周期扫描，`lease_ttl` 独立于命令时长）；签名访问路由时钟（**当剩余有效期 $\le 20\%$ 总 TTL 时触发主动预刷新**，通过 `_begin_route_refresh_singleflight` **按 `sandbox_id` 合并同进程并发刷新**防刷新风暴，失败按 `1 s` 起步、`30 s` 封顶指数退避叠加 `0–25%` 正向随机抖动）；命令传输时钟（命令预算 `7,200 s`、文件 `600 s`、WebSocket 建连 `60 s` / 心跳 `30 s`）。
   - **生产 Ingress 零宽限门禁**：尽管模拟网关 `mock_cluster_gateway` 提供 `180 s` 过期宽限，**真实生产 `Cluster Ingress`（`access.lua`）严格执行 `expires_at <= now` 即刻拒绝，且在存在更新路由代次记录时立即拒绝缺代次或旧代次（`signed_route_superseded`）请求**。

2. **客户端与共享出口 NAT 的 `nf_conntrack` 50% 容量预算公式**
   SDK 数据面通用 HTTP 连接池默认缓存 `128` 条空闲连接、`30 s` 过期（特意低于 Ingress `keepalive_timeout = 75 s` 以防服务端先关触发竞态），控制面 HTTP 池独立复用；**但 `/ws/exec` 每次命令执行都会建立全新的 TCP 连接**，且在同一台物理客户端主机或同一个共享 SNAT 出口网关后**增加 Python 进程数完全不会扩大共用的内核 `nf_conntrack` 表容量**！
   设共享跟踪表最大容量为 $M$（`nf_conntrack_max`）、背景常驻表项为 $B$、单条关闭流在表内的典型留存秒数为 $T$、其他旁路每秒新建连接速率为 $E$、单次业务操作平均产生的新建连接数为 $c$。按上游 **50% 安全水位规划线**（留出一半余量吸收抖动，另设 `>80%` 持续 `5 min` 为线上告警线），安全业务吞吐上限为：

   $$
   \text{QPS}_{\text{safe}} \le \frac{\dfrac{0.5\,M - B}{T} - E}{c}
   $$

   **按上游压测机实参完整复算**（$M = 262,144,\ T = 120\text{ s},\ B = E = 0$，每轮业务含 `30` 次操作共产生 `51` 条新建连接即 $c = 51/30 = \mathbf{1.7}$）：
   - **50% 规划线新建预算**：$0.5 \times 262,144 = \mathbf{131,072\text{ 条}}$，折合每秒允许新建 $131,072 / 120 \approx \mathbf{1,092\text{ 条新连接/s}}$（`100%` 满表极限约 `2,185 条/s`），对应安全操作吞吐约为 $1092 / 1.7 \approx \mathbf{640\text{ ops/s}}$。
   - **单箱稳态表项与轮间隔效应**：每个沙箱占用的稳态跟踪表项约为 $51 \times 120 / T_{\text{round}}$。当单轮工作 `4 s` 配合 `35–70 s` 均匀随机间隔（平均轮长 $56.5\text{ s}$）时，单箱仅占约 `108` 条；若把轮间隔压缩至 `8 s`（轮长 $12\text{ s}$），单箱占用暴涨至 `510` 条（**放大 4.7 倍**）；若要让 **`4,000` 个沙箱共用一张表**稳态不超过 50% 线，平均轮长至少需达 $4000 \times 51 \times 120 / 131072 \approx \mathbf{187\text{ s}}$（扣除 `4 s` 工作即轮间隔约 `183 s`，按保守每轮 `62` 条连接计则需约 `224 s`）。

**表 6-2：SDK `v1.8.1` 客户端连接跟踪容量四组实测对照（`nf_conntrack_max = 262,144`）**

| 压测规模与客户端配置 | 轮间停顿节拍 | 共享 `conntrack` 表实测水位 | 端到端观测结果与故障特征 |
| :--- | :--- | :--- | :--- |
| `5 / 50 / 200` 沙箱多档节拍 | 正常业务间隔 | 安全线以内 | 累计执行约 **22.8 万次操作，零失败** |
| **`1,000` 沙箱**（10 进程共享一表） | **`35–70 s` 均匀抖动间隔** | **`9.7 万–11.6 万条`（`37%–44%`）** | 连续运行 `12.5 h` 检查点，累计约 **80 万轮零失败**（精准落在 50% 预算线内） |
| `1,000` 沙箱（10 进程共享一表） | 压缩至 `2–4 s` 短间隔 | 建箱与首轮重叠，**约 `90 s` 满表** | 迅速触发内核跟踪表丢包超时 |
| **`4,000` 沙箱**（10 进程共享一表） | **无轮间停顿（0 s）** | **约 `110 s` 彻底满表（100%）** | **83.5% 操作轮失败**；但已有 WebSocket 与复用控制面连接仍正常，控制面零 `5xx`/零重启 |

3. **双向跨网桥接与写半关闭排空（`briged-service/` 与 SDK `/ws/tcp`）**
   平台将方向相反的两类跨网连通严格分离治理（注意保留上游仓库目录原始拼写 `briged-service/`）：
   - **模型侧主动出站桥接（`briged-service` -> `frps` -> `LiteLLM`）**：当沙箱内 Agent 需要调用训练集群侧动态拉起的推理服务时，由**模型作业侧主动发起 `frpc` 出站连接**，先向 `bridge-manager` 的 `allocate_port` 申请各 `frps` 实例上观测到的可用中继端口（端口耗尽返回 `503`，注意该分配并非跨进程排他锁租约），随后客户端脚本 `start_briged.sh` **强制双重核验本地 `frpc` 存活且目标 `frps` 中继端口确实在线监听后**，才向 `LiteLLM` 与 PostgreSQL 提交模型或透传端点注册（多模型部分失败或透传元数据落库失败时自动执行反向撤销补偿）。每个 Pod 单 Gunicorn Worker 运行后台清理线程（默认每 `60 s` 扫描，模型默认 TTL 为 `604,800 s` 即 7 天，**仅清理带桥接托管标记的模型**与 PG 透传记录，切勿用 7 天 TTL 替代实时连通性探测）。
   - **业务入站访问沙箱回环服务（SDK `/ws/tcp` 写半关闭隧道）**：当评测机本地（如 `127.0.0.1:18000`）需访问沙箱内部服务（如沙箱自身命名空间的 `127.0.0.1:8000`）时，每条 TCP 连接映射为一条带签名的 `/ws/tcp`（默认单客户端上限 `1,000` 条，且 `tcp_tunnel_policy.py` 严禁转发内部保留管理端口）。Linux Go 执行端 `relayTunnelDirections`（`tunnel.go`）实现了标准的 **TCP 写半关闭（Half-Close）与响应排空**：当客户端发完请求载荷关闭写方向（`EOF`）时，Agent **仅半关闭向沙箱目标服务的写通道，继续保持读通道畅通直至读完服务端等待 `EOF` 后才吐出的完整响应**（默认排空超时 `60 s`），并在客户端销毁时回收本地监听套接字与连接计数。

```mermaid
flowchart LR
    subgraph DP["直连数据面与 conntrack 预算"]
        C1["Env SDK (HTTP池128条/30s复用, 路由<=20%单飞合并刷新)"] -->|"按 QPS <= ((0.5M-B)/T-E)/c 节流"| ING["工作集群 Cluster Ingress (严格校验 expires_at 与路由代次)"]
        ING --> AG1["Sandbox Go Agent (毫秒级轻量操作 / 独立 /ws/exec 流)"]
    end

    subgraph OUT["沙箱调外部动态模型 · briged-service"]
        MDL["模型作业侧 frpc 主动出站"] -->|"1.申请端口并实测 frps 在线"| BM["bridge-manager + frps (60s巡检清理7天TTL托管记录, 落库失败反向撤销)"]
        BM -->|"2.在线核验通过后注册"| LLM["统一入口 LiteLLM 供沙箱内 Agent 调用"]
    end

    subgraph TUN["外部连沙箱内服务 · SDK /ws/tcp"]
        DEV["评测机本地 127.0.0.1:18000 (上限1000连接)"] -->|"签名 /ws/tcp (禁内部保留端口)"| RLY["Go Agent relayTunnelDirections (请求EOF仅写半关闭 + 60s排空尾包) -> 沙箱 127.0.0.1:8000"]
    end
```

#### 适用场景与边界条件

- **适用条件**：数千并发沙箱高频执行 `/ws/exec` 工具命令、沙箱内 Agent 跨网回调动态训练/Judge 模型以及通过 TCP 隧道采集沙箱内 Web / 数据库评测结果。
- **失效与禁止边界**：
  1. **严禁对已开始执行且带副作用的沙箱命令做盲目无退避连接重试**：一旦遭遇 `conntrack` 满表丢包，无抖动重试会锁死满表状态，且重放非幂等命令会破坏工作区现场——应先核对 `nf_conntrack_count / nf_conntrack_max`、分摊独立出口 IP 并引入带随机抖动的轮间节拍；
  2. **严禁把建连超时直接喂给 RL 训练器充当模型低分奖励**（`LL-PANGU-RL-007`）；
  3. 断线重连 `briged-service` 后必须重新核验中继端点与模型身份匹配，绝不可仅凭初次 `allocate_port` 响应就假定端口永久排他可用。

#### 在框架与平台中的使用方式

上线大规模多轮采样前，先采集客户端主机与共享 NAT 网关的 `sysctl net.netfilter.nf_conntrack_max` 与实测单轮新建连接数 $c$，按 50% 预算式配置 Worker 并发与随机轮间抖动；跨网模型注册统一走 `briged-service/client/start_briged.sh` 在线核验流程，本地端口访问使用 `Env SDK` 托管的 TCP Tunnel 上下文管理器。在 AutoTango 中，上述两部分别对应系统原子 `ATOM-PANGU-RL-14-SIGNED-DATA-PLANE-SDK-CONNTRACK-BUDGET` 与 `ATOM-PANGU-RL-16-BRIDGE-SERVICE-LEASE-AND-TUNNEL-DRAIN`、经验教训 `LL-PANGU-RL-007` 及护栏 `guard_pangu_rl_route_lifetime_and_conntrack_budget`。

> **官方参考文档与源码**：[客户端 conntrack 容量规划与 v1.8.1 压测报告](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/sdk/docs/client-conntrack-capacity.md#L7) · [runtime_routes.py (`_should_proactively_refresh_route` & singleflight)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/env_sdk/transport/runtime_routes.py#L40) · [cluster-ingress `access.lua` (`expires_at` & `signed_route_superseded`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/deploy/helm/cluster-ingress/files/access.lua#L397) · [briged-service `app.py` (`check_port` & TTL sweep)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/briged-service/bridge-manager/app.py#L536) · [tunnel.go (`relayTunnelDirections` 半关闭排空)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/runtime_agents/go/internal/linuxagent/tunnel.go#L249)

### 6.3 BuildKit 负载/亲和路由、推送滞回背压与五节点本地 Harbor 分发

#### 解决什么问题

在软件工程基准（如 SWE-bench / Coder 类每题独立环境镜像）的大规模强化学习中，成千上万个携带不同依赖补丁的容器镜像需要高频构建并分发至沙箱工作节点。这里潜伏着一条典型的**「构建快、推送慢、磁盘爆、拉取堵」非对称背压链**：`buildctl` 在本地完成编译解算的速度往往远快于向远端镜像仓库（Registry）并发推送大层的网络与对象存储写入速度（在早期 15K 故障注入压测中，曾因外部 SWR 获取令牌超时导致 `3,617` 个任务超时）。如果此时盲目调高构建并发度，大量已完成构建却排不上推送槽的镜像层会瞬间堆积在 BuildKit Worker 本地临时磁盘上撑爆节点，而沙箱工作节点依然拉不到任何可用镜像。

#### 核心原理

`openPangu-sandbox-system` 通过 **BuildKit 网关归一化二选一（P2C）/ 可选大层缓存亲和路由 + Worker 待推送双阈值减半滞回背压 + 五节点同机优先本地 Harbor（Ceph RGW）高吞吐镜像仓**打通交付闭环：

1. **三种构建规模配置口径的严格区分**
   阅读架构文档与部署清单时，必须把以下三组不同配置与阶段的槽位数字严格分开，切勿混为一谈：
   - **架构容量规划口径**：`100 Worker x 200 并发 = 20,000` 个规划执行中的 `buildctl` 构建槽位（注意构建槽完成不代表镜像已推送入仓可拉取）；
   - **15K FI 压测历史口径**：`50 Worker x 200`（`2 Gateway, K=4, epsilon=0.5`），计划 `15,000`、接受 `13,014`、峰值同时在途 `9,111`（成功 `7,310`、失败 `2,033`、受外部 SWR 令牌瓶颈影响超时 `3,617`）；
   - **仓库 `isolated` 生产清单实配口径（`buildkit-worker-statefulset.yaml`）**：`100` 个 Worker 副本，单副本配置 `BUILD_CONCURRENCY = 40`、`PUSH_CONCURRENCY = 20`、上下文准备并发 `8`、构建与推送队列各 `2,000`——即全集群实配 **`4,000` 个并发构建槽与 `2,000` 个独立并发推送槽**。

2. **网关容量归一化 P2C 负载路由与可选大层缓存亲和分支（`build_router.lua`）**
   - **两分支互斥入口真相**：核查 `buildkit-gateway.yaml` 中 `build_router.lua`（L305–307）可知，当默认部署开启 `GATEWAY_LOAD_BALANCING_ENABLED = 1` 时，请求**直接进入归一化负载提交分支**（即便同时配置了 `CACHE_AFFINITY_ENABLED = 1`，两个分支在当前路由入口也并非串行叠加，必须按实跑分支审计！）。
   - **负载分支（`gateway_load_scheduler.lua`）**：以有效构建上限归一化实时负载分：

     $$
     L(w) = \frac{N_{\text{unfinished}} + N_{\text{reserved}} + N_{\text{local\_inflight}} + \widehat{N}_{\text{unsampled}}}{C_{\text{build\_eff}}(w)}
     $$

     优先从有空余槽位且负载样本新鲜的合格 Worker 池中执行**二选一（Power of Two Choices, P2C）**挑较轻者（平分时再比 `waiting_push / push_limit`，无新鲜样本时回退轮转），**一旦选中立即写入提交预留计数**消除并发采样盲区。
   - **可选缓存亲和分支**：以 `平台 + 最终阶段基础镜像 (final_from_image)` 为初始路由键，异步学习清单中的最大层摘要后升级为 `平台 + max_layer_digest`（候选集 $K = 4$、探索率 $\varepsilon = 0.5$、负载 TTL `30 s`、学习缓存 TTL `86,400 s`），当候选组平均负载超过全局均分 **`1.5` 倍**时触发负载逃逸分流，防止单一热门基础层打爆个别 Worker。

3. **Worker 待推送双阈值减半滞回背压（`PushBackpressureService`）**
   每个 BuildKit Worker 持续监测**已完成构建、正在排队等待进入推送槽的任务数 $W_{\text{push}}$**（注意**只计排队等待数，绝不把正在传输中的活动推送计入阈值**），并与本机推送并发上限 $C_{\text{push}}$ 比较：

   $$
   C_{\text{build\_eff}} = \begin{cases} \max\!\big(1,\ \lfloor C_{\text{build}} / 2 \rfloor\big), & \text{进入排空态：当 } W_{\text{push}} \ge C_{\text{push}} \text{ 触发，并一直保持至 } W_{\text{push}} > 0 \\ C_{\text{build}}, & \text{恢复满血态：当且仅当 } W_{\text{push}} == 0 \text{ 时解除排空} \end{cases}
   $$

   - **不杀在途 + 归零才恢复**：以图 6-2 的 `8` 构建槽为例，当等待推送达到上限触发排空时，有效新准入构建上限立即减半为 `4`（在 `isolated` 实配 `BUILD_CONCURRENCY=40, PUSH_CONCURRENCY=20` 下则由 `40` 减半至 `20`），**已在运行中的构建任务继续平滑跑完不中断**；此后哪怕 $W_{\text{push}}$ 回落到 `1`，系统仍维持减半排空态，**必须等到积压推送队列彻底排空归零（$W_{\text{push}} = 0$）才恢复全额构建槽位**，配合独立的临时存储压力保护（`ephemeral_storage_pressure_service.py`）根治本地磁盘爆满。

4. **五节点同机优先本地 Harbor + Ceph RGW 高吞吐交付与检查点恢复**
   为彻底摆脱外部公用镜像仓的限流瓶颈，平台内置了 **5 节点对等部署的本地 Harbor 集群**：每个节点均同机部署 `Harbor Core + Registry + Ceph RGW（提供 S3 对象接口）+ 4 个 Ceph OSD`（全集群共 `20` 个 OSD），Kubernetes Service 对 `Registry` 与 `RGW` 均启用 **`PreferSameNode`（同节点优先路由，跨节点兜底）**，最大限度消减跨机东西向二次转发流量。

**表 6-3：五节点本地 Harbor + Ceph RGW 十轮 500 路并发推拉实测汇总（每轮 500 镜像 $\times$ 3 个 100 MiB 随机唯一层 = `157.3 GB`）**

| 测试方向 | 总并发度与总样本成功率 | 10 轮平均带宽 | 单轮最低 / 最高带宽 | 典型分位耗时区间（如第 5 轮 P50 / P99 / Max） | 计时口径与冗余边界说明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **镜像推送（Push）** | `100 Pod x 5 路 = 500 并发` · **5,000 / 5,000（100%）** | **74.2 Gbps**（`74.194`） | `67.956` / `77.052 Gbps` | `15.713 s` / `16.318 s` / `16.612 s` | 总有效字节 $\times 8 \div (\text{最晚结束} - \text{最早开始})$ |
| **镜像拉取（Pull）** | `100 Pod x 5 路 = 500 并发` · **5,000 / 5,000（100%）** | **68.8 Gbps**（`68.765`） | `61.942` / `75.858 Gbps` | `10.344 s` / `16.337 s` / `16.570 s` | 拉前按 Digest 清缓存，**拉取计时包含客户端 `containerd` 解包**；当前 Ceph 对象/元数据池**副本数均为 `1`**（跨节点 Service 兜底不等于对象多副本冗余） |

   安装与升级后，系统先跑 `10 MiB` 真实推拉并执行 `sha256sum` 层摘要冒烟校验；若升级中断，`harbor_recovery.py` 按状态检查点依次核验各副本卷挂载与 Redis 认证通过后才条件提交恢复（绝不用旧模板凭据盲目覆盖线上密码，且已提交恢复禁止重复回滚），最终确认镜像 Digest 可经本地 Harbor 正常拉取后再交由 6.1 节 `ImagePrewarmService` 预热至匹配架构的工作节点。

```mermaid
flowchart LR
    CTX["Coder 镜像构建请求"] --> GW["BuildKit Gateway (默认负载分支: 容量归一化 P2C + 立即预留, 或可选大层亲和 1.5x 逃逸)"]
    GW --> BLD["Worker 构建槽 (如实配40槽, 排空期有效上限减半 max(1, floor(C/2))=20, 在途构建不中断)"]
    BLD --> WQ["等待推送队列 W_push (双阈值滞回: W_push >= C_push 进排空, 直至 W_push == 0 才恢复满槽)"]
    WQ --> PSH["独立推送槽 (如实配20槽)"]
    PSH -->|"Push 74.2 Gbps (5000/5000成功)"| HB["5节点本地 Harbor + Ceph RGW (每节点Core/Registry/RGW/4 OSD, PreferSameNode同机优先)"]
    HB -->|"Pull 68.8 Gbps 含解包 + Digest摘要核验"| WARM["OpenKruise ImagePullJob 按架构预热至沙箱节点 containerd"]
```

#### 适用场景与边界条件

- **适用条件**：大规模代码修复 Agentic RL 镜像批量构建、高频环境变体衍生与百节点沙箱集群高并发冷启动/预热镜像分发。
- **失效与禁止边界**：
  1. **严禁把构建槽完成等同于镜像可交付**：在收到本地 Harbor 推送成功回执并确认 Digest 可解析前，绝不可提前触发节点预热或放行沙箱认领；
  2. **存储冗余边界警示**：上述 `74.2 / 68.8 Gbps` 基准对应的 Ceph 数据池与元数据池均为 **单副本（`size = 1`）** 高吞吐配置，`PreferSameNode` 的跨节点网络转发能力不提供磁盘损坏下的数据多副本容灾——若生产环境改为 `2` 或 `3` 副本，必须重新实测写入带宽并校准 `PUSH_CONCURRENCY`；
  3. 请求体尚未发出前的网关连接失败可安全重试，但已发出构建流后若连接中断导致提交结果不明，必须走 `gateway_load_submit.lua` 状态查证而非盲目重发整包上下文。

#### 在框架与平台中的使用方式

部署 `buildkit/yaml/isolated/` 网关与 Worker 集群（确认 `PushBackpressureService` 与临时存储保护开启），配套部署五节点 `PreferSameNode` 本地 Harbor 集群并跑通 `harbor/VALIDATION.md` 的 `10 MiB` `sha256sum` 冒烟脚本。在 AutoTango 中，该链路对应系统原子 `ATOM-PANGU-RL-15-BUILDKIT-AFFINITY-BACKPRESSURE-LOCAL-HARBOR`（开启 `train.sandbox_fusion = True`）、经验教训 `LL-PANGU-RL-008` 及护栏 `guard_pangu_rl_push_backpressure_and_image_readiness`。

> **官方参考文档与源码**：[镜像构建路由、背压与 Harbor 交付（S 第 6 节及图 6-1、6-2）](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/openPangu_sandbox_platform.md#L195) · [push_backpressure_service.py (`PushBackpressureService`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/buildkit/buildkit_api/app/services/push_backpressure_service.py#L14) · [Harbor 五节点 500 并发推拉设计说明书](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/design/sandbox/harbor%E7%89%B9%E6%80%A7%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L165) · [harbor_recovery.py (`verify_pod_mounts_and_redis_auth`)](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/harbor/harbor_recovery.py#L817)

---

## 7. AutoTango 知识库映射、RLFSIR 投影边界与权威源码索引

为了将 `openPangu-RL-system` 与 `openPangu-sandbox-system` 在五百卡超节点与十万级异构沙箱上沉淀的工程规律纳入 AutoTango 的强化学习全栈优化体系（详见 [4.1 总体架构与全栈统一 IR](../04-rsi-architecture/01-overview-and-fullstack-ir.md)、[4.2 全栈知识库、Atom 与 7-Slot 护栏](../04-rsi-architecture/02-knowledge-base-and-guards.md) 与 [6.3 RL 基准套件 R01–R05](../06-benchmarks/03-rl-r01-r05.md)），AutoTango 在 `autotango/assets/training/seeds/openpangu/rl_atoms.json` 与 `rl_lessons.json` 中固化了 **16 条全栈系统原子（`ATOM-PANGU-RL-01..16`）**、**8 条经 232 个上游源码锚点校验的防呆经验教训（`LL-PANGU-RL-001..008`）**、**33 个本地证据索引（`evidence_ids`）** 以及 **8 个专职护栏契约（`guard_pangu_rl_*`）**。

在阅读与使用这批知识资产时，必须清晰把握 **`RLFSIR` 本地字段投影与上游分布式运行时语义的边界**：
1. **5 槽 `RLFSIR` 投影覆盖度**：16 条 Atom 共定义 `29` 项结构化编辑，投影在 `autotango/rl/contracts.py` 中 `RLFSIR`（`RolePlacementIR`、`WeightRefitIR`、`RolloutEngineIR`、`TrainUpdateIR`、`MemoryLifecycleIR`）的 `13` 个真实字段上。例如 `ATOM-PANGU-RL-01/02` 投影至 `rollout.multi_pd`、`rollout.prefix_cache`、`rollout.lpt`；`ATOM-PANGU-RL-03` 投影至 `train.npu_deterministic`、`train.rollout_is_corr` 并跨层关联算子精度原子 `KIR-GENE-AP02_BF16_FP16_CANCELLATION_FP32_ACCUM`；`ATOM-PANGU-RL-07/08/09` 投影至角色 Rank 拆分、`refit.transport = "hccl"`、`refit.bucket_count = 2` 与 `memory.optimizer_offload = True`；沙箱侧 `ATOM-PANGU-RL-11..16` 统一投影至 `train.sandbox_fusion = True`（及多轮掩码 `train.multi_turn_mask = True`）。
2. **本地 `R01–R05` 校验矩阵与小拓扑互斥真相**：在本地 `R01–R05` 任务上检验字段合法性、模拟器等价性与既有 30 条通用 RL 护栏时，单条通过数分别为 `13, 16, 16, 15, 14`（无既有护栏时为 `15, 16, 16, 15, 16`）——其中 `R01` 仅单卡、`R05` 为独立解码器，故正确拦截 `Multi-PD`；`R04` 锁定双路 TP 放置，故正确拦截单卡角色拆分。在双卡任务 `R02` 与 `R03` 上遍历全部 `120` 个无序 Atom 组合对，**`118 / 120` 对完全兼容且交换应用顺序结果一致**；唯一互斥的两对正是 `(01, 07)` 与 `(02, 07)`——因为在双卡最小拓扑上，`ATOM-PANGU-RL-07` 将 `actor=(0,)` 与 `rollout=(1,)` 拆开后仅剩 `1` 张推理卡，无法再在本地启用需要 $\ge 2$ 推理 Rank 的 `Multi-PD`（而在 512-die 超节点上，推理池本身拥有数百 die，两者天然协同共存）。
3. **独立 Schema 与运行时回放边界**：`RLFSIR` 中的布尔与整数槽位仅表达高层策略骨架（例如 `rollout_is_corr = True` 或 `sandbox_fusion = True` 并不能让本地长度模拟器自动推演出 `tis_sc` 残差尾质量、`R6` 批次优先转账、显式 `0` 卡超分 `>10x` 或 `conntrack` 满表丢包率）。当前这批种子采用独立的 `autotango.openpangu.*` Schema 组织，8 个 `guard_pangu_rl_*` 定义了接入生产编排器与离线轨迹回放器时必须逐项核验的完整跨层不变式。

```mermaid
flowchart LR
    UP1["openPangu-RL-system @ ae04a9914ff7 (1053条目 / 821 Python文件实仓核验)"] --> SEED["openPangu RL 种子库 · 16条 ATOM-PANGU-RL-01..16 + 8条 LL-PANGU-RL-001..008 (232个源码锚点)"]
    UP2["openPangu-sandbox-system @ 95ff7d486f4d (1751条目 / 919 Python文件实仓核验)"] --> SEED
    SEED --> IR["RLFSIR 5槽本地投影 (placement / refit / rollout / train / memory 共13字段29项编辑, R02/R03 118/120对兼容)"]
    SEED --> GRD["8个跨层护栏契约 guard_pangu_rl_* (门控信用回滚、跨叶去重、版本清KV、0键绑卡、conntrack与推送滞回)"]
```

**表 7-1：openPangu Agentic RL 与异构沙箱技术向 AutoTango 知识库资产全量映射总表**

| Atom 编号（省略通用前缀 `ATOM-PANGU-RL-`） | 所属层级 | `RLFSIR` 本地字段编辑 | 关联教训与护栏（`LL-PANGU-RL-*` / `guard_pangu_rl_*`） | 核心证据标签（`evidence_ids`） | 上游实测收益或核心工程验收判据 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `01-BULK-TAIL-HETEROGENEOUS-PD-POOLS` | `parallel` | `rollout.multi_pd=True`, `rollout.prefix_cache=True` | `001` · `..._tail_credit_and_turn_boundary` | `RL-TAB-3-1`, `RL-TAIL-CREDITS` | 505B 同规模吞吐：**Coder +53.1%**, **Skills +49.5%**, **Office +29.5%**（`384+128=512 die`, `576+64=640` 信用） |
| `02-HISTORICAL-COST-LPT-R6-DYNAMIC-MIGRATION` | `sched` | `rollout.lpt=True`, `rollout.multi_pd=True` | `001` · `..._tail_credit_and_turn_boundary` | `RL-FIG-3-2`, `RL-TAIL-CREDITS` | `Recall@10% >= 70%` 步均节时 **10%–11.5%**；92B 陈旧度 **-25.6%**；旧批优先+锁内转账失败双向回滚 |
| `03-STRONG-CONSISTENCY-TOPK-SCORE-CENTERING` | `kir` | `train.npu_deterministic=True`, `rollout_is_corr=True`, `multi_turn_mask=True`（关联 `KIR-GENE-AP02...`） | `002` · `..._unique_response_and_score_alignment` | `RL-SC-92B` | `batch-invariant` + `HCCL STRICT` + `top_k=32` 未重归一头与残差尾质量中心化；92B 奖励峰值 **+10.7%** |
| `04-ASYNC-MULTI-TURN-GATEWAY-SSE-RESUME` | `comm` | `train.multi_turn_mask=True`, `rollout.prefix_cache=True` | `003` · `..._terminal_reward_and_timeout_budget` | `RL-GATEWAY-RESUME` | 三协议归一、外层会话哈希+内层最少在途 Ray SSE 解析、扣预算续发（上限含首试 3 次）与 `claim` 仲裁 |
| `05-TRAJECTORY-TREE-ROLLOUT-DEDUP-SESSION-LOSS` | `graph` | `train.multi_turn_mask=True` | `002` · `..._unique_response_and_score_alignment` | `RL-TREE-SESSION` | $O(N)$ 冻结增量树、共享助手首次认领（兄弟链 `loss_mask=0`）、`rollout_id` 一票基线与 $w_i(B/R)$ 会话归一 |
| `06-ADAPTIVE-TIMEOUT-OVERSAMPLING-CANCEL` | `sched` | `train.multi_turn_mask=True`, `train.sandbox_fusion=True` | `003` · `..._terminal_reward_and_timeout_budget` | `RL-TAB-2-1`, `RL-K-OF-M` | 505B 时限 `~9000->10900 s` 奖励 **`0.52->0.63`**（`>5%` 扩容并跳更）；`16-of-20` 省时 **22.7%**，真实结算才退信用 |
| `07-ASYNCFLOW-TQ-STALENESS-ROLE-PLACEMENT` | `parallel` | 最小演示拆分 `actor=(0,)`, `rollout/ref=(1,)`, `refit.transport="hccl"` | `004` · `..._versioned_refit_and_pool_ownership` | `RL-TAB-4-1` | 92B @ 910C 每 die 吞吐：Reasoning **1.8x**、Coder **+31%**（扩至 256 die 近线性）；严格四重交集算可消费整组 |
| `08-FLEXFETCH-MULTIVERSION-CHECKPOINT-ENGINE` | `comm` | `refit.transport="hccl"`, `refit.bucket_count=2` | `004` · `..._versioned_refit_and_pool_ownership` | `RL-FIG-4-2` | 3 槽锁页主存缓存 + `Mooncake TransferEngine` 拉取 + 组内 HCCL 广播 + 清旧 KV，端到端吞吐 **+5%** |
| `09-FLEX-POOL-INVENTORY-ELASTIC-SWITCH` | `sched` | `memory.optimizer_offload=True` | `004` · `..._versioned_refit_and_pool_ownership` | `RL-FLEX-POOL` | 固定池+分进程共卡弹性池双阈值切换，92B 6 步均时：**CodeQA -27.7%**、**HarborQA -30.4%** |
| `10-MULTI-REWARD-PIPELINE-OPD-TEACHER-POOLS` | `graph` | `train.sandbox_fusion=True`, `train.multi_turn_mask=True` | `003` · `..._terminal_reward_and_timeout_budget` | `RL-REWARD-ROUTES` | 单非空标签校验、黑盒 `success` 与故障 `0` 分分离、异构教师池（96/512 die）去补齐散射写回 `opd_rl_mixed_gspo` |
| `11-100K-FIVE-CLASS-HETEROGENEOUS-SANDBOX` | `graph` | `train.sandbox_fusion=True`, `train.multi_turn_mask=True` | `005` · `..._runtime_readiness_and_npu_release` | `SB-FIVE-RUNTIMES` | 生产近 **10 万并发在线沙箱**；ARM / NPU / 鸿蒙 HDC 双探 / Windows `boot_id` / MicroVM `envd` 统一抽象 |
| `12-NPU-SHARED-OVERSUBSCRIPTION-ON-DEMAND-BINDING` | `sched` | `train.sandbox_fusion=True` | `005` · `..._runtime_readiness_and_npu_release` | `SB-FIG-3-3`, `SB-FIG-3-4`, `SB-ZERO-CARD`, `SB-CARD-COORDINATION` | 同一昇腾键 `requests=0, limits=0` 常驻编译+按需绑卡；CodeAgent **在线超分 `>10x`、NPU 利用率 `>8x`**（950DT `104:8`） |
| `13-SHARDED-CONTROL-PLANE-QUOTA-WATCH-WARM-CLAIM` | `sched` | `train.sandbox_fusion=True` | `006` · `..._shard_epoch_and_claim_ownership` | `SB-FIG-4-1`, `SB-FIG-4-4`, `SB-QUOTA-3-PLUS-1`, `SB-CLAIM-CAS`, `SB-DRAIN-204800`, `SB-FIG-9-1` | 模拟集群 **20 万活跃记录**；`F/H` 打分、PG 事务锁配额、滚动窗口排空、热池 CAS 认领与 `X-Omni-Plane-Id` 灰度 |
| `14-SIGNED-DATA-PLANE-SDK-CONNTRACK-BUDGET` | `comm` | `train.sandbox_fusion=True` | `007` · `..._route_lifetime_and_conntrack_budget` | `SB-ROUTE-EXPIRY`, `SB-CONNTRACK-50PCT`, `SB-SDK-V181` | 路由 $\le 20\%$ 单飞预刷新、Ingress 零宽限校验；按 50% `conntrack` 预算跑通 1,000 箱 **80 万轮零失败**（规避 83.5% 满表故障） |
| `15-BUILDKIT-AFFINITY-BACKPRESSURE-LOCAL-HARBOR` | `sched` | `train.sandbox_fusion=True` | `008` · `..._push_backpressure_and_image_readiness` | `SB-BUILD-PLAN`, `SB-FIG-6-1`, `SB-FIG-6-2`, `SB-HARBOR-C500`, `SB-HARBOR-RECOVERY` | 容量归一化 P2C / 大层亲和、待推送达上限减半构建槽至归零恢复；5 节点本地 Harbor **Push 74.2 / Pull 68.8 Gbps** |
| `16-BRIDGE-SERVICE-LEASE-AND-TUNNEL-DRAIN` | `comm` | `train.sandbox_fusion=True`, `train.multi_turn_mask=True` | `007` · `..._route_lifetime_and_conntrack_budget` | `SB-FIG-8-2`, `SB-FIG-8-3` | `briged-service` `frpc` 出站端口在线核验后注册 `LiteLLM` + 7 天 TTL 托管巡检；SDK `/ws/tcp` 写半关闭 `60 s` 排空 |

**上游权威技术报告与源码索引**

- **`openPangu-RL-system`（固定基线提交 `ae04a9914ff7889c16ffbfb39e20e68e40f4917e`）**
  - 仓库主页与技术报告：[openPangu-RL-system AtomGit 仓库](https://atomgit.com/openpangu/openPangu-RL-system) · [《openPangu 基于昇腾 A3 超节点的 Agentic RL 实践》](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/agentic-rl-ascend-supernode-practice.md#L1) · [A3 部署并行指南 (`deploy.md`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/docs/zh-CN/deploy.md#L17)
  - 异构 PD 与慢轨迹迁移：[505B Coder 512-die 异构配置](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/tests/system_tests/e2e/pangu_505b/coder_harbor_bf16/config_harbor_async_512die_hetero.yaml#L487) · [pd_domain_groups.py](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/verl_adapt/pd_separate/pd_domain_groups.py#L276) · [local_dataflow.py (`move_billing` & `_maybe_migrate`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/timely_agent/timely_data_flow/local_dataflow.py#L182)
  - 多轮网关、轨迹树与 TIS-SC：[backends.py (`VllmHttpBackendPool`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/gateway/backends.py#L207) · [trajectory_tree.py](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/trajectory_manager/trajectory_tree.py#L409) · [score_centering.py (`tis_token_loss`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/utils/score_centering.py#L103)
  - 超时超采、OPD 混合奖励与 AsyncFlow/FlexFetch：[pool.py (`freeze_group`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/timely_agent/data_pool/pool.py#L669) · [505B 混合教师配置 (`multi_reward.yaml`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/config/multi_reward/505b/mix_teachers/multi_reward.yaml#L1) · [tq_mgr.py (`get_data_usable_set`)](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/async_flow/utils/transfer_queue/tq_mgr.py#L1505) · [flexfetch_checkpoint_engine.py](https://atomgit.com/openpangu/openPangu-RL-system/blob/ae04a9914ff7889c16ffbfb39e20e68e40f4917e/omni_rl/rl/async_flow/utils/checkpoint_engine/flexfetch_checkpoint_engine.py#L59)
- **`openPangu-sandbox-system`（固定基线提交 `95ff7d486f4d707fbb8a070b18f4bb7021d64d3c`）**
  - 仓库主页与架构白皮书：[openPangu-sandbox-system AtomGit 仓库](https://atomgit.com/openpangu/openPangu-sandbox-system) · [《openPangu 沙箱平台架构与工程实践》](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/openPangu_sandbox_platform.md#L1)
  - 五类运行时与 NPU 共享卡超分：[src/env_sdk/controlplane.py](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/env_sdk/controlplane.py#L477) · [NPU 沙箱共享卡指南](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/reference/sdk/npu-sandbox-shared-card-guide.md#L140) · [workload_factory.py](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/sandbox/workload_factory.py#L287)
  - 分片控制面、热池与长稳报告：[placement.py](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/domain/placement.py#L712) · [runtime_cleanup_drain.py](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/app/runtime_cleanup_drain.py#L89) · [launcher_runtime_pool.py](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/src/controlplane/integrations/launcher_runtime_pool.py#L820) · [配额测试报告](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/reports/testing/sandbox-quota-test-report.md#L337)
  - 客户端 `conntrack`、桥接隧道与 BuildKit/Harbor：[client-conntrack-capacity.md](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/sdk/docs/client-conntrack-capacity.md#L7) · [briged-service/README.md](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/briged-service/README.md#L416) · [sdk/docs/tcp-tunnel.md](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/sdk/docs/tcp-tunnel.md#L13) · [push_backpressure_service.py](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/buildkit/buildkit_api/app/services/push_backpressure_service.py#L14) · [Harbor 特性设计说明书](https://atomgit.com/openpangu/openPangu-sandbox-system/blob/95ff7d486f4d707fbb8a070b18f4bb7021d64d3c/docs/design/sandbox/harbor%E7%89%B9%E6%80%A7%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6.md#L165)
