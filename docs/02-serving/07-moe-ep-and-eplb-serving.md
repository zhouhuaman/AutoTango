# 2.7 大规模 MoE 专家并行与 EPLB

承接 [2.6 单卡 8B 与双卡 14B Dense 实战](06-single-and-dual-card-dense.md)，本章专论大规模 MoE 在线推理：Large-Scale EP、动态热专家均衡（EPLB）、双路径 AllGather/AllToAll 保图策略、专家卸载与 TBO 重叠。

## 大规模 MoE 专家并行

### 专家容量与路由

#### 解决什么问题

Qwen3-30B-A3B 有 48 层、隐藏宽度 2048、32 个 Q 头、4 个 KV 头、128 个专家，每 token 选 8 个，专家中间宽度 768。按该无偏置配置，专家权重每层 $128\times3\times2048\times768$ 个，48 层 BF16 恰为 54 GiB。再加注意力、路由器、归一化及独立词表，共 30532122624 个参数，约 56.87 GiB。激活约 3B 参数不能用来估算权重容量。

#### 原理与机制

稳态档并发 64，输入 128、输出 512。每位置 96 KiB，整批 KV 为 3.75 GiB。DP2 每卡若放 32 条，KV 为 1.875 GiB，权重加 KV 已达 58.75 GiB，图和工作区余量很小。若按 EP2 均分专家并复制其余权重，每卡约 29.87 GiB。还需为 AllToAll 缓冲、路由索引和热点复制留空间。

```mermaid
flowchart LR
    X["本地 token"] --> G["TopK 路由"]
    G --> A["按目的卡分组"]
    A --> D["Dispatch"]
    D --> M["专家分组矩阵乘"]
    M --> C["Combine"]
    C --> Y["逆置换和加权"]
```

#### 适用场景与边界

按驻留专家数算权重，按真实 top-k 行数算派发。活跃参数少不能推出单卡能装下全部权重。

#### 框架中的使用方式

对照模型的 `--tensor-parallel-size 2` 和 `--tensor-parallel-size 2 --enable-expert-parallel`，先检查每层本地专家数、路由权重和总派发行数，然后再计时。下述当前框架配置与 S11 历史版本分开使用。

> **官方参考文档**：[模型配置](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen3-30B-A3B.md) · [昇腾MoE部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_30b_a3b.mdx)

### 大规模 EP 通信组

#### 解决什么问题

扩展到 8 个专家 rank 后，一次派发跨越的链路可能从机内变成跨机。

#### 原理与机制

在 `--tensor-parallel-size 2 --enable-expert-parallel` 的双卡实验中，注意力权重按头切，专家按完整专家切。进入 MoE 前先弄清每个逻辑 token 有几个副本。若输入仍在两个 TP rank 上复制，不能把同一行作为两条不同请求再次派发。扩到多机时要分别列出 TP 组、DP 服务地址、专家组成员和各组的本地 rank。分离部署的 P 与 D 各自组网，再连接 KV 交接通道。

```mermaid
flowchart TB
    R["服务路由"] --> D0["注意力组 0"]
    R --> D1["注意力组 1"]
    D0 --> T["去除重复行，生成目的 rank"]
    D1 --> T
    T --> E0["专家分片 0"]
    T --> E1["专家分片 1"]
    E0 --> C["按源 rank 与行号归并"]
    E1 --> C
```

以 8 个专家 rank 均匀分 128 个专家为例，每卡每层 16 个，48 层专家权重约 6.75 GiB。若全组一轮 64 个唯一 token，每个 top-8，按逐份发送完整 BF16 向量计算，派发载荷为 $64\times8\times2048\times2=2$ MiB。均匀独立落点时约 1.75 MiB 跨 rank，回收再计一次。按目的卡合并重复载荷、压缩传输和元数据都会改变实际字节。

#### 适用场景与边界

重复 token 先确认所有权，链路估算按最大接收 rank 计。

#### 框架中的使用方式

vLLM 双卡对照用 `--tensor-parallel-size 2 --enable-expert-parallel`，扩展前在 A2 分别测试机内 HCCS 和机间 RDMA。每台将 `HCCL_IF_IP` 设为本机通信地址，`HCCL_SOCKET_IFNAME` 与 `GLOO_SOCKET_IFNAME` 对齐可达网卡，用与部署相同的 rank 排列测试小包、长提示和不等长分片。记录每卡最大接收量与最慢完成时间。多机例程里的 A3 节点数量和网卡名需要按实际拓扑重算。

> **官方参考文档**：[分布式服务](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/large_scale_ep.md) · [30B部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen3-30B-A3B.md) · [专家并行](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/expert_parallelism.mdx) · [多机配置](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/multi_node_deployment/multi_node.mdx)

### S11 双路径保图

#### 解决什么问题

AllToAll 的动态 split 回到 CPU 会在捕获区引入同步。

#### 原理与机制

```mermaid
flowchart TB
    X["路由 top-8 和分组计数"] --> S["小批固定容量"]
    X --> L["大批不等长分片"]
    X --> F["支持融合通信的设备与形状"]
    S --> A["AllGather 后筛选本地行"]
    L --> V["AllToAllV 交换分片"]
    F --> M["MC2 Dispatch 与 Combine"]
    A --> G["专家分组矩阵乘和还原"]
    V --> G
    M --> G
```

| 路径 | 每步处理 | 对图回放的影响 |
|---|---|---|
| AllGather | 先收齐输入，目标卡挑本地专家，合并部分输出 | 数据冗余，固定容量易预分配。EP2 两卡各有 32 行时，每卡再收 128 KiB 原始激活 |
| AllToAllV | 对目的 rank 计数、前缀和、打包、交换、按专家分组，回程逆置换 | 偏斜会扩大最忙卡的接收区。若动态 split 长度要取回主机，捕获边界就会中断 |
| MC2 | Dispatch/Combine 算子处理通信、路由元数据和重排，配合分组矩阵乘 | 需匹配通信域、缓冲、量化格式与算子支持。检查无有效行和填充行掩码，单测每个方向的时间 |

#### 适用场景与边界

S11 的历史实现按当步 token 数分流，大于 64 走 All-to-All，至多 64 走 AllGather，日志出现 8192 和 64 两档。后一条路径避免在图中取回动态 split。64 是实验阈值，非设备常数。投机时 32 条各验证 3 行已达 96，必须按实际 token 重判。报告没有逐核轨迹证明使用了 MC2 或某个 AllToAllV 变体。

#### 框架中的使用方式

SGLang 的实验性 `ascend_ops` 可以区分 P 与 D。以下为对应参数片段，`low_latency` 是 SGLang 的后端选项，不能由名字反推为 S11 使用的内核。选择 `ascend_fuseep` 时另有与 EPLB 互斥的限制。

```bash
--tp-size 2 --ep-size 2 --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}'
```

> **官方参考文档**：[通信方法](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/moe_comm_method.py) · [MC2与派发器](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/token_dispatcher.py) · [ascend_ops参数](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx) · [EP后端](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/expert_parallelism.mdx)

### EPLB 热专家均衡

#### 解决什么问题

专家总数均分后，热专家仍可能聚在一张卡上。

#### 原理与机制

```mermaid
sequenceDiagram
    participant R as 路由器
    participant P as EPLB 控制面
    participant W as 异步搬移
    participant N as 各 rank
    R->>P: 按物理专家上报实际执行行数
    P->>P: 聚合滑窗并计算新布局
    P->>W: 复制变动权重及量化尺度
    R->>N: 当前步仍使用旧映射
    W-->>N: 所需缓冲已就绪
    N->>N: 同一安全边界发布新映射
    N-->>R: 下一步使用新版本
```

Model Runner V2 在上游控制面维护窗口、策略、放置与重排事务。Ascend 负责实际执行量采集、量化权重视图及异步搬移，优先走 HIXL，条件不足时走 Gloo 主机中转。分别记录逻辑专家编号、物理副本、目的 rank 和版本号。Dispatch 用旧映射而 Combine 用新映射可能把结果加到错误行。更新失败时继续使用上一版，等旧读者退出再复用缓冲。

#### 适用场景与边界

若迁移暴露 18 ms，每步节省 0.3 ms，布局至少保持 60 步才能抵消一次停顿。若域每 40 步变一次，200 步滑窗反映的是五个域段的混合，更新可能追不上漂移。把同一拓扑、相同图与预算下的静态、动态两组对齐，比较最忙卡行数和步时，分开报告预测均衡度与实测收益。当前 A2 要求冗余为 0，允许移动既有专家，不可照搬其他平台的复制配置。

#### 框架中的使用方式

```bash
# 当前 A2 指南下的参数片段，前提是模型和量化组合支持 EPLB
--tensor-parallel-size 2 --enable-expert-parallel --enable-eplb \
  --eplb-config.num_redundant_experts 0 \
  --eplb-config.window_size 200 --eplb-config.step_interval 200
```

> **官方参考文档**：[EPLB指南](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/expert_parallelism_load_balancer.md) · [V2迁移事务](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/model_runner_v2_eplb.md) · [SGLang组合限制](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)

### 专家权重卸载

#### 解决什么问题

冷专家长驻设备会挤占活跃 KV，每次缺失又要传回数 MiB。

#### 原理与机制

```mermaid
flowchart LR
    G["当前层所需专家集合"] --> K["检查设备槽"]
    K -->|"命中"| M["本地分组矩阵乘"]
    K -->|"缺失"| H["主机权重和尺度"]
    H --> B["等旧读者结束再换入"]
    B --> M
    M --> S["各波部分结果相加"]
```

30B-A3B 每个 BF16 专家每层 9 MiB，每层只驻留 16 个时，48 层共 6.75 GiB。若某层需要 25 个不同专家，驻留槽全命中 16 个也至少要读 9 个，按 25 GB/s 需 3.40 ms。不能用每 token 只激活 8 个来推算整批的唯一专家数。SGLang 昇腾 Paged Experts 的 eager 路径由 CPU 规划 LRU，超出槽数时分波累加。主机需要覆盖全部分页专家，先按指南统一 ND 格式。

#### 适用场景与边界

vLLM-Ascend 的 `--additional-config '{"expert_offload_config":{"enabled":true,"num_device_experts":84}}'` 属于单卡 950 的指定 MXFP 模型路径，禁用 EP/EPLB。Prefill 跨层复用两块缓冲，Decode 按需取权重。图捕获按填充后行数乘 top-k 检查槽位。12 行乘 6 需 72 槽，在 84 以内，16 行需 96 槽就会超限。可选 DSpark 专家池会限制候选集合，应独立评估准确率。

#### 框架中的使用方式

```bash
SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1 sglang serve --model-path /models/moe \
  --device npu --tp-size 1 --moe-a2a-backend none --disable-shared-experts-fusion \
  --enable-paged-experts --paged-experts-num-resident 16 \
  --disable-prefill-cuda-graph --disable-decode-cuda-graph
```

> **官方参考文档**：[专家卸载](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/moe_expert_offload.md) · [Ascend分页专家](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/paged_experts.mdx) · [通用分页说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/paged_experts.mdx)

### DynTRA 负载均衡

#### 解决什么问题

两个解码副本各跑 16 条，历史读取量可能相差四倍。

#### 原理与机制

按请求所占 KV 块数估算各解码副本的历史读取量。调整准入或暂停部分序列时保留原页归属，避免把调整调度顺序变成跨卡迁移。

```mermaid
flowchart LR
    D["各 D rank 上报本地快照"] --> P["按 KV 块数估负载"]
    P --> A["本地准入或继续执行"]
    P --> B["保留 KV 并暂停"]
    B --> R["在原 rank 恢复"]
```

#### 适用场景与边界

旧 `enable_balance_scheduling` 按上一步收集的运行数判断。若上限 16，快照 [16,8] 的最大值等于上限，各 rank 都暂停从等待队列准入，已有请求仍运行。重构将全局未完成判断接入引擎钩子，保留调度门控语义。该机制从 v0.33.0 起标为弃用。两者处理请求负载，EPLB 处理层内专家负载，监控指标要分开。

#### 框架中的使用方式

两个 D rank 各跑 16 条请求，每条分别有 32 和 8 页。按请求数看完全均衡，历史读取却约为 512 对 128 页。DyntraLB 在单机、内部 DP 大于 1 的分离 Decode 上，汇合运行与可准入请求快照，调整本地执行集合。暂停仍占 KV，不能靠它解除页池耗尽。D 端保留 `kv_role="kv_consumer"`，附加 `--additional-config '{"scheduler_config":{"dyntra_lb_config":{"enabled":true}}}'`，复测暂停时长与长请求 E2E。

> **官方参考文档**：[DyntraLB](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/dyntra_lb.md) · [旧调度器重构](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/balance_schedule_refactor.md) · [调度选项](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/additional_config.md)

### TBO 与 16-AIV 配额

#### 解决什么问题

派发和回收若串行排在 GMM 两侧，两批要多等一轮通信。

#### 原理与机制

```mermaid
sequenceDiagram
    participant C as 通信流
    participant F as 专家计算流
    C->>F: 微批一派发完成
    par 计算一
        F->>F: 第一组专家矩阵乘
    and 派发二
        C->>C: 第二组 token 到达
    end
    F-->>C: 微批一结果可回收
    par 回收一
        C->>C: 逆置换与回收
    and 计算二
        F->>F: 第二组专家矩阵乘
    end
    F-->>C: 交付微批二结果
    C->>C: 回收二并按请求顺序合并
```

将 64 行拆为两个 32 行微批，每批的派发、计算、回收假设为 0.4、1.2、0.4 ms。串行 4.0 ms，按图理想重叠为 $0.4+1.2+1.2+0.4=3.2$ ms。若拆小与资源争抢让每批计算变成 1.7 ms，总时长变成 4.2 ms。输入、输出和路由索引都需双缓冲，归并等两个完成事件。

#### 适用场景与边界

Two-Batch Overlap 只有在通信尾缩短超过计算减速时才有收益。16-AIV 是设计约束，不能当作硬件常数。

#### 框架中的使用方式

[本地 S11 设计记录](../06-benchmarks/04-serving-s01-s13.md) 提出 `<=16-AIV` 通信配额。可在能控制通信核数的实现中扫 8、12、16，比较通信尾、GMM 时长与总步时。守卫实际排除的是 64 AIV 忙等、同步主机迁移等已知模式，没有自动证明每个内核都满足 16 核上限。SGLang Ascend 支持表把 `--enable-two-batch-overlap` 标为 Planned，A2 上 DeepEP 也不能照搬 `HCCL_OP_EXPANSION_MODE=AIV`。S11 未验证 TBO 或这个配额的独立收益。vLLM 另有面向 A2 eager、AllGather、W4A8 Prefill 的 `ffn_dual_overlap.py`，在 MoE 内将计算与上一微批 ReduceScatter 重叠，使用独立 SDMA 流。它与 SGLang 的全步 TBO 开关适用范围不同。

> **官方参考文档**：[TBO支持状态](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx) · [通信和图桶约束](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx) · [FFN重叠实现](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/ffn_dual_overlap.py)

### S11 四域首差

#### 解决什么问题

稳态占一半权重，四个 Prefill 域各占 1/8。并发 64 的解码轮最多产生 $64\times8=512$ 份专家分派。定义两卡偏斜 $\sigma=|n_0-n_1|/(n_0+n_1)$，则最忙卡接收比例为 $(1+\sigma)/2$。若 $\sigma=0.68$，最忙卡处理 84%，按行数线性估计比均分慢 1.68 倍。这里用的是构造的偏斜场景，实际小矩阵效率和网络路径还会改变结果。

#### 原理与机制

[报告 B](../06-benchmarks/04-serving-s01-s13.md) 的正式实验在同一对 910B2 上使用 vLLM 与插件 0.18.0。A 为 TP2、eager、4096。B 以 TP2 做注意力，EP2 分专家，开启图、8192 预算和动态 EPLB。最初 8 个冗余槽的尝试已撤销，正式 B 共 2 个额外物理槽，每卡 $(128+2)/2=65$ 个。每卡每层多 1 个专家，48 层另占 432 MiB。该历史配置不能作为当前 A2 启动模板。

| 场景 | 输入与 gate 先验 | 原始倍率 | 最低 token 一致率 | A1/B1 首项一致 | 整条相同 |
|---|---|---:|---:|---:|---:|
| steady | 384 条 128→512，无偏置 | 3.2918× | 76.63% | 91.41% | 24/384 |
| domain0 | 192 条 2048→64，无偏置 | 1.5719× | 82.15% | 88.54% | 113/192 |
| domain1 | 同长度，按专家序号施加对数偏置 | 1.5457× | 26.94% | 25.00% | 32/192 |
| domain2 | 双峰中心 12 和 37 | 1.5553× | 42.10% | 38.02% | 46/192 |
| domain3 | 每波移动 21 个专家位置 | 1.5952× | 37.35% | 39.58% | 49/192 |

四域均 c32，施加的是 gate logits 先验，真实 top-8 直方图需另测。四域 GM 1.5669×，与稳态合成原始 2.2711×，**S11 一致性 FAIL，无有效加速倍率**。两次同配置复测分别完全一致，domain1 却有 144/192 条一开始就分歧。76 条权重更新完成、264 条同卡重复放置候选日志包含多进程重复，不能按日志条数推算成功迁移率。

```mermaid
flowchart LR
    I["冻结相同前缀与专家布局"] --> T["逐层比 gate 与 top-8"]
    T --> M["核对逻辑到物理编号"]
    M --> P["核对派发与逆置换"]
    P --> S["比较加权归并和残差"]
    S --> E["逐项恢复 EPLB 与图"]
```

#### 适用场景与边界

一次可复查的消融应固定图、预算和通信后端，先只改专家放置，再只改是否迁移。逐层保存每卡接收行数、重复和遗漏的源行、空专家、权重版本与首个分歧处的 logits。首项已错时，后续生成放大无法解释起因。

#### 框架中的使用方式

以 `--tensor-parallel-size 2 --enable-expert-parallel` 固定基线，分轮改变重排策略，在首个不同 token 回查派发索引。

> **官方参考文档**：[专家放置](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/expert_parallelism_load_balancer.md) · [重排观测](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/model_runner_v2_eplb.md) · [首差定位](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/msprobe_guide.md)
