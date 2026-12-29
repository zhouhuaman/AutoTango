# 2.5 vLLM-Ascend 与 SGLang 架构对照

[上一章](03-graph-capture-and-async-sched.md)讨论了如何重用图和历史状态。如果现在多给一张卡，应该把矩阵切成两半，还是再起一个完整副本？以 S10 为例，作决定前先算单卡能否容纳模型和最长请求，再算每轮有多少次跨卡等待。测量时还要确保两种执行方案给用户返回了相同的结果。

## 技术点全景关系与组合决策

横向对照先固定请求和到达方式，再决定优化哪个执行环节。S07、S08 是各自的饱和对照，S10、S11 的正确性结果决定倍率能否采用。

```mermaid
flowchart TB
    A["前端请求"] --> B["调度与页池"] --> C["图回放与融合"] --> D["14B 双卡"] --> E["专家派发"] --> F["状态提交"]
    C -.->|"依赖 requires"| X00["写槽和布局一致"]
    C -.->|"协同 synergy"| X01["FIA 与预热"]
    C -.->|"互斥 excludes"| X02["动态主机分支入整图"]
    D -.->|"依赖 requires"| X10["DP2 每卡能装全模"]
    D -.->|"协同 synergy"| X11["独立副本错峰排队"]
    D -.->|"互斥 excludes"| X12["两卡用尽后再做 TP2"]
    E -.->|"依赖 requires"| X20["所有 rank 同一映射"]
    E -.->|"协同 synergy"| X21["EPLB 平衡热专家"]
    E -.->|"互斥 excludes"| X22["动态回传 split 保整图"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| 图回放与融合 | 写槽和布局一致 | FIA 与预热 | 动态主机分支入整图 |
| 14B 双卡 | DP2 每卡能装全模 | 独立副本错峰排队 | 两卡用尽后再做 TP2 |
| 专家派发 | 所有 rank 同一映射 | EPLB 平衡热专家 | 动态回传 split 保整图 |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 单卡首字慢 | 先查队列再查 FIA 与分块 | 按请求拆 TTFT，禁止相加阶段 P99 |
| 单卡 8B 输出慢 | 图桶与调度重叠分轮验证 | S07、S08 分别核对输出和绝对速率 |
| 14B 双卡 | 先预算 DP2，再测 TP2 通信 | 固定总并发，S10 首差未过不可报有效倍率 |
| MoE 尾部或混合状态漂移 | S11 查派发映射，S12 查状态槽 | 按逻辑行逆置换，比较首个不同输出 |

## vLLM-Ascend · 技术点全景关系与组合决策

从 Scheduler 给出的每请求行数追到 NPUWorker 的写槽和任务参数。图模式看实际回放，跨卡路径看每个通信组的接收量。

```mermaid
flowchart TB
    A["Scheduler 新增行"] --> B["NPUWorker 块表"] --> C["ModelRunner 图分派"] --> D["FIA 或分页核"] --> E["TP 与 EP 汇合"]
    C -.->|"依赖 requires"| X00["固定缓冲与桶覆盖"]
    C -.->|"协同 synergy"| X01["异步刷新元数据"]
    C -.->|"互斥 excludes"| X02["图内同步取回长度"]
    E -.->|"依赖 requires"| X10["通信组顺序一致"]
    E -.->|"协同 synergy"| X11["细粒度 TP 与 EP"]
    E -.->|"互斥 excludes"| X12["单卡专家卸载叠加 EP"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| ModelRunner 图分派 | 固定缓冲与桶覆盖 | 异步刷新元数据 | 图内同步取回长度 |
| TP 与 EP 汇合 | 通信组顺序一致 | 细粒度 TP 与 EP | 单卡专家卸载叠加 EP |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 多行 Extend | FIA、分块和页表校验 | 逐行核对可见历史 |
| 均匀单行 Decode | 整图与适配分页核 | 核对工作区与图外耗时 |
| 专家偏斜 | 先 EP 再 EPLB | 收益必须覆盖搬移且版本一致 |

## SGLang · 技术点全景关系与组合决策

按请求索引跟踪缓存和运行批。树上的命中决定新增行，设备执行结果还要经反分词进程才能成为客户端事件。

```mermaid
flowchart TB
    A["TokenizerManager"] --> B["Scheduler 与 RadixCache"] --> C["运行批与图桶"] --> D["NPU 注意力与 MoE"] --> E["反分词与返回"]
    B -.->|"依赖 requires"| X00["命中路径引用"]
    B -.->|"协同 synergy"| X01["Chunked Prefill"]
    B -.->|"互斥 excludes"| X02["HiCache 同时禁用树"]
    C -.->|"依赖 requires"| X10["结果索引仍有效"]
    C -.->|"协同 synergy"| X11["重叠调度"]
    C -.->|"互斥 excludes"| X12["提前复用在途槽"]
    D -.->|"依赖 requires"| X20["读写布局匹配"]
    D -.->|"协同 synergy"| X21["MLA 分块"]
    D -.->|"互斥 excludes"| X22["不兼容的专家后端与 EPLB"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| Scheduler 与 RadixCache | 命中路径引用 | Chunked Prefill | HiCache 同时禁用树 |
| 运行批与图桶 | 结果索引仍有效 | 重叠调度 | 提前复用在途槽 |
| NPU 注意力与 MoE | 读写布局匹配 | MLA 分块 | 不兼容的专家后端与 EPLB |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 共享长提示 | 先测树命中再试分层缓存 | 独立输入单列零命中代价 |
| 滚动补位 | 运行批、图桶、异步结果索引 | 断连与 EOS 不得串槽 |
| 双卡吞吐停滞 | 先分离 TP 和独立双副本，再测图 | 固定模板、提交节奏与输出长度 |

## 请求入口与框架执行路径

### 两框架核心架构对照

#### 解决什么问题

相同的 32 路请求，第九步仍在 Prefill。先查谁在决定新增行，才能定位算子是否真的变慢。

#### 原理与机制

vLLM-Ascend 与 SGLang 都需要维护请求状态、模型执行状态和返回流。下表给出查代码时的入口。类名和进程划分随版本变化，定位时先从实际加载的后端追踪调用栈。

| 观察点 | SGLang-NPU 常见入口 | vLLM-Ascend 常见入口 | 要记录的事件 |
|---|---|---|---|
| 请求进入 | TokenizerManager | API 前端与异步引擎 | 分词结束、入队 |
| 形成批次 | Scheduler、Extend 与 Decode | EngineCore、Scheduler | 准入、分块、抢占 |
| 管理页面 | RadixCache、请求到槽位映射 | KVCacheManager、块表 | 获取引用、写入、回收 |
| 提交设备工作 | ModelRunner 与 NPU 图后端 | NPU Worker 与 ModelRunner | 命中图桶或回退 |
| 注意力 | AscendAttnBackend | Ascend Attention 后端 | 实际查询长度、掩码和 tiling |
| 采样与返回 | 采样器与 DetokenizerManager | 采样器与输出处理器 | 采样完成、首个有效 SSE 事件 |
| 多卡执行 | DP 控制和 TP 组 | 分布式执行器和专家组 | 小包归约、路由与负载偏斜 |

```mermaid
flowchart LR
    A["分词和入队"] --> S["调度器"]
    S --> M["批次元数据"]
    M --> N["设备执行和采样"]
    N --> D["增量反分词"]
    D --> E["流式返回"]
    N -->|"完成和剩余预算"| S
```

#### 适用场景与边界

若 NPU 采样结束很早，客户端却迟迟收不到首个字，按图逐段打时间戳。异步队列可以把 UTF-8 拼接、停止串处理和 SSE 编码移出调度线程。队列应有容量限制，按请求 ID、代次和输出序号恢复顺序。遇到慢客户端，应施加背压或按协议取消，不能让输出队列无限保留设备张量。断连后要继续处理已发出的设备事件，防止旧结果写进复用槽位。

#### 框架中的使用方式

以 32 路 2048→64 为例，一波提交 65536 个提示位置，8192 总预算下即使没有解码竞争，也至少需要 8 个满预算步。vLLM 的 Scheduler 把本轮新增 token 数和分配的新块交给 worker，Ascend 插件把它们编成设备批。SGLang 的 Scheduler 从等待队列和运行批组织 Extend 或 Decode，沿请求索引找到 KV 槽，结果交给反分词进程。定位第九步为何仍在 Prefill，先对照被调度的实际行数、剩余提示和缓存命中，随后才查内核。

vLLM 设 `--max-num-batched-tokens 8192`，SGLang 另记实际 Extend 行数，勿将请求上限等同于行预算。

> **官方参考文档**：[插件概览](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/overview.md) · [功能矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/support_matrix/feature_matrix.md) · [Ascend安装](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx) · [NPUWorker](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/worker.py) · [调度循环](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) · [ModelRunner](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/model_runner.py)

### 配置与环境变量模板

#### 解决什么问题

设备号、页长和预算只要有一处不一致，比较的就可能是两种并发容量。

#### 原理与机制

可见卡先限定进程能使用哪些设备，启动参数再确定并行组和页池。运行时指标的热更新不重建这些静态资源，切换拓扑需要另起进程。

```mermaid
flowchart LR
    E["启动前可见卡和通信环境"] --> P["解析并行组和静态配置"]
    P --> W["Worker 初始化并写运行配置"]
    W --> G["分配 KV 和捕获图"]
    W --> H["可热载的日志与指标级别"]
    H --> M["观察窗口和恢复"]
```

#### 适用场景与边界

32 条都保留 8192 位置需 36 GiB KV，另加 15.26 GiB 权重。若用 64 GiB 的 82% 作粗估，静态额度约 52.48 GiB，只多 1.22 GiB。两框架内存参数的扣减项不同，最终看启动日志的可分配 token、页数和最大并发。命令用于建立观测基线，不能由参数名推出两者具有相同资源。

#### 框架中的使用方式

```bash
# 单 API 进程监控，目录须独占且可写，沿用实际容器的可见卡编号
export ASCEND_RT_VISIBLE_DEVICES=0
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
vllm serve Qwen/Qwen3-8B --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 8192 \
  --block-size 128 --gpu-memory-utilization 0.92 \
  --additional-config '{"enable_cpu_binding":true,"runtime_config_hot_reload":true,"runtime_config":{"metrics":{"level":"basic"}}}'
```

`ASCEND_RT_VISIBLE_DEVICES` 决定可见设备，组合 `--device-ids` 时先核对逻辑与物理编号。`additional_config` 传递昇腾扩展，多个设置应合并成一个 JSON。启动时默认值叠加 `runtime_config` 会覆盖既有 `runtime/config/runtime_config.json`。开热载后可在运行文件中把 `metrics.level` 临时改为 `detail`，不要同时通过只改变内存的端点调级。更改 TP、KV 布局或图桶要重建执行环境。多 API 进程的指标目录由框架管理。

```bash
# 另起一轮 SGLang 对照，使用独立的服务环境
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --device npu \
  --attention-backend ascend --tp-size 1 --context-length 8192 \
  --max-running-requests 32 --page-size 128 --chunked-prefill-size 8192 \
  --mem-fraction-static 0.82
```

> **官方参考文档**：[additional_config](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/additional_config.md) · [runtime_config](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/runtime_config.md) · [env_vars](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/env_vars.md) · [设备选择](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/device_selection.md) · [NPU环境变量](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/environment_variables.mdx) · [SGLang参数](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/server_arguments.mdx)

### 约束采样与流式返回

#### 解决什么问题

一个 token 已生成，客户端仍可能在等完整字符或满足语法的片段。

#### 原理与机制

语法状态先给候选词表加掩码，采样后推进状态，反分词端再将可交付的字符封装成 SSE 事件。一个事件可以包含多个 token。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant F as 接口层
    participant S as 调度与采样
    C->>F: 模型名、消息和输出约束
    F->>S: 提示 ID 和语法状态
    S->>S: 合法词表掩码与采样
    S-->>F: 已确认的 ID 和结束原因
    F-->>C: 按序发送增量
    C->>F: 取消或读到结束
    F->>S: 回收请求和语法状态
```

#### 适用场景与边界

每个请求单独维护可接受下一项的语法状态，先屏蔽不合法候选再采样。投机拒绝只推进已确认的分支。若词表有 151936 项，32 行按位压缩的合法集合共 593.5 KiB，若逐项 1 B 则是 4.64 MiB。观察语法编译和掩码复制是否拖慢首字。推理模型还需指定匹配的推理解析器，限制最终答案与限制思考段的行为不同。遇到长度截断或中途断连，保留结束原因，完整接收后再做 schema 校验。S07、S08 的引擎计时不含这些开销。

#### 框架中的使用方式

同一 HTTP 请求送到两个服务时，先核对 `/v1/models` 的实际服务名、聊天模板和最大生成长度。下面是两套兼容前端都应按部署版本验证的 `/v1/chat/completions` 请求体。先用非流式验证约束，再单独开 `stream` 观察事件边界。

```json
{
  "model":"Qwen/Qwen3-8B",
  "messages":[{"role":"user","content":"用一个布尔字段 ok 表示是否收到了请求。"}],
  "temperature":0,"max_tokens":64,"stream":false,
  "response_format":{"type":"json_schema","json_schema":{"name":"receipt",
    "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},
              "required":["ok"],"additionalProperties":false}}}
}
```

> **官方参考文档**：[约束生成](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/structured_output.md) · [OpenAI接口](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/openai_api.mdx) · [结构化输出](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/structured_outputs.mdx) · [推理模型约束](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/structured_outputs_for_reasoning_models.mdx)

## 注意力与算子融合

### FIA 与分页注意力

#### 解决什么问题

同一张 PagedAttention 块表既能服务单行也能服务多行，误走单行路径会使因果范围出错。

#### 原理与机制

先检查批内每条请求本轮的查询行数。纯单行解码且页表、头维与数据类型受支持时，可以测试专用分页解码核。多行 Prefill、命中前缀后的 Extend、投机验证则需要支持多查询和正确因果对齐的路径，例如匹配版本的 `npu_fused_infer_attention_score`。FIA 也可以覆盖某些单行场景。分流条件应来自内核能力和实测时间。

同一步的主机长度、页表和写槽通常可以在层间复用。`tensor.shape` 多数时候只读元数据，真正要防的是在每层把设备长度张量 `.tolist()` 取回主机。以下上下文使用已提交的主机快照，混合模型另取各层自己的缓存视图。

```mermaid
flowchart TB
    M["读 q_lens 与块表"] --> D["每条单行且 PA 条件满足"]
    D --> P["按页遍历历史"]
    M --> F["多查询或混合批"]
    F --> I["FIA 核对累计长度与因果边界"]
    M --> L["MLA 压缩历史"]
    L --> Z["校验潜变量与 RoPE 的物理步长"]
```

#### 适用场景与边界

本例 `kv_lens` 包含新写入的位置，已移除填充行。若算子要求累计查询段末，还需对 `q_lens` 求前缀和。工作区可按最大允许形状预分配，跨流共享前必须等待上次使用结束。压缩掩码的尺寸取决于具体 sparse mode，不能把某个训练核的掩码直接传给推理核。

对 `q_lens=[1,3]` 和 `kv_lens=[129,515]`，累计查询末点是 [1,4]。后一个请求第一行只可见 513 个位置。vLLM 后端先检查 `using_paged_attention` 等条件再调用 `torch_npu._npu_paged_attention`。FIA 也可消费分页 KV，分页存储并不强制选择 PA。另一个容易混淆的选项是指南中的 FA3 测试路径，安装配套包后通过 `--additional-config '{"rl_config":{"enabled":true,"enable_training_consistency":true}}' --compilation-config '{"cudagraph_mode":"PIECEWISE"}'` 对齐训练与推理注意力。该 FA3 实现的 tiling 在主机侧执行，注意力留在图外，RoPE 用外部实现，滑动窗口不在支持范围内。

#### 框架中的使用方式

把以下检查放在 vLLM 注意力分派前，分别传单行和混合查询。

```python
class AscendStepAttentionContext:
    def __init__(self, q_lens, kv_lens, block_table, slot_mapping, paged_supported):
        self.q_lens = tuple(q_lens)
        self.kv_lens = tuple(kv_lens)
        assert self.q_lens and len(self.q_lens) == len(self.kv_lens)
        assert all(0 < q <= k for q, k in zip(self.q_lens, self.kv_lens))
        self.max_seq_len = max(self.kv_lens)
        self.block_table = block_table
        self.slot_mapping = slot_mapping
        self.single_query = paged_supported and max(self.q_lens) == 1
```

> **官方参考文档**：[FIA与PA分派](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/attention_v1.py) · [AscendAttnBackend](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py) · [NZ索引](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py) · [FA3训练推理一致性](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/flash_attention.md) · [后端选择](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/attention_backend.mdx)

### MLA 分形布局与索引

#### 解决什么问题

D 为 512 时，按每个 token 连续写 512 个元素会破坏分块读核的地址约定。

#### 原理与机制

```mermaid
flowchart LR
    subgraph P["页与分块"]
        D["512 维按 16 切分"] --> N["每页 32 块"]
        N --> B["页 2 块 5，共偏移 69 块"]
    end
    subgraph R["每块有 128 个槽"]
        B --> A["69 × 128 = 8832"]
        T["槽 3"] --> F["行号 8835"]
        A --> F
    end
    F --> V["读写 16 元素"]
```

在 SGLang NPU 的一种 MLA 分块布局里，`[page,1,D/16,page_size,16]` 将每个位置拆成多个 16 元素块。若 $D=512$、页长 128，页 2 的槽 3、第 5 个分块从行 $(2\times32+5)\times128+3=8835$ 开始，每行 16 个元素。用普通 token-major 写法会落错行。检查 `SGLANG_USE_FIA_NZ` 解析值、实际写核和读核的 FRACTAL_NZ 约定，不能假定所有布局都取相同分形尺寸。

#### 适用场景与边界

FRACTAL_NZ 需要读写两端共同支持。切换存储后重建页池，禁止沿用旧前缀。

#### 框架中的使用方式

在支持该布局的 SGLang 模型启动前设 `export SGLANG_USE_FIA_NZ=1`。在第 2 页写入唯一序号，逐块回读核对第 8835 行。

> **官方参考文档**：[NZ索引](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py) · [NPU 内存布局](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py)

### 融合算子参考实现

#### 解决什么问题

Qwen3-8B 投影输出每行有 $4096+1024+1024=6144$ 个元素。若把 Q、K 的归一化结果落到 HBM，再读回来做 RoPE，每行额外写读 $2\times5120\times2=20480$ B。2048 行就是 40 MiB。融合的目标是保留这部分中间结果。下面用普通 PyTorch 实现参考，输入是连续拼接的 Q、K、V，旋转表只存半个头维。

#### 原理与机制

残差和 RMSNorm 融合时，后续层可能同时需要相加结果及其归一化结果，先确认 `npu_add_rms_norm` 的返回值与别名。SwiGLU 的 Gate 和 Up 顺序也要检查。词表大小 151936，64 行 FP32 logits 为 37.09 MiB，贪婪解码可在设备侧做 argmax，只传 64 个 ID。随机采样必须保留温度、TopK、TopP、惩罚与随机流，分片词表还需全局候选合并。

对于 [MLA 吸收态](01-prefill-decode-and-kv-cache.md)，键上投影可提前与查询投影组合。若缓存采用 FRACTAL_NZ，写入和分页读取要共享同一物理步长。检查末页不足一个分形块时掩码是否生效，同时测量每轮布局转换时间，避免为减少读量而增加反复转置。

```mermaid
flowchart LR
    X["每行 6144 元素"] --> S["拆出 Q 与 K"]
    S --> R["按头归一化并旋转"]
    R --> A["Q 进入注意力"]
    R --> W["K 写入页槽"]
    X --> V["V 原值写槽"]
```

#### 适用场景与边界

该参考按 NeoX 半维配对，先在 FP32 中归约，最后转回。若目标实现中间先转 BF16，应在参考中复现该舍入点再比较。测试时加入重复位置、非连续位置和第一行非零偏移。遇到仅 TP2 出错的情况，先确认本地 Q 与 KV 头顺序，再查归约精度。

#### 框架中的使用方式

用下列参考检查昇腾融合路径的中间输出，按相同位置与头索引比较。

```python
import torch

def qkv_norm_rope(qkv, nq, nk, dim, q_scale, k_scale, cos, sin, pos, eps=1e-6):
    assert dim % 2 == 0 and nq % nk == 0
    assert qkv.ndim == 2 and pos.shape == (qkv.size(0),)
    q, k, v = qkv.split([nq * dim, nk * dim, nk * dim], dim=-1)
    c, s = cos[pos].float()[:, None, :], sin[pos].float()[:, None, :]
    assert c.shape == s.shape == (qkv.size(0), 1, dim // 2)

    def rotate(x, scale):
        h = x.reshape(x.size(0), -1, dim).float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
        a, b = (h * scale.float()).chunk(2, dim=-1)
        return torch.cat((a * c - b * s, b * c + a * s), -1).to(x.dtype)

    return rotate(q, q_scale), rotate(k, k_scale), v.reshape(-1, nk, dim)
```

> **官方参考文档**：[算子开发](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/development/operator_development.mdx) · [性能测试](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/development/operator_performance_optimizing.mdx) · [算子绑定](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/add_custom_aclnn_op.md)

### 服务指标与精度剖析

#### 解决什么问题

假定一条请求 TTFT 180 ms，到调度器排队 70 ms，前向 82 ms，余下 28 ms 应沿分词、传输与首个有效 SSE 事件追踪。相同请求的分段时间才可相减，各阶段独立 P99 不能相加。先抓 `/metrics` 和客户端时间，再在窄窗口打开 detail，对齐 rank、请求号、图桶和调度步。SGLang 可用 `--enable-metrics` 收集服务指标。

#### 原理与机制

先按请求号连接客户端时间和服务端计数，再按调度步定位图桶和设备流。性能时间线确定在哪段等待，张量统计确定哪一层首次偏离。

```mermaid
flowchart LR
    C["客户端逐请求时间戳"] --> M["服务指标分解等待和执行"]
    M --> T["Profiler 框出异常步"]
    T --> L["同前缀重放和 msprobe 统计"]
    L --> A["恢复正常配置后跑 AISBench"]
```

#### 适用场景与边界

先比同一输入的层级统计量，再缩小到第一个异常层。TP 切片先按逻辑头拼回，MoE 按原 token 次序逆置换。只有统计量不足时才对选定步骤导出完整张量。统计和落盘改变步时，准确率评估、带探针定位和无探针吞吐必须分轮。若 500 题中多错 3 道，精度下降 0.6 个百分点，应回看这些请求的截断和模板。

#### 框架中的使用方式

先按 `ms_service_metric` 文档对照服务时间，再在独立诊断轮启用 msprobe。

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep -E 'time_to_first_token|queue|cache_usage'
# 诊断轮的 vLLM 参数，先在对应环境安装 msprobe
--additional-config '{"dump_config":{"task":"statistics","level":"L1","dump_path":"/data/msprobe_dump","statistics":{"list":[]}}}'
# 在 AISBench 配好接口、服务模型名、数据集和生成长度后执行
ais_bench --models vllm_api_general_chat --datasets math500_gen_0_shot_cot_chat_prompt.py \
  --mode all --dump-eval-details --merge-ds
```

> **官方参考文档**：[msprobe](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/msprobe_guide.md) · [MS_Service_Metric](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/ms_service_metric.md) · [AISBench](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/evaluation/using_ais_bench.md) · [服务剖析](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/service_profiling_guide.md) · [SGLang精度定位](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/msprobe_debugging_guide.mdx) · [NPU剖析](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx)
