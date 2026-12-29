# 2.3 vLLM-Ascend、SGLang-NPU 与双卡推理

[上一章](02-graph-prefix-speculative.md)讨论了如何重用图和历史状态。如果现在多给一张卡，应该把矩阵切成两半，还是再起一个完整副本？以 S10 为例，作决定前先算单卡能否容纳模型和最长请求，再算每轮有多少次跨卡等待。测量时还要确保两种执行方案给用户返回了相同的结果。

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

## 单卡 8B 饱和对照

### S07 SGLang 饱和对照

#### 解决什么问题

S07、S08 的三档分别是并发 32 的 2048 输入 / 64 输出，共 448 条，并发 64 的 512 / 256，共 640 条，以及并发 64 的 128 / 512，共 512 条。8B 权重约 15.26 GiB，按 144 KiB/位置，第一档即使 32 条都占足 2112 个位置，逻辑 KV 也只有 9.28 GiB。若设备报告占用远高于这个数，先查看预分配池、页对齐和图工作区。

#### 原理与机制

[报告 B](../06-benchmarks/04-serving-s01-s13.md) 使用真实框架和全深度、完整词表的合成权重。四轮按 A1、B1、B2、A2 排列，每档取两对 B/A 的几何均值，三档等权。下表速率为输出 tok/s。四轮逐请求全序列一致，S07 预热 logprob 与 S08 每请求平均生成 logprob 的最大绝差均为 0，门槛为 0.02。两者没有比较全词表。

| 框架和负载 | A1 | B1 | B2 | A2 | 档位倍率 |
|---|---:|---:|---:|---:|---:|
| S07 Prefill | 272.9403 | 344.9649 | 344.4859 | 267.9688 | 1.2747× |
| S07 Balanced | 1066.7355 | 1977.4809 | 1969.5339 | 1091.3704 | 1.8290× |
| S07 Decode | 1207.6920 | 2731.5642 | 2716.6612 | 1238.2885 | 2.2276× |
| S08 Prefill | 223.1724 | 368.4557 | 368.2219 | 222.4122 | 1.6533× |
| S08 Balanced | 703.9233 | 1989.3579 | 1978.1297 | 701.9332 | 2.8221× |
| S08 Decode | 749.4879 | 2599.5987 | 2601.6620 | 756.5455 | 3.4537× |

```mermaid
flowchart TB
    Q["固定长度与波次"] --> S["S07 两边 FIA 和 8192"]
    Q --> V["S08 两边关闭前缀缓存"]
    S --> SA["A 关闭图与重叠"]
    S --> SB["B 图与重叠"]
    V --> VA["A eager 与 4096"]
    V --> VB["B 仅解码全图与 8192"]
```

#### 适用场景与边界

**S07，SGLang 0.5.12，1.7317× PASS。** 原始滚动提交 1.7977× 未过，Decode 两次 A 仅 9/512 条完整一致。第二轮统一 FIA、8192 和整批提交，正式输出通过，异步预热最大 logprob 差约 0.0314，仍失败。最后让预热与正式波次对齐，核对前三个输出的 logprob。A 设 `disable_cuda_graph=True, disable_overlap_schedule=True`，B 同时改为 False，桶为 1/2/4/8/16/32/64，页长 128。每波全部结束再发下一波，不能据此推算滚动在线收益。

#### 框架中的使用方式

当前快照将图开关分为两阶段，历史实验的 Python 字段不直接当作命令行选项。SGLang 对照轮向 `python -m sglang.launch_server` 附加 `--disable-prefill-cuda-graph --disable-decode-cuda-graph --disable-overlap-schedule`，再逐个撤销。原报告的联合收益不可拆成两个单项收益。

> **官方参考文档**：[Qwen3-8B昇腾部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8b.mdx) · [Qwen3_Dense](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen3-Dense.md) · [解码图](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md) · [基准工具](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx) · [分阶段图参数](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/fields/exec_.py)

### S08 vLLM 解码整图

#### 解决什么问题

vLLM-Ascend 的 8B 饱和流量下，要区分一次能送多少行与每步发射耗时。

#### 原理与机制

**S08，vLLM-Ascend 0.30.0，2.5258× PASS。** 使用 `LLM.generate`、dummy loader、seed 9102、`logprobs=1`。A 设 `enforce_eager=True, max_num_batched_tokens=4096`。B 用 8192 及 `FULL_DECODE_ONLY`，同七个桶，日志确认回放。A1 之后因设备冲突停止，在同卡续跑 B1/B2/A2，父进程新增 BF16 自检上下文，配对连续性减弱。没有启用 Breakable。

#### 适用场景与边界

B1 的 Decode 分别为 2731.56 与 2599.60 tok/s，两个相对倍率的大小次序恰好相反。S08 基线更慢且改了预算，S07 同时改重叠。要做框架横比需固定权重、采样输出、引擎边界、图桶、预热和调度流，再比较同口径绝对值。

#### 框架中的使用方式

vLLM-Ascend 先保留 `--max-num-batched-tokens 4096 --enforce-eager`，再单测 8192 预算，最后用 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` 替换 eager 并核对捕获桶。

> **官方参考文档**：[Qwen3-8B昇腾部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8b.mdx) · [Qwen3_Dense](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen3-Dense.md) · [解码图](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md) · [基准工具](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx) · [分阶段图参数](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/fields/exec_.py)

## S10 双卡容量与通信

### 14B 双副本准入

#### 解决什么问题

两卡 DP2 仍要在每张 64 GiB 卡上容纳完整 14B 权重。

#### 原理与机制

DP2 的两张卡各装完整权重，空闲页不能互借。TP2 切分同一份模型，代价是每层需要组内交换。先用最长请求验证单卡能否独立服务，再比较两种布局。

```mermaid
flowchart TB
    A["计算每卡峰值"] --> B["单副本可容纳"]
    A --> C["必须切分"]
    B --> D["比较 DP2 和 TP2"]
    C --> E["稠密层 TP"]
    C --> F["专家层 EP 或 TP"]
    D --> G["核对相同请求与输出"]
    E --> G
    F --> G
```

14B 是 40 层、隐藏宽度 5120、40 个 Q 头、8 个 KV 头、头维 128，BF16 权重约 27.508 GiB。总并发 32 分给两个副本，每卡 16 条。长输入档每条按 2048 加 64 预留，逻辑 KV 为 $16\times2112\times160$ KiB，即 5.15625 GiB。按 128 个位置一页，则每条 17 页，每卡 272 页，共 5.3125 GiB。加 3.9 GiB 示例工作区仍低于 60 GiB。单卡容纳使 DP2 成为候选，实际仍要测预填充峰值。

```mermaid
flowchart LR
    Q["全局并发 32"] --> A["副本 0 的 16 条"]
    Q --> B["副本 1 的 16 条"]
    A --> X["272 页和完整权重"]
    B --> Y["另一个独立页池和权重"]
```

#### 适用场景与边界

按最忙副本的历史长度预算。若一份模型加单条最长请求已经装不下，独立复制无法缓解。

#### 框架中的使用方式

按实测语义分别启动两个 `--tp-size 1 --max-running-requests 16` 实例，隔离可见设备、端口与缓存。TP 对照为单实例 `--tp-size 2 --max-running-requests 32`。S10 的两个独立引擎由脚本路由，和框架内 DP Attention 的同步方式不同。

> **官方参考文档**：[副本路由](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dp_dpa_router_guide.mdx) · [设备映射](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/device_selection.md) · [DP与注意力DP](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dp_dpa_router_guide.mdx) · [实例参数](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/server_arguments.mdx)

### TP2 归约通信税

#### 解决什么问题

TP2 将部分读权重成本减半，同时引入每轮约 80 次归约。

#### 原理与机制

在常见列切、行切配对下，注意力输出和 MLP 输出每层各一次 AllReduce。全批每步 $2L=80$ 次，**不能再乘 32 条请求**。每次 BF16 消息大小为

$$
A=32\times5120\times2=327680\ {\rm B}=320\ {\rm KiB}.
$$

双卡 ring 每卡发送量等于完整消息大小，每轮发 25 MiB，接收另计。若小包固定项假设为 25–45 μs，仅启动就需 2.0–3.6 ms。再假设有效注入带宽为 40 GB/s，传输项为 $80A/(40\times10^9)=0.65536$ ms。全部串行约 2.66–4.26 ms。这里的启动与带宽都是示例，v4.5 微基准最小档是 4 MiB，无法直接验证 320 KiB 的延迟。若已有同尺寸 AR 的实测耗时，就不能再加传输项。

双卡 TP 也减少每卡权重读取。若忽略复制和缓存，一轮完整读 14B 权重约 29.54 GB，按 1.2 TB/s 需 24.61 ms，理想均分后只需 12.31 ms。上面的通信估算不足以单独抵消这项差距。应实测分片矩阵效率、排队、图回放和实际可见通信。

```mermaid
flowchart LR
    Q["QKV 按列切"] --> A["各卡本地头"]
    A --> O["输出投影按行切"]
    O --> R["归约 320 KiB"]
    R --> G["GateUp 按列切"]
    G --> D["Down 按行切"]
    D --> T["再归约 320 KiB"]
```

#### 适用场景与边界

归约暴露时间取决于真实消息大小和与计算的重叠，小包优先看启动延迟。

#### 框架中的使用方式

以 `--tensor-parallel-size 2` 建基线，检查每卡 20 个 Q 头与 4 个 KV 头。若改用 ReduceScatter 加 AllGather、通信融合或序列并行，必须按实际轨迹重算同步次数。

> **官方参考文档**：[通信边界](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [集合通信剖析](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx)

### DP2 与 TP2 吞吐

#### 解决什么问题

同样是两张卡，若两边各给相同的单卡并发，就改变了总流量。

#### 原理与机制

令 $t_1(b)$ 为单副本处理 $b$ 条请求的步时，$t_2(B)$ 为 TP2 处理全批的步时，单位秒。稳定且均衡的纯解码中

$$
R_{\rm DP2}=2\frac{B/2}{t_1(B/2)},\quad
R_{\rm TP2}=\frac B{t_2(B)},\quad
\frac{R_{\rm DP2}}{R_{\rm TP2}}=\frac{t_2(B)}{t_1(B/2)}.
$$

两副本合计仍只产生 $B$ 个 token。若两边不均衡，用 $\sum_i b_i/t_i$ 估计独立稳态速率。对有限请求集则用总完成数除以完整墙钟时间。交替到达的长输入和长输出若按奇偶轮询，会被分到两个不同副本。可以成对路由，或按剩余提示、解码负载和前缀位置估计最早完成的副本。

1P1D 分离还需转交 KV。一个 2048 位置提示要传 320 MiB，假设 40 GB/s 有效带宽，单次约 8.39 ms，未计打包、同步和排队。双卡下要看两阶段能否稳定重叠，不能只比较各自的峰值。

```mermaid
flowchart LR
    Q["长短交错输入"] --> A["第 0 和 1 条给副本 0"]
    Q --> B["第 2 和 3 条给副本 1"]
    A --> T["取最早开始到最晚结束"]
    B --> T
```

#### 适用场景与边界

Mixed 的零基请求号用 `rank = (j // 2) % 2`。如果两副本各完成 128 条，同时起跑，分别在 90 和 110 秒结束，整批只有 $256/110=2.327$ req/s。

#### 框架中的使用方式

固定 32 路，用两个 SGLang `--tp-size 1 --max-running-requests 16` 实例和一个 `--tp-size 2 --max-running-requests 32` 实例对照。

> **官方参考文档**：[路由与负载](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dp_dpa_router_guide.mdx) · [分离部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)

### S10 双卡首差复盘

#### 解决什么问题

S10 的每档有 256 条请求，mixed 交替 2048/64 和 128/512，balanced 为 512/256。下面按原始回执列出 req/s。

#### 原理与机制

| 档位 | A1 | B1 | B2 | A2 | B/A | 最低 token 一致率 |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 0.9162 | 2.4209 | 2.7208 | 1.1156 | 2.5386× | 14.39480% |
| balanced | 1.5235 | 3.5822 | 3.7889 | 1.5521 | 2.3958× | 13.99841% |

原始几何倍率为 $\sqrt{2.5386\times2.3958}\approx2.4662$。两档数值最大绝差分别为 0.466780 与 0.062773，**均未通过，审计没有给出有效倍率**。A 使用 TP2，B 使用双 TP1 副本。`sgbench.py` 同时改变图回放、调度重叠和预填充预算，mixed 按相邻请求对分派。把 2.4662× 全部解释为省掉 80 次 AR 没有实验依据。要隔离拓扑影响，固定分块、图模式、输入顺序和总并发，先让输出通过，再测同尺寸 AR 与每轮暴露时间。

```mermaid
flowchart TB
    A["同请求回放"] --> T["A 为 TP2、4096、eager"]
    A --> D["B 为独立副本、8192、图和重叠"]
    T --> C["逐条查首个分歧位置"]
    D --> C
    C --> F["冻结同前缀，逐层对照"]
```

#### 适用场景与边界

A1/B1 首 token 匹配为 93.36% 与 92.97%，首个分歧位置中位数为第 13 与第 11 项，整条仅 2/256、0/256。B1/B2 两档都完整一致，Balanced 的 A1/A2 自身也只有 254/256。**S10 一致性 FAIL**。优先固定相同前缀和采样，比较 TP 切片拼接、归约前后残差与词表候选，再单独切图和分块。BF16 次序差是待验证假设。见[双副本脚本](../06-benchmarks/04-serving-s01-s13.md)。

#### 框架中的使用方式

在 SGLang 两种拓扑上同时启用 `--enable-deterministic-inference` 做新诊断轮，固定输入 ID。保留原实验失败结论。

> **官方参考文档**：[确定性推理](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/deterministic_inference.mdx) · [分层比较](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/msprobe_debugging_guide.mdx)

## 多卡并行切分轴

### 序列并行与通信融合

#### 解决什么问题

S10 的 80 次归约来自常规 TP 的计算图。调优时先写清当前复制的是激活、历史还是权重。三者占用的生命周期分别是一层、一条请求和整个服务实例。

#### 原理与机制

Sequence Parallel 沿 token 行切分。让归约结果直接留在本地行分片上，等到下一处确实需要全量输入时再聚合，可减少中间激活驻留。

```mermaid
flowchart LR
    R["检查每卡重复内容"] --> S["当层 2048 行激活用 SP"]
    R --> C["16K 请求历史看 CP"]
    R --> P["40 层权重看 PP"]
    R --> T["MoE 复制组件看细粒度 TP"]
```

```mermaid
flowchart TB
    X["TP 行切局部结果"] --> R["ReduceScatter 按行分发"]
    R --> S["本地归一化或送入专家"]
    S --> G["需要完整输入时 AllGather"]
    D["同一 DP 组的复制词表"] --> T["沿 DP 轴再分权重"]
    T --> E["跨组交换输入或候选"]
```

#### 适用场景与边界

投影前若必须先恢复完整行数，要把重聚合计回成本。

#### 框架中的使用方式

SP 把整批行数分摊到 TP rank，减少通信边界附近的重复状态。以 2048 行、宽 5120、BF16 计算，一份激活 20 MiB，TP2 行均分后每卡 10 MiB。重新聚合的通信和填充仍要计入。MoE 的 SP 避免将各 TP rank 上的相同 token 重复送入专家。vLLM 对相应路径用 `--tensor-parallel-size 2 --additional-config '{"enable_flashcomm1":true}'`，MoE 再配所需 EP。Dense SP 有特定模型族和平台限制，不能据此假定 S10 的 Qwen3-14B 使用过该路径。

> **官方参考文档**：[序列并行](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [上下文并行](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md) · [流水线并行](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/pipeline_parallel.md) · [FlashComm与SP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [Ring_SP评估](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/ring_sp_performance.mdx)

### 细粒度张量并行

#### 解决什么问题

MoE 词表层在 DP 副本重复，单份 BF16 表就有数百 MiB。

#### 原理与机制

Fine-grained TP 针对 **MoE 模型** 内部的稠密组件。Embedding 和 LM head 可跨 DP 轴进一步切分。按 30B-A3B 词表 151936、宽 2048 估算，一份 BF16 表是 593.5 MiB，标准 TP2 以后每卡 296.75 MiB，再沿 DP2 对半得 148.375 MiB。固定容量交换需要所有 rank 到场，包括没有有效行的 rank。

#### 适用场景与边界

`oproj_tensor_parallel_size` 与 `mlp_tensor_parallel_size` 要求标准 TP 与 PCP 均为 1，在分离 D 端开启重算调度，连接器链包含 `PreemptOffloadConnector`，并使用图分派。若有 32 路、每请求 3 个草稿且预算足够，最大解码步为 128 行，最大捕获桶只有 64 时，这两项可能在启动时被自动禁用。MLP 需要各 rank 实际行数对齐，o_proj 用容量填充。不能把这两个字段追加到上面的 TP2 命令。另有 `qkv_iproj_tensor_parallel_size` 用于指定 KDA 模型，需同时整除 DP 大小和 KDA 头数。独立 Dense 副本也没有该特性需要的跨 DP 组。

#### 框架中的使用方式

```bash
--tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel \
  --additional-config '{"finegrained_tp_config":{"embedding_tensor_parallel_size":2,"lmhead_tensor_parallel_size":2}}'
```

> **官方参考文档**：[分组件切分](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/Fine_grained_TP.md) · [FlashComm与SP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [Ring_SP评估](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/ring_sp_performance.mdx)

### 上下文并行预填充

#### 解决什么问题

16K 因果提示按行对半切，后一半工作量接近前一半三倍。

#### 原理与机制

PCP 需要平衡每个查询能看到的键数。按首尾配对分配查询段，让可见历史短的段补偿可见历史长的段。

```mermaid
flowchart LR
    P["提示切成 4 段"] --> A["rank 0 取首尾段"]
    P --> B["rank 1 取中间两段"]
    A --> Q["汇集所需 KV 并还原顺序"]
    B --> Q
    Q --> H["解码时按历史位置分片"]
    H --> M["按分片最大值合并分母和输出"]
```

#### 适用场景与边界

重新排列必须保留请求内原位置，跨请求不能共享可见范围。

#### 框架中的使用方式

16K 因果提示连续均分，前半段平均只能看约 4096 个键，后半段约 12288，查询等长仍有近 3 倍工作差。按 SGLang 的 Zigzag 思路，分为 4 个 4096 块，首尾配对和中间配对各有 8192 行，两组可见键总数相同。跨请求重置分段，记录原位置，最后恢复顺序。vLLM 可在支持的组合上从 `--tensor-parallel-size 1 --prefill-context-parallel-size 2 --enforce-eager` 起测，额外 PCP rank 计入设备预算。

> **官方参考文档**：[兼容矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md) · [上下文切分设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/context_parallel.md) · [Zigzag](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/prefill_cp.mdx) · [历史分片](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dcp.mdx)

### 解码历史分片

#### 解决什么问题

每个 rank 重读 18 MiB 历史时，单纯增加 TP 可能没有减小这部分流量。

#### 原理与机制

DCP 对每个查询分别算历史分片。若局部最大值、指数和与未归一化输出为 $m_i,l_i,u_i$，令 $m=\max_i m_i$，全局输出为

$$
o=\frac{\sum_i e^{m_i-m}u_i}{\sum_i e^{m_i-m}l_i}.
$$

#### 适用场景与边界

合并前需要局部最大值与归一化分母，空分片要避免产生无效数。

#### 框架中的使用方式

两个等长分片若 $m_1=0,m_2=\ln 3$、$l_1=l_2=1$，局部输出 2 与 6 合并为 5，直接平均会得到 4。空分片贡献零。MLA 的 18 MiB/层若按历史二分，各卡约 9 MiB，须加查询交换和归并。vLLM `--decode-context-parallel-size 2` 按拓扑复用已有组，当前指南保留 MLA/SFA，已移除 GQA DCP。SGLang 的 `--dcp-size` 另查模型和后端，通用 GPU 示例不足以证明 A2 可用。

> **官方参考文档**：[兼容矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md) · [上下文切分设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/context_parallel.md) · [Zigzag](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/prefill_cp.mdx) · [历史分片](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dcp.mdx)

### 流水线阶段边界

#### 解决什么问题

权重单卡放不下，又不希望每层都跨卡做 TP 归约。

#### 原理与机制

PP 按层分级。微批一离开第一级，微批二即可进入。末级返回采样结果之前，同一条请求的下一项仍不能进入首级。

```mermaid
sequenceDiagram
    participant A as 前 20 层
    participant B as 后 20 层
    A->>B: 微批一的残差和隐藏态
    par 处理下一批
        A->>A: 微批二前半
    and 完成上一批
        B->>B: 微批一后半与采样
    end
    B-->>A: 微批一下一项
    A->>B: 微批二交接
```

#### 适用场景与边界

Pipeline Parallel 适合能填满各段的多微批流量。单流要承担完整的跨段往返。

#### 框架中的使用方式

40 层教学切分取两段各 20 层，`--tensor-parallel-size 1 --pipeline-parallel-size 2`，SGLang 对照入口为 `--tp 1 --pp-size 2`。32 行、宽 5120 的 BF16 隐藏态一份为 320 KiB，另传同形残差则为 640 KiB。两段等时且有 8 个独立微批，忽略传输时理想利用率 $8/(8+2-1)=88.9\%$。单条请求必须等末段采样后才能生成下一项，无法用未来位置填空。按实测层时和边缘词表负载重新分段。vLLM 指南另列 PP 与 KVPP 联用的间歇性输出差异，联合配置必须重过一致性门禁。

> **官方参考文档**：[vLLM流水线](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/pipeline_parallel.md) · [SGLang流水线](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pipeline_parallelism.mdx) · [阶段内缓存分布](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kvpp.md)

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

## 混合模型与状态一致性

### LFM2.5 短卷积状态槽池

#### 解决什么问题

LFM2.5-1.2B 只有 6 层 GQA，另 10 层保存 `B * x` 的最近两项。用原始层号到紧凑池索引的映射，避免给 16 层都预留 KV。每条请求的 BF16 卷积状态为 $10\times2048\times2\times2=80$ KiB，64 路共 5 MiB。小容量也可能引起严重错误，因为每一步都会原地覆写。

#### 原理与机制

```mermaid
flowchart TB
    A["已完成的前缀"] --> K["只读 KV 页"]
    A --> V["冻结卷积快照"]
    K --> X["请求 A 私有后缀"]
    K --> Y["请求 B 私有后缀"]
    V --> C["复制到槽 A"]
    V --> D["复制到槽 B"]
    C --> X
    D --> Y
```

全新请求从零历史开始，后续分块从上一块末尾开始，命中前缀从该位置的冻结快照开始。只有第一种情况可以直接清零。若缓存只保留 KV 没有对应的卷积状态，要重算缺失历史或放弃这次命中。示例只管理卷积槽，页池由调用者提供。异步调用者须在最后一次读写结束后再调用 `release`。

令 $z_t=B_t\odot x_t$，核长 3 的逐通道卷积按时间顺序取权重 $w_0,w_1,w_2$，门控后输出为

$$
y_t=C_t\odot(w_0\odot z_{t-2}+w_1\odot z_{t-1}+w_2\odot z_t).
$$

#### 适用场景与边界

写回 $(z_{t-1},z_t)$ 之前要保证旧状态最后一次读取已经结束。若 32 路每步保存完整快照，单步 2.5 MiB，8 步最多 20 MiB。6 层 GQA 另有每位置 12 KiB，32 路 640 位置共 240 MiB。下文给出可复用的分页实现示例，实测引擎采用静态 KV。

#### 框架中的使用方式

LFM2.5 的本地状态检查如下。移植到框架时，把槽号绑定到请求代次。

```python
import torch

class HybridLfm2StatePool:
    def __init__(self, max_seqs, paged_kv_pool, device, hidden_size=2048):
        self.paged_kv_pool = paged_kv_pool  # 仅包含六个注意力层
        self.slots = torch.zeros(max_seqs, 10, hidden_size, 2,
                                 dtype=torch.bfloat16, device=device)
        self.free = list(reversed(range(max_seqs)))
        self.active = set()

    def admit(self, snapshot=None):
        if not self.free:
            raise BufferError("no free convolution slot")
        i = self.free[-1]
        if snapshot is None:
            self.slots[i].zero_()
        else:
            assert snapshot.shape == self.slots[i].shape
            assert snapshot.dtype == self.slots.dtype
            self.slots[i].copy_(snapshot)
        self.free.pop()
        self.active.add(i)
        return i

    def freeze(self, i):
        assert i in self.active
        return self.slots[i].clone()

    def release(self, i):
        self.active.remove(i)
        self.free.append(i)

def shard_lfm2_in_proj_tp(weight, rank, size):
    h = weight.shape[1]
    assert weight.shape == (3 * h, h) and 0 <= rank < size and h % size == 0
    lo, hi = rank * h // size, (rank + 1) * h // size
    return torch.cat([w[lo:hi] for w in weight.chunk(3, dim=0)], dim=0)
```

用两条请求从同一快照分叉，只修改第一条，确认第二条和原快照逐元素不变。TP2 还要按同一通道顺序切深度卷积核和输出投影的输入轴。把各 rank 的三路权重分别拼回，检查与加载前逐位相等。

> **官方参考文档**：[短卷积与目标验证](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/lfm2.py) · [混合模型内存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_model_memory.mdx) · [状态检查点](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx)

### S12 块长 8 因果复核

#### 解决什么问题

增量计算的浮点顺序会影响后续采样。若每步重跑全序列，解码成本又随历史增长。

#### 原理与机制

```mermaid
sequenceDiagram
    participant P as 增量图
    participant V as 因果全序列参考
    participant S as 状态池
    P->>S: 每一步保存卷积快照
    P->>V: 已提交序列和前七个提议
    V->>V: 右补齐并同时评分八个位置
    alt 第三项有任一行分歧
        V-->>S: 恢复消费第三项输入后的快照和游标
        V-->>P: 提交前三项，以目标第三项为锚点
    else 全部匹配
        V-->>P: 提交整块
    end
```

[复核代码](../06-benchmarks/04-serving-s01-s13.md) 中 `TILE=8`。已输出序列长 $l$，剩余 $r$ 项，本轮提议 $n=\min(r,8-((l-1)\bmod 8))$。若 $l=129$ 且预算足够，则提议 8 项。目标输入仅拼前 7 个提议，评分行从最后一个已提交位置开始。右侧补齐至 8 的倍数，因果掩码阻止读取未来。若第三项首次有一行不符，整个批都提交到第三项并以目标值纠正，丢弃后五项。快照对应已经消费的输入，纠正项将在下一次输入时写入状态。

| [报告 A](../06-benchmarks/04-serving-s01-s13.md) 路径 | Prefill，16 路 2048→64 | Decode，32 路 128→512 | 首对整条一致 |
|---|---:|---:|---|
| 纯增量，排除 | 38.1375× | 26.5749× | 62/96、60/192 |
| 前两名差不超过 0.5 时回退，排除 | 5.6461× | 未完成 | 85/96 |
| 分块因果复核 | 4.0186× | 3.5833× | 96/96、192/192 |

#### 适用场景与边界

B1 的 Prefill 在 84 次复核中纠正 39 次，Decode 共 4433 个批量候选步，在 725 次中纠正 393 次。计入快照、复核与回滚后 **S12 3.7947× PASS，两对 100% 逐 token 一致**。基线是本地每步全序列前向，输出按确认段交付，未测外部逐字 ITL。原始纯增量参考的补齐方式也不同，速度差不能全部归因于复核。

#### 框架中的使用方式

本地参考以 `TILE=8` 截断候选，在首次分歧处保存目标输出。框架对照先用 vLLM `--enforce-eager` 验证因果与回滚，块长由复核代码控制。

> **官方参考文档**：[状态回滚实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/lfm2.py) · [混合缓存复用](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx) · [候选验证](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx)

## 实验记录与误差归因

### 推理配置与实测回执

#### 解决什么问题

S10 的离线模型主指标 MAPE 为 154.58%，耗时 MAPE 为 51.76%。即使模拟器能生成同名配置，也可能遗漏图回退或并发路径。保留预测值、原始观测和正确性结论三列，才能判断下一次应该修模型还是修代码。

#### 原理与机制

| 仓内字段组 | 可控变量 | 对照时另记 |
|---|---|---|
| RequestSchedIR | 连续批处理、短优先、分块和总 token 预算 | 到达序列与排空时间 |
| BatchGraphIR | eager、整图、分段图、草稿长度与接受率 | 图命中、填充、真实回滚成本 |
| KVCacheIR | Radix、容量和卷积状态 | 引用寿命、分叉和复核 |
| ParallelMoEIR | 单卡、DP2、TP2、EP2 和四域偏斜 | 每卡行数与实际通信 |
| ServingKirIR | QKV 归一化与旋转融合 | 布局、精度和中间张量 |

```mermaid
flowchart LR
    I["固定负载与策略"] --> M["模型预测时间"]
    I --> R["实机 ABBA 回执"]
    R --> G["单独判定正确性"]
    M --> D["按阶段比较误差"]
    R --> D
```

#### 适用场景与边界

预测和实测要用同一到达流，且均保留失败项。

#### 框架中的使用方式

用 `--enable-expert-parallel` 和图配置记录实际部署，另把生效值写入 ServingFSIR。

例如 S11 先将 `ParallelMoEIR` 的专家布局和图模式固定，再记录每步分派字节。若只用平均带宽，无法解释 64 行附近的通信切换。参见[仿真误差与回执汇总](../06-benchmarks/04-serving-s01-s13.md)。

> **官方参考文档**：[昇腾精度评测](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation.mdx) · [性能复测](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/performance_benchmark.md) · [SGLang模拟器](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/sglang_simulator.mdx)

[在线强化学习](../03-rl/01-grpo-ppo-math-and-lifecycle.md)继续使用这些采样与缓存机制，但每次更新后模型都可能改变。下一章将解释为何版本号、行为概率和 EOS 掩码必须跟随每条轨迹。

## 推理 Serving 官方仓库文档导航总表

下表汇集三章用到的 138 个不同仓库文件，含设计稿、使用指南、部署示例与实现源码。按本地快照核过文件名和大小写。链接指向 `main`，内容会随上游更新。查历史实测时以报告的版本为准。空栏表示三章没有引用该侧同类文件。

| 查找主题 | vLLM-Ascend | SGLang 与 Ascend NPU |
|---|---|---|
| 起步与平台支持 | [插件概览](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/overview.md) · [启动服务](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start.md) · [功能矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/support_matrix/feature_matrix.md) | [Ascend安装](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx) · [昇腾快速入门](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/getting-started/quick_start.mdx) · [NPU 支持矩阵](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx) |
| 设备和环境变量 | [设备映射](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/device_selection.md) · [env_vars](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/env_vars.md) | [NPU环境变量](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/environment_variables.mdx) |
| 参数与热更新 | [additional_config](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/additional_config.md) · [runtime_config](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/runtime_config.md) | [实例参数](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/server_arguments.mdx) |
| 请求接口与约束 | [约束生成](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/structured_output.md) | [OpenAI接口](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/openai_api.mdx) · [结构化输出](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/structured_outputs.mdx) · [推理模型约束](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/structured_outputs_for_reasoning_models.mdx) |
| 批预算与性能调优 | [性能调优](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/optimization_and_tuning.md) | [分块调优](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx) · [通信和图桶约束](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx) |
| 执行器与调度源码 | [NPUWorker](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/worker.py) | [ModelRunner](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/model_runner.py) · [调度循环](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) · [Overlap 索引](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/overlap_utils.py) |
| 注意力分派 | [FIA与PA分派](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/attention_v1.py) · [FA3训练推理一致性](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/flash_attention.md) | [后端选择](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/attention_backend.mdx) · [AscendAttnBackend](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py) |
| 页分配与物理布局 | [跨步视图](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/non_contiguous_kv_cache.md) | [allocator_npu.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/allocator_npu.py) · [memory_pool_npu.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py) |
| 前缀树与淘汰 | [KV Cache Pool](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/KV_Cache_Pool_Guide.md) | [RadixCache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) · [驱逐策略](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/radix_eviction_policy.mdx) · [SGLang会话缓存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/session_radix_cache.mdx) |
| 主机卸载与抢占 | [CPU卸载](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kv_cache_cpu_offload.md) · [抢占恢复](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/preempt_offload_connector.md) · [LMCache部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/lmcache_deployment.md) | — |
| 分层池与外部存储 | [Ascend Store](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md) · [缓存池诊断](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md) | [HiCache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache.mdx) · [HiCache 设计](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx) · [后端配置](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_best_practices.mdx) · [运行时挂载](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_storage_runtime_attach_detach.mdx) |
| 逐层与混合池化 | [逐层传输](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md) · [混合注意力](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/mooncake_hybrid_attention.md) · [逐层和稀疏卸载](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/layerwise_and_sparse_kv_cache_offloading.md) · [卸载设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.md) | — |
| 稀疏索引与缓存分布 | [HiSparse](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/hisparse.md) · [KVPP 设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/kvpp.md) · [KVPP 部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kvpp.md) | [SGLang稀疏缓存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx) |
| 稀疏模式互斥校验 | — | [稀疏配置校验](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/hisparse_hook.py) |
| PD 分离 | [推拉时序](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md) · [单机部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/features/pd_disaggregation_mooncake_single_node.md) · [双机部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md) | [分离部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) |
| 分离部署排错 | — | [SGLang NPU 分离排错](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/faq.mdx) |
| 多轮与多模态分离 | [多轮会话准入](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/decoder_append_prefill.md) · [昇腾EPD](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/epd_disaggregation.md) · [编码器缓存](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/encoder_cache_manager.md) | [SGLang多模态分离](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/epd_disaggregation.mdx) |
| 短优先、离线与 QoS | [短请求优先](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/short_request_first.md) · [作业分组](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/batch_job_aware_scheduler.md) · [AI QoS](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/Ai_QoS_introduction_en.md) | — |
| 图模式与断点 | [图模式](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md) · [ACL Graph](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/ACL_Graph.md) | [Breakable CUDA Graph](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/breakable_cuda_graph.mdx) · [NPU 断图源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py) |
| 图参数注册 | — | [分阶段图参数](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/fields/exec_.py) |
| 编译与输入更新 | [npugraph_ex](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/npugraph_ex.md) · [ModelRunner 输入](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/ModelRunner_prepare_inputs.md) | — |
| JIT 与算子开发 | [Triton预热](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/triton_jit_warmup.md) · [TileLang预热](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md) · [TileLang接入](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/contribution/contributing_tilelang_operators.md) · [算子绑定](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/add_custom_aclnn_op.md) | [sgl-kernel-npu](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/development/operator_development.mdx) · [性能测试](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/development/operator_performance_optimizing.mdx) |
| 投机与自适应深度 | [投机解码](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/speculative_decoding.md) | [EAGLE 与验证](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx) · [自适应投机](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx) |
| 权重与 KV 量化 | [量化部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/quantization.md) · [量化设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/quantization.md) | [SGLang量化](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantization.mdx) · [昇腾格式支持](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/quantization.mdx) · [KV 量化与 A2 INT8](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx) |
| 专家量化分派 | — | [ModelSlim 专家分派](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/modelslim/modelslim.py) |
| 批不变性与绑核 | [批不变算子](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/batch_invariance.md) · [绑核配置](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/cpu_binding.md) · [绑核设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/cpu_binding.md) | [确定性推理](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/deterministic_inference.mdx) |
| 远程装载与 LoRA | [RFork](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/rfork.md) · [Netloader](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/netloader.md) · [LoRA](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/lora.md) | [R-Fork](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/rfork.mdx) · [LoRA](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/lora.mdx) |
| 服务指标与压测 | [MS Service Metric](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/ms_service_metric.md) · [性能基准](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/performance_benchmark.md) | [生产指标](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/production_metrics.mdx) · [昇腾压测](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/evaluation/performance_testing.mdx) · [基准工具](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx) |
| 精度与剖析 | [msprobe](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/msprobe_guide.md) · [AISBench](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/evaluation/using_ais_bench.md) · [服务剖析](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/service_profiling_guide.md) | [msprobe](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/msprobe_debugging_guide.mdx) · [昇腾精度评测](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation.mdx) · [集合通信剖析](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx) |
| Dense、MoE 与 MLA 部署 | [Qwen3 Dense](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen3-Dense.md) · [Qwen3-30B-A3B](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Qwen3-30B-A3B.md) | [Qwen3-8B](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8b.mdx) · [Qwen3-30B-A3B](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_30b_a3b.mdx) · [DeepSeek部署](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_r1.mdx) |
| 副本、序列与组件切分 | [FlashComm 与 SP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/sequence_parallelism.md) · [Fine-grained TP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/Fine_grained_TP.md) | [路由与负载](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dp_dpa_router_guide.mdx) · [Ring SP](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/ring_sp_performance.mdx) |
| 上下文与流水线 | [PCP 与 DCP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md) · [CP 设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/context_parallel.md) · [PP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/pipeline_parallel.md) | [Zigzag](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/prefill_cp.mdx) · [DCP](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/dcp.mdx) · [PP](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pipeline_parallelism.mdx) |
| 多机与大规模 EP | [大规模 EP](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/large_scale_ep.md) | [EP后端](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/expert_parallelism.mdx) · [多机配置](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/multi_node_deployment/multi_node.mdx) |
| 专家通信与重叠源码 | [通信方法](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/moe_comm_method.py) · [MC2与派发器](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/token_dispatcher.py) · [FFN重叠实现](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/ffn_dual_overlap.py) | — |
| 专家迁移与请求均衡 | [EPLB](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/expert_parallelism_load_balancer.md) · [V2 EPLB 设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/model_runner_v2_eplb.md) · [DyntraLB](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/dyntra_lb.md) · [旧调度器重构](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/balance_schedule_refactor.md) | — |
| 专家卸载与分页 | [专家卸载](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/moe_expert_offload.md) | [Ascend分页专家](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/paged_experts.mdx) · [通用分页说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/paged_experts.mdx) |
| 混合状态与模拟 | — | [混合模型内存](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_model_memory.mdx) · [混合缓存复用](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx) · [LFM2 源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/lfm2.py) · [SGLang 模拟器](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/sglang_simulator.mdx) |
