# 2.8 LFM2.5 混合推理与官方文档总表

承接 [2.7 大规模 MoE 专家并行与 EPLB](07-moe-ep-and-eplb-serving.md)，本章剖析混合短卷积 + GQA 模型（LFM2.5-1.2B）的状态槽管理与块长 8 因果复核（S12），并附 vLLM-Ascend 与 SGLang 官方文档直达总表。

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

> [!TIP] 延伸阅读：openPangu 超节点实践
> 面向 Atlas 900 A3 超节点 505B 长上下文多轮推理（`Pangu-FusionPool` 跨机 DDR 前缀池、MoME 256-Token 回退重算、`FelixCP`、`FlexMoE` 与 `W4A8C8`）及昇腾 950 生成式推荐推理（`GenRec-Infer` 时域 PD 分离与受限 Beam Search `LiteAttention`），详见 [7.3 A3 超节点推理与 GenRec-Infer](../07-openpangu/03-openpangu-inference-system.md) 与 [7.4 openPangu-op 核心算子重写与 KIR 映射](../07-openpangu/04-openpangu-ascend-ops.md)。
