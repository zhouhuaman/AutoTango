# AscendInfraBench T05 预训练模型适配与优化报告：MindSpeed-LLM · LFM2.5-1.2B 混合短卷积架构原生适配（Scope = Adapt）

> **证据等级严格声明**：本报告全部性能与显存指标均通过 **V1.5 冻结标尺虚拟拦截回放（`level="V1.5", verified_npu=False, V2=0`）** 真实跑出（`VirtualNPUShim + VirtualDispatchMode + NPUCachingAllocatorReplay + VirtualAscendProfiler`，硬件模型 `Ascend910B2` 64 GiB HBM），未修改任何冻结标尺文件（`ruler.sha256` 7/7 完整匹配），并通过 16 层全量 `HF ↔ MCore` 双向权重往返零误差校验（`max_abs_diff == 0.0`）与 CPU FP64 正/负例数值门禁。

---

## 1. 任务定义与 LFM2.5-1.2B 混合架构规格

- **赛题编号与作用域**：`T05` · `MindSpeed-LLM · LFM2.5-1.2B MCore Training Adaptation`（`Scope=Adapt`, 单卡 `1 NPU 1/1/1/1`）
- **评测负载与计分口径**：单卡 BF16 预训练（`TP=PP=CP=DP=1`，零跨卡通信），长序列 `seq=4096`，全局批次 `GBS=4`（每步优化器更新处理 `16,384` tokens），`10` 步热身 + `20` 步计分更新（计分总吞吐量 `327,680` tokens）；指标为 `Training tok/s = 0.8 × steady_tok/s + 0.2 × e2e_tok/s`。
- **忠实 LFM2.5-1.2B 混合短卷积 + GQA 模型几何**：
  - 总层数 **16 层 = 10 层门控因果短卷积（`Gated Causal Short-Conv`, `layer_idx ∈ {0,1,3,4,6,7,9,11,13,15}`）+ 6 层分组查询注意力（`GQA`, `full_attn_idxs = (2, 5, 8, 10, 12, 14)`）**；
  - 核心维度：`hidden_size=2048, intermediate_size=8192 (SwiGLU w1/w2/w3), num_attention_heads=32, num_key_value_heads=8 (GQA 4:1, head_dim=64, 含每头 q_layernorm / k_layernorm), conv_kernel=3, vocab_size=65536, norm_eps=1e-5, rope_theta=1e6, tie_word_embeddings=True`；
  - 精确参数规模：16 层全深度总参数量 **`1,170,340,608`（约 1.17B 参数，共 149 个参数张量）**，与上游 `transformers.Lfm2ForCausalLM` 参数键集合及张量形状 **100% 精确一致**；4 层混合搜索切片（3 层 Short-Conv + 1 层 GQA）参数量 `396,398,720`。

---

## 2. HF ↔ MCore 双向权重转换规范与往返零误差验证

为补齐 MindSpeed-LLM / Megatron-Core 对 LFM2.5 混合短卷积架构的原生训练与多卡扩展能力，构造了包含 **120 条映射规则** 的双向权重转换器（`convert_lfm25_hf_to_mcore` / `convert_lfm25_mcore_to_hf`），严格规避 `LL-RL-002` 门控通道错位陷阱：

| 模块层级 | HuggingFace 权重键 (`Lfm2ForCausalLM`) | 原生 MCore 权重键 (`MCoreLFM25Model`) | 张量形状 (1.2B) | 转换与 TP 切分对齐变换规范 |
| :--- | :--- | :--- | :---: | :--- |
| 词嵌入 / 输出头 | `model.embed_tokens.weight` (= `lm_head.weight`) | `embedding.word_embeddings.weight` | `[65536, 2048]` | 共享词表权重（`TP>1` 按词表维 `dim=0` 切分） |
| 层前 / FFN 前归一化 | `model.layers.{i}.{operator_norm, ffn_norm}.weight` | `decoder.layers.{i}.{input_layernorm, pre_mlp_layernorm}.weight` | `[2048]` | 恒等映射 |
| **门控短卷积 (10层)** | `model.layers.{i}.conv.in_proj.weight` (`[B; C; x]`) | `decoder.layers.{i}.short_conv.in_proj.weight` | `[6144, 2048]` | **先拆分为 `(B, C, x)` 三个 `[2048, 2048]` 分量再按 TP rank 分组拼接 `[B_r; C_r; x_r]`**，严格与深度卷积组一一对齐 |
| **门控短卷积 (10层)** | `model.layers.{i}.conv.conv.weight` | `decoder.layers.{i}.short_conv.conv1d.weight` | `[2048, 1, 3]` | 深度可分离因果卷积核（`groups=2048/TP`，按通道 `dim=0` 切分） |
| **门控短卷积 (10层)** | `model.layers.{i}.conv.out_proj.weight` | `decoder.layers.{i}.short_conv.out_proj.weight` | `[2048, 2048]` | RowParallel 线性层（按输入维 `dim=1` 切分） |
| **GQA 注意力 (6层)** | `model.layers.{i}.self_attn.{q_proj, k_proj, v_proj}.weight` | `decoder.layers.{i}.self_attention.linear_qkv.weight` | `[3072, 2048]` | **按 8 个 KV 头组交错打包 `[Q_g(256); K_g(64); V_g(64)] × 8`**，任意 TP 切分天然对齐 |
| **GQA QK 归一化 (6层)** | `model.layers.{i}.self_attn.{q_layernorm, k_layernorm}.weight` | `decoder.layers.{i}.self_attention.{q_layernorm, k_layernorm}.weight` | `[64]` | 恒等映射 |
| **GQA 输出投影 (6层)** | `model.layers.{i}.self_attn.out_proj.weight` | `decoder.layers.{i}.self_attention.linear_proj.weight` | `[2048, 2048]` | RowParallel 线性层 |
| **SwiGLU FFN (16层)** | `model.layers.{i}.feed_forward.{w1, w3}.weight` | `decoder.layers.{i}.mlp.linear_fc1.weight` | `[16384, 2048]` | **离线预合并 `[w1_r; w3_r]`**（彻底消除运行时 `torch.cat` 拷贝） |
| **SwiGLU FFN (16层)** | `model.layers.{i}.feed_forward.w2.weight` | `decoder.layers.{i}.mlp.linear_fc2.weight` | `[2048, 8192]` | RowParallel 线性层 |
| 末层归一化 | `model.embedding_norm.weight` | `decoder.final_layernorm.weight` | `[2048]` | 恒等映射 |

### 实测转换校验结果（`summary.json -> hf_mcore_weight_conversion`）
- **16 层全尺寸（`1,170,340,608` 参数，149 张量）`HF -> MCore(TP=1) -> HF` 往返误差**：**`max_abs_diff == 0.0`（精确比特级零误差）**；
- **16 层全尺寸 `HF -> MCore(TP=2 分片) -> HF` 往返误差**：**`max_abs_diff == 0.0`（精确比特级零误差）**；
- **负例对照（朴素对半切分 `[6144, 2048]` `in_proj` 触发 `LL-RL-002`）**：立即产生显著通道错位误差（高斯初始化下 `diff = 0.0441`，斜坡张量下 `diff = 2.3828`），证明通道分组映射的必要性；
- **前向等价性校验**：`HF` 与转换后 `MCore` 模型在相同输入下 FP64 前向输出 **`max_abs_diff == 0.0`**，且与上游 `transformers.Lfm2ForCausalLM` 交叉比对键集合 100% 吻合、前向输出 **`max_abs_diff == 0.0`**！

---

## 3. 核心实测性能总览（16 层 1.17B `seq=4096, GBS=4` 全深度验证）

> **基线显存墙诊断**：在 `seq=4096, GBS=4` 下，未适配的 Eager 注意力若直接跑 `MBS=4, accum=1`，6 层 GQA 物化 `[4, 32, 4096, 4096]` FP32 注意力矩阵导致峰值分配显存高达 **`121.10 GiB`（`reserved 122.93 GiB` -> 严重虚拟 OOM）**！因此合法未适配强基线必须采用 **`MBS=1, grad_accum=4`**（峰值分配显存 `34.09 GiB`，零 OOM）。

| 评测维度 | 未适配强基线（HF Eager `MBS=1×4`） | 未融合 `MBS=4` 对照（证明显存墙） | 均衡显存 Pareto 解（`MCore + ChunkCE, MBS=4`） | 最低显存 Pareto 解（`MCore + ChunkCE + Selective AC`） | **最终吞吐胜出解（`MCore 全融合 + MBS=4×1`）** | **16L 最终加速比 / 收益** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **微批次布局 (`MBS × Accum`)** | `1 × 4` | `4 × 1` | `4 × 1` | `4 × 1` | **`4 × 1`** | 消除 4× 微批次串行启动 |
| **16L 稳态步时 `step_time_ms`** | `1751.88 ms` | `1667.81 ms` (OOM) | `785.05 ms` | `838.01 ms` | **`741.68 ms`** | **`2.3620×`（步时降低 57.66%）** |
| **16L 稳态吞吐 `steady_tok/s`** | `9,352.24 tok/s` | OOM 否决 | `20,869.99 tok/s` | `19,551.00 tok/s` | **`22,090.41 tok/s`** | **`+136.20%`** |
| **16L 端到端吞吐 `e2e_tok/s` (10+20步)** | `9,326.30 tok/s` | OOM 否决 | `20,809.85 tok/s` | `19,494.94 tok/s` | **`22,026.47 tok/s`** | **`+136.18%`** |
| **16L 综合计分吞吐 `composite_tok/s`** | `9,347.05 tok/s` | OOM 否决 | `20,857.96 tok/s` | `19,539.79 tok/s` | **`22,077.62 tok/s`** | **`2.3620×`** |
| **16L 峰值分配显存 `peak_alloc`** | `34.09 GiB` | `121.10 GiB` (**OOM**) | **`26.11 GiB`** | **`18.19 GiB`** | **`40.31 GiB`** (`res 42.52 GiB`) | 较同 `MBS=4` 省 **`80.80 GiB`** 显存！ |
| **16L 算子派发总数 `op_count`** | `10,328` | `2,248` | `1,120` | `1,316` | **`1,006`** | **算子派发锐减 `-90.26%`** |
| **跨卡通信事件数 `comm_count`** | `0` | `0` | `0` | `0` | **`0`** | 严格锁定单卡 `1/1/1/1` |

---

## 4. 四代 Profiling 驱动的 RSI 进化轨迹与消融分析

### 4.1 4 层混合切片（3×Short-Conv + 1×GQA，`seq=4096, GBS=4`）阶梯演进（`results/T05/ablations.json`）

| 演进阶段 | 累计激活补丁集 | 4L 步时 (ms) | 4L 峰值显存 | 融合命中率 | 4L 综合吞吐 (tok/s) | 相对基线加速比 | 核心瓶颈突破解析 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 0** | `[]`（HF Eager `MBS=1×4` 基线） | `457.02` | `10.44 GiB` | `0.00%` | `35,828.99` | `1.000×` | `_to_copy` 占 `68.78 ms`、`mul` 占 `51.08 ms`、Eager Softmax+BMM 占 `62.68 ms` |
| **Stage 1** | `['mcore_pack']` | `452.14` | `10.44 GiB` | `0.00%` | `36,216.52` | `1.011×` | 离线预合并 `linear_qkv`、`linear_fc1`、消除冗余 `pad_mask` 与 `.contiguous()` 拷贝 + `foreach` AdamW |
| **Stage 2** | `+ ['short_conv', 'rmsnorm', 'rope', 'swiglu']` | `397.58` | `9.91 GiB` | `12.24%` | `41,186.21` | `1.150×` | 全网 45 处 `npu_rms_norm`（含 QK Norm）+ `npu_swiglu` + `npu_rotary_mul` + 左填充因果短卷积 |
| **Stage 3** | `+ ['attention']` (`MBS=1×4`) | `275.87` | **`6.88 GiB`** | `14.08%` | `59,356.86` | `1.657×` | `seq=4096` `npu_fusion_attention` 免除 GQA `4× repeat_kv` 展开与 $O(S^2)$ 矩阵物化，显存骤降 34% |
| **Stage 4** | **`+ ['mbs4']`（`MBS=4×1` 吞吐冠军）** | **`259.37`** | `22.36 GiB` | `12.50%` | **`63,132.38`** | **`1.762×` (16L `2.362×`)** | 显存释放解锁单步满批次 `16,384` tokens，Cube GEMM 饱和度提升且内核启动减至 1/4 |
| **Stage 5** | `+ ['chunk_loss']`（显存 Pareto 精英 1） | `302.74` | **`8.17 GiB`** | `8.96%` | `54,088.21` | `1.510×` (16L `2.232×`) | 消除 `[16384, 65536]` FP32 Logits（省 **`14.20 GiB`** 峰值显存，16L 下仅 `26.11 GiB`） |
| **Stage 6** | `+ ['checkpoint']`（显存 Pareto 精英 2） | `313.69` | **`6.28 GiB`** | `11.83%` | `52,200.55` | `1.457×` (16L `2.091×`) | 选择性重算保留 GEMM/Conv/FA 输出，16L 全深度显存压至极致的 **`18.19 GiB`** |

> **为什么 T05 吞吐胜出解不开启 `chunk_loss` 与 `checkpoint`（与 T04 恰好相反）？**
> 在 T04（8.19B 参数）中，关闭 `chunk_loss/checkpoint` 会以 `80.36 GiB` 击穿 64 GiB 显存上限；而在 T05（1.17B 参数）中，`npu_fusion_attention` 已将 16L `MBS=4` 峰值显存从 `121.10 GiB` 降至 `40.31 GiB`（`reserved 42.52 GiB < 64 GiB`），完全处于 64 GiB 安全水位之内！因此 RSI 自动依据 Pareto 前沿与 16L 容量门禁，避免了不必要的 Logits 分块与激活重算开销，在 16L 上比开启 `chunk_loss + checkpoint`（`838.01 ms`）再快 **`96.33 ms`（+13.0%）**，同时将两个低显存解保留在 5D Pareto 档案中。

### 4.2 单因素 Leave-One-Out 消融（4 层切片，基于胜出配置）

- **移除 `attention`（退回 Eager GQA）**：步时从 `259.37 ms` 恶化至 `380.31 ms`（**`+120.94 ms`, +46.6%**），4L 显存飙至 `34.47 GiB`（16L 下直接 `121.10 GiB` OOM），为第一核心收益源；
- **移除 `rmsnorm`**：步时恶化至 `298.16 ms`（**`+38.79 ms`, +15.0%**），全模型每层含 `operator_norm`、`ffn_norm` 及 GQA `q_layernorm/k_layernorm`，FP32 转型带宽占比极高；
- **移除 `mbs4`（退回 `MBS=1, accum=4`）**：步时恶化至 `275.87 ms`（**`+16.50 ms`**，16L 下差距扩大至微批次循环 4 倍启动开销）；
- **移除 `swiglu`**：步时恶化至 `270.57 ms`（**`+11.20 ms`, +4.3%**），得益于 MCore 预合并 `linear_fc1` 零 `torch.cat` 开销；
- **移除 `rope`**：步时恶化至 `261.07 ms`（**`+1.70 ms`**）；
- **关于 `short_conv` 的诚实标尺发现**：原生 MCore `_MCoreShortConv` 相比 HF `_HFShortConv` 消除了全 1 掩码广播乘法与输出 `.transpose(-1,-2).contiguous()` 布局拷贝；但在冻结 `op_lut.py` 下，自定义 Python Autograd 左填充卷积反传的 3 次切片归约会比单次 C++ `aten.convolution_backward`（在 `op_lut` 中 `flops=0` 仅按单次 `Roofline` 计 `0.20 ms`）多计 `2.58 ms`（已如实记录于 `rsi_audit_t04_t05.md` `RSI-G4`）。

---

## 5. 正确性、拼包边界隔离与数值门禁验证

1. **CPU FP64 数值等价与拼包文档短卷积边界隔离门禁（`t05_tiny_gate`）**：
   - 在含 2 段变长拼包文档（`cu_seqlens = [7, 16]`）的微缩双精度混合模型上，对比未打补丁 HF FP64 模型与加载转换后权重的 MCore 全补丁模型（含 `cu_seqlens` 文档边界 `K-1` 因果卷积状态重置，对齐 `LL-RL-001`）：
   - **正例结果**：`passed = True`，`loss_diff = 0.0`，`grad_diff = 4.44e-16`，`update_diff = 5.52e-15`（远低于 `1e-10` 阈值）；
   - **负例结果（`corrupt=True` 注入跨文档短卷积边界泄漏）**：`passed = False`，门禁精准捕获前 `K-1` token 的跨文档状态污染并拒绝。
2. **运行时不变量校验**：
   - 单卡 `comm_count == 0`，`implicit_syncs == []`，`silent_fallbacks == []`；
   - `MindSpeedPatchesManager` 注册与退出清理 100% 无残留。
3. **落盘产物清单（`agents/v44_pretrain_t01_t06/results/T05/`）**：
   - `summary.json`、`generations.json`、`ablations.json`、`baseline_trace.json`、`winner_trace.json`。
