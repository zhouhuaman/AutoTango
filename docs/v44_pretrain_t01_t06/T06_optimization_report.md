# AscendInfraBench T06 · OpenBuild Qwen3-4B 双卡分布式训练系统构建与多代 RSI 进化报告

> **证据等级严格声明**：本报告全部吞吐（`tok/s`）、单步耗时（`step_time_ms`）、通信重叠率（`comm_overlap_ratio`）与显存水位（`peak_allocated_gib` / `peak_reserved_gib`）均出自 **AutoTango V1.5 冻结标尺虚拟拦截回放（`level="V1.5"`, `verified_npu=False`, `V2=0`）**，通过真实 PyTorch ATen + `torch_npu` 虚拟流与融合算子垫片 + `FakeHCCLContext` + `VirtualAscendProfiler` + `NPUCachingAllocatorReplay(64 GiB)` 逐算子捕获回放产生；数值等价门禁与 Step 1..30 → Step 31 独立续训门禁均在真实 CPU 张量引擎（`FP64` 与 `BF16 + FP32 Master Shards`）上实测通过。未修改任何冻结标尺文件，零上游源码拷贝（Zero-Upstream-Copy）。

---

## 一、核心成果摘要（36 层全深度 `4,022,468,096` 参数实测）

针对 `OpenBuild · Qwen3-4B 2-NPU Distributed Training System`（`hidden=2560, intermediate=9728, heads=32, kv_heads=8, head_dim=128, vocab=151936, layers=36`，词嵌入与输出头权重绑定，共 **`4,022,468,096` ≈ 4.02B 参数**，双卡 `Ascend910B2` 64 GiB HBM，`BF16` 前反向 + `FP32` 主权重 AdamW），我们在 **36 层全深度** 下完成了 `Gen 0 → Gen 4` 多代 Profiling 驱动进化、强基线对标、9 组系统消融以及两项强制正确性/续训门禁验证：

| 对比方案 | `long_seq` 稳态吞吐<br>(`seq=2048, GBS=16`) | `update_heavy` 稳态吞吐<br>(`seq=512, GBS=64`) | **两档等权几何均值**<br>(官方主指标 ↑) | **相对朴素基线加速比**<br>(long / upd / **GM**) | **相对强基线加速比**<br>(long / upd / **GM**) | 36L 峰值分配显存<br>(long / upd, ≤64 GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gen 0 朴素基线**<br>(`gen0_naive_eager_ddp`) | `5,655.28 tok/s`<br>(`5,794.23 ms`) | `2,926.95 tok/s`<br>(`11,195.27 ms`) | **`4,068.50 tok/s`** | `1.0000×` / `1.0000×` / **`1.0000×`** | `0.7364×` / `0.5115×` / `0.6137×` | `61.57 GiB` / `49.11 GiB`<br>(`oom=False`) |
| **强基线（已开异步重叠）**<br>(`strong_baseline_async_overlap`) | `7,680.14 tok/s`<br>(`4,266.59 ms`) | `5,722.28 tok/s`<br>(`5,726.39 ms`) | **`6,629.32 tok/s`** | `1.3580×` / `1.9550×` / **`1.6294×`** | `1.0000×` / `1.0000×` / **`1.0000×`** | `54.08 GiB` / `41.62 GiB`<br>(`oom=False`) |
| **Gen 4 胜出架构 (Winner)**<br>(`gen4_adaptive_mbs_2_8_streaming_ce`) | **`11,993.36 tok/s`**<br>(`2,732.18 ms`) | **`13,837.99 tok/s`**<br>(`2,367.97 ms`) | **`12,882.70 tok/s`** | **`2.1207×`** / **`4.7278×`** / **`3.1664×`** | **`1.5616×`** / **`2.4183×`** / **`1.9433×`** | **`55.43 GiB` / `55.42 GiB`**<br>(`oom=False`) |

* **关键技术突破**：
  1. **单步算子下发数削减高达 97.0%**：在最严苛的 `update_heavy (seq=512, GBS=64)` 档位上，36 层单步设备算子数从朴素基线的 **`229,338` 个**（强基线仍高达 **`217,796` 个**）骤降至 **`6,888` 个**，HCCL 集合通信调用从 **`12,736` 次**（强基线 `796` 次）压降至 **`12` 次**（6 个均衡分桶 `ReduceScatter` + 6 个原地 `AllGather`）！
  2. **暴露通信削减 99.75%、重叠率达 `91.71%`**：暴露通信耗时从朴素基线的 `1,174.75 ms`（`long_seq`）/ `4,698.99 ms`（`update_heavy`）降至 **`11.91 ms`**（`131.81 ms` 通信被反向计算与分桶优化器更新完全掩盖）。
  3. **两项强制门禁全部比特级/机器精度级通过**：
     * **CPU FP64 双卡双步数值等价门禁**：正例 `loss_diff = 0.0`、`grad_max_diff = 3.47e-17`、`param_max_diff = 5.24e-16`（`< 1e-15`）；故意破坏 K/V 切片与梯度缩放的负例 `loss_diff = 5.63e-3`、`param_max_diff = 4.00e-3` 被严格拒绝。
     * **Step 1..30 存盘 → 异种子全新实例加载 → Step 31 独立续训门禁（`fresh_step_31=True`）**：`long_seq` 与 `update_heavy` 两档均达成 **`resume_loss_diff == 0.0`**、**`resume_param_diff == 0.0`**、**`resume_master_diff == 0.0`**；故意漏存 `optimizer_states`（`resume_param_diff = 3.91e-3`）与故意漏存 `fp32_master_shards`（`resume_master_diff = 3.66e-3`）两组负例均被门禁精准拦截。

---

## 二、从零构建的双卡 Qwen3-4B 训练系统架构设计

交付实现位于 `autotango/training/virtual_runtime/pretrain_t06_openbuild.py`（纯基础 `PyTorch / torch_npu / torch.distributed`，兼容 Python 3.9 与 Python 3.12，无任何 `MindSpeed` / `TorchTitan` 运行时依赖）：

```mermaid
flowchart TD
    subgraph FWD["Forward (BF16, Profile-Adaptive MBS: long_seq=2 / update_heavy=8)"]
        A["Just-in-Time Bucket AllGather Wait\n(Bucket b_i parameter view ready before first consumer layer)"] --> B["Tied Embedding (151936 x 2560)"]
        B --> C["36x Qwen3 Fused Block:\nnpu_rms_norm -> Fused QKV (6144x2560) -> QK npu_rms_norm -> npu_rotary_mul\n-> BSND npu_fusion_attention (32Q / 8KV Native GQA) -> O_proj\n-> npu_rms_norm -> Fused Gate+Up (19456x2560) -> npu_swiglu -> Down_proj"]
        C --> D["Final npu_rms_norm + Zero-Recompute StreamingLinearCrossEntropy (chunks=8)"]
    end
    subgraph BWD["Backward + Async Reverse Bucket ReduceScatter"]
        D --> E["Microbatch 1..Accum-1: Local Grad Accum (no_sync)"]
        E --> F["Final Microbatch: Post-Accumulate-Grad Hook on 6 Size-Balanced Buckets (~670M params each)\n-> Async reduce_scatter_tensor on rs_stream"]
    end
    subgraph OPT["Sharded Multi-Tensor FP32 Master Optimizer + In-Place Async AllGather"]
        F --> G["Reverse Bucket Pipeline (Bucket 5 -> 0):\nWait RS(b_i) -> AdamW(foreach=True) on Rank's 1/2 FP32 Master Shard\n-> Async In-Place all_gather_into_tensor(bucket_param_buffers[b_i]) on ag_stream"]
    end
```

1. **参数守恒与双向权重映射**：
   * 词表与 LM-Head 共享权重：`151,936 × 2,560 = 388,956,160`；
   * 每层精确包含：输入/后置 RMSNorm（`2 × 2,560`）、QKV 投影（离散 `4096+1024+1024` 或融合 `6144 × 2560 = 15,728,640`）、Qwen3 特有的 `q_norm` / `k_norm`（`2 × 128`）、输出投影 `o_proj`（`2560 × 4096`）、MLP Gate+Up（离散 `2 × 9728` 或融合 `19456 × 2560 = 49,807,360`）与 `down_proj`（`2560 × 9728`），单层共 `100,930,816` 参数；
   * 36 层加最终 `norm (2,560)` 合计严格恒等于 **`4,022,468,096` 参数**（所有进化代与基线 100% 一致）。
2. **原地连续分桶存储池（Zero-Copy Contiguous Bucket Parameter Views）**：
   * 将全网 290 个融合后张量按前向拓扑顺序与元素字节数均衡划分为 **6 个连续 `BF16` 参数池 `bucket_param_buffers[0..5]`**（每桶约 `6.70 亿` 参数 ≈ `1.34 GB`），所有 `nn.Parameter` 均为桶缓冲区的零拷贝 `view`；
   * 每个 Rank 仅持有本桶 `1/2` 切片的连续 `FP32` 主权重（`bucket_masters[bi]`）及单实例 `torch.optim.AdamW([m_shard], foreach=True)` 状态（`exp_avg`、`exp_avg_sq`），静态显存相比未分片全量 FP32 主权重方案直降 **`~22.5 GiB`**，且更新后 `all_gather_into_tensor` 直接原地写回 `bucket_param_buffers[bi]`，零额外全量缓冲拷贝。
3. **零重算原地流式线性交叉熵（`StreamingLinearCrossEntropyFn`）**：
   * 针对 `151,936` 超大词表导致 `[MBS×S, 151936]` FP32 logits 瞬时冲高数 GiB 显存的问题，自定义 `torch.autograd.Function` 将 token 维切分为 8 块流式处理：每块前向算出 `log_softmax` 累加 `nll_loss` 后，立即原地执行 `exp_()` 与 `scatter_add_` 求出精确 `dlogits = (softmax - one_hot) / N_valid`，当场完成 `grad_x` 与 `grad_w.addmm_` 累加并释放分块 logits。相比 `torch.utils.checkpoint` 分块交叉熵**省去 100% 的反向 LM-Head GEMM 重复计算**（单步立省 `~140 ms`），同时较未分块交叉熵降低峰值分配显存 **`5.49 GiB`**（`60.91 GiB → 55.43 GiB`）。

---

## 三、多代 Profiling 驱动 RSI 进化全轨迹（36 层全深度实测）

每一代均依据上一代胜出解在 `VirtualAscendProfiler` 下暴露的首要瓶颈定向生成候选，并在 36 层全深度两档负载上接受 **64 GiB 零 OOM + 零隐式同步 + 零静默回退 + 精确参数/Token 守恒 + FP64 数值等价** 五重一票否决门禁检验：

| 代际 / 候选 ID | Profiler 瓶颈诊断驱动的演化动作 | 门禁结论 | `long_seq`<br>耗时 / 吞吐 / 峰值显存 | `update_heavy`<br>耗时 / 吞吐 / 峰值显存 | **两档几何均值**<br>(`tok/s`) | 相对朴素基线<br>(**GM 加速比**) | 相对强基线<br>(**GM 加速比**) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gen 0 (Baseline)**<br>`gen0_naive_eager_ddp` | 初始朴素双卡训练器：`MBS=1` 微批同步 AllReduce、离散 Q/K/V 与 Gate/Up、eager 算子、逐参数未融合 FP32 AdamW | PASS | `5794.23 ms`<br>`5,655.28 tok/s`<br>`61.57 GiB` | `11195.27 ms`<br>`2,926.95 tok/s`<br>`49.11 GiB` | **`4,068.50`** | `1.0000×` | `0.6137×` |
| **Strong Baseline**<br>`strong_baseline_async_overlap` | 强基线对照：已启用 `no_sync` + 逐参数异步 `ReduceScatter` + 分片 FP32 AdamW + 异步 `AllGather` 重叠（`MBS=1`，eager 算子） | PASS | `4266.59 ms`<br>`7,680.14 tok/s`<br>`54.08 GiB` | `5726.39 ms`<br>`5,722.28 tok/s`<br>`41.62 GiB` | **`6,629.32`** | `1.6294×` | `1.0000×` |
| **Gen 1a**<br>`gen1_nosync_only` | **瓶颈**：Gen 0 暴露 `all_reduce` 高达 `1.17s / 4.70s`（微批重复同步风暴）→ 引入 `no_sync()` 仅末微批同步 | PASS | `4644.70 ms`<br>`7,054.92 tok/s`<br>`61.57 GiB` | `6104.50 ms`<br>`5,367.84 tok/s`<br>`49.11 GiB` | `6,153.84` | `1.5126×` | `0.9283×` |
| **Gen 1b (Selected)**<br>`gen1_nosync_fused_qkv_gateup` | **瓶颈**：每层 7 次零散 GEMM → 在 `no_sync` 基础上**融合 QKV (`6144×2560`) 与 Gate+Up (`19456×2560`)**（算子数减 `~2.0 万`） | **PASS ★** | `4626.91 ms`<br>`7,082.04 tok/s`<br>`61.57 GiB` | `5988.38 ms`<br>`5,471.93 tok/s`<br>`49.11 GiB` | **`6,225.15`** | **`1.5301×`** | `0.9390×` |
| **Gen 2 (Selected)**<br>`gen2_ascend_fused_kernels` | **瓶颈**：Gen 1 Vector/Elemwise 散碎算子（`mul/add/to_copy/pow/repeat_interleave`）占 >70% 算子数 → 启用 **`npu_rms_norm` + `npu_rotary_mul` + `npu_swiglu` + `BSND npu_fusion_attention` (原生 GQA)** | **PASS ★** | `3331.53 ms`<br>`9,835.71 tok/s`<br>`56.68 GiB` | `3942.42 ms`<br>`8,311.65 tok/s`<br>`48.58 GiB` | **`9,041.62`** | **`2.2223×`** | **`1.3639×`** |
| **Gen 3 (Selected)**<br>`gen3_bucketed_zero2_foreach_overlap` | **瓶颈**：Gen 2 同步 `all_reduce` 完全暴露 + 未分片优化器占满显存阻塞扩微批 → 启用 **6-Bucket 连续池逆序异步 RS + 分片 `AdamW(foreach=True)` + 原地异步 AG**（重叠率达 **`91.71%`**，显存立省 `7.5 GiB`） | **PASS ★** | `2891.34 ms`<br>`11,333.14 tok/s`<br>`49.19 GiB` | `3502.23 ms`<br>`9,356.33 tok/s`<br>`42.76 GiB` | **`10,297.41`** | **`2.5310×`** | **`1.5533×`** |
| **Gen 4a (WINNER)**<br>`gen4_adaptive_mbs_2_8_streaming_ce` | **瓶颈**：Gen 3 在 `update_heavy` 仍跑 32 次 `512`-token 微批（`52,344` ops）→ **两档自适应微批 `MBS=(2, 8)` + 零重算流式分块交叉熵 (`chunks=8`)**（两档均压至 4 次微批、`6,888` ops，显存 `55.43 GiB < 64 GiB`） | **PASS 🏆** | **`2732.18 ms`**<br>**`11,993.36 tok/s`**<br>**`55.43 GiB`** | **`2367.97 ms`**<br>**`13,837.99 tok/s`**<br>**`55.42 GiB`** | **`12,882.70`** | **`3.1664×`** | **`1.9433×`** |
| **Gen 4b (Vetoed)**<br>`gen4_aggressive_mbs_4_16_no_recompute` | 激进继续倍增微批至 `MBS=(4, 16)`（`8,192` tok/mb，无层重算）测试 36L HBM 极限 | **VETO ❌**<br>(`72.66 GiB` OOM) | `2629.16 ms`<br>(`12,463.31` 理论)<br>**`72.66 GiB` OOM** | `2265.13 ms`<br>(`14,466.25` 理论)<br>**`72.66 GiB` OOM** | *(被 OOM 否决)* | *(Vetoed)* | *(Vetoed)* |
| **Gen 4c**<br>`gen4_aggressive_mbs_4_16_selective_recompute_12` | 为挽救 `MBS=(4, 16)` OOM 开启前 12 层（33%）选择性激活重算（显存压回 `62.16 GiB` 过门禁，但 12 层前向 GEMM 重算开销反超微批收益） | PASS | `2833.02 ms`<br>`11,566.46 tok/s`<br>`62.16 GiB` | `2428.54 ms`<br>`13,492.87 tok/s`<br>`62.16 GiB` | `12,492.58` | `3.0706×` | `1.8844×` |

---

## 四、系统消融实验与收益-代价权衡分析（`ablations.json` 36L 实测）

围绕胜出解 `gen4_adaptive_mbs_2_8_streaming_ce`（`GM = 12,882.71 tok/s`，峰值 `55.43 GiB`），我们在 36 层全深度下完成了完整的 **Leave-One-Out 消融** 与 **分块交叉熵 / 选择性重算权衡实验**：

| 消融项 (`ablation_tag`) | 门禁 | `long_seq` 吞吐 | `update_heavy` 吞吐 | 两档几何均值 | **相对 Winner 变化** | 36L 峰值分配显存 | 物理机制解读 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`winner_full`（完整胜出解）** | **PASS** | `11,993.36` | `13,838.01` | **`12,882.71`** | **`0.00%`** | `55.43 GiB` | 全优化协同工作点，安全留出 `8.57 GiB` 分配余量 |
| `ablate_sync_step_allreduce_no_zero2`<br>（退回同步步级 AllReduce + 未分片优化器，`MBS=1`） | PASS | `9,617.67` | `7,148.73` | `8,291.81` | **`-35.64%`** | `54.66 / 48.58 GiB` | 贡献最大支柱：6-Bucket ZeRO-2 既消灭暴露通信与逐参数更新开销，又腾出显存解锁自适应大 `MBS` |
| `ablate_no_ascend_fused_ops`<br>（关闭昇腾融合算子，保持 `MBS=(2, 8)`） | **OOM ❌** | `8,434.96` | `9,470.81` | `8,937.89` | **`-30.62%` 且 OOM** | **`65.21 GiB` (>64G)** | 极其关键发现：关闭昇腾融合算子不仅使吞吐暴跌 30.6%，且未融合 FP32 RMSNorm 与 GQA `repeat_interleave(4)` 使 36L 激活暴涨 `+9.78 GiB` 直接触发 OOM！ |
| `ablate_no_adaptive_mbs_keep_mbs1`<br>（关闭自适应微批，锁定两档 `MBS=1`） | PASS | `11,044.65` | `7,908.18` | `9,345.75` | **`-27.46%`** | `47.17 / 42.76 GiB` | `update_heavy` 从 `13,838` 跌回 `7,908 tok/s`（`-42.9%`），证明自适应微批对短序列高频更新档的决定性作用 |
| `ablate_no_fused_qkv_gateup_proj`<br>（拆回离散 Q/K/V 与 Gate/Up 5 个 Linear） | PASS | `11,671.81` | `13,411.70` | `12,511.55` | **`-2.88%`** | `55.43 GiB` | 融合 QKV 与 Gate+Up 稳定贡献 `+3.0%` 端到端净吞吐并免除 `npu_swiglu` 前的 `torch.cat` 拷贝 |
| **`ablate_unchunked_full_ce`**<br>（关闭流式分块 CE，直接物化全词表 FP32 logits） | PASS | `12,010.11` | `13,860.31` | `12,902.09` | `+0.15%` | **`60.91 GiB` (+5.49G)** | 未分块 CE 虽有 `0.15%` 微弱算子合并优势，但 151,936 词表 FP32 logits 令显存暴涨 **`+5.49 GiB`** 逼近 64 GiB 临界区；`StreamingLinearCE` 以几乎零开销（`0.15%`）换取 `5.49 GiB` 宝贵安全余量 |
| **`ablate_checkpoint_chunk_ce`**<br>（改用 `torch.utils.checkpoint` 分块 CE） | PASS | `11,476.22` | `13,154.09` | `12,286.55` | **`-4.63%`** | `56.44 GiB` | `checkpoint` 分块 CE 在反向把超大词表 LM-Head GEMM 重算第二遍，浪费 `~140 ms/step`，完败于我们的零重算 `StreamingLinearCE` |
| **`ablate_selective_recompute_33pct_mbs_2_8`**<br>（在 `MBS=(2, 8)` 开启 12 层选择性重算） | PASS | `11,149.49` | `12,929.94` | `12,006.76` | **`-6.80%`** | `50.18 GiB` (-5.25G) | 在 `MBS=(2, 8)` 已满足 `<64 GiB` 时开启 33% 层重算虽省 `5.25 GiB`，但重算 FLOPs 净亏 `6.80%` 吞吐 |
| **`ablate_selective_recompute_50pct_mbs_4_16`**<br>（开启 18 层重算以解锁 `MBS=(4, 16)`） | PASS | `11,164.74` | `13,053.69` | `12,072.32` | **`-6.29%`** | `56.91 GiB` | 18 层重算成功消除 `MBS=(4, 16)` 的 `72.66 GiB` OOM，但 50% Transformer 层重算代价超过微批翻倍收益，证明 **`MBS=(2, 8)` + 零层重算 + 流式分块 CE** 是 64 GiB 约束下的全局 Pareto 最优甜点！ |

---

## 五、强制正确性门禁与 Step 30 → Step 31 独立续训门禁详表

### 1. 真实 CPU FP64 微缩双卡模型数值等价门禁
在真实 CPU `torch.float64` 双 Rank 环境下（保留绑定词表、2:1 GQA、Qwen3 `q_norm/k_norm`、RoPE、SwiGLU 及 `-100` ignore mask），连续执行 2 步完整更新，严格对标 `Gen 0`（`MBS=1, accum=4` 微批同步 AllReduce + 离散投影 + 全量 CE + 未分片 AdamW）与 `Gen 4 Winner`（`MBS=4, accum=1` + 融合 QKV/GateUp + `StreamingLinearCrossEntropy` + 6-Bucket ReduceScatter + 分片 `AdamW(foreach=True)` + 原地 AllGather）：

| 测试用例 | 步 1 / 步 2 Loss 差值 (`loss_diff`) | 首步归约梯度最大差 (`grad_max_diff`) | 更新后全参数最大差 (`param_max_diff`) | 双卡间参数一致性 (`cross_rank_diff`) | 门禁判定 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **正例（Baseline vs Gen 4 Winner）** | **`0.0`** | **`3.47 × 10⁻¹⁷`** | **`5.24 × 10⁻¹⁶`** | **`0.0`** | **PASS ✅** (`< 10⁻¹⁰`) |
| **负例（注入切片错位/漏除 `world_size`）** | `5.63 × 10⁻³` | `9.32 × 10⁻²` | `4.00 × 10⁻³` | `0.0` | **REJECTED ✅** (成功拦截) |

### 2. 真实 Step 1..30 存盘 → 全新实例加载 → Step 31 独立续训门禁（`fresh_step_31.json`）
在真实 `BF16` 计算 + 双卡分片 `FP32 Master-Weight` 6-Bucket AdamW 训练器上，对比 **连续不中断跑完 Step 1..31 的参考模型** 与 **跑完 Step 1..30 序列化落盘（`step_0030_rank_{0,1}.pt`）→ 销毁实例 → 使用异种子（`seed + 999`）初始化全新模型/优化器/RNG → 加载落盘状态独立运行 Step 31（`fresh_step_31=True`）** 的续训模型：

| 续训检验场景 | `fresh_step_31` | Step 1..30 前缀差 | **`resume_loss_diff`** | **`resume_param_diff`** | **`resume_master_diff`** | 门禁判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **正例：`long_seq` 档 (Step 30 → 31)** | `True` | `0.0` | **`0.0`** | **`0.0`** | **`0.0`** | **PASS ✅** |
| **正例：`update_heavy` 档 (Step 30 → 31)** | `True` | `0.0` | **`0.0`** | **`0.0`** | **`0.0`** | **PASS ✅** |
| **负例 A：故意漏存分片 `optimizer_states`** | `True` | `0.0` | `0.0` *(前向步 31 未用新参)* | **`3.91 × 10⁻³`** | **`5.09 × 10⁻⁴`** | **REJECTED ✅** (成功拦截) |
| **负例 B：故意漏存各卡 `fp32_master_shards`** | `True` | `0.0` | `0.0` | **`3.91 × 10⁻³`** | **`3.66 × 10⁻³`** | **REJECTED ✅** (成功拦截) |

---

## 六、交付文件清单与复现命令

* **核心训练栈与 RSI 引擎**：`autotango/training/virtual_runtime/pretrain_t06_openbuild.py`
* **双环境精炼单测套件**：`autotango/tests/test_v44_pretrain_t06_openbuild.py`
* **36 层全深度实验产物目录**：`agents/v44_pretrain_t01_t06/results/T06/`
  * `summary.json`、`generations.json`、`ablations.json`、`fresh_step_31.json`
  * `long_seq_baseline_trace.json`、`long_seq_winner_trace.json`、`update_heavy_baseline_trace.json`、`update_heavy_winner_trace.json`
* **RSI 系统自我诊断报告**：`agents/v44_pretrain_t01_t06/rsi_audit_t06.md`

```bash
# 1. Python 3.12 (含上游挂载环境) 单测验证
PYTHONPATH=.:refs_v4/MindSpeed:refs_v4/MindSpeed-LLM:refs_v4/torchtitan:refs_v4/torchtitan-npu \
  refs_v4/.venv_real_rsi/bin/python -B -m unittest -v autotango/tests/test_v44_pretrain_t06_openbuild.py

# 2. Python 3.9 (纯净无上游依赖环境) 单测验证
PYTHONPATH=. python3 -B -m unittest -v autotango/tests/test_v44_pretrain_t06_openbuild.py
```
