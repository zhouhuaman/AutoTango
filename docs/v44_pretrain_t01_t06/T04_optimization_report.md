# AscendInfraBench T04 预训练联合优化报告：MindSpeed-LLM · Qwen3-8B 四卡协同搜索（Scope = Joint）

> **证据等级严格声明**：本报告全部性能与显存数据均通过 **V1.5 冻结标尺虚拟拦截回放（`level="V1.5", verified_npu=False, V2=0`）** 真实跑出（`VirtualNPUShim + FakeHCCLContext + VirtualDispatchMode + NPUCachingAllocatorReplay + VirtualAscendProfiler`，硬件模型 `Ascend910B2` 64 GiB HBM），未修改任何冻结标尺代码（`ruler.sha256` 7/7 完全一致），且全部通过单进程 CPU FP64 正/负例数值等价门禁。

---

## 1. 任务定义与真实模型工作负载规格

- **赛题编号与作用域**：`T04` · `MindSpeed-LLM · Qwen3-8B 4-NPU Training (Joint)`（`Scope=Joint`, `≤4 NPUs`）
- **评测负载与计分口径**：BF16 预训练，默认基线 `PP2-DP2`，序列长度 `seq=2048`，全局批次 `GBS=16`（每步优化器更新全局处理 `32,768` tokens），`30` 步优化器更新；综合吞吐指标 `Training tok/s = 0.8 × steady_tok/s + 0.2 × e2e_tok/s`。
- **真实上游模型架构（Qwen3-8B-Base 精确几何）**：
  - 真实实例化上游 `mindspeed_llm.fsdp2.models.qwen3.qwen3.Qwen3ForCausalLM` + `mindspeed.patch_utils.MindSpeedPatchesManager`；
  - 架构参数：`hidden_size=4096, intermediate_size=12288, num_attention_heads=32, num_key_value_heads=8 (GQA 4:1), head_dim=128, vocab_size=151936, tie_word_embeddings=False`（独立 `embed_tokens` 与 `lm_head`）；
  - 参数规模：2 层代表性搜索切片全局参数量 **`1,630,556,672`（1.63B）**；**36 层全深度模型全局参数量 `8,190,735,360`（8.19B）**。

---

## 2. 核心实测结果总览（36 层 8.19B 全深度验证 & 2 层搜索切片）

| 评测维度 | 默认强基线（`PP2-DP2 1F1B`, 未打补丁） | 朴素基线对照（`PP2-DP2 GPipe`） | 36L 最低显存 Pareto 解（`TP2-DP2 + SP/MC2 + 7 补丁`） | **最终 Joint 胜出解（`DP4-ZeRO2 MBS=4 + 7 补丁`）** | **36L 最终加速比 / 收益** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **并行拓扑 (`TP/PP/DP`)** | `1 / 2 / 2` (1F1B) | `1 / 2 / 2` (GPipe) | `2 / 1 / 2` (SP+MC2) | **`1 / 1 / 4` (ZeRO-2)** | 消除 PP 气泡与尾 Stage 失衡 |
| **微批次布局 (`MBS × Accum`)** | `1 × 8` | `1 × 8` | `4 × 2` | **`4 × 1`（零梯度累加驻留）** | 微批次循环次数 `8 → 1` |
| **36L 单步稳态耗时 `step_time_ms`** | `4472.93 ms` | `4472.93 ms` (OOM) | `3142.55 ms`（5补丁 `2596.33 ms`） | **`2503.42 ms`** | **`1.7867×`（步时降低 44.03%）** |
| **36L 稳态吞吐 `steady_tok/s`** | `7,325.84 tok/s` | OOM 否决 | `10,427.20 tok/s`（5补丁 `12,620.88`） | **`13,089.29 tok/s`** | **`+78.67%`** |
| **36L 端到端吞吐 `e2e_tok/s` (30步)** | `7,304.24 tok/s` | OOM 否决 | `10,398.91 tok/s` | **`13,042.61 tok/s`** | **`+78.56%`** |
| **36L 综合计分吞吐 `composite_tok/s`** | `7,321.52 tok/s` | OOM 否决 | `10,421.54 tok/s` | **`13,079.96 tok/s`** | **`1.7865×`** |
| **36L 峰值分配显存 `peak_alloc`** | `40.25 GiB` | `190.34 GiB` (**OOM**) | **`31.71 GiB`**（5补丁 `54.28 GiB`） | **`46.39 GiB`** (`res 49.05 GiB`) | **安全低于 64 GiB（零虚拟 OOM）** |
| **36L 通信重叠率 `comm_overlap`** | `0.00%` | `0.00%` | `54.88%` | **`76.22%`**（重叠 `340.30 ms`） | 暴露通信 `152.74 → 106.14 ms` |
| **36L 算子派发总数 `op_count`** | `31,540` | `31,540` | `12,844` | **`8,999`** | **算子启动削减 `-71.47%`** |
| **CPU FP64 数值等价门禁** | `PASS` (`diff=0.0`) | `PASS` | `PASS` (`< 1e-10`) | **`PASS` (`grad_diff=8.33e-17`)** | 负例注入 `corrupt=True` 100% 拦截 |

> **关键物理补充说明**：由于 V1.5 冻结标尺 `EventTape` 为单卡轨迹（`FakeHCCL.irecv` 仅计入 16 MiB 线速耗时 `0.30 ms`，未计入跨 Stage 1F1B 首尾微批次空等气泡 $\Delta T_{\text{pp\_bubble}} \approx \frac{PP-1}{M} T_{\text{comp}} \approx 540\text{ ms}$），默认 `PP2-DP2` 在真实四卡硬件上的实际步时约为 `~5,013 ms`，因此切向零流水气泡的 `DP4-ZeRO2` 在真实昇腾 910B2 四卡上的理论加速潜力可达 **`~2.00×`**（详见 `rsi_audit_t04_t05.md` `RSI-G2`）。

---

## 3. 四代 Profiling + HGR 驱动的 Joint 联合进化轨迹（`results/T04/generations.json`）

AutoTango RSI 联合搜索 **并行拓扑空间**（`PP2-DP2 GPipe` / `PP2-DP2 1F1B` / `TP2-DP2` / `TP2-DP2 + SP/MC2` / `DP4-ZeRO2 MBS={1,2,4}`）× **算子/通信/显存补丁空间**（`rmsnorm, rope, swiglu, attention, overlap, chunk_loss, checkpoint`）：

| 代数 | 候选标识 | 并行拓扑 (`TP/PP/DP, MBS×Acc`) | 激活补丁集 | 2L 步时 (ms) | 2L 分配显存 | 36L 全深度验证结果 (64 GiB 门禁) | 进化判定与物理归因 |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Gen 0** | `g0-c0` (基线) | `pp2_dp2_1f1b` (`1/2/2, 1×8`) | `[]` | `675.18` | `8.55 GiB` | **`PASS`** (`4472.93 ms`, `40.25 GiB`) | 默认基线：Stage 1 承担 8 次 `LMHead+CE` + 16 次 P2P + 同步 DP AllReduce |
| **Gen 1** | `g1-c0` | `pp2_dp2_gpipe` (`1/2/2, 1×8`) | `[]` | `675.18` | `23.21 GiB` | **`VETO (OOM)`** (`190.34 GiB > 64 GiB`) | 非交错 GPipe 同时驻留 8 个微批次激活图，显存暴增被拒 |
| **Gen 1** | `g1-c1` | `pp2_dp2_1f1b` (`1/2/2, 1×8`) | `rms,rope,swi,attn` | `580.66` | `7.90 GiB` | `PASS` (`2829.18 ms`, `32.99 GiB`) | 融合核心算子消除了 `_to_copy` 与 $O(S^2)$ 矩阵，但仍受困于 PP2 8 微批次开销 |
| **Gen 1** | `g1-c2` | `dp4_zero2_mbs1` (`1/1/4, 1×4`) | `overlap` | `434.48` | `15.75 GiB` | **`VETO (OOM)`** (`80.49 GiB > 64 GiB`) | **关键拓扑跃迁**：切至 `DP4-ZeRO2` 步时骤降 35.6%，但未开融合 Attention 在 36L OOM |
| **Gen 2** | `g2-c0` | `tp2_dp2` (`2/1/2, 2×4`) | `rms,rope,swi,attn,ovlp` | `359.00` | `8.21 GiB` | `PASS` (`2752.97 ms`, `38.36 GiB`) | TP2 切分权重降低显存，但每层正反传 4 次同步 TP `AllReduce` 拖慢吞吐 |
| **Gen 2** | `g2-c1` | `tp2_dp2_sp_mc2` (`2/1/2, 4×2`) | `rms,rope,swi,attn,ovlp` | `340.35` | `12.44 GiB` | `PASS` (`2596.33 ms`, `54.28 GiB`) | 启用昇腾 `npu_matmul_all_reduce` MC2 通算融合，成为 2L 切片表面最优 |
| **Gen 2** | `g2-c2` | `dp4_zero2_mbs2` (`1/1/4, 2×2`) | `rms,rope,swi,attn,ovlp` | `358.97` | `15.35 GiB` | **`VETO (OOM)`** (`68.35 GiB > 64 GiB`) | 36L 下 `accum=2` 跨微批次驻留 `15.26 GiB` `p.grad` 叠加未重算激活越过 64 GiB |
| **Gen 3** | `g3-c0` | `dp4_zero2_mbs4` (`1/1/4, 4×1`) | `rms,rope,swi,attn,ovlp` | `344.93` | `20.46 GiB` | **`VETO (OOM)`** (`80.36 GiB > 64 GiB`) | 36L 达 `2264.42 ms` 极速但无重算+全量 `[8192,151936]` FP32 logits 触发 OOM |
| **Gen 3** | `g3-c1` | `dp4_zero2_mbs4` (`1/1/4, 4×1`) | `+ chunk_loss` (6补丁) | `437.39` | `10.08 GiB` | **`VETO (OOM)`** (`69.98 GiB > 64 GiB`) | `chunk_loss` 削去 `10.38 GiB` logits 峰值，但 36L 激活仍超出 64 GiB 约 6 GiB |
| **Gen 3** | `g3-c2` | `pp2_dp2_1f1b_mbs2` (`1/2/2, 2×4`) | `+ chunk_loss` (6补丁) | `619.63` | `7.83 GiB` | `PASS` (`2671.41 ms`, `36.26 GiB`) | `PP2-DP2` 最优上限（仍慢于 `DP4-ZeRO2` 与 `TP2+MC2`） |
| **Gen 4** | **`g4-c0` (胜出)** | **`dp4_zero2_mbs4` (`1/1/4, 4×1`)** | **`+ chunk_loss, checkpoint` (全7补丁)** | **`445.53`** | **`8.80 GiB`** | **`PASS (WINNER)`** (**`2503.42 ms`, `46.39 GiB`**) | **Selective AC + Chunked CE 将 36L 压入 `46.39 GiB`，零层内 TP 通信夺冠！** |
| **Gen 4** | `g4-c2` | `tp2_dp2_sp_mc2` (`2/1/2, 4×2`) | `+ chunk_loss, checkpoint` (全7补丁) | `459.03` | `6.34 GiB` | `PASS` (`3142.55 ms`, **`31.71 GiB`**) | 36L 全场最低显存 Pareto 极值点（仅 `31.71 GiB`） |

---

## 4. 完整消融实验分析（`results/T04/ablations.json`）

### 4.1 胜出拓扑 `dp4_zero2_mbs4` 下的单因素 Leave-One-Out 消融

| 消融项（从 7 补丁胜出解移除） | 2L 步时 (ms) | 相对胜出解 $\Delta\text{ms}$ | 2L 峰值显存 | 36L 全深度可行性影响 | 关键算子级机理 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **完整胜出解（7 补丁全开）** | **`445.53`** | `0.00 ms` | **`8.80 GiB`** | **`PASS` (`46.39 GiB`)** | 吞吐、通信重叠与 64 GiB 显存边界的全局平衡点 |
| `without_overlap`（退回同步 DP AllReduce + 未分片 AdamW） | `553.95` | **`+108.42 ms`** | `14.47 GiB` | **`OOM` (>78 GiB)** | 失去 `76.2%` 通信重叠且每卡需保存完整 8.19B 优化器状态（仅静态即超 61 GiB） |
| `without_attention`（退回 Eager 矩阵乘注意力） | `525.28` | **`+79.74 ms`** | `13.98 GiB` | **`OOM` (>95 GiB)** | `MBS=4, seq=2048` 下物化 `[4, 32, 2048, 2048]` FP32 Softmax 导致带宽与显存双崩 |
| `without_rmsnorm`（退回 FP32 升维逐元素 RMSNorm） | `481.18` | **`+35.65 ms`** | `8.92 GiB` | 显著变慢 | 每层 4 处（含 `q_norm / k_norm`）FP32 `_to_copy` 转换与 `pow/mean/rsqrt` 碎核 |
| `without_rope`（退回 `cat/sin/cos` 旋转位置编码） | `450.34` | **`+4.81 ms`** | `8.80 GiB` | 变慢 | `npu_rotary_mul` 消除半维切片拼接 |
| `without_swiglu`（退回未融合 SiLU 门控） | `448.15` | **`+2.62 ms`** | `8.80 GiB` | 变慢 | 受上游 FSDP2 `fusions.py` 每步 `torch.cat` 权重拷贝抵消部分收益（见 `RSI-G5`） |
| `without_chunk_loss`（直接物化 `[8192, 151936]` FP32 Logits） | `353.07` | `-92.47 ms` (2L) | `19.18 GiB` (+10.38 GiB) | **`VETO: 36L OOM`** | 虽省去 `LMHead` 分块重算，但单次物化 `4.64 GiB` Logits + 反向梯度直接撑爆 36L 64 GiB |
| `without_checkpoint`（关闭选择性激活重算） | `437.39` | `-8.14 ms` (2L) | `10.08 GiB` | **`VETO: 36L 69.98 GiB OOM`** | 选择性重算保留全部 `mm / npu_fusion_attention` 输出，仅以 `<4%` 计算代价换取 **23.59 GiB** 36L 显存削减！ |

### 4.2 四卡并行拓扑横向对比（36 层 8.19B 全深度 vs 2 层切片）

- **为什么 `DP4-ZeRO2 (MBS=4, accum=1)` 击败 `PP2-DP2` 与 `TP2-DP2 + SP/MC2`？**
  1. **对比 `PP2-DP2`**：`PP2-DP2` 虽然把 36 层切分为每 Stage 18 层，但 `DP=2` 意味着每条流水线必须串行处理 `8` 个序列；更致命的是 **`LMHead (4096×151936 = 6.22 亿参数)` 无法被流水线切分**，Stage 1 必须对 **8 个序列**计算 `LMHead + CE`，而 `DP4` 每卡仅计算 **4 个序列**（`LMHead` 工作量减半），同时彻底消除了 16 次跨 Stage P2P 传输与 1F1B 填充/排空气泡。
  2. **对比 `TP2-DP2 + SP/MC2`**：在 2 层浅切片中由于词表参数占比高达 76.3%，`TP2` 词表切半掩盖了层内通信成本；但在 **36 层全深度**下，`TP2` 每个微批次必须执行 **72 次层内 TP 集合通信**（36 层 × 2 个 RowLinear），暴露通信达 `223.78 ms`，而 `DP4-ZeRO2` **层内通信严格为零**，整步仅在反传末尾通过异步 `ReduceScatter` / `AllGather` 隐藏 `76.22%` 的跨卡梯度同步（暴露通信仅 `106.14 ms`）。

---

## 5. 正确性与数值门禁验证

1. **微缩 CPU FP64 端到端数值等价门禁（`t04_tiny_gate`）**：
   - 正例校验（`dp4_zero2_mbs4` + 全部 7 个补丁，对比单进程未打补丁 FP64 基准前向 + 反向 + 分片 AdamW 更新）：
     `passed = True`，`loss_diff = 8.88e-16`，`grad_diff = 8.33e-17`，`update_diff = 2.51e-14`（远低于 `1e-10` 门限）；`pp2_dp2_1f1b` 与 `tp2_dp2_sp_mc2` 拓扑等价性同样 `< 1e-14` 全部通过。
   - 负例防作弊校验（`corrupt=True` 注入因果掩码/算子篡改）：`passed = False`，`grad_diff > 1e-2`，门禁 100% 准确拦截。
2. **运行时不变量校验**：
   - `FakeHCCLContext.validate_collectives()` 对所有拓扑对称性校验零死锁、零字节错配；
   - `implicit_syncs = []`，`silent_fallbacks = []`；退出上下文后 `MindSpeedPatchesManager.patches_info` 与 `transformers.modeling_qwen3` 100% 原位恢复。
3. **落盘产物清单（`agents/v44_pretrain_t01_t06/results/T04/`）**：
   - `summary.json`、`generations.json`、`ablations.json`、`baseline_trace.json`、`winner_trace.json`。
