# 7.4 openPangu-op 昇腾核心算子重写与 Tango-KIR 映射

把百万上下文（$L = 10^6$）的 DeepSeek Sparse Attention（DSA）训练步拆到算子边界上，单层会同时撞上三堵带宽与算力失配墙：稀疏注意力按每个 Query 独立收集 `Top-2048` 的 576 维潜空间 KV 行，产生 $7.08\text{ TB}$ 逻辑搬运；Lightning Indexer 把 32 个头的未归约 FP32 相关性得分从 Cube 写回 GM 交由 Vector 加权求和，单向倾泻 $64\text{ TB}$ 中间流量；4 流流形约束超连接（mHC）为了维持 24-bit FP32 投影精度，被迫先在 Vector 上把 BF16 激活升格写回 GM，再送进吞吐仅及 BF16 四分之一（Atlas A3）乃至十六分之一（Ascend 950）的 FP32 Cube 通道。

承接 [0.1 昇腾达芬奇微架构与 Roofline 模型](../00-foundations/01-ascend-hardware-architecture.md) 与 [4.2 全栈知识库、Atom 与 7-Slot 护栏](../04-rsi-architecture/02-knowledge-base-and-guards.md)，本章深入解析 `openPangu-op`（上游基线提交 `414a6ae1cf51`）面向 Atlas A2/A3 与 Ascend 950 的全系核心算子重写工程，并给出其在 AutoTango 知识库中的 `KIR-PANGU-OP-001..008`、`ATOM-PANGU-OP-01..10`、`LL-PANGU-OP-001..006` 及可执行护栏映射。

---

## 1. 微架构演进与两条算子重写定律

`openPangu-op` 覆盖稀疏注意力（Pangu Grouped SFA、Pangu Indexer）、多流残差超连接（Pangu mHC / Mega mHC）、微缩放低精度量化（Dual-Axis Block MX）、编译融合记忆与伪量化（PyPTO Engram / QAT）、单边通信计算融合（MoonEP MC2）以及 MLA 缓存前处理与混合线性递推。表面上看这些算子分属不同网络模块，底层却全部由 **Atlas A2/A3（`arch22` / NPU Arch 2201）** 与 **Ascend 950（`arch35` / Atlas A5）** 的四组定量微架构比值所支配。

**表 1-1：Atlas A3 与 Ascend 950 算子微架构关键比值对照**

| 硬件平台 | 整体 `Cube : Vector` 算力比 | `FP32@Cube : FP32@Vector` | `BF16@Cube : FP32@Cube` | 导出 `BF16@Cube : FP32@Vector` | `Cube <-> Vector` 核内数据通路与专用硬件特性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Atlas A3** (`ascend910_93`, `arch22`) | **16 : 1** | **16 : 1** | **4 : 1** | **64 : 1** | **仅限 GM 中转**（`Cube Fixpipe -> GM -> Vector MTE2` 或逆向）；`asc_copy_l0c2l1` 支持将 FP32 `L0C -> L1` 留在 Cube 内部并内联 ReLU；MTE1 `L1 -> L0A`（256 B/cycle）与 `L1 -> L0B`（128 B/cycle）呈 **2 : 1** 非对称带宽 |
| **Ascend 950** (`ascend950`, `arch35`) | **8 : 1** | **2 : 1** | **16 : 1** | **32 : 1** | **片上直连 CV 通路**（`Cube L0C -> Vector UB`、`Cube L1 <-> Vector UB`）；硬件 Vector `Histograms` 与基数 `TopK`；原生 `32x32` `UE8M0` Block MX（`FP8`/`FP4`）；`URMA`（`UBC_CTP`）单边对端 DMA |

从表 1-1 的硬件梯度出发，`openPangu-op` 的全部重写策略收敛为两条相互咬合的设计定律：**活儿尽量迁给 Cube，数据尽量少搬**。

1. **定律一：活儿尽量迁给 Cube（以可控代数膨胀换取引擎跃迁）**
   - 在 Atlas A3 上，`BF16@Cube : FP32@Vector = 64 : 1`。只要一段 Vector 逐头加权归约（如 Indexer 的 $H^I$ 头求和）、逐流混合（如 `mHC Post`）或平方和统计（如 `mHC Pre` 的 `inv_rms`）能够通过分块对角化、水平/垂直矩阵拼接或 Gram 展开改写为规整的 BF16 Cube 矩阵乘，即便原是逐元素归约的代数 FLOP 膨胀 $16\times$，理论净计算吞吐仍有 $64 / 16 = 4\times$ 的正收益，且能腾出拥塞的 AIV 向量流水并发执行后处理。
   - 面对必须维持 24-bit 尾数精度的 FP32 投影，受限于 A3 `4:1`、Ascend 950 `16:1` 的 `BF16@Cube : FP32@Cube` 吞吐落差，用 3 片未缩放 RNE 舍入的 BF16 残差权重做三次 BF16 Cube 矩阵乘级联补偿，在算力与搬运两端同时击败原生 FP32 Cube 通道。
   - 当硬件演进至 Ascend 950，`Cube : Vector` 收敛为 `8 : 1` 且 Vector 增配硬件直方图与基数 `TopK`，分块对角零填充的盈亏平衡点发生翻转——此时算子调度器必须按微架构临界点自适应将加权归约退回强化后的 Vector，杜绝跨代盲目移植。
2. **定律二：数据尽量少搬（顺应端口非对称性、消灭 GM 中转与跨卡握手）**
   - **顺应 2:1 MTE1 端口带宽**：在 Arch 2201 上，`L1 -> L0A` 带宽（`256 B/cycle`）是 `L1 -> L0B`（`128 B/cycle`）的两倍。凡是「高吞吐流式大块」乘「低频复用驻留小块」的 GEMM（如 SFA 的 PV 乘法、Indexer 的两阶段相关性与加权乘法），一律实施代数转置 $C^{\mathsf{T}} = B^{\mathsf{T}} A^{\mathsf{T}}$，迫使流式大操作数走 `256 B/cycle` 的 `L0A` 端口，驻留操作数停在 `128 B/cycle` 的 `L0B` 端口。
   - **斩断片外 GM 往返放大**：通过 4-Query 位掩码去重把离散 KV 收集压入单遍 `FRACTAL_NZ` 工作区；通过 `asc_copy_l0c2l1` 将未归约的 FP32 中间矩阵封锁在 464 KiB Cube L1 内；通过跨层 5-Stage `PanguMegaMhc` 融合、双轴单遍 `32x32` MX 量化、PyPTO `CacheMode=0` 编译裁剪与反向零缓存重计算、以及词表并行交叉熵原地覆写，彻底消除中间大张量的 HBM 落盘。
   - **单边零 DCCI 跨卡直通**：在 MoE 专家并行中，以确定性 $2E$ 虚拟专家规划配合单核独占 URMA 单边直推与 `0x7FC0DEAD` 哨兵门控的 1 MiB 拉取归约，省去双边主机同步、$R$ 倍窗口内存膨胀及标量 `DCCI` 刷盘开销。

```mermaid
flowchart TD
    HW["微架构定量约束 · A3 (16:1 CV, 64:1 BF16C/FP32V, 256/128B MTE1, GM中转) vs 950 (8:1 CV, 片上CV直连, 32x32 MX, URMA)"]
    HW --> L1["定律一 · 活儿尽量迁给 Cube (引擎卸载与低精度级联补偿)"]
    HW --> L2["定律二 · 数据尽量少搬 (L0A转置亲和, 片上驻留, 单遍融合, 单边零DCCI)"]

    L1 --> OP2["Pangu Indexer (A3两阶段分块对角Cube卸载, 96% MAC, 950自适应回退Vector)"]
    L1 --> OP3["Pangu mHC (3-BF16残差级联重建24-bit FP32 + Cube Gram inv_rms + 4-Token拼接Post)"]

    L2 --> OP1["Pangu Grouped SFA (4-Query位掩码去重69% + L0A转置PV + 阈值6跳缩放)"]
    L2 --> OP2
    L2 --> OP4["Pangu Mega mHC (跨层5算子持久帧单遍融合 + 侧流Sinkhorn重叠)"]
    L2 --> OP5["Ascend 950 双轴 32x32 Block MX (单遍行列UE8M0 + 变长分组SwiGLU反向融合)"]
    L2 --> OP6["PyPTO Engram 与 QAT (K_READY/ACK单核CV乒乓 + 零缓存无分支LSQ+重计算)"]
    L2 --> OP7["MoonEP 单边 MC2 (2E虚拟专家规划 + 单核独占URMA直推 + 0x7FC0DEAD拉取归约)"]
    L2 --> OP8["MLA 前处理与混合层 (576维RMSNorm+RoPE+PA_NZ散射 + 分块GatedDelta + 原地TP交叉熵)"]
```

**表 1-2：`openPangu-op` 核心技术依赖、协同与互斥冲突矩阵**

| 技术重写项 | 硬件与形状前置条件 | 协同增效项 | 互斥或错误配置边界 |
| :--- | :--- | :--- | :--- |
| **Grouped SFA 4-Query 去重** | A2/A3 BF16 MLA（$d_k=576, d_v=512, k=2048, T>96$） | MLA `PA_NZ` 分形缓存散射、L0A 转置 PV | `return_softmax_lse=True` 时开启跳缩放；旋转 `routeGm` 漏做 `DataCacheCleanAndInvalid`；与 Radix Cache 混开 |
| **Indexer 分块对角 Cube 卸载** | A2/A3（`Cube:Vector >= 16`），$d^I=128$ | `asc_copy_l0c2l1` 内联 ReLU、单调阈值剪枝 Top-K | 强行搬到 Ascend 950（`8:1` 下劣化）；流式 $K^I$ 误走 `128 B/cycle L0B` |
| **Indexer 单调阈值剪枝 Top-K** | $S_k > 2k$，静态 UB $\le 192\text{ KiB}$，输入无 `NaN` | INT8 量化版 QLI（`存8算8`）、950 硬件 Top-K | Ascend 950 漏传 `(2048,)` `int32` `metadata`；候选含 `NaN` 致硬件排序未定义 |
| **Mega mHC 3-BF16 跨层融合** | $n=4, Q=24$，未缩放 `[3, Q, K]` RNE 权重 | 侧流 Sinkhorn 与主流 Attention/MoE Cube 重叠 | 直接传 `requires_grad=True` 未绑自定义反向；A2/A3 设 `num_sinkhorn_iters != 0`；与 `full_recompute` 冲突 |
| **双轴 32x32 Block MX 量化** | 仅限 Ascend 950（`arch35`），偶数尾维 / `2H % 64 == 0` | MoonEP MXFP8 + `E8M0` 权重单边直推 | PTA 动态量化误传 ACLNN 枚举 `36`（须传 `24`）；`group_index` 非严格递增或 `(weight, y_origin)` 未成对提供 |
| **PyPTO Engram 与零缓存 QAT** | BF16 连续张量，$H_h \bmod 64 = 0, D_e \bmod 128 = 0$ | `CacheMode=0` 推理裁剪、无分支浮点差 STE 掩码 | $M_h > 2$ 时复用 `K_READY{0,1}` 不等 `ACK{0,1}`；`scale` 无 $\epsilon$ 下界致除零 |
| **MoonEP 单边 URMA 通信计算** | $2 \le R \le 128$，精确注册 `ccl_buffer_size` | 确定性 $2E$ `vtopk` 规划、双轴 MXFP8 专家权重 | 多 AIV 共享同对端 URMA 通道触发故障 `507035`；依赖 `Drain` 代替 `0x7FC0DEAD` 哨兵；漏掉第二道读会合屏障 |

**表 1-3：按剖析瓶颈症状检索 `openPangu-op` 重写组合**

| 剖析器观测症状 | 首选重写算子与机制 | 叠加优化 | 量化验收判据 |
| :--- | :--- | :--- | :--- |
| 稀疏注意力 `mte2_ratio > 0.50` 且 `aic_mac_ratio < 0.40` | `npu_pangu_sparse_flash_attention_pioneer`（4-Query 位掩码去重入 NZ） | L0A 转置 PV + 推理期阈值 6 跳缩放 | A3 加速 **2.04x–3.02x**，MAC 活跃率升至 **63.8%–73.0%** |
| 长序列 Indexer `aiv_vec_ratio > 0.65` 且 CV GM 流量超 GB/TB 级 | A3 启用两阶段分块对角 Cube GEMM + `asc_copy_l0c2l1` | 192 KiB 单调阈值 $\tau$ 剪枝 Top-K（推理叠加 INT8 QLI） | A3 加速 **2.1x–2.6x**（Cube MAC **96%+**）；950 加速 **1.3x–1.5x** |
| 多流残差链多核碎片、FP32 Cube 慢且步时占比达 $\sim 7\%$ | `npu_pangu_mega_mhc`（`inner_precise=2` 三重 BF16 级联 + 5 算子融合） | 侧流 20 轮 Sinkhorn 隐藏于主流 Attention/MoE Cube 之后 | A3 加速 **3.53x/3.51x**，950 加速 **3.34x/2.63x**，步时占比压至 **~2%** |
| 950 低精度训练正反两次转置量化或 MoE AllToAllV 同步暴露 | `npu_pangu_swiglu_backward_group_quant_with_dual_axis` + MoonEP | `0x7FC0DEAD` 哨兵门控 1 MiB 拉取梯度归约 | 省去二次转置量化核；单边拉取归约带宽达 **86–92 GB/s** |
| 词表并行末端或 QAT 反向因保存掩码/指数副本引发显存尖峰 | `npu_pangu_inplace_cross_entropy_sumexp_and_index_logit` + PyPTO QAT | 原地覆写 `vocab_parallel_logits` + 反向 FP32 无分支重计算 | 零额外大词表缓冲与零布尔掩码 HBM 落盘 |

---

## 2. Pangu Grouped SFA：跨 Query 位掩码去重与非对称 L0A 流水

### 2.1 4-Query Top-2048 位掩码去重与格雷序分形搬运

#### 解决什么问题

在采用 MLA 矩阵吸收（MLA-Absorb）形态的 DeepSeek Sparse Attention（DSA）中，每个时间步 Query $t$ 根据上游 Indexer 选出的 Top-$k$ 离散位置集合 $\mathcal{S}_t$（$|\mathcal{S}_t| = k = 2048$，`sparse_block_size = 1`）计算稀疏注意力：

$$
\operatorname{Attention}(Q_t, K_{\mathcal{S}_t}, V_{\mathcal{S}_t}) = \operatorname{softmax}\!\left(\frac{Q_t K_{\mathcal{S}_t}^{\mathsf{T}}}{\sqrt{d_k}}\right) V_{\mathcal{S}_t}
$$

其潜空间张量几何固定为 `q_heads` $\in [1, 64]$、`kv_heads = 1`，单行潜空间 KV 宽度 $d_k = 576$ 个 BF16 元素（含 $512$ 维非位置编码 `kv_nope` 与 $64$ 维旋转位置编码 `k_pe`，单行 $1152\text{ B}$），其中前 $d_v = 512$ 维同时充当 Value $V$。

在 Atlas A3 的 1-AIC : 2-AIV 分离微架构下，由于离散分页 KV 无法直接以 `FRACTAL_NZ` 格式送入 Cube L1，基线按单 Query 独立执行「`GM KV Cache -> Vector UB -> GM Workspace -> Cube L1`」三跳收集重排。当预填充长度推至 $L = 10^6$（$B = 1, k = 2048$）时，逻辑 KV 搬运总量高达：

$$
10^6 \times 2048 \times 576 \times 2\text{ B} \times 3 \approx 7.08 \times 10^{12}\text{ B} = \mathbf{7.08\text{ TB}}
$$

海量重复离散搬运将 MTE2/MTE3 通道彻底塞满，导致 Atlas A3 基线 Cube MAC 活跃率在 23K/38K 上下文下仅剩 $22.39\%\text{--}36.10\%$。然而长序列局部性观测表明，连续 4 个相邻 Query 的 Top-$k$ 索引并集体积仅为单个列表的 $1.3\times\text{--}1.5\times$；在 openPangu 真实 `512k-first`（`[4096, 64, 576]`，`TopK = 2048`）轨迹上，4-Query 合并去重率实测达 **69.25%**（整体区间 **65%–70%**，平均每条唯一 KV 行被复用 **3.25 次**）。

#### 核心原理

`pangu_sparse_flash_attention_pioneer` 将连续 4 个 Query $(Q_0, Q_1, Q_2, Q_3)$ 绑定为一个 `query4` 调度单元，在 Vector 侧把四组按 Token ID 升序排列的 Top-2048 列表执行 4 路归并去重（`VectorService::PrepareRoute`），为每个唯一命中的 KV 行 $j$ 生成 4-bit 归属位掩码：

$$
b_{i,j} = \mathbb{I}[j \in \mathcal{S}_i], \qquad m_j = \sum_{i=0}^{3} 2^i b_{i,j} \in \{1, 2, \dots, 15\}
$$

为了既对齐昇腾 Cube 的 16 行分形边界，又最大化前后两对 Query（`Pair 0` = $(Q_0, Q_1)$，`Pair 1` = $(Q_2, Q_3)$）的局部生命周期复用，算子设计了「**15 细桶（16 行对齐） + 3 格雷序粗桶（128 行面板对齐）**」的两级工作区布局：
- **15 个细桶（Fine Buckets `1..15`）**：按掩码值 $m_j$ 精确归类，每桶向上补齐至 16 行整数倍，使 Cube 计算完 QK 后无需逐元素随机打掩码，只需按细桶归属决定哪些 16 行分形块对当前 Query 有效。
- **3 个对亲和粗桶（Coarse Buckets `G1 -> G2 -> G3`）**：按格雷码转移顺序排列——`G1` 存放仅命中前对 `Pair 0` 的细桶（掩码集合 $\{1, 2, 3\}$，即高两位为 `00`）；`G2` 存放跨前后两对共享的细桶（掩码高两位非 `00` 且低两位非 `00`）；`G3` 存放仅命中后对 `Pair 1` 的细桶（掩码集合 $\{4, 8, 12\}$，即低两位为 `00`）。粗桶以 **128 行**为单位组织收集与传输面板。

**表 2-1：4-Query 位掩码去重与两级分桶具体数值演算示例**

| 示例唯一 KV 行号 $j$ | 命中的 Query 子集 | 4-Bit 掩码 (`b3 b2 b1 b0`) | 细桶编号 (`1..15`) | 粗桶归属与面板复用行为 |
| :---: | :--- | :---: | :---: | :--- |
| `5` | $Q_0, Q_1$ | `0011` | `3` | `G1`（仅前对 `Pair 0`，算完 `Pair 0` 即可提前释放覆盖） |
| `12` / `13` | 仅 $Q_0$ / 仅 $Q_1$ | `0001` / `0010` | `1` / `2` | `G1`（仅前对 `Pair 0`） |
| `8` / `9` | $Q_0, Q_2$ / $Q_1, Q_3$ | `0101` / `1010` | `5` / `10` | `G2`（跨对共享，在 `Pair 0` 与 `Pair 1` 间驻留复用） |
| `15` | $Q_0, Q_1, Q_2, Q_3$ | `1111` | `15` | `G2`（四路全共享，单次搬运服务全部 4 个 Query） |
| `7`, `14` | $Q_2, Q_3$ | `1100` | `12` | `G3`（仅后对 `Pair 1`，在 `Pair 0` 消费完 `G1` 槽位后填入） |

围绕该两级桶结构，核内实现了三项硬件级流水协同：
1. **提前 2 组的 4 槽旋转路由预取**：当 AIC 正在执行当前组的 PV 乘法时，AIV 已提前 2 个 `query4` 组计算好去重路由表写入 4 槽旋转缓冲 `routeGm`。由于写端走 AIV MTE3 硬件搬运引擎，而另一颗核在 `CalcSharedTopkPlan` 中用标量单元经 D-Cache 读取粗桶计数，读前必须显式执行 `DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(runInfo.routeGm)` 刷新整条数据缓存。
2. **双子核交错唯一 `FRACTAL_NZ` 收集（`ProcessVec0`）**：两颗 AIV 子核按 `取下一批 -> 打当前包 -> 写上一批` 三拍流水并发，自动合并同一物理页内地址连续的 KV 行并缓存页表转换结果。
3. **Sink 常驻与早回收信用流控**：注意力首部 128 行高频 Sink Token 跨任务常驻不重复收集；动态区采用自适应 2–4 个 NZ 槽位与 8 个面板信用（`SYNC_GATHER_FREE`），一旦 `Pair 0` 消费完 `G1` 独占槽位，无需等待 `Pair 1` 结束即可提前覆写后续面板。

```mermaid
flowchart LR
    IDX["4个相邻Query的Top-2048有序索引 (4 x 2048)"] --> MRG["Vector 4路归并去重 (PrepareRoute, 提前2组预取至4槽routeGm)"]
    MRG --> DC["跨核标量读前执行 DataCacheCleanAndInvalid"]
    DC --> BKT["4-bit掩码 m_j 分入15个16行细桶与 G1/G2/G3 三个128行格雷粗桶"]
    PAG["分页 HBM 576维潜空间 KV Cache"] --> GTH["ProcessVec0 双AIV同页合并收集 (128行Sink常驻 + 8面板信用流控)"]
    BKT --> GTH
    GTH --> NZ["单遍唯一写入 GM FRACTAL_NZ 工作区 (削减65%至70%冗余搬运)"]
```

#### 适用场景与边界条件

- **适用条件**：Atlas A2/A3 平台上的 BF16 MLA-Absorb 稀疏注意力，形状满足 `1 <= q_heads <= 64`、`kv_heads == 1`、$d_k = 576$、$d_v = 512$、`top_k == 2048`、`sparse_block_size == 1`、总 Query 行数 $T > 96$、`batch_invariant == False` 且 `meta_data == None`。
- **失效与禁止边界**：当随机采样或非连续批导致相邻 Query 的 Top-K 重叠率低于 $25\%$，或短序列批次 $T \le 96$ 时，分桶补齐与路由归并开销无法摊薄，主机会自动回退至普通 SFA 模板；若在旋转 `routeGm` 上遗漏 `DataCacheCleanAndInvalid`，标量核会读到陈旧桶边界导致访存错位；在服务侧启用 HiSparse 分层缓存时，不可与冲突的 Radix Cache 页重排开关混用。

#### 在框架与算子库中的使用方式

训练侧调用 `torch_npu.npu_pangu_sparse_flash_attention_pioneer`，推理侧调用 `torch_npu.npu_ai_infra_sparse_flash_attention_pioneer`。当输入满足 MLA-Absorb 契约时，Host Tiling 自动派发 `OP_MODE = SHARED_TOPK_TEMPLATE`。在 AutoTango 中，该重写对应算子层原子 `KIR-PANGU-OP-001`、全栈系统原子 `ATOM-PANGU-OP-01-GROUPED-SFA-4QUERY-DEDUP-NZ-GATHER`、经验教训 `LL-PANGU-OP-001` 以及可执行护栏 `guard_pangu_op_grouped_sfa_shared_topk_contract`（在 `FSIR` / `ServingFSIR` 上自动校验 `d_k=576`、`T > 96` 与缓存层级兼容性）。

> **官方参考文档与源码**：[Pangu Grouped SFA 性能优化实践报告](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/docs/Pangu%20Grouped%20SFA/openPangu%20%E6%98%87%E8%85%BE%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E8%B7%B5%E4%B9%8B%20Pangu%20Grouped%20SFA.md) · [npu_pangu_sparse_flash_attention_pioneer 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/attention/pangu_sparse_flash_attention_pioneer/docs/npu_pangu_sparse_flash_attention_pioneer.md)

### 2.2 投机跳缩放 Online Softmax 与 L0A 转置 PV 矩阵乘

#### 解决什么问题

完成 KV 去重收集后，后半段注意力流水仍面临三处微架构瓶颈：第一，常规 Online Softmax 每扫过一个新分块只要局部最大值微幅上升，就要对历史归一化分母 $\ell$ 与历史输出累加量做整块指数重缩放，占满 AIV 向量乘加流水；第二，Cube 输出的 FP32 注意力得分缓冲 `mm1ResGm_` 与 Vector 写回的 BF16 概率缓冲 `vec1ResGm_` 若分立分配，既加倍占用片外工作区又降低 L2 局部性；第三，在 PV 矩阵乘阶段，Value 块宽度 $d_v = 512$ 远大于单对 Query 的头组行数，若按教科书顺序计算 $O = P V$，大体积流式 $V$ 会被迫挤进仅 `128 B/cycle` 的 `L1 -> L0B` 窄端口，将 Cube MTE1 变成新的吞吐木桶短板。

#### 核心原理

`pangu_sparse_flash_attention_pioneer` 对 QK、Online Softmax 与 PV 三个阶段实施端到端联合改造：

1. **Q 常驻与三缓冲流式 QK（`ComputeMm1`）**：将 `query4` 全部 4 个 Query 的 $Q$ 常驻于 Cube L1 中；Key 侧在 L1 开辟 3 个 `128 x 288` 槽位，以 $K_0 = 96$ 为内积步长配合双缓冲 `L0A`/`L0B`/`L0C` 流式推进，依次对 `Pair 0` 与 `Pair 1` 仅写出有效细桶对应的得分块。
2. **门限投机跳缩放与原地别名覆写（`ProcessVec1`）**：每颗 AIV 每次处理 `32 heads x 768 columns` 得分块。标准 Online Softmax 递推式为：

   $$
   \ell' = e^{m - m'} \ell + \sum_{j \in J} e^{a_j - m'}, \qquad u' = e^{m - m'} u + \sum_{j \in J} e^{a_j - m'} v_j
   $$

   在纯前向推理或无需输出精确 LSE 的路径下（`return_softmax_lse = False`），若当前块的局部最大值超出历史参考最大值 $m$ 的幅度未超过**阈值 `6`**（同时约束部分和上界不超过 **`384`**，远在 FP32 指数安全动态范围内），算子保持参考基准 $m' = m$ 不变，直接**跳过历史项的 $e^{m - m'}$ 向量重缩放**。同时，算出的未归一化 BF16 指数权重直接**原地覆写**刚刚读完的 FP32 得分缓冲区（`vec1ResGm_` 与 `mm1ResGm_` 地址别名复用）。当训练前向设置 `return_softmax_lse = True` 时，内核自动关闭投机跳缩放，切换为严格全局最大值追踪与末块归一化修正，确保反向传播所需的 `softmax_lse` 精确无偏。
3. **顺应 `256 B/cycle L0A` 的代数转置 PV（`ComputeMm2`）**：将 $O = P V$ 转置为：

   $$
   O^{\mathsf{T}} = V^{\mathsf{T}} P^{\mathsf{T}}
   $$

   由此，每个粗桶面板上体积庞大的 $V^{\mathsf{T}}$（4 个 V 槽轮转，$512$ 维宽特征）得以从 **`256 B/cycle` 的 `L1 -> L0A`** 宽端口高速流式注入，而尺寸紧凑的概率矩阵 $P^{\mathsf{T}}$ 驻留在 `128 B/cycle` 的 `L0B` 侧（偶序号 Query 的 $P$ 全量驻留，奇序号 Query 采用 `512` 行前缀加两个 `128` 行滑窗分批驻留）。

```mermaid
sequenceDiagram
    participant V0 as AIV 收集流水 ProcessVec0
    participant C as Cube 矩阵核 ComputeMm1与Mm2
    participant V1 as AIV 归一化流水 ProcessVec1
    V0->>C: 唯一KV写入 FRACTAL_NZ 工作区并释放面板信用
    C->>C: ComputeMm1 令4-Query的Q常驻L1并流式乘3槽128x288的K
    C->>V1: 写出有效细桶 FP32 得分至共享缓冲 mm1ResGm_
    V1->>V1: 按32x768分块检查无LSE需求且局部超界不超过阈值6则跳过历史重缩放
    V1-->>C: BF16未归一化权重原地覆写同一缓冲 vec1ResGm_别名复用mm1ResGm_
    C->>C: ComputeMm2 代数转置算 V转置乘P转置 令V转置走256B每拍L0A端口
```

实测数据完整印证了「4-Query 位掩码去重 + 投机跳缩放 + L0A 转置 PV」的组合收益。在 Atlas A3 上，Cube MTE2 + Vector MTE2 + Vector MTE3 的总内存搬运占用下降超过 **50%**，带动整网端到端训练/预填充耗时下降 **3.24%–5.16%**。

**表 2-2（Table 2A）：Atlas A3 多卡上下文并行端到端算子实测（`CP = 16`, `64 Query Heads`, `Top-K = 2048`）**

| 序列长度配置 | CP Rank | 基线耗时 ($\mu\text{s}$) | Pangu Grouped SFA ($\mu\text{s}$) | 加速比 ($\times$) | 基线 MAC 利用率 | 优化后 MAC 利用率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **23K** | `0` | 4,179 | **1,386** | **3.02x** | 22.39% | **63.85%** |
| **23K** | `8` | 4,276 | **2,033** | **2.10x** | 35.70% | **70.26%** |
| **23K** | `15` | 4,272 | **2,094** | **2.04x** | 35.72% | **68.29%** |
| **38K** | `0` | 6,755 | **2,872** | **2.35x** | 29.86% | **65.09%** |
| **38K** | `8` | 6,870 | **3,207** | **2.14x** | 36.10% | **72.99%** |
| **38K** | `15` | 6,886 | **3,208** | **2.15x** | 36.01% | **72.69%** |

**表 2-3（Table 2B）：Ascend 910B3（Atlas A2，20 AIC / 40 AIV）`msprof` 硬件遥测对照（`Q = [4096, 64, 576]`, `Top-K = 2048`，实测去重率 `69.25%`）**

| `msprof` / NPU 事件指标（20 次预热后取 20 次中位数） | 普通 SFA 模板 | Shared-TopK AscendC 模板 | 变化幅度 / 加速比 |
| :--- | ---: | ---: | :--- |
| `Task Duration (us)`（设备核耗时） | 13,739.624 | **5,130.523** | **2.68x**（`-62.66%`） |
| `aic_mac_ratio`（MAC 活跃周期占比） | 0.375（37.5%） | **0.722（72.2%）** | **+34.7 pp**（相对提升 `+92.5%`） |
| `aic_mac_time (us)` | 3,886.941 | **3,619.413** | `-6.88%` |
| `cube_utilization (%)` | 75.456% | **97.693%** | **+22.24 pp** |
| 端到端公开 NPU Event 延迟 | 13.970 ms | **5.366 ms** | **2.60x**（相对 FP32 L2 误差 `0.00193159`，与 CCE 逐比特一致） |

#### 适用场景与边界条件

- **LSE 精度红线**：当算子用于需要反向梯度求导的训练前向（`return_softmax_lse = True`）时，**严禁保留无末块修正的投机跳缩放**，否则输出的 `softmax_lse` 会因参考基准 $m$ 未对齐真实全局最大值而产生系统性偏移（`LL-PANGU-OP-001`）。
- **原地别名同步前提**：`vec1ResGm_` 原地覆写 `mm1ResGm_` 依赖单个 32x768 块内部「先由 AIV 完整读入 UB，求完指数后再写回同一 GM 区间」以及 `ComputeMm1 -> ProcessVec1 -> ComputeMm2` 严格的块级事件栅栏，自定义修改双缓冲深度时不可打破该读写生命周期。

#### 在框架与算子库中的使用方式

调用 `npu_pangu_sparse_flash_attention_pioneer(..., return_softmax_lse=True)`（训练）或 `npu_ai_infra_sparse_flash_attention_pioneer(..., return_softmax_lse=False)`（推理）即可分别触发精确全局最大值修正路径与阈值 6 投机跳缩放路径。该机制在 AutoTango 中编码为 `KIR-PANGU-OP-001` 的核心变换原语 `SpeculativeThresholdOnlineSoftmax(DeltaLe6_SumLe384)` 与 `L0ABandwidthAffinityTransposePV(OT=VT_PT)`，并受 `guard_pangu_op_grouped_sfa_shared_topk_contract` 保护。

---

## 3. Pangu Indexer：分块对角 Cube 卸载与单调阈值动态剪枝

### 3.1 分块对角两阶段 GEMM 与片上 asc_copy_l0c2l1 零落盘流水

#### 解决什么问题

DSA 的上游选块器 Lightning Indexer 需要对每个 Query $t$ 扫描全部因果候选位置 $s \le t$，跨 $H^I$ 个打分头（单头维度 $d^I = 128$，Key 侧共享单个 $\mathbf{k}_s^I \in \mathbb{R}^{128}$）计算带 ReLU 激活的动态加权相关性得分：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^{I} \cdot \operatorname{ReLU}\!\left(\mathbf{q}_{t,j}^{I} \cdot \mathbf{k}_{s}^{I}\right)
$$

由于复杂度呈严格二次方 $O(L^2)$，在 30B 规模的 DSA 模型上，当上下文从 `10K` 扩展到 `200K` 时，Indexer 占整网耗时的比重在 Prefill 阶段从 **27% 飙升至 81%**，在 Decode 阶段从 **27% 攀升至 41%**（在 openPangu 长序列预训练中亦占总步时 **>20%**）。

在 Atlas A3 上，传统实现由 Cube 算出内积 $\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I$ 后写回 GM，再由 Vector 读入做 ReLU、乘权重 $w_{t,j}^I$ 并沿 $H^I$ 求和与排序。这种切分在百万序列（$L = 10^6, H^I = 32$）下触发双重灾难：
1. **Vector 算力过载**：逐头乘加与全序列 Top-$K$ 挤压在算力仅为 Cube 十六分之一的 Vector 上，占去算子总时间的 **~70%**；
2. **64 TB 的 `Cube -> Vector` GM 流量放大**：把未归约的 FP32 头级得分张量 $[B, S_q, H^I, S_k]$（下三角有效对数 $\frac{L(L+1)}{2}$）从 Cube 刷向 GM，单向传输字节数高达：

$$
\frac{10^6 (10^6 + 1)}{2} \times 32 \times 4\text{ B} \approx \mathbf{64\text{ TB}}
$$

#### 核心原理

`PanguLightningIndexerServiceCubeFast` 利用 Atlas A3 `16:1` 的 `Cube : Vector` 算力比与片上 `L0C -> L1` 回环通路，将原本落在 Vector 上的逐头 ReLU 加权归约完整搬移进 Cube（**Cube-Fills-Vector**）：

1. **从逐 Query GEMV 升维为分块对角稠密 GEMM**：对单个 Query $t$ 与宽度为 $T$ 的 Key 分块，令 $R_t = \operatorname{ReLU}(Q_t^I (K_{\text{tile}}^I)^{\mathsf{T}}) \in \mathbb{R}^{H^I \times T}$，加权求和即行向量乘矩阵 $I_{t,:} = \mathbf{w}_t^I R_t$（$[1, H^I] \times [H^I, T]$）。若逐个 Query 调 GEMV 无法填满 Cube 16 行分形；取一个含 $B_q$ 个 Query 的分块，将各 Query 的头权重行向量排成分块对角矩阵 $W_{\text{blk}} = \operatorname{diag}(\mathbf{w}_1^I, \dots, \mathbf{w}_{B_q}^I) \in \mathbb{R}^{B_q \times B_q H^I}$，并与垂直堆叠的 $R_{\text{stack}} \in \mathbb{R}^{B_q H^I \times T}$ 相乘，便将 $B_q$ 次碎片化向量归约合并为一次规整的稠密 Cube 矩阵乘 $I_{\text{blk}} = W_{\text{blk}} R_{\text{stack}} \in \mathbb{R}^{B_q \times T}$。
2. **两阶段同步代数转置亲和 `256 B/cycle L0A`**：在一个 Query Tile 扫描 $M$ 个 Key 分块的内层循环中，$Q_{\text{stack}}^I$（体积 $B_q H^I d^I$）与 $W_{\text{blk}}$（体积 $B_q^2 H^I$）全程静态不变，而 $K^I$（总体积 $M T d^I$）与中间矩阵 $R_{\text{stack}}$（每块体积 $T \cdot B_q H^I$）高速流式更替。顺应 MTE1 `L1 -> L0A`（`256 B/cycle`）对比 `L1 -> L0B`（`128 B/cycle`）的 2:1 带宽比，两阶段同时转置：
   - **第一阶段（相关性 GEMM）**：

     $$
     R_{\text{stack}}^{\mathsf{T}} = \operatorname{ReLU}\!\left(K_{\text{tile}}^I \left(Q_{\text{stack}}^I\right)^{\mathsf{T}}\right) \in \mathbb{R}^{T \times B_q H^I}
     $$

     流式 $K_{\text{tile}}^I$ 走 `256 B/cycle L0A`，静态 $(Q_{\text{stack}}^I)^{\mathsf{T}}$ 常驻 `128 B/cycle L0B`。
   - **第二阶段（分块对角归约 GEMM）**：

     $$
     I_{\text{blk}}^{\mathsf{T}} = R_{\text{stack}}^{\mathsf{T}} W_{\text{blk}}^{\mathsf{T}} \in \mathbb{R}^{T \times B_q}
     $$

     流式 $R_{\text{stack}}^{\mathsf{T}}$ 走 `256 B/cycle L0A`，静态 $W_{\text{blk}}^{\mathsf{T}}$ 常驻 `128 B/cycle L0B`。
3. **`asc_copy_l0c2l1` 片上内联 ReLU 与 464 KiB 静态 L1 布局**：调用 CANN Arch-2201 底层 C 接口 `asc_copy_l0c2l1`，将第一阶段 `L0C` 中的 FP32 矩阵直接附带**硬件内联 ReLU** 拷回 Cube 自身的 `L1` 缓冲（512 字节块对齐），实现中间矩阵 $R$ **零字节落盘 GM**。464 KiB 静态 L1 被精确切分为：`[KQT phase0 (0..48 KiB)]`、`[常驻 Q (48 KiB 起)]`、`[常驻分块对角 Weight]`、`[4x K 流式槽 (192..320 KiB)]`、`[KQT phase1 (320..464 KiB)]` 双相位乒乓环。

以 $B_q = 4, H^I = 32, T = 128, d^I = 128$ 为具体维度核算：第一阶段 `[128, 128] @ [128, 128]` 产出 `[128, 128]` 的 FP32 $R_{\text{stack}}^{\mathsf{T}}$（占 `64 KiB`，分相位存于 L1 `KQT` 区），第二阶段 `[128, 128] @ [128, 4]`（补齐至 16 列分形）产出 `[128, 4]` 已归约标量得分。Cube 写往 GM 环形缓冲供 Vector 消费的数据量直接按头数缩减为 **$1 / H^I = 1 / 32$**，百万上下文下的 `Cube -> Vector` GM 流量从 **64 TB 骤降至 2 TB**。在 INT8 推理量化版 `ai_infra_quant_lightning_indexer`（QLI，`存8算8`）中，动态激活反量化因子更被代数融合吸收进分块对角权重 $W_{\text{blk}}$ 内，省去单独反量化遍。

```mermaid
flowchart LR
    K["流式 K_tile^I (T x 128)"] -->|"MTE1 L0A (256 B/cycle)"| MM1["Stage 1 Cube GEMM · K^I @ (Q_stack^I)^T"]
    Q["常驻 (Q_stack^I)^T (128 x B_q*H^I)"] -->|"MTE1 L0B (128 B/cycle)"| MM1
    MM1 --> L0C1["L0C FP32 相关性累加"]
    L0C1 -->|"asc_copy_l0c2l1 + 内联 ReLU (零GM落盘)"| L1R["464 KiB 静态 L1 双相位 KQT 环 (512B对齐)"]
    L1R -->|"MTE1 L0A (256 B/cycle)"| MM2["Stage 2 Cube GEMM · R_stack^T @ W_blk^T"]
    W["常驻分块对角 W_blk^T (B_q*H^I x B_q)"] -->|"MTE1 L0B (128 B/cycle)"| MM2
    MM2 --> GM["GM 得分环仅写出 [T, B_q] 归约标量 (流量缩减至 1/H^I, 64TB -> 2TB)"]
```

**表 3-1（Table 3A）：Atlas A3 Pangu Indexer 流水线占用与端到端性能剖析**

| 算子变体与测试负载 | 基线总耗时 ($\mu\text{s}$) | Pangu Indexer ($\mu\text{s}$) | 加速比 ($\times$) | 核内各硬件流水线累计耗时迁移（`基线 -> 优化后` $\mu\text{s}$） |
| :--- | ---: | ---: | ---: | :--- |
| **LI**（`Query 2K / Key 100K`，BF16/FP16） | ~19,800 | **~8,900** | **2.22x**（全区间 **2.1x–2.6x**） | `Vector VEC`: ~19,400 -> **~7,200**（降至基线 **37%**）；`Vector MTE2`: ~3,900 -> **~1,000**；`Cube MAC`: ~5,300 -> **~8,700**（活跃 MAC 利用率达 **96%+**） |
| **QLI**（`Query 2K / Key 200K`，INT8 `存8算8`） | ~25,900 | **~10,700** | **2.42x**（全区间 **2.1x–2.6x**） | `Vector VEC`: ~25,800 -> **~4,800**（`-81%`）；`Cube MTE1`: ~24,800 -> **~6,200**（`-75%`）；`Cube MTE2`: ~10,700 -> **~4,200**；`Cube FIXP`: ~17,700 -> **~9,700** |

在整网端到端评测中，Atlas A3 上的 Pangu Indexer 将大模型长序列总训练/推理耗时降低了 **3%–11%**。

#### 适用场景与边界条件

- **严禁跨代盲搬至 Ascend 950**：分块对角矩阵 $W_{\text{blk}} \in \mathbb{R}^{B_q \times B_q H^I}$ 有 $(B_q - 1) / B_q$ 的元素是填充零，本质上是用 $B_q$ 倍乘加算力换取引擎迁移。在 Atlas A3（`Cube : Vector = 16 : 1`）上这笔账大幅盈余；但在 Ascend 950（`Cube : Vector = 8 : 1` 且片上 `L0C -> UB` 直连、Vector 增强）上，强行启用分块对角 Cube 加权求和反而得不偿失（`LL-PANGU-OP-002`）。
- **端口方向与 INT8 溢出边界**：若忘记转置而让流式 $K^I$ 或 $R_{\text{stack}}$ 走 `128 B/cycle L0B`，`Cube MTE1` 耗时将翻倍；在 INT8 量化版 QLI 中，融合进权重的乘积 $W \times \text{Scale}_Q$ 必须落在 FP16 可表示范围内且反量化缩放因子须为非负数。

#### 在框架与算子库中的使用方式

训练侧调用 `torch_npu.npu_pangu_lightning_indexer`，推理量化侧调用 `torch_npu.npu_ai_infra_quant_lightning_indexer`。在 AutoTango 中对应 `KIR-PANGU-OP-002`、系统原子 `ATOM-PANGU-OP-02-LIGHTNING-INDEXER-CUBE-OFFLOAD-L0C2L1`、教训 `LL-PANGU-OP-002` 与可执行护栏 `guard_pangu_op_indexer_arch_adaptive_cube_offload`（自动识别 `arch22` 与 `arch35` 切换归约引擎）。

> **官方参考文档与源码**：[Pangu Indexer 性能优化实践报告](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/docs/Pangu%20Indexer/openPangu%20%E6%98%87%E8%85%BE%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E8%B7%B5%E4%B9%8B%20Pangu%20Indexer.md) · [npu_pangu_lightning_indexer 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/attention/pangu_lightning_indexer/docs/npu_pangu_lightning_indexer.md) · [npu_ai_infra_quant_lightning_indexer 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/inference/ascendc/src/ops-transformer/attention/ai_infra_quant_lightning_indexer/docs/npu_ai_infra_quant_lightning_indexer.md)

### 3.2 单调阈值动态剪枝 Top-K 与跨代架构自适应派发

#### 解决什么问题

即使 Cube 已经把 32 个头的加权和压成单标量 $I_{t,s}$，当候选序列长度 $S_k$ 达到 $100\text{K}\text{--}1\text{M}$ 时，若 Vector 对每个 Query 的全部 $S_k$ 个候选无差别执行完整排序再截取前 $k = 2048$ 项，排序指令周期随 $S_k$ 线性乃至超线性暴涨（仍占 AIV 周期 $45\%$ 以上），且单核 `192 KiB` 的静态 UB 根本装不下几十万个 `(score, index)` 键值对。

#### 核心原理

`PanguLIFastLongSeqVector` 利用 Top-$k$ 集合第 $k$ 大元素的单调非减性质，构建**运行阈值动态剪枝流水线**：

1. **首块定界**：扫描前 $k$ 个有效因果候选（如 $k = 2048$），在 UB 内完成首次全排序，取排在第 $k$ 位的最小入选得分初始化运行下界阈值 $\tau = \text{TopK}[k - 1]$。
2. **向量比较过滤入池**：对后续流式到达的每一个 Key 得分块，先用单条向量比较指令筛出满足 $I_{t,s} \ge \tau$ 的存活候选；凡是 $< \tau$ 的候选在第一拍直接丢弃，零排序代价。存活的 `(score, index)` 被紧凑追加进受编译期静态断言 `static_assert(UbLayout<4>::BYTES == 192 KiB)` 严格看护的 UB 候选缓冲池。
3. **满批冲刷与提前挂起四路归并（`MergeSortedFour`）**：仅当 UB 候选缓冲池攒满一个批次容量 $B_{\text{flush}}$（或扫描抵达序列末端）时，才触发一次硬件向量排序冲刷——先调用 `AscendC::Sort32` 生成 32 元素有序段，再经 3 级 4 路硬件归并 `AscendC::MrgSort`（按 `32 -> 128 -> 512 -> 2048` 逐级合并，并开启 `ifExhaustedSuspension = true` 在凑够前 $k$ 项时提前挂起剩余尾部归并），与当前已维护的 Top-$k$ 列表合并为新的有序 Top-$k$，同时将阈值单调抬升为 $\tau' = \text{TopK}_{\text{new}}[k - 1] \ge \tau$。

以 $S_k = 200,000, k = 2048, B_{\text{flush}} = 2048$ 为例：随着 $\tau$ 在前几块迅速逼近全局第 2048 大分位数，后续超过 $95\%$ 的平坦低分候选在向量比较阶段即被剔除，原本需要执行约 $98$ 轮的 `2048` 规模硬件归并被压缩至个位数冲刷。

在此基础上，`openPangu-op` 形成了跨代微架构自适应双轨方案：
- **Atlas A3（`16:1` Cube:Vector）**：同时开启 **分块对角 Cube 卸载 + 单调阈值动态剪枝 Top-K**，实现 **2.1x–2.6x** 算子加速与 **96%+** Cube MAC 利用率。
- **Ascend 950（`8:1` Cube:Vector + 硬件直方图与基数 `TopK`）**：保留加权求和在强化后的 Vector 上执行，开启 **单调阈值动态剪枝 Top-K** 并配合主机侧预计算的 `(2048,)` `int32` 因果核间负载均衡元数据 `metadata`，取得 **1.3x–1.5x** 算子实测加速。

```mermaid
flowchart TD
    INIT["读取前 k=2048 个有效候选 -> 初始排序维护 TopK[0..k-1] -> 令阈值 tau = TopK[k-1]"] --> SCAN["流式读入下一块候选得分 block_scores"]
    SCAN --> CMP["向量门控过滤 · keep = (block_scores >= tau)，丢弃所有 < tau 项"]
    CMP --> APP["存活 (score, idx) 压入 192 KiB 静态受限 UB 候选池"]
    APP --> FULL{"候选池已满 或 抵达序列尾?"}
    FULL -->|"否"| SCAN
    FULL -->|"是"| SRT["AscendC::Sort32 + 3级4路 MrgSort (32->128->512->2048, ifExhaustedSuspension=true)"]
    SRT --> UPD["归并更新前 k 项并单调抬升阈值 tau_new >= tau"]
    UPD --> END{"全部因果块扫描完毕?"}
    END -->|"否"| SCAN
    END -->|"是"| OUT["输出精确 Top-2048 索引列表供下游 Grouped SFA 消费"]
```

#### 适用场景与边界条件

- **短序列旁路**：当有效因果候选总数 $S_k \le k$ 时，所有候选必然入选，动态阈值过滤自动旁路。
- **`NaN` 未定义序关系红线**：昇腾硬件 `Sort32` 与 `MrgSort` 指令在输入包含 `NaN` 时的比较序关系未定义，可能产出越界或重复的 Top-K 索引，上游必须保证打分有限无 `NaN`。
- **Ascend 950 元数据契约**：在 Ascend 950 上调用 `npu_pangu_lightning_indexer` 时，预计算的 `(2048,)` `int32` 核间均衡张量 `metadata` 为必传项，缺省会直接触发主机侧校验拒绝。

#### 在框架与算子库中的使用方式

除集成于 `npu_pangu_lightning_indexer` 与 `npu_ai_infra_quant_lightning_indexer` 内部外，独立选块场景亦可通过 `npu_ai_infra_esa_select_topk` 复用同一动态剪枝核。在 AutoTango 中，该技术映射为 `KIR-PANGU-OP-003`、系统原子 `ATOM-PANGU-OP-03-INDEXER-DYNAMIC-PRUNING-TOPK-QUANT`、教训 `LL-PANGU-OP-002` 与护栏 `guard_pangu_op_indexer_arch_adaptive_cube_offload`。

---

## 4. Pangu mHC：低精度补偿高精度与跨层五算子 Mega 融合

### 4.1 三重 BF16 残差级联投影与 Cube 分块混合重构

#### 解决什么问题

流形约束超连接（Manifold-Constrained Hyper-Connections，mHC）将传统 Transformer 的单流残差拓宽为 $n = 4$ 条并行残差流（单 Token 展平宽度 $K = nD$，投影输出维度 $Q = n(n + 2) = 24$）。在 `openPangu-2.0` 中，基线三阶段 `mHC Pre` + `mHC Sinkhorn` + `mHC Post` 存在两处严重性能塌陷：
1. **无原生混合精度乘法引发的 $8TnD$ 搬运与低速 FP32 Cube 瓶颈**：为了维持多流路由稳定性，$X \Phi^{\mathsf{T}}$（$X \in \mathbb{R}^{T \times nD}$ 为 BF16，$\Phi \in \mathbb{R}^{24 \times nD}$ 为 FP32）要求达到完整 FP32 投影精度。由于硬件不支持直接做 `BF16 @ FP32` 矩阵乘，基线被迫先派发 Vector 将 BF16 $X$ 升格为 FP32 写回 GM（写 $4TnD$ 字节），再由 Cube 从 GM 读入（读 $4TnD$ 字节，仅左矩阵往返即耗费 **$8TnD$ 字节**），且只能运行在慢速 FP32 Cube 阵列上（`BF16@Cube : FP32@Cube` 在 Atlas A3 为 `4 : 1`，在 Ascend 950 更悬殊至 `16 : 1`）。
2. **Vector 占比超 $70\%$ 且单 Token 分形利用率极低**：`mHC Pre` 的 `inv_rms` 平方和归一化、门控后处理以及整个 `mHC Post` 流间混合（$x_2 = h_{\text{res}}^{\mathsf{T}} \times \text{residual} + h_{\text{post}} \otimes h_0$）全部挤在 Vector 上；若把单个 Token 的 `mHC Post`（$n=4$ 时为 `[4, 4] @ [4, D] + [4, 1] @ [1, D]`）直接搬上 Cube，行数 `4` 和内维 `4`/`1` 远小于 BF16 Cube 基本分形 `[16, 16]`，大部分 MAC 阵列处于空转补零状态。

#### 核心原理

Pangu mHC 通过三项代数重构，将高精投影、归一化统计与流间残差混合全面迁移至满载的 BF16 Cube 流水：

1. **低精度补偿高精度：三重 BF16 残差级联投影（`PackOnlinePhi` / `inner_precise=2`）**
   IEEE-754 BF16 拥有 8 位有效尾数（1 位隐含位 + 7 位显式尾数），而 FP32 拥有 24 位有效尾数（1 位隐含位 + 23 位显式尾数），恰好是 $3 \times 8 = 24$ 位。算子将 FP32 投影权重 $\Phi \in \mathbb{R}^{Q \times K}$ 按最近偶数舍入（RNE）无损拆解为 3 片**未预缩放**（避免小指数下溢）的 BF16 张量 `[3, Q, K]`：

   $$
   W_0 = \operatorname{BF16}(\Phi), \qquad W_1 = \operatorname{BF16}\!\left(2^8 (\Phi - W_0)\right), \qquad W_2 = \operatorname{BF16}\!\left(2^{16} \left(\Phi - W_0 - 2^{-8} W_1\right)\right)
   $$

   其中 $W_0, W_1, W_2$ 分别精确捕获 $\Phi$ 的高 8 位、中 8 位与低 8 位有效尾数。核内直接使用原始 BF16 激活 $X$ 在高吞吐 BF16 Cube 上执行三次 BF16 输入、FP32 累加的矩阵乘，并在 `L0C`/FP32 累加域按 $2^{-8i}$ 加权合成：

   $$
   \widehat{Y}_3 = \sum_{i=0}^{2} 2^{-8i} \operatorname{MatMul}_{\mathrm{BF16}\times\mathrm{BF16}\rightarrow\mathrm{FP32}}\!\left(X, W_i^{\mathsf{T}}\right)
   $$

   由于投影右矩阵 $\Phi$ 仅含 $24 \times nD$ 个元素（如 $n=4, D=5120$ 时单片仅 `960 KiB`，3 片共 `2.81 MiB`，可常驻片上缓存），三次乘法的额外算力在 `4:1`（A3）与 `16:1`（950）的 BF16 Cube 加速面前完全被覆盖；更重要的是，彻底省去了 Vector 升格与 GM 中转，左矩阵 $X$ 以 BF16 直入 Cube 仅读一遍，GM 流量从 **$8TnD$ 骤降至 $2TnD$ 字节（削减 $4\times$）**。以 $T = 4096, n = 4, D = 5120$ 核算，单次调用的左矩阵流量从 `640 MiB`（$671,088,640\text{ B}$）直降至 `160 MiB`（$167,772,160\text{ B}$）。
2. **`mHC Pre` 的 Cube Gram `inv_rms` 卸载**
   将原本由 Vector 逐元素求平方和的 `inv_rms` 改写为 Cube 上的 BF16 分块 Gram 矩阵对角累加。虽然分块外积使算术 FLOP 膨胀了 $16\times$，但凭借 Atlas A3 高达 `64 : 1`（Ascend 950 为 `32 : 1`）的 `BF16@Cube : FP32@Vector` 算力比，仍获得最高 $64 / 16 = 4\times$ 的理论净提速，同时直接复用已装入 Cube L1 的 $X$ 数据块，释放 Vector 并发执行门控激活。
3. **`mHC Post` 的 4-Token 分块对角拼接 Cube GEMM**
   不再逐 Token 计算，而是一次打包 **4 个连续 Token**（共 $4 \times 4 = 16$ 行，恰好填满 Cube 16 行分形）：左矩阵将 4 个 Token 的 $4 \times 4$ 流转移矩阵 $h_{\text{res}}^{\mathsf{T}}$ 沿对角线排成 $[16, 16]$ 分块对角阵，再在右侧水平拼接按 Token 列选排布的 $h_{\text{post}}$（形状 $[16, 4]$），构成一块紧凑的 **`[16, 20]`** 左矩阵；右矩阵将 4 个 Token 的 `residual`（$[16, D]$）置于上方、4 个 Token 的支路输出 $h_0$（$[4, D]$）叠在下方，构成 **`[20, D]`** 右矩阵。由此，原本分属两路计算再相加的 $h_{\text{res}}^{\mathsf{T}} \times \text{residual} + h_{\text{post}} \otimes h_0$ 被合并为**单次 `[16, 20] @ [20, D]` BF16 Cube GEMM**；同时每次一次性将 16 个 Token 的 $h_0$ 装入 L1，跨连续 4 个 4-Token 步高效切片复用。

```mermaid
flowchart LR
    subgraph pre["mHC Pre · 三重BF16残差级联与Cube Gram"]
        PHI["FP32 权重 Phi (24 x nD, 24-bit尾数)"] -->|"RNE无损拆分 (未预缩放)"| W3["W0(高8位), W1(中8位*2^8), W2(低8位*2^16) [3, 24, nD]"]
        X["BF16 激活 X (仅读一次 2TnD, 省去8TnD升格往返)"] --> GRAM["Cube BF16 分块 Gram 求 inv_rms (16x FLOP换64:1引擎)"]
        X --> MM3["3次原生 BF16 Cube GEMM -> L0C FP32按 1, 2^-8, 2^-16 加权重建"]
        W3 --> MM3
    end
    subgraph post["mHC Post · 4-Token 分块对角拼接单次 GEMM"]
        L["左矩阵 [16, 20] = [Diag4(h_res^T) (16x16) | Col4(h_post) (16x4)]"] --> MMP["单次 [16, 20] @ [20, D] BF16 Cube GEMM"]
        R["右矩阵 [20, D] = [residual (16xD) 与 h0 (4xD, L1每16-Token复用4步) 垂直堆叠]"] --> MMP
    end
```

#### 适用场景与边界条件

- **离线 `[3, Q, K]` 权重打包铁律**：当传入离线预拆分的 3-BF16 权重开启 `inner_precise = 2` 时，张量物理形状必须严格是**未预缩放**的连续 `[3, Q, K]`（即第 0 维存放 $W_0, W_1, W_2$）。若误将其展平拼接成 `[3Q, K]`，或离线提前把 $W_1, W_2$ 乘上了 $2^{-8}, 2^{-16}$（会导致 BF16 动态范围损失殆尽），24-bit 重建精度将彻底损坏（`LL-PANGU-OP-003`）。
- **逐比特一致性与引擎比值下界**：`inner_precise = 2`（3-BF16 级联）达到完整 FP32 有效精度，但与 `inner_precise = 0`（原生 FP32）或 `1`（HF32）在末位舍入上并非逐比特全同；此外，Cube Gram `inv_rms` 仅在硬件 `BF16@Cube : FP32@Vector >= 16 : 1` 时具备正收益（Atlas A2/A3 的 `64:1` 与 Ascend 950 的 `32:1` 均满足）。

#### 在框架与算子库中的使用方式

独立前反向可调用 `npu_pangu_mhc_pre`、`npu_pangu_mhc_pre_backward` 与 `npu_ai_infra_mhc_post_grad`；支持传入 FP32 `[Q, K]` 权重由核内 `PackOnlinePhi` 在线拆分，或传入离线 `[3, Q, K]` BF16 权重配合 `inner_precise=2`。在 AutoTango 中对应 `KIR-PANGU-OP-004`、系统原子 `ATOM-PANGU-OP-04-MHC-3BF16-CASCADE-AND-CUBE-POST`、教训 `LL-PANGU-OP-003` 及护栏 `guard_pangu_op_mhc_3bf16_stack_and_sinkhorn_overlap`。

> **官方参考文档与源码**：[Pangu mHC 性能优化实践报告](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/docs/Pangu%20mHC/openPangu%20%E6%98%87%E8%85%BE%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E8%B7%B5%E4%B9%8B%20Pangu%20mHC.md) · [pangu_mhc_pre 说明](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mhc/pangu_mhc_pre/README.md) · [npu_pangu_mhc_pre_backward 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mhc/pangu_mhc_pre_backward/docs/npu_pangu_mhc_pre_backward.md)

### 4.2 跨层五阶段 Mega mHC 单遍融合与多流 Sinkhorn 掩盖

#### 解决什么问题

在采用 Sandwich Normalization 与 Block Post-Normalization 的 `openPangu-2.0` 架构中，上一层 Attention/MoE 子块出口与下一层子块入口之间紧挨着 5 个细粒度算子：`RMSNorm_0 -> MHC_Post -> RMSNorm_mid -> MHC_Pre -> RMSNorm_1`。若按层边界各自独立派发，不仅有 5 次 Kernel 发射税，每一步还要将体积达 $4TD$ 的四流残差张量反复写入并读出 HBM，使 mHC 相关算子占去整网训练步时的 **~7%**；此外，将投影输出映射为双随机矩阵的 20 轮迭代 `mHC Sinkhorn` 是纯 Vector 算子，若留在主流上串行执行，其延迟会毫无遮挡地计入关键路径。

#### 核心原理

`openPangu-op` 从核内跨层持久帧与框架级双流重叠两个维度彻底消除上述开销：

1. **跨层 5 阶段 `PanguMegaMhc` 持久帧单遍融合**：打破模块封装边界，将相邻子层衔接处的完整算子链

   $$
   [\text{RMSNorm}_0\text{（可选）}] \longrightarrow \text{MHC\_Post} \longrightarrow [\text{RMSNorm}_{\text{mid}}\text{（可选，宽度 } K=4D\text{）}] \longrightarrow \text{MHC\_Pre} \longrightarrow \text{RMSNorm}_1
   $$

   融合进单一 `1-AIC : 2-AIV`（`KERNEL_TYPE_MIX_AIC_1_2`）持久帧 Mega Kernel（自适应兼容无 Mid 的 4-op 模式与带 Mid 的 5-op 模式）。所有中间激活在片上 UB / L1 与带驻留提示的 L2 环形帧内闭环流转，一次发射直接输出 `(new_residual, new_post_mix, new_comb_res_mix, y)`，实现层间衔接**零中间 HBM 落盘**。
2. **双流并发掩盖纯 Vector `mHC Sinkhorn`**：由于 `mHC Sinkhorn` 仅使用 AIV 向量单元，而紧随其后的 Attention 或 MoE 主干计算主要由 AIC Cube 单元承载，训练框架将 `mHC Sinkhorn` 调度至独立的侧边 NPU Stream 上并发执行，使其执行时间完全隐藏在主流纯 Cube 算子的阴影之下。在具备片上直连 CV 通路的 Ascend 950（`arch35`）上，`PanguMegaMhc` 还额外支持编译期内联 `num_sinkhorn_iters = 20` 与 `shifted_prev_mix` 融合选项。

```mermaid
flowchart TD
    subgraph mega["主流 · PanguMegaMhc 跨层持久帧 (1-AIC : 2-AIV 单次发射零中间HBM落盘)"]
        S1["1. 可选 RMSNorm_0 (AIV 归一化上层子块输出 x)"] --> S2["2. MHC_Post (AIC 4-Token [16,20]@[20,D] 混合新四流残差)"]
        S2 --> S3["3. 可选 RMSNorm_mid (AIV 对 K=4D 展平残差做中置归一化)"]
        S3 --> S4["4. MHC_Pre (AIC Cube Gram inv_rms + 3-BF16 级联投影出 24 路系数)"]
        S4 --> S5["5. RMSNorm_1 (AIV 产出下层入口激活 y)"]
    end
    S4 -->|"发出投影混合系数事件"| SINK["侧流 · 纯 Vector 20轮 Sinkhorn 双随机归一化"]
    S5 --> CUBE["主流 · Attention 或 MoE 纯 Cube 重算力核 (完全掩盖侧流 Sinkhorn 耗时)"]
    CUBE --> SYNC["下一跨层边界会合消费 new_comb_res_mix"]
    SINK --> SYNC
```

在标准基准形状 $n = 4, D = 5120$、序列 Token 数 $T \in [1024, 8192]$ 下，Pangu mHC 在 Atlas A3 与 Ascend 950 两代硬件上均取得约 **3 倍以上**的稳定加速，将整网端到端训练步时占比从 **~7% 压降至 ~2%**。

**表 4-1（Table 4A）：Atlas A3 上 Pangu mHC 全尺寸延迟与加速比实测（`n = 4, D = 5120`）**

| Token 数 `T` | 3-Stage mHC FP32 ($\mu\text{s}$) | 3-Stage mHC HF32 ($\mu\text{s}$) | **Pangu mHC** ($\mu\text{s}$) | 相对 FP32 加速比 | 相对 HF32 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1,024** | 337 | 332 | **90** | **3.74x** | **3.69x** |
| **2,048** | 492 | 492 | **143** | **3.44x** | **3.44x** |
| **3,072** | 707 | 704 | **189** | **3.74x** | **3.72x** |
| **4,096** | 919 | 915 | **265** | **3.47x** | **3.45x** |
| **5,120** | 1,413 | 1,405 | **352** | **4.01x** | **3.99x** |
| **6,144** | 1,562 | 1,546 | **426** | **3.67x** | **3.63x** |
| **7,168** | 1,715 | 1,710 | **528** | **3.25x** | **3.24x** |
| **8,192** | 1,864 | 1,867 | **642** | **2.90x** | **2.91x** |
| **技术报告汇总均值** | — | — | — | **3.53x** | **3.51x** |

**表 4-2（Table 4B）：Ascend 950 上 Pangu mHC 全尺寸延迟与加速比实测（`n = 4, D = 5120`）**

| Token 数 `T` | 3-Stage mHC FP32 ($\mu\text{s}$) | 3-Stage mHC HF32 ($\mu\text{s}$) | **Pangu mHC** ($\mu\text{s}$) | 相对 FP32 加速比 | 相对 HF32 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1,024** | 138 | 104 | **43** | **3.21x** | **2.42x** |
| **2,048** | 235 | 181 | **76** | **3.09x** | **2.38x** |
| **3,072** | 355 | 279 | **109** | **3.26x** | **2.56x** |
| **4,096** | 471 | 375 | **142** | **3.32x** | **2.64x** |
| **5,120** | 602 | 481 | **175** | **3.44x** | **2.75x** |
| **6,144** | 715 | 571 | **207** | **3.45x** | **2.76x** |
| **7,168** | 826 | 660 | **240** | **3.44x** | **2.75x** |
| **8,192** | 939 | 757 | **273** | **3.44x** | **2.77x** |
| **技术报告汇总均值** | — | — | — | **3.34x** | **2.63x** |

#### 适用场景与边界条件

- **Autograd 自定义反向绑定红线**：`npu_pangu_mega_mhc` 是纯前向融合 C++ 算子，未内置自动求导图节点。训练时**严禁直接传入 `requires_grad = True` 的张量裸调**，必须封装在自定义 `torch.autograd.Function` 中：前向对输入执行 `.detach()` 调 `npu_pangu_mega_mhc`，反向显式串联 `npu_pangu_mhc_pre_backward` 与 `npu_ai_infra_mhc_post_grad`，并与 `sched.recompute_policy = dsv4_mhc`（不可与无差别 `full_recompute` 混开）配套使用。
- **A2/A3 与 Ascend 950 形状及内联 Sinkhorn 差异**：Atlas A2/A3 仅编译支持离散隐藏维 $D \in \{2560, 3584, 5120, 6144, 7168\}$，且必须固定 `num_sinkhorn_iters = 0`、`shifted_prev_mix = None`（由外部侧流重叠执行 Sinkhorn）；内联 `num_sinkhorn_iters = 20` 与任意 $D \bmod 16 = 0$ 泛化形状仅限 Ascend 950（`arch35`）。

#### 在框架与算子库中的使用方式

通过 `torch_npu.npu_pangu_mega_mhc` 调用跨层 4-op / 5-op 融合核，并在模型层为 Sinkhorn 分配辅助 `torch_npu.npu.Stream()` 通过事件与主流 Attention/MoE 同步。在 AutoTango 中映射为 `KIR-PANGU-OP-005`、系统原子 `ATOM-PANGU-OP-05-MEGA-MHC-CROSS-LAYER-5OP-FUSION`、教训 `LL-PANGU-OP-003` 与可执行护栏 `guard_pangu_op_mhc_3bf16_stack_and_sinkhorn_overlap`。

> **官方参考文档与源码**：[npu_pangu_mega_mhc 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mhc/pangu_mega_mhc/docs/npu_pangu_mega_mhc.md)

---

## 5. Ascend 950 微缩放量化与 PyPTO 编译融合算子

### 5.1 双轴 32x32 Block MX 动态量化与不规则分组 SwiGLU 反向融合

#### 解决什么问题

Ascend 950（`arch35`）Cube 原生引入了基于 `32x32` 瓦片共享无符号纯指数缩放因子 `UE8M0`（`FLOAT8_E8M0`）的微缩放低精度矩阵乘（MXFP8 / MXFP4）。在低精度预训练中，同一份前向激活或反向激活梯度（如 MoE 专家内部的 SwiGLU 反向输出 $dX$）面临双向消费矛盾：计算输入梯度 `dgrad` 需要按**行向 32 元素**归约共享指数的量化张量，而计算权重梯度 `wgrad` 则需要转置后按**列向 32 元素**归约共享指数的量化张量。

若按常规做法拆成「SwiGLU 反向核写出 BF16 $dX$ -> 行向 MX 量化核 -> 显式转置与列向 MX 量化核」三步串联，不仅多出两趟完整激活规模的 HBM 读写，而且在 MoE 变长专家分组（Grouped GEMM）场景下，一个 64 行的双块列缩放单元若跨过两个不同专家的边界，会因混入相邻专家的离群值而拉偏共享指数精度。

#### 核心原理

`openPangu-op` 在 `training/ascendc/src/ops-nn/` 中提供了两枚面向 Ascend 950 的单遍双轴微缩放融合核：

1. **单遍双轴 `32x32` 动态微缩放量化（`pangu_dynamic_block_mx_quant`）**
   AIV 单次从 HBM 装入 `32x64`（两个相邻 `32x32` 微块）的 BF16/FP16 数据至 UB，在寄存器/UB 内同时沿行轴（每行 32 元素）和列轴（每列 32 元素）执行最大绝对值 $\text{amax}$ 归约，提取 2 的幂次共享指数 `UE8M0`：

   $$
   e_{\text{shared}} = \lfloor \log_2(\text{amax}) \rfloor - e_{\max}, \qquad s = 2^{e_{\text{shared}}}
   $$

   算子内置三种工业标准指数算法：`scale_alg = 0` 为 OCP 微缩放标准（对 `FP4_E2M1`、`FP4_E1M2`、`FP8_E4M3FN`、`FP8_E5M2` 分别取 $e_{\max} \in \{2, 0, 8, 15\}$）；`scale_alg = 1` 为 cuBLAS 向上取整指数 FP8 算法；`scale_alg = 2` 为自定义最大值 `FP4_E2M1` 算法。单次扫描同时向 HBM 写出：
   - 行向量化载荷及行缩放因子 `scale1`，形状为 `[..., M, ceil(N / 64), 2]`（末尾维 `2` 打包同一 64 列宽内左右两个 `32` 元素子块的 `UE8M0` 字节）；
   - 列向量化载荷及列缩放因子 `scale2`，形状为 `[..., ceil(M / 64), N, 2]`。
2. **SwiGLU 反向与变长分组双轴量化一体融合（`pangu_swiglu_backward_group_quant_with_dual_axis`）**
   将带可选截断 `clamp_limit`、斜率系数 `alpha`、偏置 `bias` 以及 MoE 路由令牌权重乘子（`weight` 与前向原输出 `y_origin` 联合求 `grad_weight`）的 SwiGLU 反向梯度求导直接在 FP32 UB 内完成，紧接着不落盘直接做双轴 `FP8_E4M3FN` / `FP8_E5M2` 量化。针对 MoE 各专家不规则 Token 长度，核内直接读取严格递增的专家累积行数前缀和 `group_index`（长度 $G$，末项等于总行数 $T$），在每个专家边界处自动截断并补齐独立的 64 行列缩放块，一次性生成总形状精确有界的变长列向缩放张量 `scale2`：

   $$
   \operatorname{shape}(\text{scale2}) = \left[\lfloor T / 64 \rfloor + G,\; 2H,\; 2\right]
   $$

以 $T = 4096$ 个路由 Token、$G = 8$ 个本地专家、门控拼接宽度 $2H = 4096$ 为具体数值示例：融合核单趟读入 `dY [4096, 2048]` 与 `X [4096, 4096]`，零 BF16 中间落盘，直接产出供 `dgrad` 使用的行向 FP8 + `scale1 [4096, 64, 2]`，以及供 Grouped `wgrad` 使用的列向 FP8 + 专家边界隔离的 `scale2 [64 + 8, 4096, 2] = [72, 4096, 2]`。

```mermaid
flowchart LR
    IN["输入 (dY, X, 严格递增专家前缀和 group_index[G])"] --> UB["Ascend 950 AIV FP32 UB · 融合 SwiGLU 反向 (支持 clamp/alpha/bias/grad_weight)"]
    UB --> TILE["32x64 瓦片内单遍双向归约行32与列32 amax -> 计算 UE8M0 共享指数"]
    TILE --> ROW["行向输出 · dX_row_fp8 + scale1 [T, 2H/64, 2] (直供 dgrad MX GEMM)"]
    TILE --> COL["列向输出 · dX_col_fp8 + 专家边界隔离 scale2 [floor(T/64)+G, 2H, 2] (直供 Grouped wgrad MX GEMM)"]
```

#### 适用场景与边界条件

- **硬件代际硬约束**：原生 `FLOAT8_E8M0` 双轴 `32x32` 微缩放指令仅存在于 Ascend 950（`arch35`），严禁在 Atlas A2/A3 上调度。
- **PTA 与 ACLNN `dst_type` 枚举错位高危陷阱**：在 PyTorch Ascend（PTA）绑定层中，`npu_pangu_dynamic_block_mx_quant` 接收的是 PTA 类型枚举——**`dst_type = 24` 代表 `FLOAT8_E4M3FN`、`23` 代表 `FLOAT8_E5M2`**（PTA 内部会自动将其翻译为底层 ACLNN 枚举 `36` / `35`；若直接向该 PTA 接口传 `36` 会立即触发非法类型报错！），且 FP8 模式要求 `round_mode = 'rint'`；相反，`npu_pangu_swiglu_backward_group_quant_with_dual_axis` 的接口则直接接收 **`dst_type = 36`（`E4M3FN`）或 `35`（`E5M2`）**（`LL-PANGU-OP-004`）。
- **对齐与配对契约**：打包 `FP4`（`dst_type` 为 `296` 或 `297`，每字节装两个 4-bit 半字节）要求最内维为偶数；SwiGLU 分组双轴量化要求 $2H \bmod 64 = 0$、`group_index` 为严格单调递增且 `group_index[-1] == T` 的 `int64` 张量，且可选路由权重参数 `(weight, y_origin)` 必须严格成对同时传入或同时置空。

#### 在框架与算子库中的使用方式

通用激活/梯度双轴量化调用 `torch_npu.npu_pangu_dynamic_block_mx_quant`，MoE FFN 反向融合调用 `torch_npu.npu_pangu_swiglu_backward_group_quant_with_dual_axis`。在 AutoTango 中映射为 `KIR-PANGU-OP-006`、系统原子 `ATOM-PANGU-OP-06-A950-DUAL-AXIS-BLOCK-MX-QUANT-SWIGLU-BWD`、教训 `LL-PANGU-OP-004` 与护栏 `guard_pangu_op_a950_dual_axis_mx_quant_contract`（自动拦截跨代误开与枚举错传）。

> **官方参考文档与源码**：[npu_pangu_dynamic_block_mx_quant 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-nn/quant/pangu_dynamic_block_mx_quant/docs/npu_pangu_dynamic_block_mx_quant.md) · [npu_pangu_swiglu_backward_group_quant_with_dual_axis 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-nn/activation/pangu_swiglu_backward_group_quant_with_dual_axis/docs/npu_pangu_swiglu_backward_group_quant_with_dual_axis.md)

### 5.2 PyPTO 单核 CV 乒乓流水 Engram 门控记忆

#### 解决什么问题

多头 Engram 门控记忆模块需要对记忆嵌入 $E \in \mathbb{R}^{N \times D_e}$ 计算共享 Value 投影 $V = E W_v$ 以及 $M_h$ 个头的独立 Key 投影 $K_{m} = E W_{k,m} \in \mathbb{R}^{N \times H_h}$，随后将每个头的 $K_m$ 与查询 $Q_m$ 各自做带缩放权重 $\gamma_k, \gamma_q$ 的 RMSNorm，求内积后再经非线性的符号平方根 Sigmoid 门控调制输出。若按 PyTorch Eager 逐算子拼装，单层会碎裂为 6 个以上独立算子，所有 $M_h$ 个头的中间 Key 投影和两次归一化结果全部往返 HBM，且推理阶段还会无谓写出 4 份仅反向梯度所需的中间状态缓存。

#### 核心原理

`ai_infra_pypto_engram_proj_gate`（及其反向核 `ai_infra_pypto_engram_proj_gate_grad`）同时提供了面向 Atlas A2/A3（`arch32`，基于 PyPTO 张量原语）与 Ascend 950（`arch35`，基于 `pypto_pro.language` 静态 UB/L1 Tile-Group 显式地址编排）的双代单核 CV 并发实现：

1. **Cube 侧自适应 L1 驻留与 Fixpipe RNE 中继（`section_cube`）**：开启 `N_GROUP = 4` 个 L0C 累加槽并发投影；依据嵌入宽度 $D_e$ 自动编译分派两种 L1 策略——当 $D_e \le 1280$ 时启用 `DeMode = 0` 将嵌入分块全量常驻 L1 跨头复用；当 $1280 < D_e \le 6144$ 时启用 `DeMode = 1` 按 `512` 列双缓冲分段流式推进。每个头的 Key 投影算完后，由 Fixpipe 内联执行 `F322BF16`（RNE 舍入）写入紧凑的双槽 BF16 中继区。
2. **`K_READY{0,1}` 与 `ACK{0,1}` 双向背压跨核乒乓**：Cube 每写完第 $m_h$ 个头的中继槽 $p = m_h \bmod 2$，发出跨核就绪信号 `K_READY[p]`；当头数 $M_h > 2$ 进入第 $m_h \ge 2$ 拍时，Cube 在覆写槽 $p$ 之前必须先等待 Vector 发回的消费完成信号 `ACK[p]`，构成严密的双槽有界背压环。
3. **Vector 侧代数吸收 RMSNorm 与编译期缓存裁剪（`section_vector`）**：AIV 收到 `K_READY[p]` 后，以 `CAST_NONE` 零舍入直接拓宽回 FP32，并不分别物化归一化后的 $\hat{K}_m$ 与 $\hat{Q}_m$，而是将两者的均方根因子代数折叠进缩放点积的标量分母中单遍求值：

   $$
   s = \frac{\sum_{d=1}^{H_h} \left(K_{m,d}\,\gamma_{k,d}\right)\left(Q_{m,d}\,\gamma_{q,d}\right)}{\operatorname{rms}(K_m)\cdot \operatorname{rms}(Q_m)\cdot \sqrt{H_h}}, \qquad g = \sigma\!\left(\operatorname{sign}(s)\sqrt{\max(|s|,\; c)}\right)
   $$

   同时，Host 按五元组特化键 `EngramTilingKey(CMode, CacheMode, DeMode, NMode, HMode)` 选择编译实例：当推理调用传入 `return_cache = False`（`CacheMode = 0`）时，编译器在生成指令流时直接静态裁剪掉 4 份反向缓存张量的全部 MTE3 写指令。

以 $M_h = 4, D_e = 2048$（自动命中 `DeMode = 1` 512 列四段双缓冲）、$H_h = 512$ 为例：4 个头的中间 Key 投影在双槽 BF16 中继区内原地乒乓交替，全程无需分配 `[N, 4, 512]` 的全局中间激活张量。

```mermaid
sequenceDiagram
    participant C as Cube投影段 section_cube
    participant R as 双槽BF16中继区 Slot0与Slot1
    participant V as Vector门控段 section_vector
    C->>R: 投影 Head 0 经 Fixpipe F322BF16 写入 Slot 0
    C->>V: 发出跨核就绪信号 set_cross_core K_READY0
    C->>R: 投影 Head 1 经 Fixpipe F322BF16 写入 Slot 1
    C->>V: 发出跨核就绪信号 set_cross_core K_READY1
    V->>R: 等待 K_READY0 后读取 Slot 0 零舍入升FP32并吸收RMSNorm求门控 g0
    V-->>C: 发回消费完成背压信号 set_cross_core ACK0
    C->>C: Head 2 覆写前先等待 wait_cross_core ACK0 防止硬件事件寄存器合并死锁
    C->>R: 投影 Head 2 安全覆写 Slot 0
    C->>V: 发出跨核就绪信号 set_cross_core K_READY0
```

#### 适用场景与边界条件

- **跨核事件合并死锁红线**：昇腾核内跨核事件硬件寄存器会对未消费的重复 `set_cross_core` 信号发生合并（Coalescing）。在 PyPTO-Pro `arch35` 多头（$M_h > 2$）循环中，若复用 `K_READY0` / `K_READY1` 两个事件号却删去了反向 `ACK0` / `ACK1` 背压等待，一旦生产者 Cube 跑快两拍连续置位同一事件，消费者 Vector 将永远丢失一次唤醒并读到被覆写的半截数据直至死锁（`LL-PANGU-OP-005`）。
- **连续性与对齐约束**：全部输入须为连续（Contiguous）BF16 张量，单头维度须满足 $H_h \in [256, 16384]$ 且 $H_h \bmod 64 = 0$，记忆嵌入维须满足 $D_e \bmod 128 = 0$；推理部署务必显式传入 `return_cache = False`。

#### 在框架与算子库中的使用方式

通过 `ai_infra_pypto_engram_proj_gate` 与 `ai_infra_pypto_engram_proj_gate_grad` 接入训练与推理图。在 AutoTango 中映射为 `KIR-PANGU-OP-007`、系统原子 `ATOM-PANGU-OP-07-PYPTO-ENGRAM-CV-PIPELINE-GATED-MEMORY`、教训 `LL-PANGU-OP-005` 及护栏 `guard_pangu_op_pypto_engram_and_recompute_qat_alignment`。

> **官方参考文档与源码**：[ai_infra_engram_proj_gate 算子规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/pypto/src/ops-transformer/memory/ai_infra_pypto_engram_proj_gate/docs/ai_infra_engram_proj_gate_ops.md)

### 5.3 PyPTO 零缓存重计算与无分支 LSQ+ 量化感知训练

#### 解决什么问题

在对超大规模词表输出头（LM Head，如实测形状 $N = 153,376, M = 2,048$）、词嵌入层及线性 FFN 层实施 2/3/4-bit LSQ+ 量化感知训练（QAT）时，标准伪量化前向需要执行缩放除、零点偏移、四舍五入、上下界截断与反量化，反向则需要利用直通估计器（STE）截断掩码区分区间内外以分别求取权重梯度 $dW$、缩放步长梯度 $d\text{scale}$ 与零点梯度 $d\text{offset}$。传统框架把前向截断布尔掩码存进 HBM 留待反向读取：仅一个 $153,376 \times 2,048$ 的 LM Head 单层布尔掩码就要占据 `300 MiB` 持久显存，全网数十层线性权重叠加将带来数 GiB 显存膨胀，并把纯访存受限的 QAT 反向彻底堵在 HBM 读写上。

#### 核心原理

`ai_infra_pypto_qat` 利用 `@pypto.frontend.jit` 编译器（配置 `stitch_function_max_num = 64`、`vec_nbuffer_setting` 为 2 至 8 多重缓冲），将三类粒度的前反向共 **6 枚核心算子**——对称逐张量（Embedding）、对称逐通道（LM Head）与非对称逐组（Linear FFN，`group_size` $\in \{64, 128, 256\}$）——全部拼接（Stitch）为单遍片上 UB 向量融合核：

1. **零前向缓存的 FP32 UB 原地重计算**：前向核只输出伪量化后的 BF16 权重，**不向 HBM 保存任何布尔掩码或归一化中间态**；反向核在单趟读取 $(dY, W, \text{scale}, \text{offset})$ 进入 UB 后，直接在高吞吐 FP32 向量流水上重计算归一化值 $w_{\text{norm}}$ 与截断值 $w_{\text{clipped}} = \operatorname{clip}(w_{\text{norm}}, q_{\min}, q_{\max})$（算术代价远低于从 HBM 搬运掩码的延迟）。
2. **基于浮点差值放大的无分支 STE 掩码合成**：为避免向量比较分支或谓词掩码转换打断 PyPTO 多缓冲拼接流水，反向核直接用纯算术表达式合成精确的 $\{0.0, 1.0\}$ STE 门控掩码：

   $$
   m_{\text{ste}} = 1.0 - \operatorname{clip}\!\left(\left|w_{\text{norm}} - w_{\text{clipped}}\right| \times 10^{15},\; 0.0,\; 1.0\right)
   $$

   其数值机理清晰直观：凡是落在量化截断区间 $[q_{\min}, q_{\max}]$ 内的元素，$w_{\text{norm}} = w_{\text{clipped}}$，绝对差严格为 $0$，乘 $10^{15}$ 后仍为 $0$，故 $m_{\text{ste}} = 1.0$（梯度直通）；凡是越出截断边界的元素（只要浮点越界量 $\ge 10^{-15}$，在 FP32 常规量化尺度下恒成立），差值放大 $10^{15}$ 倍后立即顶到上界 $1.0$，故 $m_{\text{ste}} = 0.0$（截断区权重梯度置零，同时互补项 $1.0 - m_{\text{ste}}$ 恰好给 LSQ+ 的 `scale` / `offset` 边界梯度项提供系数）。

以 $N = 153,376, M = 2,048$ 的 LM Head 对称逐通道 QAT 核算：前向与反向合计省去超过 `600 MiB` 的掩码读写流量与 `300 MiB` 跨前反向驻留显存，单核一次扫描即可同步归约产出 $(dW, d\text{scale})$。

```mermaid
flowchart LR
    BWDIN["反向输入 (dY, W, eps保护的 scale, 可选 offset) · 零前向保存掩码"] --> UBREC["PyPTO JIT Stitched FP32 UB · 原地重计算 w_norm 与 w_clipped"]
    UBREC --> MASK["纯算术无分支合成 STE 掩码 · m_ste = 1.0 - clip(|w_norm - w_clipped| * 1e15, 0, 1)"]
    MASK --> DW["区间内直通项 -> 输出权重梯度 dW"]
    MASK --> DS["区间外饱和与舍入误差项 -> 块内归约输出 d_scale 与 d_offset"]
```

#### 适用场景与边界条件

- **除零保护与边界整数性**：可学习的量化步长 `scale` 在训练震荡中可能趋近零甚至非正，核内与调用侧必须施加 $\epsilon$ 下界保护（$\max(\text{scale}, \epsilon)$）；对称量化算子传入的量化上下界 `min_v`、`max_v` 必须是精确整数值的浮点数（如 `-8.0, 7.0`）。
- **分组整除约束**：非对称逐组模式（2/3/4-bit LSQ+）要求输入特征维满足 $M \bmod \text{group\_size} = 0$，且 `group_size` 选自 `{64, 128, 256}`。

#### 在框架与算子库中的使用方式

按模块角色分别绑定 `ai_infra_qat_symmetric_per_tensor`（Embedding）、`ai_infra_qat_symmetric_per_channel`（LM Head）与 `ai_infra_qat_asymmetric_per_group`（FFN / Attention Linear）及其对应 `*_backward` 算子。在 AutoTango 中映射为 `KIR-PANGU-OP-007`、系统原子 `ATOM-PANGU-OP-08-PYPTO-RECOMPUTE-BRANCHLESS-LSQ-QAT`、教训 `LL-PANGU-OP-005` 及护栏 `guard_pangu_op_pypto_engram_and_recompute_qat_alignment`。

> **官方参考文档与源码**：[ai_infra_pypto_qat 量化感知训练算子规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/pypto/src/ops-nn/quant/ai_infra_pypto_qat/docs/qat_ops.md)

---

## 6. MoonEP 单边通信计算（MC2）：计划驱动路由与零 DCCI 哨兵拉取归约

### 6.1 确定性 2E 虚拟专家规划与单通道独占 URMA 权重直推

#### 解决什么问题

在大规模 MoE 专家并行（详见 [1.6 MoE 专家并行与 HCCL 通信](../01-pretraining/06-moe-ep-and-hccl.md)）中，传统双边 `AllToAllV` 调度每次迭代都要先把动态路由计数拷回主机或做全局阻塞协商，一旦热门专家出现流量偏斜，全组都要等最慢热点卡算完；为平衡热点而动态复制热门专家权重时，若分多次集合通信搬运权重与低精度缩放因子，通信暴露比例常突破 $20\%$。而在 Ascend 950 上启用 `URMA`（`COMM_PROTOCOL_UBC_CTP`）单边 DMA 时，若像常规多线程核那样让多颗 AIV 并发向同一对端通道投递工作请求（WQE），会直接因共享非原子的 GM 发送/完成队列（SQ/CQ）环指针竞争而触发硬件致命错误 **`507035`**。

#### 核心原理

`openPangu-op` 的 MoonEP 算子族以「设备内确定性虚拟专家规划 + 单边零主机介入传输」重构了跨 Atlas A3 与 Ascend 950 的 MoE 通信计算底座：

1. **跨代单边通信介质统一抽象**
   - 在 **Atlas A3** 上，基于 `kfc` 对称共享内存窗口实现 `ai_infra_moon_ep_dispatch`、`ai_infra_moon_ep_combine` 与 `ai_infra_moon_ep_grad_reduce`，直接用 AIV MTE 引擎跨卡落盘并保证逐比特精确拷贝，窗口容量须满足严格 512 字节对齐下界：

     $$
     \operatorname{AlignUp}_{512}(2 N H) + \operatorname{AlignUp}_{512}(4 N) + 2 \times 512 \times R \le \text{ccl\_buffer\_size}
     $$

   - 在 **Ascend 950** 上，全面升级为 `Hcomm<COMM_PROTOCOL_UBC_CTP>` 单边 URMA 通道模式。
2. **`pangu_moonep_plan` 单边直方图交换与确定性 $2E$ 虚拟专家贪心规划**
   各 EP Rank（共 $R$ 卡，每卡拥有 $\text{epn} = E / R$ 个归属主专家）首先经单边 URMA 交换本地 `TPE`（Token-Per-Expert）统计直方图；由于交换后所有卡看到完全一致的全局负载矩阵，各卡在 AIV 内独立运行完全确定性的向量化贪心负载均衡算法，将过载热点专家自动拆分为跨卡镜像副本，一次性在设备端产出容量扩展为 $2E$ 的虚拟专家路由表 `vtopk[N]`、前缀长度 `cu_seqlens[2 * epn]` 以及跨卡专家权重复制矩阵 `experts_to_copy[R, epn]`，全程零主机 CPU 同步介入。
3. **`pangu_moon_ep_prefetch_weight` 单核独占对端通道直推**
   依据 `experts_to_copy[R, epn]`，主专家所在归属卡（Home Rank）主动将热门专家权重推送给协助承担负载的副本卡。为从物理机制上根除 `507035` 队列指针竞争，算子强制执行**单 AIV 独占单对端通道映射**：

   $$
   \text{owner\_aiv}(\text{peer}) = \text{peer} \bmod \text{aivNum}
   $$

   即通往任意目标卡 `peer` 的 URMA 通道在整个 Kernel 生命周期内仅允许编号为 `peer % aivNum` 的唯一一颗 AIV 投递请求。该所有者核在**单次 Kernel 发射**内，把 2-group（`W13` 交错排布）或 3-group（`gate / up / down`）的 BF16 权重或 Ascend 950 MXFP8 权重连同其 `E8M0` 缩放因子经非阻塞 `WriteNbi` 连续推出，并在该通道的最后一个数据包上使用硬件保序的 `WriteWithNotifyNbi` 附带尾通知魔数 **`0x7E570000`**，对端见到尾通知即可安全启动副本专家计算。

以 $R = 16, N = 4096, H = 5120$ 在 Atlas A3 上核算对称窗口下界：$\operatorname{AlignUp}_{512}(41,943,040) + \operatorname{AlignUp}_{512}(16,384) + 16,384 = 41,975,808\text{ B} \approx 40.03\text{ MiB}$；在 48 AIV 的 Ascend 950 上，$R = 16$ 个对端通道分别由 `cid = 0..15` 一对一独占直推，彻底无锁。

```mermaid
flowchart LR
    TPE["各卡本地路由计数 TPE"] -->|"单边 URMA 交换直方图"| PLAN["pangu_moonep_plan · 向量化确定性贪心均衡 (零Host同步)"]
    PLAN --> META["产出 2E 虚拟路由 vtopk[N], cu_seqlens[2*epn], 复制表 experts_to_copy[R, epn]"]
    META --> OWN["pangu_moon_ep_prefetch_weight · 严格单核独占通道 (cid == peer % aivNum, 根除故障507035)"]
    OWN --> PUSH["Home卡单次发射 WriteNbi 批量直推 2/3-group BF16或MXFP8权重 + E8M0缩放"]
    PUSH --> NOTIFY["末包挂载硬件保序 WriteWithNotifyNbi (魔数 0x7E570000) 唤醒副本卡 GroupedGEMM"]
```

#### 适用场景与边界条件

- **并发写通道禁令**：在 Ascend 950 上开发或派生任何自定义 URMA 算子时，绝不可让两颗 AIV 同时对同一 `peer` 通道句柄调用 `WriteNbi` / `ReadNbi`（必触发 `507035` 硬件队列异常，`LL-PANGU-OP-006`）。
- **窗口尺寸校验**：EP 规模支持 $2 \le R \le 128$；注册对称通信窗口 `ccl_buffer_size` 必须大于等于上述 `AlignUp512` 容量下界。

#### 在框架与算子库中的使用方式

Ascend 950 训练管线组合调用 `npu_pangu_moonep_plan` 与 `npu_pangu_moon_ep_prefetch_weight`（配合 5.1 节双轴 MXFP8 专家量化）；Atlas A3 管线调用 `npu_ai_infra_moon_ep_dispatch` 与 `npu_ai_infra_moon_ep_combine`。在 AutoTango 中映射为 `KIR-PANGU-OP-008`、系统原子 `ATOM-PANGU-OP-09-MOONEP-URMA-ZERO-DCCI-POISON-GRAD-REDUCE`、教训 `LL-PANGU-OP-006` 与护栏 `guard_pangu_op_moonep_urma_single_owner_poison_fence`。

> **官方参考文档与源码**：[npu_pangu_moonep_plan 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mc2/pangu_moonep_plan/docs/npu_pangu_moonep_plan.md) · [npu_pangu_moon_ep_prefetch_weight 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mc2/pangu_moon_ep_prefetch_weight/docs/npu_pangu_moon_ep_prefetch_weight.md)

### 6.2 零 DCCI 1 MiB 分块拉取梯度归约与 0x7FC0DEAD 哨兵门控

#### 解决什么问题

前向把热门主专家权重复制到多张副本卡后，反向传播结束时各副本卡算出的局部权重梯度 $dW_{\text{replica}}$ 必须汇总归约回主专家所在的 Home Rank。这里存在三重深层工程陷阱：
1. **Push 模式的 $R$ 倍对称窗口内存爆炸**：若由各副本卡主动用 `WriteNbi` 将梯度推回 Home Rank，Home Rank 必须在对称通信窗口内为全部 $R$ 个潜在源端分别预留不重叠的完整专家梯度槽，导致窗口显存随 EP 规模呈 $O(R)$ 膨胀。
2. **URMA `Drain` CQE 提前退休导致读脏数据**：改为由 Home Rank 按需发起 `ReadNbi` 拉取（Pull）虽能把本地接收缓冲压缩为固定大小的环形槽，但 Ascend 950 URMA 的完成队列事件（CQE / `Drain`）在数百 KiB 的大块 DMA 载荷按乱序报文段**真正全部落入目标 HBM 之前**就会提前返回完成信号——若相信 `Drain` 返回后立即读取归约，必定读到尚未写完的半截残缺梯度。
3. **标量 `DCCI` 带宽坍塌与跨步窗口覆写竞争**：若用标量核轮询标志位并频繁调用 `DCCI` 刷缓存，单边流水带宽会大幅跌落；且若快卡提前算完返回、进入下一训练步调用 `PublishRows` 改写本地发布区，而慢卡仍在拉取上一步的尾部梯度，就会发生跨步数据污染。

#### 核心原理

`pangu_moon_ep_reduce_grad` 设计了一套尾部锚定的 **1 MiB Chunk-First 零 `DCCI` 哨兵门控拉取归约协议**，在 `168–224 MiB` 通信窗口上实测达到 **86–92 GB/s** 的单边归约有效带宽，同时将接收缓冲内存缩减为 Push 模式的 $1 / R$：

1. **零 `DCCI` 全 MTE2/MTE3 数据面与首道发布屏障**：各副本卡先用向量核 MTE3 将待归约的副本梯度写入各自对称窗口尾部的发布区（`PublishRows`），随后执行第 1 道跨卡轻量令牌屏障（Token 1），保证全局待拉取源数据就绪。全程不经过标量 D-Cache，因而**零 `DCCI` 指令开销**。
2. **`0x7FC0DEAD` NaN 哨兵预投毒与逐瓦片 `WholeReduceMax` 载荷自证门控**：Home Rank 在窗口尾部维护 4 槽紧凑的 **1 MiB** 落地环形缓冲（Landing Ring）。每次针对一个 1 MiB 梯度分块发起远端拉取前，AIV 先用向量写将落地环槽全量预填（Poison）为特殊的 quiet-NaN 32-bit 哨兵字 **`0x7FC0DEAD`**；接着由通道所有者核（`cid == peer % aivNum`）发起 `ReadNbi` 单边拉取，**完全不调用不可靠的 `Drain`**。所有协同归约的消费 AIV 直接通过 MTE2 分片轮询读取落地环，对每个 64-word（256 B）数据瓦片在 UB 内执行单条硬件归约指令验证：

   $$
   \operatorname{WholeReduceMax}(\text{tile}_{64\text{w}}) < \mathtt{0x7FC0DEAD}
   $$

   由于任何合法有限 BF16 梯度对拼成的 32-bit 字在数值序上均严格小于 `0x7FC0DEAD`，只要瓦片内还有哪怕 4 个字节的 DMA 报文段尚未落盘，最大值归约结果就依然等于 `0x7FC0DEAD`；一旦该不等式成立，即从物理载荷本身 100% 证明该 256 B 瓦片已完整到达显存。
3. **确定性升序累加与双令牌尾声读会合屏障**：验证通过的瓦片在 FP32 UB 内严格按源端 `src_rank` 升序累加（跳过已作为初值装入的 Home Rank 自身槽位），保证跨运行逐比特确定性（Bit-Exact）。全部 1 MiB 分块归约写回后，算子在返回前发出**第 2 道尾声读会合屏障（Token 2 Read-Rendezvous）**——唯有确认所有远端慢卡均已结束对本卡发布区的 `ReadNbi` 拉取，才允许算子退出，彻底封死下一步 `PublishRows` 提前覆写的竞态窗口。

```mermaid
sequenceDiagram
    participant REP as 副本卡 AIV
    participant OWN as 归属卡通道所有者 AIV
    participant ALL as 归属卡全体归约 AIV
    REP->>REP: MTE3 PublishRows 写入对称窗口尾部发布区
    REP-->>ALL: 第1道屏障 Token 1 确认全局源梯度发布就绪
    ALL->>ALL: 向 1 MiB 四槽落地环全量预填哨兵字 0x7FC0DEAD
    OWN->>REP: 按 peer 模 aivNum 单核独占通道发起 URMA ReadNbi 拉取 1 MiB 分块且不调 Drain
    REP-->>ALL: 乱序分段 DMA 载荷陆续落入落地环覆盖哨兵字
    ALL->>ALL: MTE2读 64-word 瓦片并循环校验 WholeReduceMax 严格小于 0x7FC0DEAD
    ALL->>ALL: 门控放行后按升序 src_rank 在 FP32 UB 确定性累加写出且全程零 DCCI
    ALL-->>REP: 第2道尾声屏障 Token 2 完成读会合并允许下一步复用发布区
```

#### 适用场景与边界条件

- **精确 `ccl_buffer_size` 尾部锚定红线**：`pangu_moon_ep_reduce_grad` 将发布区与 4 槽落地环锚定在对称通信窗口的**末尾地址**（`window_base + ccl_buffer_size - offset`）以避开前向 Dispatch 使用的头部区间。因此调用时传入的 `ccl_buffer_size` 必须**精确等于**通信管理器实际注册查询到的 `mgr.ccl_buffer_size`——若传入人为放大或取整后的虚高数值，尾部偏移会直接越出已映射的物理对称窗口导致远端 DMA 越界故障（`LL-PANGU-OP-006`）。
- **不可删减的哨兵与双屏障**：严禁用 `Drain` 替换 `0x7FC0DEAD` 哨兵检查，亦严禁省去第 2 道尾声读会合屏障；若上游梯度已发生数值爆炸出现位模式 $\ge \mathtt{0x7FC0DEAD}$ 的异常 `NaN`，哨兵门控会持续阻塞从而暴露上游梯度异常。

#### 在框架与算子库中的使用方式

在 MoE 反向传播结束后调用 `torch_npu.npu_pangu_moon_ep_reduce_grad`，传入 `pangu_moonep_plan` 生成的 `experts_to_copy` 规划表与精确的 `mgr.ccl_buffer_size`。在 AutoTango 中映射为 `KIR-PANGU-OP-008`、系统原子 `ATOM-PANGU-OP-09-MOONEP-URMA-ZERO-DCCI-POISON-GRAD-REDUCE`、教训 `LL-PANGU-OP-006` 及护栏 `guard_pangu_op_moonep_urma_single_owner_poison_fence`。

> **官方参考文档与源码**：[npu_pangu_moon_ep_reduce_grad 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mc2/pangu_moon_ep_reduce_grad/docs/npu_pangu_moon_ep_reduce_grad.md)

---

## 7. MLA 缓存前处理、混合线性注意力与词表并行原地损失

### 7.1 MLA 576 维 KV RMSNorm+RoPE+分页分形缓存单遍写入

#### 解决什么问题

在采用 576 维潜空间 KV 的 MLA 推理与在线服务（如 `vllm-ascend`、`openPangu` 服务引擎）中，每步新生成的潜向量在进入注意力核之前必须依次经历四步异构变换：切出前 `512` 维 `kv_nope` 做 RMSNorm、切出后 `64` 维 `k_pe` 施加旋转位置编码 RoPE、执行可选的 KV Cache 低比特量化、最后按 PagedAttention 页表索引散射（Scatter）写入物理缓存池。若分四个算子执行，不仅小批量 Decode 阶段的发射税超过实际计算时间，多出三趟 GM 往返，而且若仅写成普通行主序（BNSD），下游注意力核读出时仍需再做一次到昇腾 Cube 分形（`PA_NZ`）的格式重排。

#### 核心原理

`ai_infra_kv_rms_norm_rope_cache`（位于 `inference/ascendc/src/ops-transformer/posembedding/`）将上述完整前处理链条压入单颗 AIV 融合核内单遍完成：

1. **UB 内异构分路并行变换**：一次将每个 Token 的 `576` 维原始潜向量读入 UB，前 `512` 维在 FP32 精度下完成均方根归一化并乘缩放权重 $\gamma$，后 `64` 维同步支持 `half`（前后半切分）与 `interleave_half`（奇偶交错）两种主流 RoPE 旋转模式。
2. **内联多精度缓存量化**：在写回前直接于 UB 内支持不量化（BF16/FP16）、静态缩放或 `pertile128` 动态分块 INT8 量化，以及 Ascend 950 原生 **`hifloat8`** 缓存量化（通过 `ckv_cache_dtype = 280` 启用）。
3. **五种分页物理布局直写散射**：无需中间缓冲，直接按 `slot_mapping` 页表槽位原地散射写入 `Norm`、`PA_BNSD`、`PA_NZ`、`PA_BLK_BNSD` 或 `PA_BLK_NZ` 物理缓存。其中对 Cube 最亲和的五维分形缓存 `PA_NZ` 物理形状定义为：

   $$
   \operatorname{shape}(\text{PA\_NZ}) = \left[\text{block\_num},\; \frac{D}{F},\; \text{block\_size},\; 1,\; F\right]
   $$

   此处分形内宽 $F$ 在 16-bit（BF16/FP16）下取 `16`，在 8-bit（INT8 / `hifloat8`）下取 `32`。以 `block_size = 128`、$D = 576$ 为具体数值示例：BF16 模式下物理张量形状精确为 `[block_num, 36, 128, 1, 16]`（$36 \times 16 = 576$），`hifloat8`/INT8 模式下精确为 `[block_num, 18, 128, 1, 32]`（$18 \times 32 = 576$），写入后可直接被下游 MLA / Pangu Grouped SFA 算子按分形对齐流式消费。

```mermaid
flowchart LR
    RAW["MLA 576维潜向量输入 (单趟 MTE2 读入 UB)"] --> NOPE["前 512 维 kv_nope · FP32 RMSNorm"]
    RAW --> ROPE["后 64 维 k_pe · half 或 interleave_half RoPE 旋转"]
    NOPE --> QNT["UB 内联融合重拼与可选量化 (BF16 / INT8 pertile128 / A950 hifloat8 dtype=280)"]
    ROPE --> QNT
    QNT --> SCT["按 slot_mapping 单遍原地散射入 PA_NZ [block_num, 36或18, block_size, 1, 16或32] 等5种分页布局"]
```

#### 适用场景与边界条件

- **唯一槽位写入契约**：同一次调用传入的 `slot_mapping` 有效索引中**严禁包含重复的目标缓存槽位**，否则多颗 AIV 并发散射写同一物理页行会产生未定义覆盖竞态。
- **`hifloat8` 平台边界**：`ckv_cache_dtype = 280`（`hifloat8`）依赖 Ascend 950 硬件类型支持，Atlas A2/A3 应选用 BF16/FP16 或静态/`pertile128` INT8 模式。

#### 在框架与算子库中的使用方式

推理与服务引擎在 MLA 层入口调用 `torch_npu.npu_ai_infra_kv_rms_norm_rope_cache`，取代分立的 `split + rms_norm + rotary_embedding + quant + reshape_and_cache` 子图。在 AutoTango 中映射为系统原子 `ATOM-PANGU-OP-10-MLA-KV-RMSNORM-ROPE-CACHE-AND-DELTA-RECURRENCE`（与 `ATOM-PANGU-OP-01` 通过 `mla_576_latent_kv_layout` 规则绑定）。

> **官方参考文档与源码**：[npu_ai_infra_kv_rms_norm_rope_cache 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/inference/ascendc/src/ops-transformer/posembedding/ai_infra_kv_rms_norm_rope_cache/docs/npu_ai_infra_kv_rms_norm_rope_cache.md)

### 7.2 混合线性注意力分块 Gated-Delta 递推与原地词表并行交叉熵

#### 解决什么问题

在引入混合线性注意力（如 Gated DeltaNet 结合全注意力）及超大规模词表张量并行（TP）的盘古新一代架构中，一头一尾还潜伏着两处算力与显存堵点：
1. **逐时间步线性状态递推锁死 Cube**：Gated Delta Rule 每步需更新矩阵状态 $S_t \in \mathbb{R}^{128 \times 128}$（$d_k = d_v = 128$）。若在长序列 Prefill 中按单 Token 顺序递推 $L$ 步，不仅完全用不上 Cube 矩阵乘阵列，每步还要在 UB 与 GM 间反复搬运 `128 x 128` 状态。
2. **步尾大词表交叉熵的 `8 GiB+` 瞬态显存尖峰**：在 TP 词表并行训练末端，设批序列 Token 数 $N = 32,768$、单卡词表分片 $V_{\text{local}} = 64,000$（整体支持 $N \in [1, 32\text{K}], V_{\text{local}} \in [16, 200\text{K}]$），单份 FP32 `vocab_parallel_logits` 即占 `8.0 GiB`（$32768 \times 64000 \times 4\text{ B} = 8,388,608,000\text{ B}$）。若在跨 TP 卡 `AllReduce(MAX)` 之后另行分配一份同尺寸的 `exp_logits` 张量留给反向计算 Softmax 梯度，步尾峰值显存瞬间暴涨 `8.0 GiB`，并多跑 `16.0 GiB` 的 HBM 读写。

#### 核心原理

`openPangu-op` 分别通过「块内矩阵化 + 块间极简状态递推」与「单核确定性原地指数覆写」化解上述两处瓶颈：

1. **分块 Gated-Delta 矩阵化解耦（`ai_infra_chunk_gated_delta_rule_recurrence` 等四算子协同）**
   将长度为 $L$ 的输入序列切分为 `chunk_size` $C \in \{32, 64, 128, 256\}$ 的规整块：前端先用 `ai_infra_fused_causal_conv1d` 完成因果短卷积，再用 `ai_infra_lower_triangular_inverse` 求取块内下三角变换逆矩阵，使块内非递归部分全部转化为高吞吐 Cube 批量矩阵乘；最终交给 `ai_infra_chunk_gated_delta_rule_recurrence` 的串行依赖仅剩跨块边界的极简状态跳跃更新：

   $$
   S_{[t+1]} = \gamma_{[t]} S_{[t]} + \left(V^{\text{pseudo}}_{[t]}\right)^{\mathsf{T}} \overrightarrow{K}_{[t]}
   $$

   串行递推步数直接压缩了 $C$ 倍（**32x–256x**）；而在逐 Token 自回归 Decode 阶段，则无缝切换至轻量单步核 `ai_infra_recurrent_gated_delta_rule`。
2. **原地覆写的词表并行交叉熵核心步（`pangu_inplace_cross_entropy_sumexp_and_index_logit`）**
   紧接在跨 TP Rank 的 `AllReduce(MAX)` 获得每行全局最大对数概率 $m_i$ 之后，单次发射融合完成五项操作：
   - 读入本地词表分片行并减去 $m_i$ 平移防上溢；
   - 判定真实标签 `target_i` 是否落在本卡词表区间 $[V_{\text{start}}, V_{\text{end}})$ 内，若命中则提取平移后的 `target_logit`（否则置零待后续跨卡求和）；
   - 在 FP32 下求取逐元素指数 $e^{z_{i,v} - m_i}$；
   - 采用单核行内确定性顺序累加求取本卡分母部分和 `sum_exp`（消除多核浮点归约非确定性抖动）；
   - **将算出的 `exp_logits` 直接原地覆写回输入张量 `vocab_parallel_logits` 的同一物理地址**，供反向传播直接按 $\text{grad} \propto \text{exp\_logits} / \text{global\_sum\_exp} - \mathbb{I}[\text{target}]$ 就地消费，实现**零字节额外大词表缓冲分配**。

```mermaid
flowchart TD
    subgraph delta["混合线性注意力 · 分块 Gated-Delta 递推 (d_k=d_v=128, C in 32..256)"]
        CONV["ai_infra_fused_causal_conv1d (融合因果短卷积)"] --> INV["ai_infra_lower_triangular_inverse (块内下三角求逆与并行Cube投影)"]
        INV --> REC["ai_infra_chunk_gated_delta_rule_recurrence · 仅跨块边界更新 S_[t+1] = gamma*S_[t] + (V^pseudo)^T K (串行步数压缩32x至256x)"]
    end
    subgraph ce["训练步尾 · 词表并行原地交叉熵 (N<=32K, V_local<=200K)"]
        MAX["TP AllReduce(MAX) 产出全局行最大值 m_i"] --> INP["pangu_inplace_cross_entropy_sumexp_and_index_logit"]
        INP --> OUT1["单核确定性行求和输出 (sum_exp, target_logit)"]
        INP --> OUT2["FP32 exp_logits 原地覆写 vocab_parallel_logits (以 [32768, 64000] 计立省 8.0 GiB 瞬态显存)"]
    end
```

#### 适用场景与边界条件

- **变长块边界对齐**：在 Packed 变长序列上调用 `ai_infra_chunk_gated_delta_rule_recurrence` 时，传入的 `actual_seq_lengths` 序列切分点须符合算子的块对齐与状态清零契约，避免跨样本污染递推状态 $S_{[t]}$。
- **原地改写 `logits` 的下游消费者冲突红线**：`pangu_inplace_cross_entropy_sumexp_and_index_logit` 会**永久覆写**输入 `vocab_parallel_logits` 为指数化后的 `exp_logits`。若同一训练步下游还挂载了需要读取原始未指数化 `logits` 的分支（例如多令牌预测 MTP 蒸馏损失、辅助 KL 散度正则或在线熵统计），严禁在最后一个原始 `logits` 消费者读完之前提前执行该原地算子！

#### 在框架与算子库中的使用方式

混合线性层在 Prefill 调用 `npu_chunk_gated_delta_rule_recurrence`（配合 `npu_fused_causal_conv1d` 与 `npu_lower_triangular_inverse`）、在 Decode 调用 `npu_recurrent_gated_delta_rule`；预训练词表并行损失层调用 `npu_pangu_inplace_cross_entropy_sumexp_and_index_logit`。在 AutoTango 中统一收敛于系统原子 `ATOM-PANGU-OP-10-MLA-KV-RMSNORM-ROPE-CACHE-AND-DELTA-RECURRENCE`（设置 `kir.qkv_rmsnorm_rope = True`、`kv.conv_state = True` 与 `options.npu_vocab_ce = True`）。

> **官方参考文档与源码**：[npu_chunk_gated_delta_rule_recurrence 接口规范](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/inference/ascendc/src/ops-transformer/attention/ai_infra_chunk_gated_delta_rule_recurrence/docs/npu_chunk_gated_delta_rule_recurrence.md)

---

## 8. Tango-KIR 三后端投影、护栏映射与上游源码权威索引

在 `openPangu-op`（基线版本 `414a6ae1cf51`）仓库中，生产级高性能算子主力落地于 `training/ascendc/`、`inference/ascendc/` 与 `training/pypto/`（而 `training/triton/src/ops_transformer/attention/` 在该提交处仅作为早期快速算法原型脚手架，上游 `README.md` 标注为 `NA`，定型后全部下沉为精细编排 L1/L0A/UB/URMA 的 AscendC 与 PyPTO / PyPTO-Pro 算子）。

为了让这套经过百万上下文与千卡超节点实战检验的微架构优化规律能够被 AutoTango 的自动搜索、跨框架重写与代码生成闭环（详见 [4.1 全栈优化闭环与 Full-Stack IR](../04-rsi-architecture/01-overview-and-fullstack-ir.md) 与 [4.2 全栈知识库、Atom 与 7-Slot 护栏](../04-rsi-architecture/02-knowledge-base-and-guards.md)）直接检索和泛化迁移，AutoTango 将上述全部技术蒸馏为 **8 条算子层 Tango-KIR v2 规范优化原子（`KIR-PANGU-OP-001..008`）**、**10 条系统层全栈原子（`ATOM-PANGU-OP-01..10`）**、**6 条已验证防呆教训（`LL-PANGU-OP-001..006`）** 以及 **6 个可执行护栏函数（`guard_pangu_op_*`）**。其中每一条 `KIR-PANGU-OP-*` 原子均同时完备定义了向 **`tilelang`**、**`triton`** 与 **`ascend_npu_ir`（HIVM IR）** 三种后端的形式化代码生成投影。

```mermaid
flowchart LR
    SRC["openPangu-op @ 414a6ae1cf51 (AscendC arch22/arch35 + PyPTO/PyPTO-Pro 实仓内核)"] --> KIR["8 条算子层原子 · KIR-PANGU-OP-001..008 (签名谓词 + 瓶颈触发器 + 证伪边界 + Beta后验)"]
    KIR --> P1["TileLang 投影 (T.Kernel / T.gemm / L0A流式转置)"]
    KIR --> P2["Triton 投影 (快速原型与块级掩码/重计算表达)"]
    KIR --> P3["Ascend NPU IR 投影 (hivm.hir.mmad / copy_l0c_to_l1_relu / UBC_CTP)"]
    KIR --> ATOM["10 条系统层原子 · ATOM-PANGU-OP-01..10 (适配 MindSpeed / TorchTitan-NPU / vLLM-Ascend / SGLang)"]
    ATOM --> GRD["6 条经验教训 LL-PANGU-OP-001..006 与 6 个可执行护栏 guard_pangu_op_*"]
```

**表 8-1：`openPangu-op` 核心重写与 AutoTango 知识库资产全量映射总表**

| 算子层 Tango-KIR 编号 | 系统层 Atom 编号 | 关联教训与可执行护栏 | 核心微架构变换原语 | 适用代际 | 实测收益与后验胜率 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `KIR-PANGU-OP-001` | `ATOM-PANGU-OP-01` | `LL-PANGU-OP-001` · `guard_pangu_op_grouped_sfa_shared_topk_contract` | 4-Query 4-bit 掩码去重（15 细桶/3 格雷粗桶）入 NZ、`routeGm` 清缓存、阈值 6 跳缩放、`L0A` 转置 PV | A2 / A3 | A3 **2.04x–3.02x**（MAC **~70%**）；A2 `msprof` **2.68x**（胜率 `0.909`） |
| `KIR-PANGU-OP-002` | `ATOM-PANGU-OP-02` | `LL-PANGU-OP-002` · `guard_pangu_op_indexer_arch_adaptive_cube_offload` | 两阶段转置 `L0A` 分块对角 Cube GEMM + `asc_copy_l0c2l1` 片上内联 ReLU（464 KiB L1，CV 流量缩为 $1/H^I$） | A2 / A3 | A3 **2.1x–2.6x**（Cube MAC **96%+**，Vector 耗时压至 **37%**，胜率 `0.905`） |
| `KIR-PANGU-OP-003` | `ATOM-PANGU-OP-03` | `LL-PANGU-OP-002` · `guard_pangu_op_indexer_arch_adaptive_cube_offload` | 单调阈值 $\tau$ 门控过滤 + 192 KiB 静态 UB 满批 `Sort32` + 3 级 4 路 `MrgSort`（提前挂起）+ INT8 QLI | A2 / A3 / 950 | 950 单项 **1.3x–1.5x**；A3 联合 **2.1x–2.6x**（胜率 `0.900`） |
| `KIR-PANGU-OP-004` | `ATOM-PANGU-OP-04` | `LL-PANGU-OP-003` · `guard_pangu_op_mhc_3bf16_stack_and_sinkhorn_overlap` | 未缩放 `[3, Q, K]` 3-BF16 RNE 残差级联（$8TnD \to 2TnD$）+ Cube Gram `inv_rms` + 4-Token `[16, 20]` 拼接 Post | A2 / A3 / 950 | 恢复完整 24-bit FP32 投影精度，左矩阵流量减 **4x**（胜率 `0.909`） |
| `KIR-PANGU-OP-005` | `ATOM-PANGU-OP-05` | `LL-PANGU-OP-003` · `guard_pangu_op_mhc_3bf16_stack_and_sinkhorn_overlap` | 跨层 5 算子持久帧单遍融合（`RMSNorm0->Post->Mid->Pre->RMSNorm1`）+ 侧流 Sinkhorn 与 Cube 重叠 | A2 / A3 / 950 | A3 **3.53x/3.51x**（`90..642 us`）；950 **3.34x/2.63x**（`43..273 us`，步时占比 **7%->2%**，胜率 `0.917`） |
| `KIR-PANGU-OP-006` | `ATOM-PANGU-OP-06` | `LL-PANGU-OP-004` · `guard_pangu_op_a950_dual_axis_mx_quant_contract` | 单遍双轴 `32x32` 行列 `UE8M0` Block MX 量化 + 变长分组 `group_index` SwiGLU 反向双轴量化融合 | 仅 950 | 消除二次转置重排量化核与跨专家缩放污染（胜率 `0.895`） |
| `KIR-PANGU-OP-007` | `ATOM-PANGU-OP-07` / `ATOM-PANGU-OP-08` | `LL-PANGU-OP-005` · `guard_pangu_op_pypto_engram_and_recompute_qat_alignment` | PyPTO 单核 `K_READY/ACK` 乒乓 Engram（吸收 RMSNorm + `CacheMode=0` 裁剪）+ 零缓存无分支 LSQ+ QAT | A2 / A3 / 950 | 零中间多头投影与零前向 STE 布尔掩码 HBM 落盘（胜率 `0.895`） |
| `KIR-PANGU-OP-008` | `ATOM-PANGU-OP-09` | `LL-PANGU-OP-006` · `guard_pangu_op_moonep_urma_single_owner_poison_fence` | 确定性 $2E$ `vtopk` 规划 + `peer % aivNum` 单核独占直推 + 零 `DCCI` `0x7FC0DEAD` 哨兵 1 MiB 拉取梯度归约 | A3 / 950 | 168–224 MiB 窗口实测 **86–92 GB/s**，省去 $R\times$ 接收窗口显存（胜率 `0.905`） |
| `KIR-PANGU-OP-001` & `006`（组合） | `ATOM-PANGU-OP-10` | `LL-PANGU-OP-001` · `guard_pangu_op_grouped_sfa_shared_topk_contract` | 576 维 MLA `512+64` RMSNorm+RoPE+`PA_NZ` 散射 + 分块 Gated-Delta 状态递推 + 原地覆写 TP 词表交叉熵 | A2 / A3 / 950 | 零拷贝衔接 MLA 分形缓存、递推步压缩 **32x–256x**、省去 `8 GiB+` 词表瞬态缓冲 |

**上游权威文档与源码索引（`openPangu-op` @ `414a6ae1cf51eb1991ff77535027af52f2b78db9`）**

- **仓库主页与总览清单**：[openPangu-op AtomGit 仓库](https://atomgit.com/openpangu/openPangu-op) · [README.md 算子全景矩阵](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/README.md)
- **三大官方性能优化实践技术报告**：
  - [openPangu 昇腾算子性能优化实践之 Pangu Grouped SFA](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/docs/Pangu%20Grouped%20SFA/openPangu%20%E6%98%87%E8%85%BE%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E8%B7%B5%E4%B9%8B%20Pangu%20Grouped%20SFA.md)
  - [openPangu 昇腾算子性能优化实践之 Pangu Indexer](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/docs/Pangu%20Indexer/openPangu%20%E6%98%87%E8%85%BE%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E8%B7%B5%E4%B9%8B%20Pangu%20Indexer.md)
  - [openPangu 昇腾算子性能优化实践之 Pangu mHC](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/docs/Pangu%20mHC/openPangu%20%E6%98%87%E8%85%BE%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E8%B7%B5%E4%B9%8B%20Pangu%20mHC.md)
- **核心算子接口规范文档**：
  - 稀疏注意力与选块器：[npu_pangu_sparse_flash_attention_pioneer.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/attention/pangu_sparse_flash_attention_pioneer/docs/npu_pangu_sparse_flash_attention_pioneer.md) · [npu_pangu_lightning_indexer.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/attention/pangu_lightning_indexer/docs/npu_pangu_lightning_indexer.md) · [npu_ai_infra_quant_lightning_indexer.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/inference/ascendc/src/ops-transformer/attention/ai_infra_quant_lightning_indexer/docs/npu_ai_infra_quant_lightning_indexer.md)
  - 多流超连接 mHC：[npu_pangu_mega_mhc.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mhc/pangu_mega_mhc/docs/npu_pangu_mega_mhc.md) · [pangu_mhc_pre README.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mhc/pangu_mhc_pre/README.md) · [npu_pangu_mhc_pre_backward.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mhc/pangu_mhc_pre_backward/docs/npu_pangu_mhc_pre_backward.md)
  - Ascend 950 双轴微缩放量化与 PyPTO 算子：[npu_pangu_dynamic_block_mx_quant.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-nn/quant/pangu_dynamic_block_mx_quant/docs/npu_pangu_dynamic_block_mx_quant.md) · [npu_pangu_swiglu_backward_group_quant_with_dual_axis.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-nn/activation/pangu_swiglu_backward_group_quant_with_dual_axis/docs/npu_pangu_swiglu_backward_group_quant_with_dual_axis.md) · [ai_infra_engram_proj_gate_ops.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/pypto/src/ops-transformer/memory/ai_infra_pypto_engram_proj_gate/docs/ai_infra_engram_proj_gate_ops.md) · [qat_ops.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/pypto/src/ops-nn/quant/ai_infra_pypto_qat/docs/qat_ops.md)
  - MoonEP 单边 MC2 与 MLA / 混合递推：[npu_pangu_moonep_plan.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mc2/pangu_moonep_plan/docs/npu_pangu_moonep_plan.md) · [npu_pangu_moon_ep_prefetch_weight.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mc2/pangu_moon_ep_prefetch_weight/docs/npu_pangu_moon_ep_prefetch_weight.md) · [npu_pangu_moon_ep_reduce_grad.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/training/ascendc/src/ops-transformer/mc2/pangu_moon_ep_reduce_grad/docs/npu_pangu_moon_ep_reduce_grad.md) · [npu_ai_infra_kv_rms_norm_rope_cache.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/inference/ascendc/src/ops-transformer/posembedding/ai_infra_kv_rms_norm_rope_cache/docs/npu_ai_infra_kv_rms_norm_rope_cache.md) · [npu_chunk_gated_delta_rule_recurrence.md](https://atomgit.com/openpangu/openPangu-op/blob/414a6ae1cf51eb1991ff77535027af52f2b78db9/inference/ascendc/src/ops-transformer/attention/ai_infra_chunk_gated_delta_rule_recurrence/docs/npu_chunk_gated_delta_rule_recurrence.md)
