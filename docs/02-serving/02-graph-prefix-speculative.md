# 2.2 图回放、前缀复用与投机解码

[上一章](01-prefill-decode-and-kv-cache.md)用页表表示请求的历史。本章再引入三个容易混淆的长度。图桶决定本轮能执行多少行，前缀命中决定还有多少行要算，投机验证决定算过的行中有多少能保留。把三者都写进同一个 `seq_len`，往往会在取消、换槽或跨页时出错。

## 图捕获先解决主机发射

910B2 的 32 元素加法微基准中，每次主机发射中位为 20 μs。若一步有 360 至 480 次同样成本的调用，排队约需 7.2 至 9.6 ms。设备执行与下发可以重叠，节省量取决于设备队列有多长时间为空。若主机持续领先，图回放未必缩短步时。

ACLGraph 把一段已录制的设备工作反复下发。对依赖固定地址的路径，捕获时记录的是缓冲区指针。回放前应更新原缓冲区内容。把 Python 变量重新绑定到新张量，图可能仍读旧指针。权重重新分片、KV 池重建或工作区换址后也要检查捕获是否仍有效。

```mermaid
flowchart TB
    A["检查形状与地址"] --> B["全图可重放"]
    A --> C["注意力元数据动态变化"]
    A --> D["无匹配图桶"]
    B --> E["整图回放"]
    C --> F["投影子图"]
    F --> G["动态注意力"]
    G --> H["输出与前馈子图"]
    D --> I["执行 eager 路径"]
```

整图适合形状和算子选择稳定的解码。混合 Prefill 和 Decode 时，分页注意力可能按实际长度选择 tiling 或工作区。若该选择无法在已有图内更新，可把注意力留在图外，前后稠密区间继续回放。以 36 层、每层一个切点计算，最多可形成 37 个连续的静态区域，外加 36 次动态调用。分段还会增加边界同步，实际收益要看回放、元数据和等待三项之和。

### 桶大小由布局决定

取候选桶 $\mathcal B=\{1,2,4,8,16,24,32,48,64\}$。若已压紧槽位，$b$ 个活跃请求选择 $b'=\min\{x\in\mathcal B:x\ge b\}$。17 条请求进 24 桶，填充占 $7/24=29.17\%$。若保留原槽位，只有 2 个请求但位于槽 0 和 31，仍要覆盖 32 行，或者先重排所有关联状态。

填充行必须有合法的 token、位置、长度、页表和写入规则。有些内核拒绝零长度，有些内核在屏蔽输出之前已经写 KV。不能让多个填充行无条件写同一页，更不能把 0 号页默认为空闲页。下面展示压紧后的回放接口。后端由调用者提供，负责为每个填充行设置隔离写槽、更新设备缓冲并同步事件。

```python
import bisect
import gc

CAPTURE_BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64)

class AscendPiecewiseGraphRunner:
    def __init__(self, backend, max_seqs, max_blocks):
        self.backend = backend
        self.buckets = [b for b in CAPTURE_BUCKETS if b <= max_seqs]
        self.max_blocks = max_blocks
        self.buffers = backend.allocate_static(max_seqs, max_blocks)
        self.graphs = {}

    def warmup_and_capture(self):
        enabled = gc.isenabled()
        try:
            gc.disable()
            for b in reversed(self.buckets):
                view = self.backend.initialize_capture_inputs(self.buffers, b)
                self.backend.warmup(view)
                self.graphs[b] = self.backend.capture(view)
        finally:
            if enabled:
                gc.enable()

    def prepare_and_replay(self, requests):
        n = len(requests)
        if not n:
            return []
        j = bisect.bisect_left(self.buckets, n)
        if j == len(self.buckets) or any(len(r.pages) > self.max_blocks for r in requests):
            return self.backend.eager(requests)
        b = self.buckets[j]
        if b not in self.graphs or not self.backend.compatible(requests, b):
            return self.backend.eager(requests)
        self.backend.wait_until_reusable(self.buffers)
        self.backend.stage_rows(self.buffers, requests, b)
        ready = self.backend.copy_metadata(self.buffers, b)
        self.backend.wait_on_replay_stream(ready)
        self.graphs[b].replay()
        return self.backend.retain_outputs_and_record_done(self.buffers, n)
```

`stage_rows` 要覆盖本轮所有有效字段和旧尾行，包括 token ID、位置、长度、物理页及写槽。`retain_outputs_and_record_done` 必须确保下游在缓冲复用前读完，或把结果复制到独立张量。停用 Python 循环回收只能减少捕获期间的干扰，地址稳定靠持久引用和内存池保证。图桶增加时同时记录常驻内存、流资源、首次捕获时间和各桶命中次数。

### CPU 可以提前做哪些工作

```mermaid
sequenceDiagram
    participant H as 主机调度
    participant M as 元数据流
    participant D as 设备回放
    H->>D: 提交本轮
    par 设备执行
        D->>D: 计算并采样
    and 主机准备
        H->>M: 暂存下一轮页表
    end
    D-->>H: 返回完成和取消状态
    H->>M: 修正有效行和位置
    M-->>D: 元数据就绪
    D->>D: 消费上轮输出
```

可提前计算候选槽位、预留页和处理新到达。上轮采样值、EOS 和投机接受数还未知时，先用请求 ID 与槽位代次标记暂存记录。设备可以直接把采样结果传给下一步输入，但提交前必须排除已经结束或换代的槽。对两个元数据缓冲交替写入时，分别维护“可读”和“可覆盖”事件。若观察到每隔一轮才错，优先检查双缓冲的代次和等待方向。

## 前缀树复用的是已计算的状态

只有模型版本、适配器、位置语义、前缀 token、额外输入和缓存隔离域都兼容，才能复用一段 KV。同一段文字经不同模板或分词器生成的 ID 可能不同。哈希用来定位候选，命中后仍需核对键和内容。

```mermaid
flowchart TB
    A["根节点"] --> B["前 8 页"]
    B --> C["分支一 4 页"]
    B --> D["分支二 4 页"]
    C --> E["叶一 4 页"]
    C --> F["叶二 4 页"]
    E --> G["请求私有后缀"]
```

在按页共享的 RadixCache 中，压缩边可以存放连续多页，分裂点向下对齐到页边界。若匹配 2050 个 token、每页 128 个，只复用 2048 个。后两项随私有后缀重算。若整篇提示都命中而缓存没存末位置 logits，仍需重算末位置或保留等价打分状态。

匹配和获取引用必须在同一个受保护的操作中完成。正在计算的块在写入完成事件前不可见。请求分块执行期间保留整条命中路径的引用，取消时等最后一个设备读者结束再释放。驱逐从无活跃引用的叶子开始，父节点仍有子节点时不能直接回收。共享尾页需要续写时先复制。混合模型还要恢复对应前缀的卷积历史。

### 只算未命中的后缀

提示长 2304，已命中 2048 个位置时，扩展注意力处理 256 行新 Q。第 $j$ 行新查询从 0 编号，允许读取前 $2048+j+1$ 个位置。若误用左上对齐的 $256\times2304$ 因果掩码，第一行只能看一个键。核对页表、查询起点和掩码对齐，比单独核对命中长度更重要。

有界最长前缀调度只在等待队列前 $w$ 项比较命中长度，配合等待时间上限。对独立请求，可在入队时建立首块键。计算键本身要读 $P$ 个 token，固定页长后哈希表查询平均为常数时间。首块未命中就不再扫描整条路径。窗口内全部未命中时直接按到达次序处理，同时保留新前缀的插入机会。

### S06 的理论工作量与真机差异

每组 1024 条请求，输入 2304、输出 16、并发 32。无缓存时共处理 2359296 个提示位置。理想列假设每个公共块只算一次，无驱逐、同批重复计算或末位置补算。真实列来自 `SERVING_A_REPORT.md` 的 stable2 记录。

| 输入结构 | 理想新算位置 | 实测命中位置 | 实测未命中位置 | 首对完整匹配请求 |
|---|---:|---:|---:|---:|
| shared | 264192 | 2031616 | 327680 | 860 / 1024 |
| tree | 297984 | 2015232 | 344064 | 980 / 1024 |
| independent | 2359296 | 0 | 2359296 | 1024 / 1024 |

shared 有 16 个公共页，0.6B 每页 14 MiB，公共区占 224 MiB。理想计算量为 $2048+1024\times256$。若第一批 32 条同时冷启动，额外 $31\times2048=63488$ 行，恰好等于表中的差值。tree 的根有 8 页，4 个分支各 4 页，64 个叶子各 4 页，共 280 页，占 3920 MiB，理想计算量为 $280\times128+1024\times256$。

两条复用流的输出吞吐比为 2.4442× 和 2.3674×，独立流为 0.9948×。性能比通过下限，生成差异仍需定位。先固定相同历史比较首个分歧位置的 logits，再逐项关闭页复用、换槽和分块。自由生成一旦分叉，后续输入已经不同，拿后续 logits 直接比较无法定位首因。

## 投机解码一次提交几个 token

[投机采样算法](https://arxiv.org/abs/2211.17192)让草稿器按顺序提出 $\gamma$ 个候选。目标模型并行验证，接受到首次不符为止。首次拒绝时提交一个修正 token，全部接受时再产生一个额外 token。先忽略 EOS、输出预算和停止串。令 $A$ 为连续接受的草稿数，$N=A+1$ 为本轮提交数。若在此前全部接受的条件下，每一步继续接受的概率都为 $\alpha$，则

$$
\Pr(N=k)=\alpha^{k-1}(1-\alpha),\quad 1\le k\le\gamma,\qquad
\Pr(N=\gamma+1)=\alpha^\gamma.
$$

由尾概率求和，

$$
\mathbb E[N]=\sum_{j=0}^{\gamma}\Pr(A\ge j)
=\sum_{j=0}^{\gamma}\alpha^j
=\frac{1-\alpha^{\gamma+1}}{1-\alpha},\qquad
\mathbb E[A]=\mathbb E[N]-1.
$$

$\alpha=1$ 时直接取 $\gamma+1$，$\alpha=0$ 时只提交修正项。若接受率随位置变化，用 $\prod_{i=1}^j\alpha_i$ 替换 $\alpha^j$。表中给的是提交数，末列仅在 $\alpha<1$ 时成立。

| 条件接受率 | 2 个草稿 | 3 个 | 4 个 | 5 个 | 6 个 | 无限长极限 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 1.750 | 1.875 | 1.938 | 1.969 | 1.984 | 2.000 |
| 0.70 | 2.190 | 2.533 | 2.773 | 2.941 | 3.059 | 3.333 |
| 0.80 | 2.440 | 2.952 | 3.362 | 3.689 | 3.951 | 5.000 |
| 0.90 | 2.710 | 3.439 | 4.095 | 4.686 | 5.217 | 10.000 |

### 随机采样如何保持目标分布

贪婪解码逐位置比较目标 argmax，首次不等就提交目标选择。随机采样令 $p$ 为目标分布，$q$ 为实际草稿分布，二者均已应用相应的温度和截断。对 $x\sim q$ 以 $\min(1,p(x)/q(x))$ 接受，拒绝时从

$$
r(y)=\frac{[p(y)-q(y)]_+}{\sum_z[p(z)-q(z)]_+}
$$

采样。接受贡献为 $\min(p(y),q(y))$，拒绝概率等于分母，剩余贡献为 $[p(y)-q(y)]_+$，两者相加正好为 $p(y)$。分母为零时两分布相同，不进入拒绝分支。全部接受后额外一项从目标条件分布抽取。分布保持并不保证在同一个随机种子下逐 token 相同，若验收需要逐项一致，还要对齐随机流和抽样规则。

| 草稿来源 | 成本主要来自 | 适合先测的输入 |
|---|---|---|
| 后缀或 N-gram 查找 | 索引维护和候选拷贝，无额外模型权重 | 代码重复、提示复制 |
| EAGLE 类特征草稿 | 附加权重、特征传递和候选树 | 有配套训练头的模型 |
| MTP | 预测头、额外激活和验证布局 | 检查点包含兼容预测头的模型 |

### 并发拐点需要计时

令普通单步耗时 $t_0(B)$，验证相对成本 $\kappa=t_v/t_0$，草稿和回滚在关键路径上的额外比例为 $\rho$。在相同活跃数下估算稳态吞吐倍率

$$
R(B,\gamma)\simeq\frac{\mathbb E[N]}{\kappa(B,\gamma)+\rho(B,\gamma)}.
$$

取 $\gamma=4,\alpha=0.75$，期望提交 3.0508。假设低并发下两项成本比为 1.04 和 0.05，估计 2.80×。若高并发下变为 3.9 和 0.25，仍用相同接受率只剩 0.735×。换成 $\alpha=0.70$ 则为 0.668×。这些是敏感性算例，不是 S13 实测倍率。

验证包含一个尚未写入的锚点和四个候选，矩阵行数为 $5B$。以 8B GateUp 的 $K=4096,N=24576$、标称拐点 200 代入[上一章](01-prefill-decode-and-kv-cache.md)的公式，约需 213 行，即 $B=43$ 左右进入算力侧。这个交点只描述一层投影。真正的收益边界是 $\kappa+\rho=\mathbb E[N]$。按并发、历史长度、图桶和草稿长度分组，在实测倍率接近 1 时保留一段切换迟滞，避免每步开关。

## 验证失败后怎样恢复

```mermaid
flowchart TB
    A["保存已提交长度与状态"] --> B["试写锚点和候选"]
    B --> C["确定连续接受数"]
    C --> D["按 EOS 和剩余预算截断"]
    D --> E["恢复页表与卷积状态"]
    E --> F["发布有效输出"]
    F --> G["继续或释放请求"]
```

设 `base_len` 是已有 KV 行数，位置 `base_len` 的锚点已输出但尚未写入。验证输入为锚点和 $\gamma$ 个草稿。若提交 $m$ 个新输出，通常只保留锚点和前 $m-1$ 个草稿的 KV，最后提交的输出作为下一轮锚点。其零基位置为 `base_len + m`。这和“已产生的 token 数减一”使用不同的起点。

```python
def commit_speculative_verification(base_len, gamma, proposed, remaining,
                                    page_size, eos_ids):
    # proposed 包含通过的草稿和修正项或额外项，返回提交计划。
    if min(base_len, gamma, remaining) < 0 or page_size <= 0:
        raise ValueError("invalid lengths")
    if not 1 <= len(proposed) <= gamma + 1:
        raise ValueError("invalid verification result")
    output = []
    for token in proposed[:remaining]:
        output.append(token)
        if token in eos_ids:
            break
    kept = base_len + len(output)
    pages = lambda n: (n + page_size - 1) // page_size
    stop = len(output) == remaining or (bool(output) and output[-1] in eos_ids)
    return dict(output=output, kv_len=kept,
                drop_range=(pages(kept), pages(base_len + gamma + 1)),
                next_anchor=None if stop else (output[-1], kept))
```

例如已有 126 行、页长 128、草稿 4 个，试写后为 131 行。只接受 1 个再加修正项，保留 128 行，释放逻辑页区间 $[1,2)$，下一锚点位置为 128。草稿全拒时仍保留锚点一行。剩余预算为零时应在验证前直接结束，函数也能返回空提交。

实际提交要在同一请求代次下修正设备长度、主机镜像、写槽和位置。等验证流结束后，对不再使用的页减少引用，不能释放其他请求共享的页或独立预留页。短卷积需从快照恢复并重放保留输入，单改长度无法撤销原地修改。停止串可能跨多个 token，要在流式输出前保留仍可能匹配的尾部。

### 用 S13 检查自适应策略

仓内 `serving_s07_s08_s10_s11_s13/results/audit.json` 的六档本地回放按 A–B–B–A 汇总，A、B 两列各取同一方案两次速率的几何均值。下面的吞吐除最后一行外均为输出 tok/s，最后一行为达标 req/s。

| 负载 | 权重 | A | B | 倍率 |
|---|---:|---:|---:|---:|
| 单流长提示 | 1/4 | 37.481 | 40.102 | 1.0699 |
| 单流长输出 | 1/4 | 36.718 | 73.869 | 2.0118 |
| 饱和 Prefill | 1/12 | 314.176 | 314.335 | 1.0005 |
| 饱和混合 | 1/12 | 1611.865 | 1608.562 | 0.9980 |
| 饱和 Decode | 1/12 | 2010.430 | 2018.960 | 1.0042 |
| SLO | 1/4 | 0.03678 | 0.06009 | 1.6340 |

本地加权几何倍率为 1.3698×。单流长输出记录的接受比例约 0.584，其余档没有对应的接受样本。这个汇总比例不能替代逐位置条件概率。SLO 分母很小，应同时读绝对值。回放通过本地检查，仍需单独验证 HTTP、SSE 的顺序、断连释放、停止条件和计时边界。启动时预热高频桶，同时记录冷启动耗时，避免把编译成本混入某一个请求。

[下一章](03-frameworks-vllm-sglang-moe.md)沿 vLLM-Ascend 和 SGLang-NPU 的执行路径，讨论双卡归约、专家交换和混合状态缓存。
