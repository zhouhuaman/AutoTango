# 2.3 图捕获、静态编译与异步重叠

[上一章](01-prefill-decode-and-kv-cache.md)用页表表示请求的历史。本章再引入三个容易混淆的长度。图桶决定本轮能执行多少行，前缀命中决定还有多少行要算，投机验证决定算过的行中有多少能保留。把三者都写进同一个 `seq_len`，往往会在取消、换槽或跨页时出错。

## 技术点全景关系与组合决策

先数空等时间、可跳过的提示行和每拍真正提交的输出。三者分别决定图、前缀和草稿的上限。下图的并发档是压测分组，实际拐点随模型和候选深度移动。图中的互斥包括吞吐目标冲突。若饱和时仍能提高净提交量，就保留投机。

```mermaid
flowchart TB
    A["请求与前缀匹配"] --> B["分块补算"] --> C["静态桶与 ACLGraph"] --> D["融合算子执行"] --> E["投机验证"] --> F["提交或回滚"]
    A -.->|"依赖 requires"| X00["版本和页边界一致"]
    A -.->|"协同 synergy"| X01["RadixCache 与分块"]
    A -.->|"互斥 excludes"| X02["零命中时反复扫描"]
    C -.->|"依赖 requires"| X10["固定地址且无同步 D2H"]
    C -.->|"协同 synergy"| X11["预热与元数据更新"]
    C -.->|"互斥 excludes"| X12["All-to-All 动态分片回 CPU"]
    E -.->|"依赖 requires"| X20["可回滚 KV 和状态"]
    E -.->|"协同 synergy"| X21["低并发 c≤4 配合验证图桶"]
    E -.->|"互斥 excludes"| X22["c≥32 饱和时挤占有效行"]
```

| 观察对象 | 依赖 requires | 协同 synergy | 互斥 excludes 或回退条件 |
|---|---|---|---|
| 请求与前缀匹配 | 版本和页边界一致 | RadixCache 与分块 | 零命中时反复扫描 |
| 静态桶与 ACLGraph | 固定地址且无同步 D2H | 预热与元数据更新 | All-to-All 动态分片回 CPU |
| 投机验证 | 可回滚 KV 和状态 | 低并发 c≤4 配合验证图桶 | c≥32 饱和时挤占有效行 |

| 业务瓶颈或场景 | 优先组合 | 验收与退出条件 |
|---|---|---|
| 小批步间空洞 | Host 计时、预热、整图、异步调度逐项叠加 | 按实际桶统计空洞和回退率 |
| 重复长提示 | 前缀树、锁引用、分块续算 | 独立流量走旁路，S06 核对输出 |
| 单流长回复 | 短草稿、验证图、按接受数截断 | 每秒提交量低于无投机就缩短或关闭 |
| 换批改答案 | 固定物理槽、核对规约和量化层 | 先比首差，再单测绑核和加载时间 |

## 图捕获与编译

### Host 调度瓶颈

#### 解决什么问题

910B2 的 32 元素加法微基准中，每次主机发射中位为 20 μs。若一步有 360 至 480 次同样成本的调用，排队约需 7.2 至 9.6 ms。设备执行与下发可以重叠，节省量取决于设备队列有多长时间为空。若主机持续领先，图回放未必缩短步时。

#### 原理与机制

按连续两个设备核之间的空闲区间核对主机事件。只有队列已空且下一次发射还没到达的部分，才能归因于主机供给不足。将这段时间除以稳态步时，得到消除发射空洞的收益上限占比。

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

#### 适用场景与边界

发射能与设备执行交叠。把所有 API 耗时求和只能估预算，真正可省的是关键路径上的空洞。

#### 框架中的使用方式

用 vLLM `--enforce-eager` 记录同一请求各步首尾核时间，剔除首轮编译，再与下节的整图对照。

> **官方参考文档**：[ACLGraph参数更新](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/ACL_Graph.md) · [图模式](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md)

### ACLGraph 静态分桶

#### 解决什么问题

逐算子提交跨越数百次主机调用，捕获后换址又会使旧图读错数据。

#### 原理与机制

```mermaid
flowchart LR
    subgraph C["捕获一次"]
        B["24 行静态缓冲"] --> G["记录算子与指针"]
    end
    subgraph R["每轮均匀解码"]
        Q["17 行已压紧"] --> M{"桶和地址有效？"}
        M -->|是| W["原址写入并掩码"]
        W --> A["重放 24 行图"]
        M -->|否| E["回退或重捕获"]
    end
    G --> M
    A --> O["剔除 7 行填充"]
```

ACLGraph 把一段已录制的设备工作反复下发。对依赖固定地址的路径，捕获时记录的是缓冲区指针。回放前应更新原缓冲区内容。把 Python 变量重新绑定到新张量，图可能仍读旧指针。权重重新分片、KV 池重建或工作区换址后也要检查捕获是否仍有效。

| vLLM 模式 | 捕获边界和使用条件 | 应记录的退路 |
|---|---|---|
| `NONE` | 关闭图，用 `--enforce-eager` 建立独立对照 | 逐算子下发与 Host 空洞 |
| `FULL_DECODE_ONLY` | 只对可覆盖的均匀 Decode 做整图 | Extend、混批和桶外形状另计 |
| `FULL` | 可支持的预填充与解码都争取整图 | 核对动态参数更新和工作区上限 |
| `PIECEWISE` | 把动态调用留在静态片段之间 | 统计片段数、边界等待和流资源 |
| `FULL_AND_PIECEWISE` | 混批分段，合格的均匀 Decode 可整图 | 分开报两类命中率 |

#### 适用场景与边界

整图适合形状和算子选择稳定的解码。混合 Prefill 和 Decode 时，分页注意力可能按实际长度选择 tiling 或工作区。若该选择无法在已有图内更新，可把注意力留在图外，前后稠密区间继续回放。以 36 层、每层一个切点计算，最多可形成 37 个连续的静态区域，外加 36 次动态调用。分段还会增加边界同步，实际收益要看回放、元数据和等待三项之和。

#### 框架中的使用方式

vLLM 的 `FULL_DECODE_ONLY` 先覆盖均匀解码，确认桶内没有同步 D2H 再放量。

```bash
vllm serve Qwen/Qwen3-8B --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64]}'
```

> **官方参考文档**：[ACLGraph参数更新](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/ACL_Graph.md) · [图模式](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md)

### 分桶填充与地址复用

#### 解决什么问题

仅按活跃数选桶，可能漏掉仍在第 31 号槽的请求。

#### 原理与机制

取候选桶 $\mathcal B=\{1,2,4,8,16,24,32,48,64\}$。若已压紧槽位，$b$ 个活跃请求选择 $b'=\min\{x\in\mathcal B:x\ge b\}$。17 条请求进 24 桶，填充占 $7/24=29.17\%$。若保留原槽位，只有 2 个请求但位于槽 0 和 31，仍要覆盖 32 行，或者先重排所有关联状态。

填充行必须有合法的 token、位置、长度、页表和写入规则。有些内核拒绝零长度，有些内核在屏蔽输出之前已经写 KV。不能让多个填充行无条件写同一页，更不能把 0 号页默认为空闲页。下面展示压紧后的回放接口。后端由调用者提供，负责为每个填充行设置隔离写槽、更新设备缓冲并同步事件。

```mermaid
flowchart LR
    A["17 行压紧"] --> B["选择 24 桶"]
    B --> C["隔离 7 个填充槽"]
    C --> D["按事件更新静态输入"]
    D --> E["只保留 17 行结果"]
```

#### 适用场景与边界

`stage_rows` 要覆盖本轮所有有效字段和旧尾行，包括 token ID、位置、长度、物理页及写槽。`retain_outputs_and_record_done` 必须确保下游在缓冲复用前读完，或把结果复制到独立张量。停用 Python 循环回收只能减少捕获期间的干扰，地址稳定靠持久引用和内存池保证。图桶增加时同时记录常驻内存、流资源、首次捕获时间和各桶命中次数。

#### 框架中的使用方式

在 vLLM 的 `cudagraph_capture_sizes` 中加入 24、48 后，用下面的压紧布局检查回放。保留原槽的路径另按最大有效槽号选桶。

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

> **官方参考文档**：[捕获约束](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/ACL_Graph.md) · [分阶段图桶](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/server_arguments.mdx)

### Breakable 分段图

#### 解决什么问题

注意力依赖主机长度时，整段捕获会遇到同步点。

#### 原理与机制

执行到无法录制的调用时结束当前片段，由运行时执行动态部分，再从下一个静态区间继续录制。断点两侧张量的形状和地址契约都要满足。

```mermaid
flowchart TB
    I["模型前向"] --> C["编译路径捕获 FX"]
    C --> X["npugraph_ex 恢复原地操作并融合"]
    X --> G["ACLGraph 录制整图或各片段"]
    I --> B["Breakable 运行时设置断点"]
    B --> S["录制静态段，动态调用留在段间"]
    G --> R["更新输入后回放"]
    S --> R
```

#### 适用场景与边界

本地 `main` 指南把模型编译路径标为弃用，部分模型已默认 Breakable，其他模型使用该开关仍属实验。Breakable 和 NONE 会关掉 npugraph_ex。SGLang 有单独的 NPU 分段实现，每段用 `torch.npu.NPUGraph`，消费主机输入的注意力在段间执行。通用 Breakable CUDA 指南的 `--debug-cuda-graph` 不支持 NPU。按安装版后端注册和启动日志确认能力，避免把 CUDA 调试开关当作昇腾开关。

#### 框架中的使用方式

在适用版本把以下命令作为独立对照。

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=1 vllm serve Qwen/Qwen3-8B \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}'
```

> **官方参考文档**：[FX优化](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/npugraph_ex.md) · [Breakable_ACLGraph](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md) · [通用断图调试](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/breakable_cuda_graph.mdx) · [NPU分段源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py)

### npugraph_ex 编译

#### 解决什么问题

按层复制中间结果会消耗数十 MiB 读写，回放本身不会消除复制。

#### 原理与机制

```mermaid
flowchart TB
    subgraph FX["编译期检查别名和读者"]
        F["FX 图生成新张量"] --> C["复制回原缓冲"]
        C --> D{"旧值仍需读取？"}
        D -->|否且允许原地写| I["直接更新原缓冲"]
        D -->|是| K["保留所需复制"]
    end
    subgraph RT["运行期"]
        I & K --> P["执行优化后的函数"]
        P --> G["ACLGraph 捕获与重放"]
    end
```

在支持编译的版本中，TorchAir 的 `npugraph_ex` 处理 FX 图。它可以把函数化产生的“新张量再复制回去”恢复为合法的原地更新，按规则融合算子。`force_eager=True` 在这里表示该阶段只优化可调用对象，运行时捕获仍由 ACLGraph 负责。假设 36 层每层少一次 64 行、4096 维的 BF16 整张量复制，一步少读写 36 MiB。要用算子轨迹确认复制确实消失，检查原张量是否仍有读者。

#### 适用场景与边界

仅在仍支持模型编译的版本测试，避开 Breakable 与 NONE，检查图优化日志及回放命中。

#### 框架中的使用方式

```bash
# 仍支持模型编译的路径
vllm serve Qwen/Qwen3-8B --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true}}'
```

> **官方参考文档**：[FX优化](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/npugraph_ex.md)

## 异步调度与算子预热

### ModelRunner 异步更新

#### 解决什么问题

上一步还在采样，下一步已经需要新的槽位和页表。复用旧长度会把 KV 写错行。

#### 原理与机制

第 t 步执行时，主机先构造下一批的已知字段。依赖采样结果的字段通过事件补齐。写完暂存区、完成 H2D、更新注意力参数后，回放流才可读取。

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

#### 适用场景与边界

可提前计算候选槽位、预留页和处理新到达。上轮采样值、EOS 和投机接受数还未知时，先用请求 ID 与槽位代次标记暂存记录。设备可以直接把采样结果传给下一步输入，但提交前必须排除已经结束或换代的槽。对两个元数据缓冲交替写入时，分别维护“可读”和“可覆盖”事件。若观察到每隔一轮才错，优先检查双缓冲的代次和等待方向。

#### 框架中的使用方式

在 vLLM 的 `ModelRunner_prepare_inputs` 路径中，若两条请求已算 [128,512]，本轮调度 [1,3]，扁平位置为 [128,512,513,514]，查询累计偏移为 [0,1,4]，有效 KV 长度变成 [129,515]。主机准备连续暂存区，按块表算写入槽，异步 H2D 后再让回放流消费。整图路径中，捕获时固化的注意力任务参数还需通过后端的更新机制重设，单改 Python 长度列表没有效果。

vLLM 使用 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`，交替提交两种长度核对更新前后写槽。

> **官方参考文档**：[输入构建](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/ModelRunner_prepare_inputs.md) · [注意力任务更新](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/ACL_Graph.md) · [Scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) · [异步结果索引](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/overlap_utils.py)

### 调度与执行重叠

#### 解决什么问题

每个 token 回到 CPU 再组批，1.5 ms 调度就可能让 8 ms 计算间歇停顿。

#### 原理与机制

```mermaid
sequenceDiagram
    participant H as 主机调度器
    participant N as 设备执行流
    participant F as 结果槽
    H->>N: 下发本轮
    par 设备执行 8 ms
        N->>F: 写入本轮结果，记录事件
    and 主机组批 1.5 ms
        H->>H: 用未来结果索引准备下轮
    end
    H->>N: 携带索引下发
    N->>F: 消费前等待完成事件
    F-->>N: 读取对应代次的结果
    Note over H,N: 另计串行检查 0.4 ms，理想步时 8.4 ms
```

下一批先携带未来结果索引，只有消费上一批输出时才等待事件。可隐藏时间取决于两个阶段中较短的一段。

#### 适用场景与边界

请求取消与 EOS 仍需处理。若输出和槽位代次无法对齐，先退回串行。

#### 框架中的使用方式

SGLang 的 Zero-Overhead Overlap Scheduler 把上一批结果处理与下一批下发错开。用未来结果索引表示尚未可读的输出，在设备端建立依赖，避免主机逐 token 等待。假设设备 8 ms、独立调度 1.5 ms、不可隐藏检查 0.4 ms，串行 9.9 ms，理想重叠后 8.4 ms。固定图桶只切换 `--disable-overlap-schedule` 做消融，检查短请求到达、EOS 和回收时间线。S07 同时改了图与重叠，不能用它单独量化调度成本。

> **官方参考文档**：[Scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) · [异步结果索引](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/overlap_utils.py)

### Triton JIT 预热

#### 解决什么问题

7 个桶可能生成 28 个特化版本。冷编译一旦落到首个请求上就会推高尾延迟。

#### 原理与机制

预热的单位是编译键。若 17 行与 24 行只是启动网格不同，就可共用可执行文件。若行数进入编译常量，则要在捕获前分别准备。

```mermaid
flowchart LR
    R["Runner 激活注册窗口"] --> K["按包装器收集编译键"]
    K --> D["Dummy 运行与补登记"]
    D --> W["去重并编译"]
    W --> C["捕获前检查设备和缓存"]
    C --> T["真实输入复用产物"]
```

#### 适用场景与边界

以 7 个图桶、两种 dtype、两种布局为例。若每一维都静态特化，最多有 28 种组合。若行数仅决定运行时 grid，只需覆盖剩余 4 类编译键。Triton 的 `AscendTritonJitKernel` 在注册窗口调用 `register_warmup`，`get_warmup_keys` 去重后预编译。注册并不触发编译，未覆盖的步长、对齐或常量仍可能让线上首请求编译。分别记录冷进程、热磁盘缓存和第二次同形请求时间。

#### 框架中的使用方式

在 vLLM-Ascend 文档示例的初始化窗口调用 `EXAMPLE_TRITON_KERNEL.register_warmup(vllm_config)`，对照编译键数和第二次回放的编译事件。

> **官方参考文档**：[Triton预热](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/triton_jit_warmup.md)

### TileLang JIT 预热

#### 解决什么问题

捕获中缺一个特化键就可能使整个图桶不可用。

#### 原理与机制

```mermaid
flowchart LR
    subgraph W["捕获前，950PR 或 950DT"]
        S["注册 scale"] --> K["枚举特化键"]
        K --> J["在目标设备预热并缓存"]
    end
    subgraph C["捕获时只查缓存"]
        A["15 行"] --> Q{"同设备且键命中？"}
        B["37 行，相同 scale"] --> Q
        Q -->|是| R["可共用已编译核"]
        Q -->|否| X["拒绝本次捕获"]
    end
    J --> Q
    X -.->|补齐缺键| K
```

TileLang 指南面向 950PR/950DT。`AscendTileLangJitKernel` 在捕获时检查设备归属和特化缓存，缺键即拒绝。新增算子时把包装器和特化参数一同注册，提供 CustomOp、编译适配、CPU 分派测试和单卡精度用例。不能把这条指南当成 910B2 已验证的 JIT 后端。

#### 适用场景与边界

同一 scale 下的 15 行和 37 行可以命中同一特化。先确认分派键与设备归属，再比较冷、热加载。

#### 框架中的使用方式

按官方 HeadTileKernel 示例，在注册期调用 `kernel.register_warmup(scale=scale)`。逐个枚举 `kernel.get_warmup_keys(scale)` 核对覆盖。

> **官方参考文档**：[TileLang预热](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md) · [TileLang接入](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/contribution/contributing_tilelang_operators.md)

### 自定义 ACLNN 接入

#### 解决什么问题

自定义核在 eager 上数值正确，仍可能因 Meta 形状或别名错误而无法捕获。

#### 原理与机制

```mermaid
flowchart LR
    subgraph N["设备执行路径"]
        H["op_host 规划切分"] --> K["op_kernel 执行"]
        K --> B["torch_binding.cpp"]
    end
    subgraph M["图推导路径"]
        T["输入形状与类型"] --> P["Meta 推导输出与别名"]
    end
    B --> C{"实际结果符合 Meta？"}
    P --> C
    C -->|是| G["捕获后对照 eager"]
    C -->|否| F["修正绑定或形状推导"]
```

910B2 上若接入自定义 aclnn，在 `csrc` 下分别实现 `op_host` 与 `op_kernel`，向 `build_aclnn.sh` 加入目标 SoC，在 `torch_binding.cpp` 绑定，`torch_binding_meta.cpp` 描述输出形状、dtype 和别名。SGLang 的 `sgl-kernel-npu` 是独立的 Ascend C 与 Triton 包，按镜像固定版本。两种绑定要在各自的运行环境中检查。

#### 适用场景与边界

用 1、17、64 行和非连续输入校验真算子与 Meta 输出。接着在固定地址上填入两批不同数据，第二次回放应跟随新输入。若 eager 正确而图始终返回首批结果，优先检查包装器是否持有临时地址。

#### 框架中的使用方式

在 vLLM-Ascend 环境加载绑定并核对算子命名空间。

```python
from vllm_ascend.utils import enable_custom_op
enable_custom_op()  # 注册到 torch.ops._C_ascend
```

> **官方参考文档**：[aclnn绑定](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/add_custom_aclnn_op.md)

### sgl-kernel-npu 核包

#### 解决什么问题

镜像能导入 SGLang，运行到第一个融合核时却可能找不到对应实现。

#### 原理与机制

```mermaid
flowchart LR
    W["选 Ascend 后端"] --> V["核对三方版本"]
    V --> D{"轨迹命中目标核？"}
    D -->|否| F["排查缺失实现或回退"]
    subgraph T["sgl-kernel-npu 分形状验算"]
        A["单行解码"] --> C["对照参考输出"]
        B["64 行图桶"] --> C
    end
    D -->|是| A & B
```

前端选择 NPU 后端，包提供具体设备核。记录包、torch-npu 和前端版本后，再从时间线核实实际调用。

#### 适用场景与边界

对 1 行解码和 64 行分桶分别验精度。仅查版本不能排除回退。

#### 框架中的使用方式

在 SGLang Worker 所用环境执行，再用 `--device npu --attention-backend ascend` 启动。

```python
from importlib.metadata import version
for package in ("sglang", "torch-npu", "sgl-kernel-npu"):
    print(package, version(package))
```

> **官方参考文档**：[Triton预热](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/triton_jit_warmup.md) · [TileLang预热](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md) · [TileLang接入](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/contribution/contributing_tilelang_operators.md) · [aclnn绑定](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/add_custom_aclnn_op.md) · [sgl-kernel-npu](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/development/operator_development.mdx) · [算子调优](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/development/operator_performance_optimizing.mdx)
