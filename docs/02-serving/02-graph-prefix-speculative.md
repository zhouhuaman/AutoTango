# 2.2 图回放、前缀复用与投机解码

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

## 前缀树与缓存一致性

### RadixAttention 前缀树

#### 解决什么问题

只有模型版本、适配器、位置语义、前缀 token、额外输入和缓存隔离域都兼容，才能复用一段 KV。同一段文字经不同模板或分词器生成的 ID 可能不同。哈希用来定位候选，命中后仍需核对键和内容。

#### 原理与机制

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

提示长 2304，已命中 2048 个位置时，扩展注意力处理 256 行新 Q。第 $j$ 行新查询从 0 编号，允许读取前 $2048+j+1$ 个位置。若误用左上对齐的 $256\times2304$ 因果掩码，第一行只能看一个键。核对页表、查询起点和掩码对齐，比单独核对命中长度更重要。

#### 适用场景与边界

vLLM 的 APC 按父块摘要、当前完整 token 块与额外隔离键形成链式键。若第 9 页首项变化，后面即使文字相同，父摘要也不同。SGLang 的 RadixCache 沿压缩边逐段匹配，`page_aligned` 截断尾部，命中后增加路径上的 `lock_ref`。两个读者共享根下 8 页，引用从 0 到 2。一个结束后仍为 1，另一个结束才降到 0。LRU 先从可驱逐叶子中选最久未访问者，移除叶子才可能使父节点成为候选。用 vLLM `--enable-prefix-caching` 和 `--no-enable-prefix-caching` 对照，SGLang 可用 `--disable-radix-cache` 建立无树基线。

#### 框架中的使用方式

SGLang 用 `--page-size 128 --chunked-prefill-size 2048`，先发公共前缀再发分支，核对完整页命中与后缀行数。

> **官方参考文档**：[前缀与外部池](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/KV_Cache_Pool_Guide.md) · [RadixCache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) · [驱逐策略](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/radix_eviction_policy.mdx)

### 引用计数与 LRU 驱逐

#### 解决什么问题

两个读者共享一条路径时，先完成的一方不能把另一方的页释放。

#### 原理与机制

匹配和获取引用必须在同一个受保护的操作中完成。正在计算的块在写入完成事件前不可见。请求分块执行期间保留整条命中路径的引用，取消时等最后一个设备读者结束再释放。驱逐从无活跃引用的叶子开始，父节点仍有子节点时不能直接回收。共享尾页需要续写时先复制。混合模型还要恢复对应前缀的卷积历史。

#### 适用场景与边界

LRU 只在可逐出的候选中按最近访问时间选取。引用从 2 降到 1 仍须保留，降到 0 才可能成为候选。

#### 框架中的使用方式

在 SGLang RadixCache 内部对已匹配节点调用 `cache.inc_lock_ref(node)`，最后一个设备读者退出后配对 `cache.dec_lock_ref(node)`。检查沿途节点的 `lock_ref`。

> **官方参考文档**：[RadixCache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) · [驱逐策略](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/radix_eviction_policy.mdx)

### O(1) 零命中旁路

#### 解决什么问题

独立请求流 independent 没有历史可复用，按全长查树还会侵占 Host 预算。

#### 原理与机制

有界最长前缀调度只在等待队列前 $w$ 项比较命中长度，配合等待时间上限。对独立请求，可在入队时建立首块键。计算键本身要读 $P$ 个 token，固定页长后哈希表查询平均为常数时间。首块未命中就不再扫描整条路径。窗口内全部未命中时直接按到达次序处理，同时保留新前缀的插入机会。

```mermaid
flowchart LR
    K["首块键与隔离域"] --> H["查首块索引"]
    H -->|"无匹配"| F["直接入队，保留插入机会"]
    H -->|"有匹配"| T["沿树核对最长整页前缀"]
    T --> E["只调度后缀"]
```

#### 适用场景与边界

固定页长下，首块旁路相对提示总长是均摊 $O(1)$，构键本身为 $O(P)$。索引应随树一起更新，阳性还要获取引用。这里是保护 independent 地板的设计例，报告没有对这段代码单做计时。

#### 框架中的使用方式

用 SGLang `--disable-radix-cache` 测无树对照，关闭分层缓存。保留插入能力的旁路属于以下本地设计。

```python
def prefix_candidate(index, domain, ids, page=128):
    if len(ids) < page:
        return None
    return index.get((domain, tuple(ids[:page])))
```

> **官方参考文档**：[整页匹配](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) · [缓存状态](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx)

### S06 批槽与 BF16 漂移

#### 解决什么问题

复用后数学输入相同，BF16 结果却可能随批形漂移。

#### 原理与机制

每组 1024 条请求，输入 2304、输出 16、并发 32。无缓存时共处理 2359296 个提示位置。理想列假设每个公共块只算一次，无驱逐、同批重复计算或末位置补算。真实列来自 [报告 A](../06-benchmarks/04-serving-s01-s13.md) 的最终 lane3 记录。

| 输入结构 | 理想新算位置 | 实测命中位置 | 实测未命中位置 | 首对完整匹配请求 |
|---|---:|---:|---:|---:|
| shared | 264192 | 2031616 | 327680 | 1024 / 1024 |
| tree | 297984 | 2015232 | 344064 | 1024 / 1024 |
| independent | 2359296 | 0 | 2359296 | 1024 / 1024 |

shared 有 16 个公共页，0.6B 每页 14 MiB，公共区占 224 MiB。理想计算量为 $2048+1024\times256$。若第一批 32 条同时冷启动，额外 $31\times2048=63488$ 行，恰好等于表中的差值。tree 的根有 8 页，4 个分支各 4 页，64 个叶子各 4 页，共 280 页，占 3920 MiB，理想计算量为 $280\times128+1024\times256$。

```mermaid
flowchart LR
    A["strong2 跨槽复用和投影变化"] --> B["stable2 固定投影与 256 行块"]
    B --> C["shared 860 条与 tree 980 条匹配"]
    C --> D["lane3 按物理批槽分区"]
    D --> E["三档两对均 1024 条一致"]
```

前两轮暴露了 BF16 结果对执行布局的敏感性。stable2 的独立流 1024/1024，复用流仍分叉。[最终索引](../06-benchmarks/04-serving-s01-s13.md)按物理批槽分区，边键为 128 个 token 的原始字节，最长路径 2048，所有分区共享 64 条完整路径的容量。只有同一槽位和同一前缀才复用，每批取共同可用的对齐长度。命中时把缓存内容复制到私有静态槽，0.6B 的 32 路各命中 2048 就要复制 7 GiB。实际分区容量按 64 条整路径预留约 14 GiB，不能用理想树去重后的 3920 MiB 替代。固定轮转恰好让分支与槽位稳定对应。换成滚动补位要重新测命中率。这个实验验证了修复效果，未逐核定位首次舍入差。

#### 适用场景与边界

最终 shared 2.4344×、tree 2.3794×，**S06 2.4067× PASS**。independent 两次零命中，倍率 0.9931×，高于 0.95 地板。全场景重跑后才计入 S09。首步 logits 抽检无法替代自由生成逐 token 检查。

#### 框架中的使用方式

固定 `--page-size 128 --max-running-requests 32`，再用相同提示轮转与滚动补位分别回放。物理分区由实验索引实现，普通 RadixCache 不保证固定批槽。

> **官方参考文档**：[批不变性](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/batch_invariance.md) · [确定性推理](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/deterministic_inference.mdx)

## 投机解码与验证

### 期望提交与接受率

#### 解决什么问题

一次提出四项并不意味着减少四次目标前向，第一处拒绝会截断整段。

#### 原理与机制

投机采样算法让草稿器按顺序提出 $\gamma$ 个候选。目标模型并行验证，接受到首次不符为止。首次拒绝时提交一个修正 token，全部接受时再产生一个额外 token。先忽略 EOS、输出预算和停止串。令 $A$ 为连续接受的草稿数，$N=A+1$ 为本轮提交数。若在此前全部接受的条件下，每一步继续接受的概率都为 $\alpha$，则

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

#### 适用场景与边界

```mermaid
flowchart LR
    D["草稿 a b c"] --> V["目标一次验证锚点与三项"]
    V --> R["接受 a 和 b"]
    R --> C["c 被拒绝，提交修正项"]
    V --> A["三项都接受，追加奖励项"]
```

#### 框架中的使用方式

例如 `num_speculative_tokens=3`，第一、二、三项条件接受概率分别为 0.9、0.7、0.5，期望提交 $1+0.9+0.63+0.315=2.845$。若剩余预算只有 2，期望变为 1.9。统计时分别记录提议量、条件分母、实际提交量和浪费的验证行。

按 vLLM 的 `--speculative-config` 分别记录提议数、接受数和含修正项的提交数。

> **官方参考文档**：[昇腾投机配置](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/speculative_decoding.md) · [SGLang投机解码](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx)

### 随机验证与分布保持

#### 解决什么问题

直接按贪婪相等判断会扭曲随机采样分布。

#### 原理与机制

贪婪解码逐位置比较目标 argmax，首次不等就提交目标选择。随机采样令 $p$ 为目标分布，$q$ 为实际草稿分布，二者均已应用相应的温度和截断。对 $x\sim q$ 以 $\min(1,p(x)/q(x))$ 接受，拒绝时从

$$
r(y)=\frac{[p(y)-q(y)]_+}{\sum_z[p(z)-q(z)]_+}
$$

采样。接受贡献为 $\min(p(y),q(y))$，拒绝概率等于分母，剩余贡献为 $[p(y)-q(y)]_+$，两者相加正好为 $p(y)$。分母为零时两分布相同，不进入拒绝分支。全部接受后额外一项从目标条件分布抽取。分布保持并不保证在同一个随机种子下逐 token 相同，若验收需要逐项一致，还要对齐随机流和抽样规则。

例如 $p=(0.6,0.4)$、$q=(0.8,0.2)$。草稿第一类接受概率 0.75，第二类为 1，总拒绝质量 0.2 全部分给第二类，恢复目标的 0.4。SGLang NPU 的默认 target-only 验证和上述经典拒绝采样应分开配置。后者在支持的 EAGLE3 或 NEXTN 上用 `--speculative-use-rejection-sampling --speculative-eagle-topk 1`，不能叠加非默认接受阈值或确定性模式。

```mermaid
flowchart LR
    Q["从 q 提议"] --> A["按目标与草稿概率比接受"]
    A -->|"接受"| T["提交并继续"]
    A -->|"拒绝"| R["从正残差采样后结束本轮"]
```

#### 适用场景与边界

截断或温度变化后，必须使用实际采样分布。若分母为零，两分布相同，拒绝分支不会执行。

#### 框架中的使用方式

在兼容的 vLLM 草稿配置上固定请求字段 `{"temperature":1.0}`，用多次独立采样比频率。另用 `{"temperature":0}` 比贪婪 ID。

> **官方参考文档**：[昇腾采样约束](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx) · [验证算法](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx)

### 查表草稿与 N-gram

#### 解决什么问题

长段复制任务不一定值得常驻第二个模型。

#### 原理与机制

| 草稿来源 | 成本主要来自 | 适合先测的输入 |
|---|---|---|
| 后缀或 N-gram 查找 | 索引维护和候选拷贝，无额外模型权重 | 代码重复、提示复制 |
| EAGLE 类特征草稿 | 附加权重、特征传递和候选树 | 有配套训练头的模型 |
| MTP | 预测头、额外激活和验证布局 | 检查点包含兼容预测头的模型 |

```mermaid
flowchart TB
    P["历史 token"] --> N["匹配最长后缀并复制后续"]
    H["目标隐藏状态与新 token"] --> E["EAGLE 预测特征"]
    F["多层特征融合"] --> G["EAGLE-3 生成候选"]
    T["模型内未来位置预测头"] --> M["MTP 递推"]
    N --> V["目标验证"]
    E --> V
    G --> V
    M --> V
```

**Prompt-Lookup。** 历史 `[7,9,2,6,4,7,9]` 的末尾二元组在开头出现过，可以复制 [2,6,4]。从最长允许长度向下找匹配，未命中直接解码。代码补全和模板容易产生重复，自由改写要统计空提议开销。vLLM 的 `ngram` 可设匹配范围 2 至 5，草稿上限 3。

#### 适用场景与边界

适合模板、代码回填和重复段落。未找到后继时直接走目标模型，单列查表耗时。

#### 框架中的使用方式

vLLM 的 Prompt-Lookup 参数片段如下。

```bash
--speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

> **官方参考文档**：[查表和预测头](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/speculative_decoding.md)

### EAGLE 特征草稿

#### 解决什么问题

自由生成时，末尾二元组未必在历史出现，查表覆盖率低。

#### 原理与机制

**EAGLE 与 EAGLE-3。** 前者利用目标特征和错位一项的 token 信息递推预测特征，再产生词表候选。EAGLE-3 融合多层特征，训练时让草稿接触自身滚动输出，减少长链偏差。以 8B 宽度 4096 为例，三层 BF16 特征未压缩拼接占每行 24 KiB，64 行是 1.5 MiB。树形验证要给节点记录父指针、深度位置和祖先掩码，同层兄弟互不可见。分支数 2、深度 3 的满树有 14 个非根节点，预算为 4 时必须剪枝。树的提交数取决于命中路径，不能直接代入线性独立接受率。

#### 适用场景与边界

草稿模型、目标层输出与词表必须匹配。树宽增加会抬高验证行数和候选缓存。

#### 框架中的使用方式

第一段是 vLLM 的 EAGLE-3 片段，第二段用于 SGLang。

```bash
--speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3}'
# SGLang NPU 的 Qwen3-8B 配套草稿示例
--speculative-algorithm EAGLE3 --speculative-draft-model-path /models/eagle3 \
  --speculative-num-steps 3 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 --speculative-draft-model-quantization unquant
```

原版 EAGLE 用匹配检查点配 `"method":"eagle"`。SGLang 的步数、树分支、验证预算各有含义，`--speculative-eagle-topk` 与用户采样的 top-k 独立。换草稿时重新捕获目标验证桶，并记录峰值显存。

> **官方参考文档**：[查表和预测头](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/speculative_decoding.md) · [树形验证](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx) · [昇腾EAGLE3](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8b.mdx)

### MTP 多步预测

#### 解决什么问题

希望复用目标模型表示，降低单独执行草稿网络的成本。

#### 原理与机制

**MTP。** 训练好的预测模块把上一深度的表示与后继 token 嵌入组合，预测更远位置。部署时先确认检查点是否带匹配头、是否共享输出投影、草稿 KV 是否独立。一个草稿、接受率 0.6，则每轮期望 1.6 项，普通步 10 ms 时，提议和核验合计需低于 16 ms。缺少相应权重的模型不能靠选择 `mtp` 获得预测头。

#### 适用场景与边界

从一步开始。预测头缺失或权重布局不兼容时保留普通解码。

#### 框架中的使用方式

N-gram、EAGLE 和 MTP 三种参数片段互斥，分轮测试。带 MTP 权重的模型使用下列片段。

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

> **官方参考文档**：[查表和预测头](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/speculative_decoding.md)

### 投机收益的并发拐点

#### 解决什么问题

接受率不变，验证成本随并发增加仍可能把加速变为减速。

#### 原理与机制

令普通单步耗时 $t_0(B)$，验证相对成本 $\kappa=t_v/t_0$，草稿和回滚在关键路径上的额外比例为 $\rho$。在相同活跃数下估算稳态吞吐倍率

$$
R(B,\gamma)\simeq\frac{\mathbb E[N]}{\kappa(B,\gamma)+\rho(B,\gamma)}.
$$

取 $\gamma=4,\alpha=0.75$，期望提交 3.0508。假设低并发下两项成本比为 1.04 和 0.05，估计 2.80×。若高并发下变为 3.9 和 0.25，仍用相同接受率只剩 0.735×。换成 $\alpha=0.70$ 则为 0.668×。这些是敏感性算例，不是 S13 实测倍率。

验证包含一个尚未写入的锚点和四个候选，矩阵行数为 $5{B}$。以 8B GateUp 的 $K=4096,N=24576$、标称拐点 200 代入[上一章](01-prefill-decode-and-kv-cache.md)的公式，约需 213 行，即 $B=43$ 左右进入算力侧。这个交点只描述一层投影。真正的收益边界是 $\kappa+\rho=\mathbb E[N]$。按并发、历史长度、图桶和草稿长度分组，在实测倍率接近 1 时保留一段切换迟滞，避免每步开关。

```mermaid
flowchart LR
    L["c=1..4 时验证 5 至 20 行"] --> T["实测草稿与核验总耗时"]
    H["c=32..64 时验证 160 至 320 行"] --> T
    T --> R["每个已提交 token 的耗时"]
    R -->|"连续多窗低于基线"| A["保留当前深度"]
    R -->|"超过基线"| B["缩短草稿或关停"]
```

#### 适用场景与边界

按 c≤4 与 c≥32 分组观察。低并发检查验证能否命中图桶，高并发检查验证行是否挤走真实请求。

#### 框架中的使用方式

例如在 vLLM 使用 `--speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":5}'`。每个并发档交替跑 `num_speculative_tokens` 为 1、3、4 和关闭投机的对照，按端到端提交量加权。还要核对图桶的行数上限和 KV 预留，避免只记录没有发生回退的批次。

> **官方参考文档**：[自适应深度](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx) · [固定与动态配置](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/speculative_decoding.md)

### 乐观试写与状态回滚

#### 解决什么问题

第一个被拒绝的候选已经写进 KV，继续使用该页会污染下一拍。

#### 原理与机制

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

#### 适用场景与边界

例如已有 126 行、页长 128、草稿 4 个，试写后为 131 行。只接受 1 个再加修正项，保留 128 行，释放逻辑页区间 $[1,2)$，下一锚点位置为 128。草稿全拒时仍保留锚点一行。剩余预算为零时应在验证前直接结束，函数也能返回空提交。

实际提交要在同一请求代次下修正设备长度、主机镜像、写槽和位置。等验证流结束后，对不再使用的页减少引用，不能释放其他请求共享的页或独立预留页。短卷积需从快照恢复并重放保留输入，单改长度无法撤销原地修改。停止串可能跨多个 token，要在流式输出前保留仍可能匹配的尾部。

#### 框架中的使用方式

将 vLLM `num_speculative_tokens` 设为 4，以下测试核对每种接受长度的提交边界。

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

> **官方参考文档**：[验证与候选](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx) · [混合状态检查点](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx)

### S13 自适应实测

#### 解决什么问题

只报单流长输出会隐藏三档饱和流量下的近零增益。

#### 原理与机制

仓内 `serving_s07_s08_s10_s11_s13/results/audit.json` 的六档本地回放按 A–B–B–A 汇总，A、B 两列各取同一方案两次速率的几何均值。下面的吞吐除最后一行外均为输出 tok/s，最后一行为达标 req/s。

| 负载 | 权重 | A | B | 倍率 |
|---|---:|---:|---:|---:|
| 单流长提示 | 1/4 | 37.481 | 40.102 | 1.0699 |
| 单流长输出 | 1/4 | 36.718 | 73.869 | 2.0118 |
| 饱和 Prefill | 1/12 | 314.176 | 314.335 | 1.0005 |
| 饱和混合 | 1/12 | 1611.865 | 1608.562 | 0.9980 |
| 饱和 Decode | 1/12 | 2010.430 | 2018.960 | 1.0042 |
| SLO | 1/4 | 0.03678 | 0.06009 | 1.6340 |

```mermaid
sequenceDiagram
    participant D as 二元转移表
    participant T as 目标模型
    participant K as KV 槽
    D->>T: 提议一个后继
    T->>K: 试写锚点和提议
    alt 第一个目标选择等于提议
        T->>K: 保留两行并提交两项
    else 不等
        T->>K: 只保留锚点，下一轮覆盖试写行
    end
```

[报告 B](../06-benchmarks/04-serving-s01-s13.md) 的 S13 使用全深度合成权重。只有 single_decode 的 128→512 使用在线稀疏二元转移表和双位置贪心验证，B 两轮各接受 188/322，约 58.39%。四轮 512 个 ID 完全相同。图覆盖 c1/32/64，单流同时改变了图和投机。三档饱和 GM 仅 1.0009×。重复的合成序列不能预测真实文本接受率。

#### 适用场景与边界

SLO 初测的槽位复用覆盖了旧请求末项，四轮作废。修正后独立 ABBA 两边都开图，最多 8 个活动槽。A 每 8 步查入队，B 看下次到达和截止时间。128 条请求、2 req/s、3.2 秒截止，四轮达标数依次为 2、4、4、3。B 只有 3.125% 达标，1.6340× 对少数请求很敏感。**S13 1.3698× PASS** 是分档策略的加权结果，不能推成统一开启投机的增益。计分未覆盖流式 HTTP。

#### 框架中的使用方式

以 vLLM `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,32,64]}'` 建图对照，再单独加查表。官方 N-gram 与 S13 在线转移表需分别计时。

> **官方参考文档**：[动态策略](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx) · [基准方法](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx)

## 量化与批不变性

### W8A8 权重与激活

#### 解决什么问题

上线先锁定模型版本、量化描述与适配器集合，再对照相同前缀、不同批形的输出。最后单独计量加载到首个可服务请求的时间，避免把冷启动收益误记为稳态加速。

#### 原理与机制

```mermaid
flowchart LR
    W["固定权重和适配器"] --> B["1 路与 32 路同前缀比较"]
    B --> A["确认数值后测稳态步时"]
    W --> C["独立测加载到首个请求"]
```

对称量化取 $s=\max_i|x_i|/(2^{b-1}-1)$，全零组单独处理。存整数 $\mathrm{round}(x_i/s)$，反量化再乘 $s$。无截断时单项误差至多 $s/2$。峰值 1.27 的一组数，INT8 步长 0.01，0.234 恢复为 0.23，绝差 0.004。对称 INT4 步长约 0.18143，同一值恢复为 0.18143，绝差约 0.05257。减小分组可削弱离群值影响，但每组需要尺度。

```mermaid
flowchart LR
    C["代表性长短输入校准"] --> W["按层打包权重与尺度"]
    W --> L["加载时转换布局"]
    L --> Q["激活按张量或每行量化"]
    Q --> M["量化矩阵乘与反量化"]
    M --> V["同前缀 logits 和任务分数"]
```

| 方案 | 8B 全参数按目标位宽的理想权重 | 执行代价与检查点 |
|---|---:|---|
| BF16 | 15.26 GiB | 同一上下文的参考输出 |
| W8A16 | 7.63 GiB | 只压权重，激活保留 16 位，注意反量化是否融合 |
| W8A8 | 7.63 GiB | 激活也量化，静态标定查饱和率，动态按行计归约成本 |
| W4A8 | 3.81 GiB | 4 位打包，检查分组尺度、解包、专家小矩阵和回退层 |

在 910B2 上按有效 1.2 TB/s 假设，8,190,735,360 参数完整读取一次，BF16、8 位、4 位分别约 13.65、6.83、3.41 ms。若其他路径固定 6 ms，8 位额外付 1 ms，4 位付 2 ms，步时倍率约为 $19.65/13.83=1.42$ 与 $19.65/11.41=1.72$。这里没有量化实测。实际还要扣除保持浮点的层，检查算子支持矩阵，尤其区分 Dense、MoE 和不同硬件。

#### 适用场景与边界

按 SGLang 的 Ascend 支持表，A2 的 ModelSlim Linear 支持静态与动态 W8A8，MoE 列有动态 W4A8 和 W8A8。W8A16 要另外核对 AWQ 等来源与层类型。MXFP4 W4A8 属于另一种格式，不能因为位宽相同就复用 A2 的整数算子。

#### 框架中的使用方式

先用 W8A8 核对权重描述。W4A8、W8A16 需另选匹配的检查点与内核。

```bash
# 已用 ModelSlim 离线量化，指向含量化描述的目录
vllm serve /models/qwen3-8b-w8a8 --quantization ascend
python -m sglang.launch_server --model-path /models/qwen3-8b-w8a8 \
  --device npu --attention-backend ascend
```

vLLM 通过 `AscendModelSlimConfig` 给各层选择实现，检查 `quant_model_description.json` 与加载后的实际 dtype。SGLang 可由已量化检查点自动识别。分别在相同提示下记录首个翻转位置、逐层误差、长上下文任务分与 P99，再决定是否保留异常层的 BF16。若 1000 题答对数从 820 降至 814，准确率损失为 0.6 个百分点，须与预设容差比较。

> **官方参考文档**：[量化入口](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/quantization.md) · [昇腾能力矩阵](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx) · [量化部署](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/quantization.md) · [逐层方法](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/quantization.md) · [昇腾格式支持](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/quantization.mdx) · [SGLang量化](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantization.mdx)

### W4A8 专家量化

#### 解决什么问题

专家参数占满设备时，8 位仍可能放不下目标副本数。

#### 原理与机制

两个 4 位权重可以打包到一个字节。若一层的专家权重原为 9 MiB BF16，纯权重载荷约 2.25 MiB，另加尺度。激活按运行时分布量化到 8 位。

#### 适用场景与边界

先核对 A2 上的动态整数 MoE 路径，不能把 `W4A8_MXFP` 的打包方式套到 `W4A8_DYNAMIC`。小批量下解包和路由成本可能抵消收益。

#### 框架中的使用方式

用已量化且单卡能容纳的模型执行 `python -m sglang.launch_server --model-path /models/moe-w4a8 --device npu --attention-backend ascend`。核对 ModelSlim 描述与 `get_moe_scheme` 选中的 `ModelSlimW4A8Int8MoE`。

> **官方参考文档**：[昇腾格式支持](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/quantization.mdx) · [ModelSlim 专家分派](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/modelslim/modelslim.py)

### W8A16 权重量化

#### 解决什么问题

激活离群值影响 8 位标定时，希望只压缩权重，保留 16 位激活。

#### 原理与机制

8B 理想权重约减半至 7.63 GiB。以 4096 维激活为例，单行仍需 8192 B。权重能否边读边解量化决定峰值会否反弹。

#### 适用场景与边界

先核实量化方案、位宽、分组大小和层类型。若加载期展开为浮点权重，按实际驻留量重算 KV 余量。

#### 框架中的使用方式

用已有 GPTQ 8 位检查点执行 `python -m sglang.launch_server --model-path /models/dense-gptq-8bit --device npu --attention-backend ascend`，核验检查点元数据与加载器选中的 Linear 路径。

> **官方参考文档**：[昇腾格式支持](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/quantization.mdx) · [SGLang量化](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantization.mdx)

### KV 记录量化

#### 解决什么问题

把 BF16 改成 INT8，尺度和未量化的旋转键仍占空间。

#### 原理与机制

将 512 维潜变量分成四组，每组共享一个 FP32 尺度，另保留 64 维 BF16 旋转键。每行实际为 512 + 16 + 128 = 656 B，不能按 576 B 估算。

```mermaid
flowchart LR
    X["512 维潜变量"] --> Q["4 组各 128 元素"]
    Q --> I["512 B INT8 与 16 B 尺度"]
    R["64 维 BF16 旋转键"] --> P["拼成 656 B 记录"]
    I --> P
    P --> A["支持该布局的稀疏 MLA 核"]
```

#### 适用场景与边界

该配方拒绝普通 GQA 模型。索引器默认仍用 BF16，另开 `--indexer-kv-cache-dtype int8` 有不兼容 HiCache 等限制。在 arch35 对应路径使用 `--kv-cache-dtype fp8_e4m3`。FP8 用浮点指数和短尾数，INT8 依赖组尺度，等宽并不意味着同误差或同内核。不要把 FP8 权重检查点、KV 存储和 910B2 原生计算能力混为一谈。

#### 框架中的使用方式

SGLang 的 A2 DSA 路径可在兼容模型上用 `--kv-cache-dtype int8`，例如按 GLM-5.2 部署拓扑附加此选项。每组一份 FP32 尺度，旋转键 128 B 不压缩。16384 个位置每层从 18 MiB 降至 10.25 MiB，纯读取上界约 1.756×。若历史读只占原步时 40%，即便无解量化成本，整步也仅约 $1/(0.6+0.4\times656/1152)=1.21$ 倍。每 128 个位置比较一次尺度与离群行，重点看近似并列的索引是否改变选中集合。

> **官方参考文档**：[DSA记录格式](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx) · [稀疏缓存类型](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/hisparse.md) · [NPU支持表](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)

### 批不变性与确定性

#### 解决什么问题

同一请求独跑和混批首个候选不一致时，吞吐对照失去可比性。

#### 原理与机制

```mermaid
flowchart TB
    P["固定前缀和采样规则"] --> B["单条与 32 条混批"]
    B --> L["首个不同位置回灌相同历史"]
    L --> K["检查归约顺序和内核分派"]
    P --> N["固定 cpuset 与卡的 NUMA 关系"]
    N --> T["量主机就绪到设备启动的 P99"]
```

换批长可能改变 GEMM 分块和规约树。BF16 在 1 附近相邻可表示值差 $2^{-7}$，若两个候选仅差 0.003，舍入就可能改变排序。固定随机种子只能控制抽样流。先在同卡同权重上做单条、混批、换槽、取消后补位四组贪心对照，再测异构并行。报告 A 的分槽索引也不能代替跨拓扑验证。

#### 适用场景与边界

vLLM 在源码构建时也需设置 `VLLM_BATCH_INVARIANT=1`，仅给预编译 wheel 增加运行环境变量无法补装算子。该路径不支持请求抢占，应降低准入避免发生。SGLang 的 ascend 后端支持确定性与 Radix，额外核对投机验证限制。

#### 框架中的使用方式

用下列两组 Batch Invariance 与确定性对照分别定位。

```bash
# 需已装批不变性自定义算子
VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-8B \
  --no-enable-chunked-prefill --no-enable-prefix-caching --block-size 128
# SGLang 独立对照
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --device npu \
  --attention-backend ascend --enable-deterministic-inference
```

> **官方参考文档**：[批不变算子](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/batch_invariance.md) · [确定性支持](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/deterministic_inference.mdx)

### CPU 绑核与抖动

#### 解决什么问题

同一图桶的设备时长稳定，主机却间歇晚发一毫秒。

#### 原理与机制

按 NUMA 邻近性划分调度、分词和通信线程，避免跨节点访问及多个 Worker 争抢同一物理核。

#### 适用场景与边界

容器可见 CPU 集合太小或网卡中断集中时，静态绑定可能加剧尾延迟。

#### 框架中的使用方式

Host 抖动单独测。在 Linux 用 `lscpu -e=CPU,NODE,CORE`、`npu-smi info -t topo` 对照可见拓扑，容器还要看 `/proc/self/status` 的 `Cpus_allowed_list`。若两张卡各邻近 16 个可用物理核，先各留 2 个给系统与网卡，再看调度、分词和通信线程是否争抢余下 14 个。vLLM-Ascend 自动绑核可用 `--additional-config '{"enable_cpu_binding":false}'` 做反向对照。若某次 8 ms 步时中 Host 空等从 1.2 降至 0.4 ms，最多省 10%，须检查 P99 和设备忙时是否同步改善。

> **官方参考文档**：[批不变算子](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/batch_invariance.md) · [确定性支持](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/deterministic_inference.mdx) · [绑核配置](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/cpu_binding.md) · [绑核设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/cpu_binding.md)

## 权重加载与适配器

### RFork 远端加载

#### 解决什么问题

扩容时多个副本同时读共享存储，冷启动时间可能高于请求等待预算。

#### 原理与机制

```mermaid
flowchart LR
    C["新副本构建本地布局"] --> R["RFork 向规划器租用兼容种子"]
    C --> N["Netloader 按 rank 匹配来源"]
    R --> T["TransferEngine 拉取"]
    N --> H["HCCL 顺序收发"]
    T --> W["校验权重，预热并捕获"]
    H --> W
    W --> A["加入路由"]
```

按 8B BF16 的 16.38 GB 估算，4 GB/s 存储读取需 4.10 s，25 GB/s P2P 需 0.66 s。若初始化与捕获仍需 12 s，整套冷启动约从 16.10 s 降到 12.66 s。并发扩容还要看种子出口和存量服务的 ITL。

#### 适用场景与边界

SGLang 通用 R-Fork 指南给出 `--load-format remote_instance` 的 GPU 路径。该文档可用于对照启动流程，不能据此认定 910B2 已支持同一后端。

#### 框架中的使用方式

- `--load-format rfork` 通过 `--model-loader-extra-config` 设置 `rfork_scheduler_url` 等字段。规划器按配置指纹、结构摘要和拓扑发租约，远端读取失败要先解除注册与服务，再走允许的默认加载回退。旧权重仍被固定时不能再分配一份。

> **官方参考文档**：[RFork租约](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/rfork.md) · [SGLang远端启动](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/rfork.mdx)

### Netloader 权重直传

#### 解决什么问题

源端已装载约 16 GB 权重，目标副本仍要从存储重读。

#### 原理与机制

按源设备、分片和张量次序直接传入目标缓冲。以 25 GB/s 计，16.38 GB 的理想载荷时间约 0.66 s。

#### 适用场景与边界

先校验版本与张量摘要。目标侧独立建立 KV、通信组和图，不能继承源进程地址。

#### 框架中的使用方式

- `--load-format netloader --model-loader-extra-config '{"SOURCE":[{"device_id":0,"sources":["127.0.0.1:19374"]}]}'` 给出本机演示端点，实际填权重源公布的地址。接收方要与发送方的分片和张量顺序一致。检查主模型和草稿监听端口，完成后再建立本副本独立的 KV 与图。

> **官方参考文档**：[RFork租约](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/rfork.md) · [权重直传](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/netloader.md) · [SGLang远端启动](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/rfork.mdx)

### 多 LoRA 槽位

#### 解决什么问题

两个租户共用一个基座，重复装载 8B 权重的成本远高于适配器本身。

#### 原理与机制

每层输出 $Y=XW^\top+(\alpha/r)(XA^\top)B^\top$。以 4096 到 4096、秩 16 为例，每个适配器每个投影新增 $16(4096+4096)$ 个 BF16 元素，即 256 KiB。36 层各一个投影为 9 MiB，两套共 18 MiB，实际要逐一加上所有目标模块和对齐工作区。

```mermaid
flowchart LR
    R["请求选择适配器名"] --> V["解析到版本和设备槽"]
    V --> X["整批共享基础投影"]
    V --> L["按行分组做低秩增量"]
    L --> Y["按原次序相加"]
    X --> Y
    Y --> F["最后一个读者完成才允许换槽"]
```

#### 适用场景与边界

vLLM 请求的 `model` 选择注册名。管理面若启用 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`，通过受控的 `/v1/load_lora_adapter` 与 `/v1/unload_lora_adapter` 更新，先用新名加载、验证，再切流和排空旧版本。将版本写进前缀键与图槽映射，核对混批的每行输出。A2/A3 单槽、短批的专用路径有额外约束，多槽不宜沿用单槽性能。跨 DP 的 EP 图组合还有限制，按支持表逐项验收。

#### 框架中的使用方式

Multi-LoRA 分别使用下列入口。

```bash
vllm serve Qwen/Qwen3-8B --enable-lora --max-loras 2 --max-lora-rank 16 \
  --lora-modules finance=/models/finance support=/models/support
# SGLang 的对应参数片段
--enable-lora --lora-backend ascend --lora-paths finance=/models/finance support=/models/support --max-device-loras 2
```

> **官方参考文档**：[vLLM多适配器](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/lora.md) · [SGLang动态加载](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/lora.mdx) · [NPU后端](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)

[下一章](03-frameworks-vllm-sglang-moe.md)沿两个框架的真实执行路径比较多卡并行和混合状态。
