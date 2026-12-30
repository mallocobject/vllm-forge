# 数据模块

[项目入口](../README.md) · [计算模块](compute.md) · [控制模块](control.md) · [路由模块](router.md)

`src/data/` 保存请求、批次和 KV 页。它向路由模块提供请求和容量记录，向调度器提供页分配和回收接口，向计算模块提供设备张量及页表。数据模块可以独立导入，无需加载 Qwen3、分词器或 Triton 核。

[请求记录](#请求记录) · [批次数据](#批次数据) · [KV 页池](#kv-页池) · [L1 淘汰顺序](#l1-淘汰顺序) · [两级缓存](#两级缓存) · [L2 分段 LRU](#l2-分段-lru) · [共享前缀索引](#共享前缀索引) · [缓存统计](#缓存统计) · [缓存验证](#缓存验证)

## 请求记录

[Sequence](../src/data/sequence.py) 保存一条请求已确认的 token 历史。相同提示的两条请求有独立的身份和生命周期，允许共享已发布的完整 KV 页。

| 字段 | 含义 |
|---|---|
| `status` | [请求阶段](control.md#请求阶段)，由调度器更新 |
| `token_ids`、`num_tokens` | 提示和已确认的输出 ID，以及两者的总长度 |
| `num_prompt_tokens`、`num_completion_tokens` | 提示长度和已生成长度。抢占时二者保持不变 |
| `num_cached_tokens` | 当前用于调度的 KV 进度。完整前缀命中时临时退一位，以便回放最后一个查询 |
| `num_scheduled_tokens` | 常规调度本轮处理的长度。提前提交的 Decode 使用批次自己的长度快照 |
| `num_prefix_tokens` | 最近一次准入命中的只读前缀总长度，包含本卡和主机命中 |
| `route_plan`、`num_restored_pages` | DP 派发的[恢复预算](router.md#恢复预算)和跨多次准入累计上传的完整页数 |
| `num_host_tokens` | 最近一次准入从主机池上传的 token 数。请求结束后仍保留 |
| `block_table`、`num_published_blocks` | 逻辑页到物理页的映射，以及已经处理过前缀发布的完整页数 |

常规调度仅在 `num_scheduled_tokens > 0` 且 `num_cached_tokens + num_scheduled_tokens == num_tokens` 时采样。假设 4 个提示 token 已产生 1 个输出，此时请求被抢占。重算前 4 个 token 后仍需再处理已有的第 5 个 token，才能产生新输出。

## 批次数据

[batch.py](../src/data/batch.py) 定义调度器和计算模块在单卡内交换的批次记录。路由模块按请求派发，不参与组批。

| 记录 | 写入方 | 使用方式 |
|---|---|---|
| `ScheduledBatch` | 控制模块 | 先放 Decode 行，再放 Prefill 行。`offsets` 划分本轮输入，`context_lens` 是本轮写完后的长度，`num_samples` 只统计需要采样的行 |
| `Batch` | `BatchBuilder` 或 `DecodeInputs` | 连续存储上的张量视图，包含 ID、位置、物理写入槽、长度、页表和采样参数。底层空间会复用 |
| `PendingBatch` | 计算模块 | 保存异步 Decode 的计划、输入、GPU 采样结果、主机缓冲区和完成事件。确认上一轮时可让失效页表停止复用 |

例如，一条 Decode 计算 1 个 token，随后一条 Prefill 只计算了本轮能容纳的 3 个 token，提示尚未处理完。此时 `offsets=[0, 1, 4]`，`num_decodes=1`，`num_samples=1`。第二行只写入 KV，返回的占位值不会进入历史。

## KV 页池

[KVLayout](../src/data/block_pool.py) 仅包含层数、KV 头数和头维度。计算模块从模型提取这三个值，[显存规划](compute.md#显存规划)和 `BlockPool` 按同一布局计算字节数并分配 K、V 两个张量。

```text
每个张量形状 = [层数, 物理页数, 每页 token 数, KV 头数, 头维度]
逻辑页号     = 位置 // block_size
物理写入槽   = block_table[逻辑页号] × block_size + 位置 % block_size
```

物理写入槽 `-1` 表示跳过 KV 写入，用于完整前缀的只读回放和图补齐行。它和[控制模块的 Decode 槽位](control.md#准入和槽位)用途不同，后者只标识请求占用的批次行号。

[KVManager](../src/data/kv_manager.py) 负责四个操作。

1. `try_allocate` 匹配前缀并检查容量。先引用全部命中页，再分配首块所需的新页，防止命中页在本轮被淘汰。
2. `reserve` 只为当前调度到的位置扩展页表。整批容量不足时不改变任何页表。
3. `sync_prefix` 只发布新确认的完整页。刚采样的输出尚无 KV，不能提前发布。
4. `deallocate` 从尾页向前释放引用。回收后清空页表和进度，保留 token 历史。页仍被 GPU 使用时由控制模块[延迟回收](control.md#延迟释放-kv-页)。

下面的 CPU 示例只验证页分配。300 个 token 的请求先预留前 128 个位置，随后扩展到 300 个位置。示例没有运行模型，释放时跳过前缀发布。

```python
import torch
from src.data import KVLayout, KVManager, Sequence

kv = KVManager(
    KVLayout(num_layers=2, num_key_value_heads=2, head_dim=64),
    num_blocks=4, block_size=256, prefix_backend="radix",
    device=torch.device("cpu"), dtype=torch.float32,
)
seq = Sequence.from_prompt([1] * 300, block_size=kv.block_size)
if kv.try_allocate(seq, token_budget=128):
    print(len(seq.block_table))  # 1
    if kv.reserve([seq], [300]):
        print(len(seq.block_table))  # 2
    kv.deallocate(seq, publish=False)
```

## 前缀缓存与淘汰

`prefix_backend` 默认使用 `radix`。每页默认 256 个 token，两条请求共享前 300 个 token 后分叉，后到的请求可以复用前 256 个。整段提示完整命中时仍需只读回放最后一个 token 取得 logits。

| 后端 | 索引方式 |
|---|---|
| [radix](../src/data/prefix/radix_index.py) | 每个完整页的 token ID 元组是一个键，树路径表示前文。压缩边可包含多页，查询遇到首个不同页即停止 |
| [hash](../src/data/prefix/hash_index.py) | 链式 XXH64，从第二页起将上一页的哈希值加入本页输入。命中后核对 token ID |
| [noop](../src/data/prefix/noop_index.py) | 关闭跨请求前缀复用 |

### Radix 并发去重

同批请求可能在发布前各自计算相同的页。发布时若[树](../src/data/prefix/radix_tree.py)中已有相同路径，先引用树中的物理页，再更新请求页表并归还重复页。分叉后的页和未写满的尾页仍由各请求独立使用。已提交的 Decode 可能还在读取旧页表，旧页要保留到相应回读事件完成。

例如，4 条请求分别包含相同的前 768 个 token 和 1 个不同的尾部 token。冷启动首轮共需 16 页。Prefill 确认后只需 3 个共享页和 4 个私有页，归还的 9 页可供新请求使用。预分配的 GPU 页池大小保持不变。

### L1 淘汰顺序

每个 Worker 在 CPU 上维护本卡的前缀索引和淘汰顺序，KV 数据存放在显存。空闲页按 FIFO 分配。用完空闲页后，从 LRU 队首寻找最早释放的可淘汰页。引用命中页时，它退出 LRU。最后一个引用释放后，仍可复用的页加入队尾。

同一请求从后向前释放页。[RadixTree.remove_leaf](../src/data/prefix/radix_tree.py) 每次只移除叶节点的最后一页，跳过分支节点和压缩边的中间页。即使取消短请求，也会保留通往已缓存后缀的路径。

在只有 4 页的池中先缓存 A，再同时处理 `AB` 和 `ABC`。两条请求各算一份 B，发布后树中只保留一份。请求结束后有 1 个空闲页，LRU 顺序为 C、B、A。新请求 `XY` 占用空闲页并淘汰 C。下次提交 `ABC` 时仍能复用 `AB`，只需计算 C。

## 两级缓存

| 层级 | 容量与范围 | 保存的内容 |
|---|---|---|
| L1 显存 | 每张 GPU 独立的 `num_kv_blocks` 页 | 运行中的 KV 和可复用前缀，物理页号由本卡分配 |
| L2 主机内存 | 同机所有 Worker 共用 `host_kv_blocks` 页 | 已经确认且写满的不可变 KV 页，各卡相同的页只备份一份 |

[KVManager](../src/data/kv_manager.py) 统一处理两层命中。准入时先从本卡索引匹配最长连续前缀，再从该位置开始向 [HostCache](../src/data/cache/host_cache.py) 申请连续就绪的主机页，受[恢复预算](router.md#恢复预算)和本卡剩余空间限制。遇到第一个缺页或在写页就停止，本轮剩余部分交给 Prefill。恢复出的页在计算流等待上传完成后可用，同批后续请求可以直接引用这些 L1 页。

例如每页 256 个 token，输入为 `ABCD` 和 32 个额外 token。目标 GPU 已有 `AB`，L2 有 `ABC`。本卡保留 `AB`，只上传 `C`，然后计算 `D` 和最后的 32 个 token。此时 `num_prefix_tokens=768`、`num_host_tokens=256`，需执行 288 个查询。若 L2 缺 `C`，即使存在 `D`，本次也只复用 `AB`。

### 固定容量与溢出

`num_kv_blocks=0` 时在启动阶段按[显存规划](compute.md#显存规划)求出固定容量。`host_kv_blocks=0` 关闭 L2。正数页池在启动时一次分配，运行期间保持原大小。默认 `radix` 和 `hash` 可使用 L2，`noop` 跳过前缀匹配与发布。

| 触发条件 | 处理方式 |
|---|---|
| Worker 新确认完整页 | L1 发布并报告页键。若 L2 尚无该页且能取得写槽，立即提交[异步备份](compute.md#主机与显存之间的传输) |
| L1 需要新页 | 按[本卡的 LRU 顺序](#l1-淘汰顺序)回收。原页已打包后即可复用显存，L2 副本继续独立存活 |
| L2 已满 | 先回收中断的写入，再按[分段 LRU](#l2-分段-lru)选择可替换的叶页。跳过持锁页、新页的父页及仍有子页的前缀 |
| 候选页都被占用 | 跳过本次剩余备份，推理继续。后续 L1 命中可以补写已缺失的主机副本 |
| 一个前缀超过整个 L2 | 优先保留能放下的前部完整页，后续页只留在 L1 |
| 请求结束、被抢占或取消 | 由调度器释放本卡引用，已发布的主机页仍可由其他 Worker 复用 |

例如 L2 共 2 页，原有 `AB`。新前缀 `XY` 写入时，先以 `X` 替换 `B`，再以 `Y` 替换已成为叶子的 `A`。如果 GPU 0 仍有 `AB`，该卡可以直接使用它并尝试补写 L2。若另一张卡既无本地命中也无主机副本，就从头计算。

### L2 分段 LRU

各 Worker 在 CPU 上共同维护 L2 的分段 LRU（SLRU）。**试用段**接收新备份的叶页，**保护段**保留从 L2 读过的叶页。两段共用主机页池，晋升和降级只更新索引，KV 数据留在原槽。

| 事件 | 叶页的处理 |
|---|---|
| Worker 从 L2 取得读租约 | 连续命中的末页若为试用段叶页，将其晋升到保护段。已在保护段的页只刷新访问时间 |
| 查重或本卡 L1 命中 | `contains()` 只查询，重复备份命中就绪页时刷新时间。两者都不触发晋升 |
| 保护段超出上限 | 将保护段最久未用的叶页降到试用段，刷新其访问时间 |
| 需要替换就绪页 | 先查试用段，没有可替换的叶页时再查保护段。段内优先淘汰最久未用的页，时间相同优先淘汰深页。新页不继承旧页的复用标记 |

保护段的上限为 L2 总页数的 75%，向下取整。8 页的主机池最多保护 6 个叶页，只有 1 页时不晋升。父页有子页期间不参与淘汰，也不占保护段名额。最后一个子页离开后，父页按原有复用标记重新参与排序。

例如，L2 有 4 个槽。GPU 0 写入 `AB`，GPU 1 从 L2 读取 `AB`，此时 `A` 有子页，`B` 晋升到保护段。随后依次写入 `AC`、`AD` 和 `AE`，最后一次写入淘汰试用段中最旧的 `C`。如果目标 GPU 只剩 `A`，下次请求 `AB` 时仍能从 L2 恢复 `B`。

### 跨进程标识与并发

[Sequence.storage_keys()](../src/data/sequence.py) 为完整页计算链式键。首键只依赖本页 token ID，之后每次对上一页 32 字节键和本页小端 int32 token ID 计算 BLAKE2b 摘要。前文不同的相同尾页得到不同键。Router 生成输入页键并随请求发送，Worker 仅需为后续新写满的页扩展键列表。本卡 Radix 仍使用 token ID 元组。

[EngineConfig.cache_id](../src/control/config.py) 根据模型真实路径、权重文件元数据、模型配置、页形状、精度、格式版本和 `cache_namespace` 隔离共享池。同一模型的相对路径、绝对路径与符号链接共用标识。同一标识的页数或页大小不匹配会拒绝启动，避免调整其他进程已经映射的区域。

[PageStore](../src/data/cache/page_store.py) 在共享目录中预分配三个映射。`pages.bin` 保存 KV，`index.bin` 为每个槽记录页键、父键、深度、最近访问时间、复用标记和状态，`prefix.bin` 保存可重建的[共享前缀索引](#共享前缀索引)。只有 KV 数据需要注册为锁页内存。Router 只维护[各卡的 L1 目录](router.md#前缀亲和度与负载)，无需映射 L2。

1. 分配器在短临界区内查重并选择槽位。相同页已有副本或正在写入时，其他卡无需再复制。
2. 写入者独占槽并标记 `WRITING`。下载完成后转换为共享锁，发布 `READY`。传输期间不持有全局分配锁。
3. 读者按键查找槽位，取得共享锁后再次核对完整键和状态。多个进程可以同时读取同一页，H2D 完成后由回调释放锁。
4. 写入中断的页不能被读取。进程退出后，系统释放槽锁，下一次分配可以回收失去写入者的槽。

### 共享前缀索引

[PageIndex](../src/data/cache/page_index.py) 在所有 Worker 间共享一张开放寻址哈希表。取页键前 8 字节确定起始桶，遇到冲突就向后探测并比较完整键。删除时将探测路径经过空位的条目向前移动，避免频繁淘汰后堆积删除标记。设 L2 有 `N` 个槽，表中有 `4N` 个桶。每个槽最多贡献本页和父页两个键，装载率不超过 50%。单页查找和查重平均为 `O(1)`。16,384 个槽对应的 `prefix.bin` 约为 3.02 MiB，所有 Worker 共用一份。

每个键记录物理槽号和直接子页数。子页从预留时就保护父页，写入失败或被替换时撤销计数。即使父页的传输失败，只要子页仍在，表中就保留父键和计数。后续补回父页时，它会继续受子页保护。

两个共享最小堆从同一个定长数组的两端向中间增长。第一个堆依次排列空槽、写入中、试用段叶页和内部页。第二个堆只存保护段叶页。每个物理槽在数组中只出现一次，分段边界在 `prefix.bin` 中占 8 字节。单次堆调整为 `O(log N)`。

读者在持有页锁时更新命中页的访问时间，并为末尾叶页记录复用标记。分配锁空闲时立即更新堆，忙时直接返回，由分配器查找候选页时补做调整。锁冲突和待处理的晋升会增加查找可用槽时的工作量。

### 缓存生命周期

| 操作 | L1 显存 | L2 主机内存 |
|---|---|---|
| `reset_kv()` | 清空本卡或 DP 组各卡的前缀索引，保留页池 | 保留已发布的页 |
| 关闭引擎，未指定 `host_cache_dir` | 释放显存页池 | 清理 `/dev/shm` 下的临时目录 |
| 关闭引擎，显式指定 `host_cache_dir` | 释放显存页池 | 保留目录，其他引擎可以按相同模型和命名空间继续复用 |

建议将 `host_cache_dir` 设为有足够空间的 tmpfs 目录，例如 `/dev/shm/forge`。手动清理共享目录前，先关闭所有使用它的引擎。新任务需要隔离缓存时，可设置不同的 `cache_namespace`。

所有使用者退出后，首个重新打开该目录的 Worker 从 `index.bin` 重建 `prefix.bin` 并恢复各页的分段，后续 Worker 直接挂接。进程更新索引期间会设置未完成标记。若该进程异常退出，下一位读者或写入者取得分配锁后会重建索引。若写入者仍持锁，读者直接查表并在页锁内复核，不等待分配锁。

**升级已有主机池时，先关闭使用该目录的旧 Worker。** 复用标记使用 `FORGEKV2` 记录原有的一个填充字节，原有 KV 可以继续使用，旧版叶页从试用段开始。

### 缓存统计

`engine.flush_cache()` 等待此前已提交的备份和恢复完成，适合测试和观测。正常请求只读取已就绪的页。单卡返回字典，DP 按 rank 返回字典列表。DP 的 `host_ready` 在全部 Worker 刷新后从共享池采样一次，各卡显示同一个值。其余计数按进程累计，可跨卡求和。

| 字段 | 含义 |
|---|---|
| `host_ready` | 当前共享池中 `READY` 页数，最大为 `host_kv_blocks` |
| `host_writes` | 该 Worker 成功发布到 L2 的页数 |
| `host_reads` | 该 Worker 从 L2 提交上传的页数 |
| `host_evictions` | 分配新写槽时直接替换的已就绪页数 |
| `backup_dropped` | 候选页都被占用时跳过的备份页数。重复页和超出单前缀深度上限的页不计入 |

评估复用收益时，还要比较[恢复与重算耗时](router.md#服务时间标定)。`host_reads` 增加意味着更多页从主机传到显存，节省的 Prefill 时间能否抵消传输开销取决于模型和负载。

## 缓存验证

### 冷热分支测试

[冷热分支测试](../tests/test_host_cache.py) 用预设的 KV 数据复现[分段 LRU 示例](#l2-分段-lru)。CPU 用例验证淘汰顺序，双卡用例还会经过真实的显存和主机内存传输。两者都不加载模型。

```bash
python -m unittest tests.test_host_cache.HostCacheTest.test_shared_hot_suffix_survives_one_off_siblings
CUDA_VISIBLE_DEVICES=0,1 python -m unittest tests.test_host_cache.HostCacheTest.test_cross_gpu_hot_suffix_survives_one_off_siblings
```

### L2 索引基准

[索引基准](../benchmarks/host_index.py) 在 `/dev/shm` 中用 64 字节模拟页，按每条前缀 8 页填满池。另一个独立打开的句柄测量未命中查询、重复命中查询、连续 4 页加锁再释放，以及满池替换并发布一页。各列为 7 组测量的单次平均耗时中位数，单位为微秒。测量只覆盖 CPU 索引和页锁，不含模型计算与 KV 搬运。

```bash
python -m benchmarks.host_index
```

### 双卡前缀复用基准

[双卡回放](../benchmarks/kv_cache.py) 每轮更换第一个 token，先清空各卡 L1，保留固定大小的共享 L2。输入共 1,056 个 token，前 1,024 个构成 4 个完整页。脚本交替选择来源卡，核对冷算、跨卡恢复和本卡命中的首个贪心输出，并检查主机页数、读写与淘汰计数。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.kv_cache --rounds 4 --enforce-eager
CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.kv_cache --rounds 4 --enforce-eager \
    --host-kv-blocks 2 --auto-route
```

第二条命令在空闲时验证 L1 亲和度，再给原卡增加 Decode 负载并触发[热点分流](router.md#热点检测)。2 页主机池每轮只恢复前 512 个 token，后 544 个由目标卡计算。算上两轮预热，6 轮共写入 12 页、读取 12 页、淘汰 10 页，最终保留 2 页。
