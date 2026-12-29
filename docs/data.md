# 数据模块

[项目入口](../README.md) · [计算模块](compute.md) · [控制模块](control.md)

`src/data/` 保存请求、批次和 KV 页。它向调度器提供页分配和回收接口，向计算模块提供设备张量及页表。数据模块可以独立导入，无需加载 Qwen3、分词器或 Triton 核。

## 请求记录

[Sequence](../src/data/sequence.py) 保存一条请求已确认的 token 历史。相同提示的两条请求有独立的身份和生命周期，允许共享已发布的完整 KV 页。

| 字段 | 含义 |
|---|---|
| `status` | [请求阶段](control.md#请求阶段)，由调度器更新 |
| `token_ids`、`num_tokens` | 提示和已确认的输出 ID，以及两者的总长度 |
| `num_prompt_tokens`、`num_completion_tokens` | 提示长度和已生成长度。抢占时二者保持不变 |
| `num_cached_tokens` | 当前用于调度的 KV 进度。完整前缀命中时临时退一位，以便回放最后一个查询 |
| `num_scheduled_tokens` | 常规调度本轮处理的长度。提前提交的 Decode 使用批次自己的长度快照 |
| `num_prefix_tokens` | 分配时命中的只读前缀长度 |
| `block_table`、`num_published_blocks` | 逻辑页到物理页的映射，以及已经处理过前缀发布的完整页数 |

常规调度仅在 `num_scheduled_tokens > 0` 且 `num_cached_tokens + num_scheduled_tokens == num_tokens` 时采样。假设 4 个提示 token 已产生 1 个输出，此时请求被抢占。重算前 4 个 token 后仍需再处理已有的第 5 个 token，才能产生新输出。

## 批次数据

[batch.py](../src/data/batch.py) 定义三个模块交换的批次记录。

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

### 淘汰顺序

空闲页按 FIFO 分配。用完空闲页后，从 LRU 队首寻找最早释放的可淘汰页。引用命中页时，它退出 LRU。最后一个引用释放后，仍可复用的页加入队尾。

同一请求从后向前释放页。[RadixTree.remove_leaf](../src/data/prefix/radix_tree.py) 每次只移除叶节点的最后一页，跳过分支节点和压缩边的中间页。即使取消短请求，也会保留通往已缓存后缀的路径。

在只有 4 页的池中先缓存 A，再同时处理 `AB` 和 `ABC`。两条请求各算一份 B，发布后树中只保留一份。请求结束后有 1 个空闲页，LRU 顺序为 C、B、A。新请求 `XY` 占用空闲页并淘汰 C。下次提交 `ABC` 时仍能复用 `AB`，只需计算 C。
