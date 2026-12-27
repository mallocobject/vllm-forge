# Qwen3 前向执行

`run.py` 默认在 CUDA 上按调度结果选择执行方式。调度器决定本轮的真实请求，图回放使用固定大小的桶，返回结果时移除补齐行。

| 本轮请求 | 执行方式 |
|---|---|
| 纯 Decode | 向上选择最小可用桶，回放 CUDA Graph。默认桶为 1、2、4、8、16、32 |
| 纯 Prefill、分块 Prefill、混合批次 | 共用 `torch.compile(fullgraph=True, dynamic=True)` 的模型前向 |
| CPU 或开启 `enforce_eager` | Eager |

## 请求队列和 Decode 槽位

| 调度结构 | 请求状态 | 何时离开 |
|---|---|---|
| `prefill_queue` | 等待 Prefill，含未处理完的分块和被抢占后需要重算的请求 | 最后一块完成采样后，结束或进入候补队列 |
| `decode_ready_queue` | 已完成 Prefill，持有自己的 KV 页和已确认的最后一个 token | 按先进先出顺序补入空槽 |
| `decode_batch` | 占用 Decode 槽位的活跃请求，按行排列 | 达到生成上限、遇到 EOS、被取消或被抢占 |

`max_num_seqs` 限制同时接纳的请求数，候补也占用名额和 KV 页。`max_decode_seqs` 单独限制 Decode 槽位数，默认等于 `max_num_seqs`。每轮还受 token 预算限制。下面的命令允许四条请求一起完成 Prefill，前三条进入 Decode，第四条等待空槽。

```bash
python run.py --batch --temperature 0 --max-num-seqs 4 --max-decode-seqs 3
```

调度器优先补空槽，候补不够时才收缩。已知生成上限时，ZOS 可以提前安排顶替。若 B 的 EOS 在下一轮已提交后才确认，已提交的 B 行会被丢弃，D 从下一次可提交的前向开始顶替。候补跨页时先尝试为整批预留 KV 页。如果回收待释放的页后仍无法分配，则保留候补顺序，等待本轮结果确认后重新调度。

## 输入缓冲区

纯 Decode 使用独立的 `DecodeInputs`，包括 Eager 批次。Prefill 和混合批次使用 `BatchBuilder`，按实际 token 数打包变长输入、累计长度和页表。分流依据是调度类型，单 token 的 Prefill 仍使用通用缓冲区。

纯 Decode 每行只处理一个 token，省去变长 Attention 使用的 `cu_seqlens_q` 和 `cu_seqlens_k`。首次组批和布局变化时，CPU 计算位置和物理槽位，交替使用两块固定页内存，复用前等待各自的复制事件。每次构建的输入一次性异步复制到 GPU。存在随机采样时，在同一次复制中追加采样参数和行顺序。ZOS 批次稳定时，GPU 可以直接复用并更新已有输入。

## 纯 Decode 的 ZOS 异步调度

CUDA 默认开启 ZOS。可通过命令行 `--no-zos`、配置文件 `zos: false` 或 Python 接口 `EngineConfig(..., zos=False)` 关闭。命令行 `--zos` 和 `--no-zos` 优先于 YAML。启动日志会显示实际生效的状态。

只有调度器选出的纯 Decode 批次才进入 ZOS。Prefill、分块 Prefill 和混合批次都使用常规执行路径，批次结束时不提前提交 Decode。即使 Prefill 只处理一个 token，也遵循这一规则。引擎最多提前提交一轮 Decode。每次 `step()` 返回本轮确认的请求和有效 token 数，提前计算的部分在下次确认时才计入。

1. 前向和采样后，GPU 保留采样 ID，并异步复制到两块轮换使用的固定页内存之一。每块缓冲区有独立的完成事件。
2. CPU 根据已知长度为下一轮预留 KV 页，记录输入位置和上一轮的采样行号。此时 `Sequence.token_ids`、已确认的 KV 长度和已发布前缀保持不变。
3. GPU 在下次回放覆盖采样缓冲区之前，先把真实 ID 写入下一轮输入。CPU 提交前向后只等上一轮的回读事件，随后追加真实 token、检查 EOS 并发布已完成的 KV 页。

| 情况 | 下一轮如何获取输入 |
|---|---|
| 首轮纯 Decode | 从 CPU 已确认的 token 历史构建输入，初始化采样参数和页表 |
| Decode 行序、行数和页均未变 | 一个 Triton 核直接推进 GPU 上的 ID、位置、长度与物理槽位，复用页表和采样参数 |
| 跨页 | 预留下一页并刷新输入布局，行序一致时直接复制 GPU 上的 ID |
| 槽位顶替 | 从 A、B、C 变为 A、D、C 时，行映射为 `[0, -1, 2]`。CPU 把 D 的已确认 token 按位取反后放入输入缓冲区，Triton 核恢复 D 的 ID，并读取 A、C 的 GPU 采样结果。各行使用所属请求的页表和采样参数 |
| 缩批或换行 | 在输入 ID 区暂存上一轮的行号，GPU 按行取回对应样本。例如从 A、B、C 缩为 A、C 时使用 `[0, 2]`。只移动 token ID，各请求沿用自己的 KV 页 |
| 新 Prefill 可进入、存在未完成的分块、KV 不足或缺少对应样本 | 先确认已提交的结果，再恢复常规调度 |

### 延迟释放 KV 页

已知达到生成上限的请求不再提前提交，可以直接释放。遇到意外 EOS 或取消时，调度器立即移除对应的活跃请求。如果 GPU 还在使用它的页，调度器将请求和是否发布前缀的标记保存在 `deferred_free_queue` 中。该请求的页仍计入已占用空间。

以 B 在第 N 轮生成 EOS 为例，GPU 此时已经收到第 N+1 轮的 A、B、C。只要 KV 页足够，CPU 可以先提交第 N+2 轮的 A、D、C。D 直接使用自己的页。CPU 正常回读第 N+1 轮时，完成事件同时保证 B 的最后一次写入已结束。此时可以安全回收 B 的页，并丢弃 B 的额外样本。只发布截至第 N 轮已确认的完整前缀页，取消请求时不发布。额外的随机采样仍可能消耗随机数。

引擎最多提前一轮，同一轮待释放的请求共用一个回读事件，在事件复用前统一回收。若预留下一轮 KV 页失败且存在待释放请求，调度器先等待该事件、回收并重试。没有活跃请求和候补时，以及重置 KV 或关闭引擎时，也会等最后一轮写入完成。

### 常驻调度计划

稳定批次用 `ResidentPlan` 保存调度计划、请求顺序和可继续复用的步数。调度器在创建计划时计算各行写入本次预定位置后，当前页还剩多少槽位、请求还可生成多少 token，取所有行的最小值作为倒计时。比如一个 256 token 的页刚写完偏移 253，页内最多还能推进两次。

倒计时有效且行序相同时，CPU 复用请求列表、行映射、偏移和上下文长度数组。CPU 确认上一轮结果时逐行推进长度并检查 EOS。只有到达页边界或请求结束时才需要检查前缀发布。倒计时到期、行序变化、请求取消或新 Prefill 获得预算时，调度器重新评估下一步。重置 KV 和关闭引擎会清理常驻计划。

## Decode 图与页表

页表的列数限制单条请求能用多少页，每列保存的物理块编号仍可指向整个 KV 池。设 `max_model_len` 为 RoPE 缓存支持的位置数，Prefill、混合批次和 Decode 的输入缓冲区按以下上限分配。

```text
宽页表列数 = min(num_kv_blocks, ceil(max_model_len / block_size))
常规 Decode 页表列数 = min(宽页表列数, ceil(context_len / block_size))
```

例如 Qwen3-0.6B 支持 40960 个位置，块大小为 256，`context_len=2048`。如果 KV 池至少有 160 块，常规页表为 8 列，宽页表为 160 列。任一请求需要第 9 页时，整个 Decode 批次切到宽页表。两种布局复用同一块 GPU 输入存储，按批量桶和页表宽度分别捕获图。

入队时，提示保留最后 `min(context_len, max_model_len)` 个 token。生成可以超过 `context_len`，每条请求最多采样 `max_model_len - 提示长度 + 1` 个 token。最后一个有效位置仍可采样一次，采样结果无需再写入 KV。ZOS 也按这个上限停止提前提交。

每种布局中各张量的地址和步长固定。补齐行读取首个请求的有效页，`slot_mapping=-1` 禁止 KV 写入。补齐不会占用调度预算或分配新 KV 块。

图缓存的键为 `(桶大小, 页表宽度, 是否在图内推进输入)`。两种图共用固定地址的输入、logits 和贪心 token ID 缓冲区，回放后只取真实行。

| 图类型 | 使用条件 | 图内操作 |
|---|---|---|
| 普通 Decode | 首轮、跨页、收缩、槽位顶替、含随机采样或关闭 ZOS | 模型前向、LM Head、逐行 `argmax` |
| ZOS 稳定贪心 Decode | 调度器允许原地推进，且所有行均为贪心采样 | `advance_decode`、模型前向、LM Head、逐行 `argmax` |

稳定图先读取上一轮的贪心 ID，更新输入 ID、位置、上下文长度和物理槽位，再将新结果写回同一地址。`advance_decode` 根据当前的 `slot_mapping` 跳过负槽位，因此 6 条和 8 条请求可以复用同一张 8 行图。

含随机采样的稳定批次独立提交输入推进核，使用普通图，在图外处理 logits 并复用图内的贪心 ID。CPU 调度、KV 页管理和异步回读始终在图外执行。

`max_num_seqs` 必须是 2 的幂。桶从 1 开始逐次翻倍，直到 `max_num_seqs`。例如上限为 64 时，33 至 64 条请求共用 64 行图。`max_num_batched_tokens` 和 `max_decode_seqs` 只限制实际调度量，不改变捕获的桶。

[启动时](memory.md#启动流程)引擎在正式 KV 池上按桶从大到小捕获，每个桶先捕获宽页表，再捕获常规页表。宽度相同时只捕获一种布局。捕获用的输入只读第 0 页，所有槽位均设为 -1，不占用请求或写入 KV。关闭 ZOS 时仅捕获普通图。

首轮 Decode 直接回放。各桶共享图内存池，同一 Runner 在同一推理流上串行执行，在下一次回放前消费输出。`reset_kv()` 保留 KV 地址与已捕获的图，`close()` 释放它们。

## Prefill 和混合批次

编译路径的 `forge::paged_prefill` 在运行时读取 `ForwardContext`，与 Eager 共用以下读写逻辑。

| 批次 | KV 写入 | FlashAttention 读取 |
|---|---|---|
| 启动预热 | 跳过 | 本轮 K/V，`block_table=None` |
| 正式推理（纯 Prefill、分块 Prefill、混合批次） | 按 `slot_mapping` 写入分页池，跳过只读槽位 | 根据页表读取整段上下文 |

启动预热时触发首次编译。单 token 的 Prefill（例如完整前缀命中）可能单独触发编译。比较稳态性能时，在同一进程中预热需要测量的形状和桶。使用不同的补齐大小或页表宽度时，BF16 计算结果可能有小幅差异。

## 运行与验证

```bash
python run.py --batch --temperature 0 --max-new-tokens 12
python run.py --batch --no-zos --temperature 0 --max-new-tokens 12
python run.py --batch --temperature 0 --max-num-batched-tokens 7 --max-new-tokens 12
python run.py --batch --temperature 0 --max-num-batched-tokens 7 --max-new-tokens 12 --enforce-eager
python -m unittest discover -s tests -p test_execution.py -v
```

引擎接口可用 `EngineConfig(..., enforce_eager=True)` 切换到 Eager。CUDA 上的 Eager 仍可使用 ZOS。默认配置最多同时调度 32 条请求。命令行的 `--batch` 示例只包含四条请求。
