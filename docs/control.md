# 控制模块

[项目入口](../README.md) · [计算模块](compute.md) · [数据模块](data.md) · [路由模块](router.md)

控制模块负责引擎生命周期和每张卡的批次调度。单卡 [Engine](../src/control/engine.py) 直接调用[文本处理](router.md#文本与请求)并执行推理。多卡时，[路由模块](router.md)将准备好的请求发给目标卡，各卡独立运行 `TokenEngine`。[Scheduler](../src/control/scheduler.py) 组织批次、执行抢占并确认结果。[SchedulingPolicy](../src/control/scheduling_policy.py) 决定何时接纳 Prefill 及其预算。[DecodeSlots](../src/control/decode_slots.py) 维护候补顺序和活跃行号。调度、策略和槽位都可以单独在 CPU 上测试。

[请求阶段](#请求阶段) · [准入和槽位](#准入和槽位) · [Prefill 策略](#自适应-prefill) · [ZOS](#纯-decode-的-zos-异步调度) · [单机数据并行](#单机数据并行) · [重置与关闭](#重置与关闭)

## 请求阶段

[SequenceStatus](../src/data/sequence.py) 描述一条请求的生命周期。单个 token 的处理进度由[长度与页表](data.md#请求记录)表示。

| 阶段 | 进入时机 | 调度位置 |
|---|---|---|
| `WAITING` | 新请求入队，或被抢占后等待重算。首次 KV 分配失败时保持此状态 | `prefill_queue` |
| `PREFILL` | 第一次成功调度输入块，直到最后一块结果确认。分块之间保持此状态 | `prefill_queue` |
| `DECODE` | 最后一块 Prefill 采样后仍需继续生成。获得槽位不会改变阶段 | `decode_slots.ready` 或 `decode_slots.active` |
| `FINISHED` | 达到生成上限、命中有效 EOS 或被取消 | 离开调度队列。GPU 可能仍持有尚待回收的页 |

```mermaid
stateDiagram-v2
    [*] --> WAITING
    WAITING --> PREFILL: 首块调度成功
    PREFILL --> PREFILL: 还有未处理的输入
    PREFILL --> DECODE: 已采样且继续生成
    PREFILL --> FINISHED: 满足停止条件或取消
    DECODE --> DECODE: 继续生成
    DECODE --> FINISHED: 满足停止条件或取消
    WAITING --> FINISHED: 取消或生成上限为零
    PREFILL --> WAITING: 回收部分 KV
    DECODE --> WAITING: 抢占
    FINISHED --> [*]
```

例如，输入 600 个 token，每轮预算 256，没有前缀命中，生成上限为 3。下表按 `step()` 返回时的 CPU 确认结果记录。

| 时刻 | 本轮计算的 token 数 | 已确认 KV 长度 | 已生成 token 数 | 阶段 |
|---|---:|---:|---:|---|
| 入队 | 0 | 0 | 0 | `WAITING` |
| 第 1 轮 | 256 | 256 | 0 | `PREFILL` |
| 第 2 轮 | 256 | 512 | 0 | `PREFILL` |
| 第 3 轮 | 88 | 600 | 1 | `DECODE` |
| 第 4 轮 | 1 | 601 | 2 | `DECODE` |
| 第 5 轮 | 1 | 已释放 | 3 | `FINISHED` |

初次处理提示时，最后一块 Prefill 产生首个输出 token。若 `max_tokens=1` 或首个 token 命中有效 EOS，请求从 `PREFILL` 直接进入 `FINISHED`。完整前缀命中仍需回放最后一个 query 取得 logits，这一步也属于 `PREFILL`。

`max_tokens=0` 的请求在入队时直接结束，不分配 KV 或运行模型。`generate()` 不产出 token，`generate_batch()` 在对应位置返回空字符串。

入队时提示保留最后 `min(context_len, max_model_len)` 个 token。输出可以超过提示截断上限 `context_len`，但最多采样 `max_model_len - 提示长度 + 1` 个 token。最后一个有效位置仍可采样一次。

## 准入和槽位

| 参数 | 默认值 | 约束 |
|---|---:|---|
| `max_num_seqs` | 32 | 同轮接纳的总请求数上限。活跃、候补和本轮 Prefill 共用，必须是 2 的幂 |
| `max_decode_seqs` | 跟随 `max_num_seqs` | 活跃 Decode 行数上限，可取 1 到 `max_num_seqs` 的任意整数 |
| `max_num_batched_tokens` | 4096 | 一轮最多实际处理多少个 token。每个参与本轮的 Decode 消耗 1 个，候补不消耗 |

调度器先按 FIFO 填充空槽，为可执行的 Decode 预留 KV，再按[调度策略](#自适应-prefill)从队首接纳 Prefill。每批只有最后一条 Prefill 可能被分块，每条请求只为实际计算到的位置申请 KV 页。

例如，4 条请求 A、B、C、D 同时完成 Prefill，槽位上限为 2。它们都处于 `DECODE`。下面先看没有在途批次的情况。

| 事件 | 槽 0 | 槽 1 | 候补顺序 |
|---|---|---|---|
| 首次分配 | A | B | C、D |
| A 结束 | C | B | D |
| 取消 D | C | B | 空 |
| C 结束 | B | 空 | 空 |

候补保留自己的 token 和 KV。空槽优先由队首候补原位接替，没有候补时由活跃末行补位。`slot_of(seq)` 返回当前 CPU 行号，没有槽位时返回 `None`。槽号 0 是有效行。`scheduler.decode_batch` 和 `scheduler.decode_ready_queue` 提供只读快照。

下面的示例使用一个 Decode 槽位。两条请求都生成三个 token，第二条在第一条结束前只有候补资格。

```python
from src import Engine, EngineConfig, SamplingParams

config = EngineConfig(
    model="models/Qwen3-0.6B", num_kv_blocks=8, max_num_seqs=2, max_decode_seqs=1
)
with Engine(config) as engine:
    params = SamplingParams(max_tokens=3, ignore_eos=True)
    requests = [engine.add_request(text, params) for text in ("你好", "Hello")]
    slots = engine.scheduler.decode_slots
    while not engine.scheduler.is_finished:
        engine.step()
        print([(seq.status.name, slots.slot_of(seq)) for seq in requests])
```

## 自适应 Prefill

默认开启自适应 Prefill。混合批次会中断纯 Decode 的 CUDA Graph 回放和 ZOS 连续提交，因此调度器会合并短请求，并根据实际参与计算的 Decode 行数限制每轮 Prefill 的工作量。

| 本轮 Decode 行数 | Prefill token 预算 | Prefill 请求数上限 |
|---|---|---|
| 0 | 全部预算 | 剩余名额 |
| 1～16 | 剩余预算与 1024 的较小值 | 最多 8 条，受剩余名额限制 |
| 17 及以上 | 剩余预算与 512 的较小值 | 最多 8 条，受剩余名额限制 |

例如，8 条 Decode 正在运行，同时到达 16 条长度为 32 的输入。在默认配置且 KV 页充足时，两个混合批次就能完成这 16 条 Prefill，每批处理 256 个输入 token。

可通过 `--no-adaptive-prefill`、配置文件中的 `adaptive_prefill: false` 或 `EngineConfig(..., adaptive_prefill=False)` 关闭。关闭后跳过合并等待，混合批次最多接纳一条 Prefill，可使用本轮剩余的全部 token 预算。命令行 `--adaptive-prefill` 可覆盖配置文件重新开启。

### 短请求合并

一批 Prefill 处理完且队列清空后，调度器最多等待两轮纯 Decode 来合并短请求。即使没有新请求，每次确认纯 Decode 也会消耗一轮等待时间。队列仍有积压或没有 Decode 可执行时，下一轮直接继续处理 Prefill。

满足以下任一条件时提前结束等待。

- 队列达到 4 条或足以填满剩余名额。
- 输入总长度达到本轮 Prefill 预算。判断时最多查看 3 条请求的原始长度，实际执行时按扣除前缀命中后的计算量消耗预算。
- 队首请求已分块或需要回放已生成的 token。

等待合并可能增加单条短请求的首 token 延迟。两轮只限制主动等待时间，名额或 token 预算耗尽、前面还有其他请求时，实际等待可能更长。

### 常规调度和 ZOS 共用决策

`schedule()` 和 `lookahead()` 都通过 `SchedulingPolicy.plan_prefill()` 取得本轮或下一轮的计划。它依次计算 `prefill_budget()` 和 `prefill_limit()`，再由 `should_prefill()` 判断是否执行。没有可用名额、没有剩余预算或仍在等待合并时，策略返回 `None`。策略只读队列，实际分配 KV 和安排请求由常规调度完成。

常规调度根据本轮选中的 Decode 行数扣减 token 预算。ZOS 根据已知的长度上限扣除将结束的行，再预测候补补位。候补始终占用准入名额，只有即将执行的行消耗 token 预算。即使能够复用常驻计划，只要下一轮应该接纳 Prefill，ZOS 就停止预排。

例如，刚完成一批 Prefill 后到达一条短请求，有足够空位且输入较短。当前的两轮合并窗口按下表推进。

| 当前轮 | 本轮开始时剩余等待轮数 | ZOS 的判断 | 本轮确认后 |
|---|---:|---|---|
| 第 1 轮纯 Decode | 2 | 预计还剩 1 轮，可以提前提交第 2 轮 | 还剩 1 轮 |
| 第 2 轮纯 Decode | 1 | 预计等待结束，停止预排 | 还剩 0 轮 |
| 第 3 轮混合批次 | 0 | 常规调度接入 Prefill | 若队列清空，重新开启两轮窗口 |

预判不会修改计数，只有 `postprocess()` 确认结果时才调用 `policy.commit()`。关闭 ZOS 后沿用相同规则。已提交的 Decode 仍需执行完，预排之后才到达的新请求和意外 EOS 会在下一次决策中体现。

### 对照实验

在项目根目录运行[单卡回放](../benchmarks/prefill.py)。同一个引擎先预热两种策略，再用相同的输入和输出长度成对交替运行。加上 `--no-zos` 可以单独观察关闭预排时的行为。`--output` 向指定文件追加每次回放的数据。

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.prefill --rounds 16 --output /tmp/prefill.jsonl
```

每次回放先完成背景请求的 Prefill，再计时 40 轮。前两轮为纯 Decode，新请求从第 3 轮起按指定轮次到达，每条生成 16 个 token。固定使用 48 个 KV 块，首个输入 token 互异，贪心采样并忽略 EOS。该回放使用按轮次到达的合成请求，不能代表固定请求速率下的服务延迟。

| 输出 | 含义 |
|---|---|
| `mixed`、`ahead` | 含 Prefill 的混合轮数、已提前提交下一轮 Decode 的轮数，分别取各次回放中位数 |
| `tok/s` | 计时段所有输出 token 数除以用时，取各次回放中位数 |
| `TTFT` | 新请求从入队到首个 token 被 CPU 确认的时间，合并请求统计分位数 |
| `ITL` | 持续生成的背景请求相邻两次输出的间隔，同轮共享一次计时，合并轮次统计分位数 |
| `differing-sequences` | 两种调度在同组输入下生成的 token 序列不完全相同的请求数，每对只计一次 |

混合批次和纯 Decode 走不同的计算路径。即使使用贪心采样，批次形状和低精度舍入也可能改变分数接近时的选择。回放会核对输出长度、Prefill 工作量、请求结束和资源释放，并单独列出输出差异。

## 抢占与取消

调度器因 KV 不足无法推进 Decode 且无 Prefill 可执行时，先尝试回收队首分块 Prefill 的 KV，再抢占最新候补，最后才考虑活跃末行。至少保留一条活跃请求尝试推进。若仍然没有可执行工作，`Engine.step()` 报告 KV 容量不足。

- `scheduler.preempt(seq)` 负责移除相应槽位或候补位置、释放 KV 并回到 `WAITING`。已经在 Prefill 队列中的请求保留位置。被抢占的 Decode 优先回放，若队首有持有 KV 页的分块 Prefill，则排在它之后，避免两者相互等待。回放覆盖提示和已生成的历史，直到追上 `num_tokens` 才能再采样。
- `scheduler.cancel(seq)` 可以结束任意未完成的请求。取消后不再接受额外的采样，也不发布新的前缀页。重复取消已结束的请求没有副作用。

## 纯 Decode 的 ZOS 异步调度

CUDA 默认开启 ZOS。可通过命令行 `--no-zos`、配置文件 `zos: false` 或 Python 接口 `EngineConfig(..., zos=False)` 关闭。命令行 `--zos` 和 `--no-zos` 优先于 YAML。启动日志会显示实际生效的状态。

只有调度器选出的纯 Decode 批次才进入 ZOS。Prefill、分块 Prefill 和混合批次都使用常规执行路径，批次结束时不提前提交 Decode。即使 Prefill 只处理一个 token，也遵循这一规则。引擎最多提前提交一轮 Decode。每次 `step()` 返回本轮确认的请求和有效 token 数，提前计算的部分在下次确认时才计入。

1. 前向和采样后，GPU 保留采样 ID，并异步复制到两块轮换使用的固定页内存之一。每块缓冲区有独立的完成事件。
2. CPU 根据已知长度为下一轮预留 KV 页，记录输入位置和上一轮的采样行号。此时 `Sequence.token_ids`、已确认的 KV 长度和已发布前缀保持不变。
3. GPU 在下次回放覆盖采样缓冲区之前，先把真实 ID 写入下一轮输入。CPU 提交前向后只等上一轮的回读事件，随后追加真实 token、检查 EOS 并发布已完成的 KV 页。

有关回放、跨页及换桶的计算细节见[GPU 输入更新](compute.md#gpu-输入更新)。

### 预排与提交

调度器根据剩余长度预排下一轮的行序。对已知将结束的请求，`plan_replacements()` 可以提前安排候补。`source_rows` 的非负值指向上一批采样行，`-1` 表示候补使用自己的已确认 token。预排阶段不移除候补。预留 KV 失败时保留原队列，恢复常规调度。

GPU 提交成功后，CPU 先确认上一轮的结果，再由 `DecodeSlots.commit()` 将存活请求调整到已提交的行序。遇到意外 EOS 或取消，CPU 槽位和 GPU 上已经提交的行可能短暂不同。调度器丢弃失效行的结果。

### 延迟释放 KV 页

如果第 N 轮确认时，[Radix 去重](data.md#radix-并发去重) 将完整页替换为已有的共享页，第 N+1 轮可能已使用旧页表提交。调度器更新 CPU 页表，将被替换的物理页记入 `deferred_blocks`，直到第 N+1 轮回读事件完成才回收。下一次提交仍复用 GPU 上的采样结果，但重新构建调度计划和输入页表，随后恢复常规增量更新。

已知达到生成上限的请求不再提前提交，可以直接释放。遇到意外 EOS 或取消时，调度器立即移除对应的活跃请求。如果 GPU 还在使用它的页，调度器将请求和是否发布前缀的标记保存在 `deferred_free_queue` 中。该请求的页仍计入已占用空间。

以 B 在第 N 轮生成 EOS 为例，GPU 此时已经收到第 N+1 轮的 A、B、C。只要 KV 页足够，CPU 可以先提交第 N+2 轮的 A、D、C。D 直接使用自己的页。CPU 正常回读第 N+1 轮时，完成事件同时保证 B 的最后一次写入已结束。此时可以安全回收 B 的页，并丢弃 B 的额外样本。只发布截至第 N 轮已确认的完整前缀页，取消请求时不发布。额外的随机采样仍可能消耗随机数。

引擎最多提前一轮，同一轮待释放的请求共用一个回读事件，在事件复用前统一回收。若预留下一轮 KV 页失败且存在待释放请求，调度器先等待该事件、回收并重试。没有活跃请求和候补时，以及重置 KV 或关闭引擎时，也会等最后一轮写入完成。

### 常驻调度计划

稳定批次用 `ResidentPlan` 保存调度计划和可继续复用的步数，行序直接取自计划中的请求列表。调度器在创建计划时计算各行写入本次预定位置后，当前页还剩多少槽位、请求还可生成多少 token，取所有行的最小值作为倒计时。比如一个 256 token 的页刚写完偏移 253，页内最多还能推进两次。

倒计时有效且行序相同时，CPU 复用请求列表、行映射、偏移和上下文长度数组。CPU 确认上一轮结果时逐行推进长度并检查 EOS。常驻计划只在页边界或请求结束时需要检查前缀发布。倒计时到期、行序变化、请求取消或新 Prefill 获得预算时，调度器重新评估下一步。重置 KV 和关闭引擎会清理常驻计划。

## 单机数据并行

[DataParallelEngine](../src/control/dp/engine.py) 用 `spawn` 创建一个 [CPU Router](router.md#进程与消息) 和每张目标 GPU 对应的 [Worker](../src/control/dp/worker.py)。Router 与 Worker 是同级子进程，客户端统一管理它们的启动和回收。Router 异常退出时，客户端仍能关闭各个 GPU 进程并唤醒等待结果的调用方。

客户端将请求与 `Generation` 关联，提交后等待[选卡结果](router.md#查看选卡结果)。批量请求可以连续发出，最后按输入顺序收集结果。客户端通过独立线程接收消息，用户回调可以继续提交新请求。

每个 Worker 持有自己的模型副本、L1、调度器和 CUDA Graph。它接收带有[恢复预算](router.md#恢复预算)的请求，在两次 `TokenEngine.step()` 之间处理新请求和取消消息。前缀、Prefill 进度或活跃 Decode 行数发生变化时才上报调度信息，稳定的 Decode 无需等待 Router 逐轮确认。请求从准入到结束在选中的卡上执行。

## 重置与关闭

- 单卡通过 `engine.memory_plan.num_blocks` 查看实际页数，DP 通过 `engine.memory_plans[rank].num_blocks` 查看各卡的页数。调用方传入的配置保留原值。
- `Engine.reset_kv()` 取消单卡当前请求，清空本卡前缀索引和块分配记录，保留模型、物理 KV 存储、输入缓冲区与已捕获的图。旧页面内容不会被逐字节擦除。
- `DataParallelEngine.reset_kv()` 要求所有请求结束或完成取消，随后清空各卡的本地索引和路由记录。两种重置都保留共享主机缓存。需要完全冷启动时可使用新的 `cache_namespace`。
- 提前停止流式推理时可显式调用生成器的 `close()`，释放该请求占用的块。批量生成遇到异常时也会清理该批未完成的请求。
- 退出 `with` 或显式调用 `engine.close()` 会同步设备、释放图和引擎持有的张量引用，再清理空闲的分配器缓存。`close()` 可重复调用。外部仍持有的张量和 CUDA 运行时资源可能继续占用显存。
