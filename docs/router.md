# 路由模块

[项目入口](../README.md) · [计算模块](compute.md) · [数据模块](data.md) · [控制模块](control.md)

[`src/router/`](../src/router/__init__.py) 负责把请求派给一张 GPU。它处理文本、统计每张卡的 L1 前缀和在途负载、识别热点并给出恢复预算。选定 GPU 后，由该卡的[调度器](control.md#准入和槽位)决定何时执行 Prefill 和 Decode。

[进程与消息](#进程与消息) · [文本与请求](#文本与请求) · [前缀亲和度与负载](#前缀亲和度与负载) · [热点检测](#热点检测) · [恢复预算](#恢复预算) · [查看选卡结果](#查看选卡结果) · [服务时间标定](#服务时间标定) · [并发基准](#共享前缀并发基准)

## 进程与消息

[控制模块](control.md#单机数据并行)管理客户端和 GPU Worker 的生命周期。一个 DP 组有一个独立的 CPU 进程运行 [RouterService](../src/router/service.py)。它按消息顺序更新路由状态，既不持有 GPU 物理页号，也不映射[共享主机页池](data.md#共享前缀索引)。

在项目内部，`src.router` 只依赖 `src.data`。[RouterConfig](../src/router/service.py) 只携带路由所需的配置，Worker 通过数据模块的记录传递容量。这样 Router 接收启动消息时无需导入控制模块或计算模块。

```mermaid
flowchart LR
    C["客户端<br/>DataParallelEngine"]
    R["CPU Router<br/>分词与反分词、L1 目录、负载、热点"]
    G0["GPU 0 Worker<br/>调度器、模型、L1"]
    G1["GPU 1 Worker<br/>调度器、模型、L1"]
    H["L2 共享主机页池"]
    C -->|文本或 token ID| R
    R -->|选卡结果、生成文本或 ID| C
    R -->|序列、页键、恢复预算| G0
    R -->|序列、页键、恢复预算| G1
    G0 -->|页变更、进度、输出 ID| R
    G1 -->|页变更、进度、输出 ID| R
    G0 <-->|异步备份和恢复| H
    G1 <-->|异步备份和恢复| H
```

| 时机 | 消息方向 | 传递的内容 |
|---|---|---|
| 启动 | 客户端 → Router | `RouterConfig` 包含分词器路径、词表大小、上下文上限、页长、前缀复用开关和 L2 页数。可附带耗时标定表 |
| 就绪 | Router ↔ Worker | Router 发出 EOS ID。Worker 回报 [MemoryPlan](../src/data/memory_plan.py)、模型位置上限、主机池路径和可选的标定标识。Router 核对位置上限与池路径，再将容量信息返回客户端 |
| 派发 | Router → Worker | [Sequence](data.md#请求记录) 携带 token ID、完整页键和 `RoutePlan` |
| 执行 | Worker → Router | `progress` 报告剩余 Prefill 工作、L1 页增删和活跃 Decode 行数。流式请求另发 `token` |
| 完成或取消 | Worker → Router | `result` 确认请求结束，Router 释放负载和反分词状态，并向调用方返回结果或确认取消 |

## 文本与请求

Router 加载一份模型分词器，启动时把 EOS ID 发给各 Worker。文本输入在 Router 转成 token ID，直接传入的 ID 跳过分词。单卡和 DP 共用[请求准备逻辑](../src/router/requests.py)，保留输入末尾最多 `min(context_len, 模型位置上限)` 个 token，限制生成长度。Router 校验输入 ID 并为完整页生成[链式键](data.md#跨进程标识与并发)。

- `submit()` 在 Router 校验并选卡后返回 `Generation`。`result()` 只返回新生成的 token ID。
- `generate_batch()` 连续提交请求，Router 在每条请求结束时反分词，客户端按输入顺序返回文本。
- `generate()` 为每个流使用独立的[增量反分词状态](../src/router/text.py)。如果一个字符跨多个 token，前面的片段可以为空字符串。
- `engine.tokenizer.encode()` 和 `decode()` 在 DP 模式下转发给 Router。单卡 `Engine` 直接在本进程使用分词器。

## 前缀亲和度与负载

[PrefixDirectory](../src/router/directory.py) 保存一张从完整页键到 GPU 位图的表。多个 GPU 命中同一前缀时只保存一份键。某卡淘汰页时清除对应位，最后一个副本离开 L1 后删除该键。仅存在于 L2 的页不进入路由目录。

匹配时从全部 GPU 开始，依次与各页位图求交集。某张卡首次缺页时就确定它的命中长度，后面的页不再计入。例如 `A` 在两张卡上，`B` 仅在 GPU 0，`C` 仅在 GPU 1。请求 `ABC` 在 GPU 0 命中 2 页，在 GPU 1 命中 1 页。

当 `max_tokens=0` 时，请求直接完成，不占用路由负载。其余请求由 [PrefixRouter](../src/router/router.py) 排除无法容纳 `输入长度 + max_tokens − 1` 个 KV 位置的卡。显式指定 `rank` 时也要通过容量检查。自动选卡采用 [LMetricPolicy](../src/router/policy.py)，参考 [LMETRIC 第 5 节](https://arxiv.org/pdf/2603.15202#page=8)。

```text
本次 Prefill = max(1, 输入长度 − 本卡 L1 连续命中长度)
分数 = (排队和分块处理中剩余的 Prefill token 数 + 本次 Prefill) × (在途请求数 + 1)
```

分数越低越优先。平分时依次优先本卡命中更多、在途请求更少、卡号更小的卡。完整命中仍需回放最后一次查询。共享 L2 的就绪状态、恢复预算和标定耗时都不参与评分。

Router 在派发前预留负载，后续提交可以看到在途请求。每个 Prefill 分块确认后，Worker 回报剩余 token 数，其中已经扣除了实际复用的页。进入 Decode 后只计请求数。抢占会重新计入待回放的 token，完成或确认取消后释放负载。在途请求包括等待、分块 Prefill 和 Decode。

例如输入 1,056 个 token，GPU 0 已缓存前 1,024 个，GPU 1 空闲且无本地副本。先忽略热点分流。

| GPU 0 已有 Prefill 积压 | GPU 0 在途数 | GPU 0 分数 | GPU 1 分数 | 选择 |
|---:|---:|---:|---:|---|
| 0 | 0 | 32 | 1,056 | GPU 0 |
| 0 | 2 | 96 | 1,056 | GPU 0 |
| 512 | 2 | 1,632 | 1,056 | GPU 1 |

最后一行中，若 L2 已有连续 4 页，GPU 1 只需上传 1,024 个 token 的 KV 并计算剩余 32 个。若 L2 为空，GPU 1 计算全部 1,056 个 token。两种情况派发时的评分相同。

### 单独验证选卡

下面的例子直接使用 `src.router`。两次查询都包含 1,056 个输入 token，GPU 0 持有前 4 页。第二次查询之前，先向 GPU 0 提交一条 512 个 token 的背景请求。

```python
from src.router import PrefixRouter

router = PrefixRouter([16, 16], block_size=256, host_slots=8)
keys = [b"A", b"B", b"C", b"D"]  # 用短键代替四个完整页的链式摘要
router.update(0, {}, dict.fromkeys(keys, True))
first = router.assign(1, keys, tokens=1056, max_tokens=1)
assert (first.rank, first.local_tokens, first.score) == (0, 1024, 32)
router.finish(first.rank, 1)

router.assign(2, [], tokens=512, max_tokens=1, rank=0)
second = router.assign(3, keys, tokens=1056, max_tokens=1)
assert (second.rank, second.restore_pages, second.score) == (1, 4, 1056)
router.finish(second.rank, 3)
router.finish(0, 2)
```

`assign()` 预留负载，`update()` 应用 Worker 的进度与页变更，`finish()` 释放该请求的剩余负载。[路由测试](../README.md#验证)覆盖前缀变更、分流、跨进程消息和异常退出。

## 热点检测

Router 参考[论文第 5.2 节](https://arxiv.org/pdf/2603.15202#page=11)维护最近 60 秒的自动选卡记录，数量上限为各卡页数之和。只有实际比较多张候选卡时才更新窗口。每条请求用最长 L1 命中的末页键归类，冷请求只计入总数。

1. 某个前缀的请求占比超过持有该最长前缀的候选卡占比，且有负载的持有卡连续赢得该前缀的 `2 × 持有卡数` 次评分时，尝试分流一次。
2. 首次分流只考虑在途请求更少、积压的 Prefill token 数不多于原卡的候选卡。选择其中分数最低的一张，记录 `route.hotspot=True`。
3. 若目标卡原本空闲，Router 会暂时记录它接收的热点键与请求数。首份进度回报之前，同一前缀的后续请求可继续分流到这张卡，条件是该卡在途数仍少于原卡、队列里全是这批分流请求，且平均预留 Prefill 长度不超过新请求在该卡上的预计长度。收到进度、结束通知或该热点过期后清除记录。

第三步处理连续到达的同前缀请求。以两张卡和 8 条同时到达的同长请求为例，原卡已持有前缀，另一张卡空闲。在 Worker 尚未回报时，路由可依次选择 `0、0、1、1、0、1、0、1`。每条请求仍按实际已知的 L1 命中量预留工作，上传或计算并发布前，GPU 1 的亲和度一直为零。显式指定 `rank` 时直接派往该卡。

## 恢复预算

每次派发把 [RoutePlan](../src/data/sequence.py) 附在请求上。它只含目标 `rank`、预计本地命中页数 `local_pages` 和最多允许上传的页数 `restore_pages`。页键由请求携带，物理页由工作进程自行分配。

`submit(..., max_restore_pages=n)` 限制整个请求累计从 L2 上传的完整页数。设为 0 时仍可复用 L1、备份新页。省略时，预算覆盖预计 L1 命中之后、主机池容量范围内的完整输入页。预算是上限，排队期间新就绪的页也可复用。

Worker 优先复用实际匹配的所有 L1 页。当整条输入无法一次放入剩余显存时，先预留首个 Prefill 分块需要的空间，避免恢复额外页阻塞准入。恢复从本卡命中前缀的下一页开始，遇到缺页或锁冲突就停止。

```text
计划终点 = local_pages + restore_pages
可上传页数 = max(0, min(restore_pages − 已上传页数, 计划终点 − 实际 L1 页数, 剩余显存页数))
```

例如，计划本地命中 2 页、最多上传 2 页。若准入时 L1 增至 3 页，只上传第 4 页。若 L1 只剩 1 页，最多上传第 2、3 页，第 4 页重新计算。同批后续请求可以直接使用先前请求已恢复的页。已经提交的上传会计入累计页数。即使后续页提交失败或请求被抢占，重试时也不会返还这部分预算。

## 查看选卡结果

把示例保存为项目根目录下的 `dp_example.py`，在两张可见 GPU 上运行。`spawn` 会在子进程中重新导入入口脚本。把引擎的导入和创建放在 `if __name__ == "__main__"` 内，避免 Router 随脚本加载 GPU 代码。示例先让 0 号卡发布 4 页，再观察自动选卡和指定 1 号卡时的上传量。

```python
import sys

if __name__ == "__main__":
    from src import DataParallelEngine, EngineConfig, SamplingParams

    config = EngineConfig(
        model="models/Qwen3-0.6B", enforce_eager=True,
        num_kv_blocks=16, max_num_seqs=4, host_kv_blocks=8,
    )
    ids = [10, 20, 30, 40] * 256 + [50] * 32
    sampling = SamplingParams(max_tokens=1, ignore_eos=True)
    profile = sys.argv[1] if len(sys.argv) > 1 else None
    with DataParallelEngine(config, dp_size=2, cost_profile=profile) as engine:
        engine.submit(ids, sampling, rank=0).result()
        engine.flush_cache()  # 让本例的 4 页在下次派发前全部就绪

        local = engine.submit(ids, sampling)
        print(local.result(), local.rank, local.route.local_tokens)  # 0 号卡，1024 token

        peer = engine.submit(ids, sampling, rank=1, max_restore_pages=2)
        print(peer.result(), peer.route.plan)
        print(peer.num_restored_pages, peer.num_host_tokens)  # 2 页，512 token
        print(peer.cost, peer.prefill_ms)  # 提供标定表时可对照估计和实测
        print(engine.routing_stats())
```

省略 `rank` 时自动选卡，显式编号按 `CUDA_VISIBLE_DEVICES` 中的顺序从 0 开始。`job.cancel()` 可取消未结束的请求。Router 或 Worker 异常退出后，等待中的调用会收到错误，需要关闭并重建引擎。

| 读取时机 | 字段 | 含义 |
|---|---|---|
| 派发时 | `job.route.plan` | 目标卡、预计 L1 命中页数、允许上传的页数 |
| 派发时 | `job.route.local_tokens`、`prefill_tokens` | 本卡预计命中长度，以及只扣除 L1 后预留的 Prefill 长度 |
| 派发时 | `job.route.queued_prefill_tokens`、`batch_size`、`active_decodes` | 选中卡在接收本请求前的 Prefill 积压、在途请求数、活跃 Decode 行数 |
| 派发时 | `job.route.score`、`hotspot` | 选中卡的分数、是否因热点分流 |
| 完成后 | `job.num_prefix_tokens`、`num_host_tokens` | 最近一次准入实际复用的总长度和其中从 L2 恢复的长度 |
| 完成后 | `job.num_restored_pages` | 跨多次准入实际上传的累计页数 |

`engine.routing_stats()` 直接读取 Router 的最新记录，按 rank 返回 `l1_pages`、`batch_size`、`queued_prefill_tokens`、`active_decodes` 以及自上次重置以来的 `dispatches` 和 `hotspot_redirects`。其中 `l1_pages` 只计入已发布的完整页。查看实际 L2 占用和传输量用 [flush_cache()](data.md#缓存统计)。

## 服务时间标定

[单卡标定脚本](../benchmarks/kv_cost.py) 在同一张 GPU 上交替测量重算、实际上传和本卡命中。每轮打乱顺序，校验命中长度和 Decode 行数，保留原始毫秒值。默认按起点、中点、终点组合命中长度，`--all-splits` 可测量所有完整页划分。

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.kv_cost --enforce-eager \
    --tokens 288 544 1056 --active-decodes 0 2 --rounds 7 --output /tmp/forge-cost.json
CUDA_VISIBLE_DEVICES=0,1 python dp_example.py /tmp/forge-cost.json
```

默认关闭计时，`job.prefill_ms`、`job.route.cost` 和 `job.cost` 均为 `None`。传入 `cost_profile` 后，Worker 开始计时，并在启动时上报[设备与模型标识](../src/control/dp/worker.py)。Router 只为模型、KV 格式、GPU 型号、PyTorch 版本、执行模式、分块预算和前缀后端均匹配的卡启用标定表。

选卡后，Router 用 [CostModel](../src/router/cost_model.py) 查找样本。输入长度、本地命中页数、上传页数和活跃 Decode 行数都一致时才返回耗时中位数。缺少对应样本时，耗时估计为 `None`，仍可读取 Worker 的实测值。

| 字段 | 含义 |
|---|---|
| `job.route.cost` | 派发时按预计 L1 命中、上传 0 页得到的重算基准 |
| `job.cost.service_ms` | 按首次采样对应的实际准入形状查得的中位数，已含上传、布局转换和剩余 Prefill |
| `job.cost.recompute_ms` | 保留相同 L1 命中并重算余下部分的中位数。缺少对照时为 `None` |
| `job.cost.savings_ms` | `recompute_ms − service_ms`，负值表示这组样本中恢复更慢 |
| `job.prefill_ms` | Worker 从首个已准入的 Prefill 步开始到首个采样结果的实测耗时，包含中途穿插的 Decode，排除分词、排队和进程间通信 |

## 共享前缀并发基准

用[双卡并发脚本](../benchmarks/dp_routing.py)对比固定送往原卡与自动路由。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.dp_routing --rounds 12 --enforce-eager
```

每轮预热一个 1,024 token 的前缀，随后连续提交 8 条长度为 1,056 的合成输入，每条贪心生成 8 个 token。两张卡各有 4 个请求槽，主机池共 8 页。两种策略交替运行，轮换原卡。计时从提交第一条请求到全部返回，排除预热和等待备份的时间。脚本检查所有请求的实际前缀命中，并检查另一张卡在整轮中仅需上传一份共享前缀。

| 输出 | 如何解读 |
|---|---|
| `owner`、`mode` | 持有热前缀的原卡编号，以及固定派往原卡（`owner`）或自动选卡（`auto`）的策略 |
| `local`、`peer` | 原卡和另一张卡各自接收的请求数。固定派发时为 8∶0，自动路由时观察分流比例 |
| `host_tokens` | 整轮从 L2 上传的 token 数。固定原卡时为 0，分流后应为 1,024。后续命中同一前缀的请求直接复用目标卡的 L1 |
| `burst_ms`、`median` | 每轮整批耗时及各策略的耗时中位数，单位为毫秒 |
| `output tokens/s` | 测量轮次的输出 token 总数除以总耗时。脚本使用已分词的输入，数值不含分词开销 |

动态组批会改变低精度运算的舍入，接近并列的 logits 可能选出不同 token。检查传输正确性时要保持批次布局一致，并对照[跨卡逐字节测试](../tests/test_host_cache.py)。
