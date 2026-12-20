# Qwen3 前向执行

`run.py` 默认在 CUDA 上按调度结果选择执行方式。调度器决定本轮的真实请求，图回放使用固定大小的桶，返回结果时移除补齐行。

| 本轮请求 | 执行方式 |
|---|---|
| 纯 Decode，1 至 32 条 | 向上选择 1、2、4、8、16、32 中的最小可用桶，回放 CUDA Graph |
| 纯 Decode，超过 32 条 | 整批 Eager，保留请求顺序 |
| 纯 Prefill、分块 Prefill、混合批次 | 共用 `torch.compile(fullgraph=True, dynamic=True)` 的模型前向 |
| CPU 或开启 `enforce_eager` | Eager |

## 输入缓冲区

纯 Decode 使用独立的 `DecodeInputs`，包括 Eager 和超过 32 条请求的批次。Prefill 和混合批次继续使用 `BatchBuilder`，按实际 token 数打包变长输入、累计长度和页表。分流依据是调度类型，单 token 的 Prefill 仍使用通用缓冲区。

纯 Decode 每行只处理一个 token。CPU 直接计算位置和物理槽位，省去变长 Attention 使用的 `cu_seqlens_q` 和 `cu_seqlens_k`。两块固定页内存交替准备输入，复用前等待各自的复制事件。每步一次异步复制到独立的 GPU 缓冲区。全贪心只上传 token ID、位置、槽位、上下文长度和页表。存在随机采样时，在同一次复制中追加采样参数和行顺序。

## Decode 图与页表

常规页表宽度取 `ceil(context_len / block_size)` 与物理块总数的较小值。页表中的物理块编号仍可指向整个 KV 池。由于 `context_len` 只限制提示长度，生成中可能出现更长的序列。任一请求超出常规页表宽度时，整个 Decode 批次使用与物理块总数等宽的布局。两种布局复用同一块 GPU 输入存储，按批量桶和页表宽度分别捕获图。切换宽度不调整输入存储的容量。

每种布局中各张量的地址和步长固定。补齐行读取首个请求的有效页，`slot_mapping=-1` 禁止 KV 写入。补齐不会占用调度预算或分配新 KV 块。

每个图包含模型前向、LM Head 矩阵乘法和逐行 `argmax`。所有桶共用按最大可达桶分配的 logits 和 token ID 缓冲区，回放后只取真实行。全贪心批次直接回读 ID。含随机采样的批次在图外使用本轮采样参数处理 logits，混合采样复用图内算出的贪心 ID。改变温度或过滤条件无需重新捕获图。随机采样批次也会执行图内的 `argmax`。

正式推理时，每个桶首次使用会在独立 CUDA 流上预热并捕获。各桶共享显存池，依赖同一 Runner 在同一推理流上串行执行，在下一次回放前消费输出。`reset_kv()` 保留 KV 地址与已捕获的图，`close()` 释放它们。自动显存计算会先用临时 KV 池探测各桶开销，详见[显存与资源管理](memory.md)。

## Prefill 和混合批次

`forge::paged_prefill` 在运行时读取本轮 ForwardContext，调用 Triton KV 写入与 FlashAttention 变长分页接口。编译器通过 fake 实现推断输出形状。当前批次的页表、累计长度和已有前缀均由本轮上下文提供。

自动显存探测时就可能触发首次编译。单 token 的 Prefill（例如完整前缀命中）可能单独触发编译。比较稳态性能时，在同一进程中预热需要测量的形状和桶。使用不同的补齐大小或页表宽度时，BF16 计算结果可能有小幅差异。

## 运行与验证

```bash
python run.py --batch --temperature 0 --max-num-batched-tokens 7 --max-new-tokens 12
python run.py --batch --temperature 0 --max-num-batched-tokens 7 --max-new-tokens 12 --enforce-eager
python -m unittest discover -s tests -p test_execution.py -v
```

引擎接口可用 `EngineConfig(..., enforce_eager=True)` 切换到 Eager。默认配置最多同时调度 8 条请求。要使用全部六个桶，可设置 `--max-num-seqs 32` 并通过引擎提交足够多的请求。命令行的 `--batch` 示例只包含四条请求。
