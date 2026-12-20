# Qwen3 前向执行

`run.py` 默认在 CUDA 上按调度结果选择执行方式。调度器仍然决定哪些请求参与本轮，模型前向后只对需要采样的真实请求执行 LM Head 和采样。

| 本轮请求 | 执行方式 |
|---|---|
| 纯 Decode，1 至 32 条 | 向上选择 1、2、4、8、16、32 中的最小可用桶，回放 CUDA Graph |
| 纯 Decode，超过 32 条 | 整批 Eager，保留请求顺序 |
| 纯 Prefill、分块 Prefill、混合批次 | 共用 `torch.compile(fullgraph=True, dynamic=True)` 的模型前向 |
| CPU 或开启 `enforce_eager` | Eager |

## Decode

`BatchBuilder` 在原有输入缓冲区中按桶大小确定各张量的偏移，页表列数固定为 KV 池的块数。每步仍然只需一次打包上传。补齐行读取首个请求的有效页，`slot_mapping=-1` 禁止 KV 写入。回放后先裁掉补齐行，再计算 logits。补齐不会占用调度预算或分配新 KV 块。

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
