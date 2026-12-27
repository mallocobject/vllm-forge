# 显存与资源管理

`run.py` 默认按 GPU 总显存的 90% 规划用量。启动日志会输出 KV 块数、容量和总 token 槽位。槽位由所有请求和前缀缓存共享，单条请求仍受模型位置范围和可用块数限制。

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --gpu-memory-utilization 0.85 --batch
CUDA_VISIBLE_DEVICES=0 python run.py --num-kv-blocks 64 --batch
```

| config.yaml 参数 | 默认值 | 作用 |
|---|---|---|
| `gpu_memory_utilization` | 0.9 | 自动模式的整卡目标占用比例，范围为 (0, 1]，已包含其他进程占用 |
| `num_kv_blocks` | 0 | 0 启用自动模式。指定正整数仍会预热，跳过自动估算和比例限制，仅检查 KV 容量能否放入当时的空闲显存，需要自行预留运行空间 |
| `block_size` | 256 | 每块 token 数，分页 FlashAttention 要求为 256 的正整数倍 |

## 启动流程

1. 在 meta 设备上构造 Qwen3 结构，按目标精度直接为权重分配存储。共享的 Embedding 和 LM Head 只分配一次，RoPE 缓存保留 FP32。加载 safetensors 时预取下一分片，Q/K/V 和 Gate/Up 直接拷贝到融合参数对应的区间。缺失、重复或形状不符的目标权重会导致加载失败。
2. 按批次 token 预算和模型位置上限运行一次最大 Prefill，并对每行最后一个 token 做 Top-p 采样。此时 `ForwardContext.store` 为空，Attention 将连续 K/V 直接交给 `flash_attn_varlen_func`，跳过分页写入。预热结束后恢复随机数状态。启用编译时，正式 Runner 复用预热用的编译模型。
3. 重新读取空闲显存。自动模式根据预热峰值预留运行空间，按完整块向下取整，剩余预算不足一块时终止启动。引擎只分配一次正式 KV 池，并通过 `PagedStore` 将各层的 KV 页交给 Attention。
4. 在正式 Runner 上从大桶到小桶预捕获 [Decode CUDA Graph](execution.md#decode-图与页表)。所有桶共享图内存池。开启 ZOS 时同时捕获稳定贪心图。Eager 模式跳过编译和图捕获。

```text
单块字节数 = 2 × 层数 × block_size × KV 头数 × head_dim × 每个元素字节数
运行预留 = 预热期间已分配显存峰值 − 预热后常驻显存 + 图共享输出缓冲区 + 128 MiB
KV 预算 = 总显存 × gpu_memory_utilization − (总显存 − 空闲显存) − 运行预留
```

其中 2 表示 K 和 V。以 Qwen3-0.6B、BF16、每块 256 个 token 为例，每块占用 28 MiB。图共享输出缓冲区包含最大桶的 logits 和贪心 token ID，Eager 模式下为零。128 MiB 余量用于页表、图工作区和分配器开销。权重和其他进程占用已反映在空闲显存中。预算按启动时的设备状态估算，运行中其他进程增加用量或新形状触发编译仍可能导致显存不足。

## 前缀缓存与淘汰

前缀哈希依赖 `xxhash`，可通过 `python -m pip install xxhash` 安装。`Sequence` 缓存完整块的 XXH64 键，新增完整块时只追加新键。Radix 使用独立块哈希，Hash 将前一块的键写在本块 token 字节之前。两个后端在匹配时都逐块核对 token ID。

优先按 FIFO 分配空闲页。空闲队列耗尽时，从 LRU 队首淘汰最早释放的缓存页。命中并实际分配给请求时，该页退出 LRU 队列。最后一个引用释放后，仍可复用的页加入队尾。只检查能否分配不会刷新顺序。

同一请求按从后向前的顺序释放页。例如 `A → B → C` 同时释放时，C 先入队，A 最后入队。这样优先淘汰后缀，保留更容易复用的公共前缀。Radix 可直接缩短叶节点的压缩路径。若内部节点因取消请求等原因失效，仍需移除依赖它的路径。

## 生命周期

```python
from src import Engine, EngineConfig

config = EngineConfig(model="/path/to/Qwen3-0.6B")
with Engine(config) as engine:
    print(engine.memory_plan)
    print(engine.generate_batch(["你好"]))
    engine.reset_kv("hash")
```

- `engine.config.num_kv_blocks` 保存实际块数。调用方传入的配置保留原值，可用于重新创建引擎并再次探测。
- `reset_kv()` 取消当前请求，清空前缀索引和块分配记录，保留模型、物理 KV 存储、输入缓冲区与已捕获的图。旧页面内容不会被逐字节擦除。
- 提前停止流式推理时可显式调用生成器的 `close()`，释放该请求占用的块。批量生成遇到异常时也会清理该批未完成的请求。
- 退出 `with` 或显式调用 `engine.close()` 会同步设备、释放图和引擎持有的张量引用，再清理空闲的分配器缓存。`close()` 可重复调用。外部仍持有的张量和 CUDA 运行时资源可能继续占用显存。
