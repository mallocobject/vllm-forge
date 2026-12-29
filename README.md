# vllm-forge

单机 Qwen3 推理引擎。默认单卡运行，支持连续批处理、分块 Prefill、Radix 前缀复用、CUDA Graph 和提前一轮提交 Decode 的 ZOS 调度。多卡采用数据并行（DP），通过共享主机内存复用 KV 前缀，无需 NVLink 或 GPU P2P。

## 快速运行

将权重和分词器放到 `models/Qwen3-0.6B`，或用 `--model` 指定本地模型目录。运行需要 CUDA 版 PyTorch、Triton、Transformers、safetensors、PyYAML、tqdm、FlashAttention 2 和 FlashInfer。共享缓存需要 NumPy，Hash 后端及其测试需要 `xxhash`。已验证的版本见[计算环境](docs/compute.md#计算环境)。

在项目根目录运行单卡示例。命令行参数会覆盖 [config.yaml](config.yaml) 的配置。

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --batch --temperature 0 --max-new-tokens 6 \
    --num-kv-blocks 8 --max-num-seqs 4 --max-decode-seqs 2
```

```python
from src import Engine, EngineConfig, SamplingParams

config = EngineConfig(
    model="models/Qwen3-0.6B", num_kv_blocks=8, max_num_seqs=4, max_decode_seqs=2
)
with Engine(config) as engine:
    texts = engine.generate_batch(["你好", "Hello"], SamplingParams(max_tokens=16))
    print(texts)
```

示例中的 8 个显存页适合短输入。常规调度和 ZOS 共用[自适应 Prefill 策略](docs/control.md#自适应-prefill)，优先推进 Decode，合并短输入，按 Decode 负载切分长输入。`--no-adaptive-prefill` 可限制每轮最多混入一条 Prefill。

## 单机多卡与共享 KV

每张卡各加载一份完整模型。共享缓存用来复用前缀，单条请求执行时所需的 KV 仍须放进一张卡的显存。下例给每卡分配 16 个显存页，两张卡共用 8 个主机页。Qwen3-0.6B 使用 BF16 和默认页长时，主机池共占 224 MiB，每张卡另有 56 MiB [传输缓冲](docs/compute.md#主机与显存之间的传输)。

```bash
CUDA_VISIBLE_DEVICES=0,1 python run.py --dp-size 2 --batch --temperature 0 \
    --max-new-tokens 8 --max-num-seqs 4 --num-kv-blocks 16 --host-kv-blocks 8
```

| 配置项 | 默认值 | 作用范围 |
|---|---|---|
| `dp_size` | `1` | 启动时使用的 GPU 数。Python 接口通过 `DataParallelEngine` 指定 |
| `num_kv_blocks` | `0` | 每张卡各自的 L1 页数，0 表示启动时按[显存预算](docs/compute.md#显存规划)计算 |
| `host_kv_blocks` | `0` | 整个 DP 组共享的 L2 页数。正数启用异步备份，单卡也可用 |
| `host_cache_dir` | `null` | 默认在 `/dev/shm` 创建临时目录，关闭时清理。指定可注册为锁页内存的目录可跨引擎复用 |
| `disk_kv_blocks`、`disk_cache_dir` | `0`、`null` | 启用 L2 后，同时指定正数页数和本地目录以开启 L3，接收后台回收页和溢出页 |
| `cache_namespace` | `""` | 在同一模型和目录下隔离不同任务的共享缓存 |

父进程按[前缀亲和度与负载](docs/control.md#前缀亲和度与负载)选卡。原卡繁忙时，另一张卡可从共享主机池恢复前缀。Python 接口支持[限制每个请求的上传页数](docs/control.md#恢复预算)、[查看选卡与实际命中](docs/control.md#查看选卡结果)和[对照恢复与重算耗时](docs/control.md#服务时间标定)。

内置批量示例的短提示通常凑不满一页。用长提示验证[跨卡复用](docs/data.md#双卡前缀复用基准)，或对比[自动路由与固定原卡的吞吐](docs/control.md#共享前缀并发基准)。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.kv_cache --auto-route --rounds 10 --enforce-eager
CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.dp_routing --rounds 12 --enforce-eager
```

## 三个模块

源代码位于 `src/`，`ref/` 仅用作参考。单卡直接调用 `Engine`。多卡时，父进程派发请求，各卡独立运行 `Engine.step()`。每轮由控制模块组批、计算模块执行前向与采样，结果确认后数据模块发布完整的 KV 页。

| 模块 | 职责与入口 | 进一步阅读 |
|---|---|---|
| [计算](docs/compute.md) | [ModelRunner](src/compute/model_runner.py) 执行前向与采样，[KVTransfer](src/compute/kv_transfer.py) 管理传输和事件 | [Decode 图与页表](docs/compute.md#decode-图与页表) |
| [数据](docs/data.md) | [Sequence](src/data/sequence.py) 保存请求状态，[KVManager](src/data/kv_manager.py) 管理页和前缀 | [三级缓存](docs/data.md#三级缓存)、[预热与统计](docs/data.md#磁盘预热与统计) |
| [控制](docs/control.md) | [DataParallelEngine](src/control/dp/engine.py) 选卡，[Engine](src/control/engine.py) 和 [Scheduler](src/control/scheduler.py) 在卡内组批 | [请求阶段](docs/control.md#请求阶段)、[Decode 槽位](docs/control.md#准入和槽位) |

## 验证

```bash
python -m pip install xxhash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0,1 python -m unittest discover -s tests -v
```

CPU 测试覆盖调度、路由、共享页锁、异常退出和磁盘损坏恢复。GPU 测试还覆盖编译、捕图、跨页和 ZOS。双卡测试使用临时小模型，无需下载权重。仅有单卡时将可见设备改为 `0`，双卡用例会自动跳过。
