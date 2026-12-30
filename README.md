# vllm-forge

单机 Qwen3 推理引擎。默认单卡运行，支持连续批处理、分块 Prefill、Radix 前缀复用、CUDA Graph 和提前一轮提交 Decode 的 ZOS 调度。多卡采用数据并行（DP），通过共享主机内存复用 KV 前缀，无需 NVLink 或 GPU P2P。

[快速运行](#快速运行) · [单机多卡与共享 KV](#单机多卡与共享-kv) · [四个模块](#四个模块) · [验证](#验证)

## 快速运行

将权重和分词器放到 `models/Qwen3-0.6B`，或用 `--model` 指定本地模型目录。运行需要 CUDA 版 PyTorch、Triton、Transformers、safetensors、PyYAML、tqdm、FlashAttention 2 和 FlashInfer。共享缓存需要 NumPy，Hash 后端及其测试需要 `xxhash`。已验证的版本见[计算环境](docs/compute.md#计算环境)。

在项目根目录运行单卡示例。命令行参数优先于 [config.yaml](config.yaml)，未指定的引擎参数取 [EngineConfig](src/control/config.py) 的默认值。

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

多卡时，[CPU Router](docs/router.md) 独立运行，负责分词、反分词、选卡和热点检测。每张 GPU 各运行一个 Worker，加载完整模型并独立调度 Prefill 和 Decode。单条请求所需的 KV 仍须放进一张卡的显存。

下例给每卡分配 16 个显存页，两张卡共用 8 个主机页。Qwen3-0.6B 使用 BF16 和默认页长时，主机池共占 224 MiB，每张卡另有 56 MiB [传输缓冲](docs/compute.md#主机与显存之间的传输)。

```bash
CUDA_VISIBLE_DEVICES=0,1 python run.py --dp-size 2 --batch --temperature 0 \
    --max-new-tokens 8 --max-num-seqs 4 --num-kv-blocks 16 --host-kv-blocks 8
```

| 配置项 | 默认值 | 作用范围 |
|---|---|---|
| `dp_size` | `1` | 启动时使用的 GPU 数。Python 接口通过 `DataParallelEngine` 指定 |
| `num_kv_blocks` | `0` | 每张卡各自的 L1 页数，0 表示启动时按[显存预算](docs/compute.md#显存规划)计算 |
| `host_kv_blocks` | `0` | 整个 DP 组共享的 L2 页数。正数启用异步备份，单卡也可用 |
| `host_cache_dir` | `null` | 默认在 `/dev/shm` 创建临时目录，关闭时清理。指定固定目录可[跨引擎复用](docs/data.md#缓存生命周期)，建议使用 tmpfs |
| `cache_namespace` | `""` | 在同一模型和目录下隔离不同任务的共享缓存 |

Router 按[各卡 L1 前缀命中和负载](docs/router.md#前缀亲和度与负载)选卡。目标 Worker 在准入时重新匹配本卡 L1，从共享 L2 恢复连续命中的后续页，剩余部分由 Prefill 计算。

两级缓存的容量在启动后固定。各卡独立回收 [L1 显存页](docs/data.md#l1-淘汰顺序)。启用 L2 后，各 Worker 在 CPU 上通过[共享前缀哈希表](docs/data.md#共享前缀索引)查重，按[分段 LRU](docs/data.md#l2-分段-lru)优先淘汰试用段中未被占用的叶页。

Python 接口支持[限制每个请求的上传页数](docs/router.md#恢复预算)、[查看选卡与实际命中](docs/router.md#查看选卡结果)和[对照恢复与重算耗时](docs/router.md#服务时间标定)。

内置批量示例的短提示通常凑不满一页。用长提示验证[跨卡复用](docs/data.md#双卡前缀复用基准)，或对比[自动路由与固定原卡的吞吐](docs/router.md#共享前缀并发基准)。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.kv_cache --auto-route --rounds 10 --enforce-eager
CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.dp_routing --rounds 12 --enforce-eager
```

## 四个模块

源代码位于 `src/`，`ref/` 仅用作参考。单卡通过 `Engine` 直接准备请求，多卡通过 [DataParallelEngine](docs/control.md#单机数据并行) 将请求发给 Router。选卡后，每张卡独立组批、执行前向与采样，确认结果后发布完整的 KV 页。

| 模块 | 职责与入口 | 进一步阅读 |
|---|---|---|
| [计算](docs/compute.md) | [ModelRunner](src/compute/model_runner.py) 执行前向与采样，[KVTransfer](src/compute/kv_transfer.py) 管理传输和事件 | [Decode 图与页表](docs/compute.md#decode-图与页表) |
| [数据](docs/data.md) | [Sequence](src/data/sequence.py) 保存请求状态，[KVManager](src/data/kv_manager.py) 管理页和前缀 | [两级缓存](docs/data.md#两级缓存)、[缓存统计](docs/data.md#缓存统计) |
| [控制](docs/control.md) | [DataParallelEngine](src/control/dp/engine.py) 管理进程和请求结果，[Scheduler](src/control/scheduler.py) 在卡内组批 | [请求阶段](docs/control.md#请求阶段)、[Decode 槽位](docs/control.md#准入和槽位) |
| [路由](docs/router.md) | [RouterService](src/router/service.py) 处理文本和进程消息，[PrefixRouter](src/router/router.py) 根据前缀和负载选卡 | [选卡示例](docs/router.md#单独验证选卡)、[热点检测](docs/router.md#热点检测) |

## 验证

只检查[路由策略和进程消息](docs/router.md#单独验证选卡)时，可以直接用 Python 标准库运行。测试会模拟分词器和 Worker。

```bash
python -S -m unittest tests.test_router tests.test_router_service tests.test_kv_cost
```

完整测试需要安装[运行依赖](#快速运行)。根据可见设备选择 CPU 或 GPU 命令。

```bash
python -m pip install xxhash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0,1 python -m unittest discover -s tests -v
```

CPU 测试覆盖调度、路由、增量反分词、共享页锁、分段淘汰和异常退出。GPU 测试还覆盖编译、捕图、跨页和 ZOS。双卡用例使用预设 KV 数据或临时小模型验证跨卡复用，无需下载权重。仅有单卡时将可见设备改为 `0`，双卡用例会自动跳过。
