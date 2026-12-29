# vllm-forge

单卡 Qwen3 推理引擎。支持连续批处理、分块 Prefill、分页 KV Cache、Radix 前缀复用、CUDA Graph 和提前一轮提交 Decode 的 ZOS 调度。

## 三个模块

| 模块 | 负责什么 | 入口 |
|---|---|---|
| [计算](docs/compute.md) | 执行前向、写入 KV、采样、回读结果和复用 GPU 输入 | [ModelRunner](src/compute/model_runner.py) |
| [数据](docs/data.md) | 保存请求和批次记录，管理 KV 页、引用计数与前缀索引 | [Sequence](src/data/sequence.py)、[KVManager](src/data/kv_manager.py) |
| [控制](docs/control.md) | 管理请求阶段、Decode 槽位和调度预算，协调引擎生命周期 | [Engine](src/control/engine.py)、[Scheduler](src/control/scheduler.py)、[SchedulingPolicy](src/control/scheduling_policy.py) |

```text
src/control/engine.py ──► src/compute ───────► src/data
          │                                      ▲
          └────────────► Scheduler / DecodeSlots ─┘
```

一次 `Engine.step()` 从调度器获取 `ScheduledBatch` 或接续上轮的 `PendingBatch`。计算模块返回采样结果后，控制模块确认 token 历史和请求状态，数据模块按确认进度发布完整的 KV 页。

请求经历 `WAITING → PREFILL → DECODE → FINISHED`。分块期间保持 `PREFILL`，等待 Decode 槽位和已经占用槽位的请求均为 `DECODE`。首个采样就满足停止条件时可以直接结束。详见[阶段和槽位](docs/control.md#请求阶段)。

## 快速运行

将权重和分词器放到 `models/Qwen3-0.6B`，或通过 `--model` 指定本地模型目录。运行环境需要 CUDA 版 PyTorch、Triton、Transformers、safetensors、PyYAML、tqdm、FlashAttention 2 和 FlashInfer。Hash 后端及其测试还需要 `xxhash`。已验证的版本见[计算环境](docs/compute.md#计算环境)。

在项目根目录执行以下命令，按设备情况修改 GPU 编号。

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --batch --temperature 0 --max-new-tokens 6 \
    --num-kv-blocks 8 --max-num-seqs 4 --max-decode-seqs 2
```

[配置文件](config.yaml)提供默认参数，命令行可覆盖。`--num-kv-blocks 8` 适用于上述短输入示例。设置为 0 时按显存预算自动规划页数。

默认优先推进 Decode，合并短 Prefill，并按 Decode 负载切分长输入。常规调度和 ZOS 预排共用同一套规则。可用 `--no-adaptive-prefill` 切回每轮最多混入一条 Prefill 的策略。详见[调度规则和单卡对照实验](docs/control.md#自适应-prefill)。

```python
from src import Engine, EngineConfig, SamplingParams

config = EngineConfig(
    model="models/Qwen3-0.6B", num_kv_blocks=8, max_num_seqs=4, max_decode_seqs=2
)
with Engine(config) as engine:
    texts = engine.generate_batch(["你好", "Hello"], SamplingParams(max_tokens=16))
    print(texts)
```

## 验证

```bash
python -m pip install xxhash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python -m unittest discover -s tests -v
```

CPU 测试可以验证调度、页池和小模型参考计算。GPU 测试还覆盖编译、捕图、跨页和 ZOS。源代码位于 `src/`，`ref/` 仅用作参考。
