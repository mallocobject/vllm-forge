# 计算模块

[项目入口](../README.md) · [数据模块](data.md) · [控制模块](control.md) · [路由模块](router.md)

[ModelRunner](../src/compute/model_runner.py) 按 [ScheduledBatch](data.md#批次数据) 构建输入，执行前向、KV 写入和采样。`run()` 返回当前批次结果，`submit()` 提交纯 Decode 并返回 `PendingBatch`。请求的准入、阶段变化和槽位顺序由[控制模块](control.md)决定。

[计算环境](#计算环境) · [显存规划](#显存规划) · [主机与显存之间的传输](#主机与显存之间的传输) · [前向路径](#前向路径) · [Decode 图与页表](#decode-图与页表) · [GPU 输入更新](#gpu-输入更新)

## 计算环境

本项目在 RTX 4090 D 上使用以下环境验证。版本对应本地测试环境，其他环境需要匹配 PyTorch、CUDA 和扩展的二进制接口。

| 组件 | 版本 |
|---|---|
| Python、CUDA Toolkit | 3.12、13.0 |
| PyTorch、Triton | 2.14.1+cu130、3.8.0 |
| NumPy | 2.5.4 |
| Transformers、safetensors | 4.57.6、0.8.0 |
| FlashAttention、FlashInfer | 2.8.3.post2、0.7.8 |

`Engine` 在 CUDA 上运行，支持 FP16 和 BF16。分页 FlashAttention 要求 `block_size` 为 256 的正整数倍。模型和算子的 CPU 参考路径用于测试。开启 `enforce_eager` 会关闭编译和捕图，CUDA 上仍可使用 ZOS。

## 显存规划

1. [权重加载器](../src/compute/models/loader.py) 在 meta 设备上构造模型后，按目标精度直接分配参数。共享的 Embedding 和 LM Head 只分配一次，RoPE 缓存使用 FP32。Q/K/V 和 Gate/Up 分片直接写入融合权重的对应区间。
2. [plan_memory](../src/compute/memory.py) 预热一次变长 Prefill 和 Top-p 采样，测量运行峰值并恢复随机数状态。此时尚未分配 KV 池，注意力直接读取投影得到的 K、V。
3. [Qwen3ForCausalLM](../src/compute/models/qwen3.py) 提供 `kv_layout` 和 `max_model_len`。显存规划通过 [KVLayout.block_bytes()](data.md#kv-页池) 换算页数。引擎只分配一次正式 KV 池，再在最终地址上捕获 Decode 图。容量结果由 [MemoryPlan](../src/data/memory_plan.py) 保存，可直接传给[路由模块](router.md#进程与消息)和客户端。

```text
每页字节数 = 2 × 层数 × block_size × KV 头数 × 头维度 × 元素字节数
运行预留   = max(0, 预热峰值 − 预热后常驻显存) + 图共享输出 + 128 MiB
KV 预算    = 总显存 × gpu_memory_utilization − (总显存 − 当前空闲显存) − 运行预留
自动页数   = floor(KV 预算 / 每页字节数)
```

以 Qwen3-0.6B、BF16、每页 256 个 token 为例，每页 28 MiB。自动模式的 `gpu_memory_utilization` 默认 0.9，目标占用包含其他进程和模型权重。图共享输出包括最大桶的 logits 和贪心 token ID，在 Eager 下为零。启动后其他进程增加用量或遇到新编译形状仍可能导致显存不足。

`num_kv_blocks` 默认为 0，按上述预算自动规划。指定正整数时仍会预热，跳过比例预算，只检查固定页池能否放入当前空闲显存。使用固定页数时需要自行预留运行空间。

## 主机与显存之间的传输

启用[共享缓存](data.md#两级缓存)后，每张卡的 [KVTransfer](../src/compute/kv_transfer.py) 在显存规划前分配两个暂存页，分别用于上传和下载。主机端按 `[页号, K/V, 层, 页内位置, KV 头, 头维度]` 排列，因此一整页的所有层可以连续传输，GPU 仍使用原有层优先布局和 CUDA Graph 地址。

| 方向 | 完成的操作 | 此时允许的动作 |
|---|---|---|
| 下载 D2H | 计算流写完已确认的页 | 下载流等待生产事件后，把各层 K、V 打包到显存暂存页 |
| 下载 D2H | 打包完成 | 计算流可按原有调度和 ZOS 依赖复用 L1 源槽，下载流继续从暂存页复制 |
| 下载 D2H | 复制到主机完成 | 完成回调可发布共享主机页，其他进程才能读取 |
| 上传 H2D | 源页已复制至显存暂存页 | 释放主机源页的读锁，将暂存数据分别写入本卡 K 和 V |
| 上传 H2D | 本卡 K 和 V 写入完成 | 计算流可用这些页执行前向 |

Worker 取得 L2 写槽后立即提交打包。复用同一显存块时，`before_reuse()` 让计算流等待该块最近一次打包完成事件。此后 D2H 和主机页发布可继续异步执行。同一方向的复制在同一条流中串行使用暂存页。

每个 GPU Worker 分别对共享映射调用 `cudaHostRegister`，关闭时等待在途操作完成并注销。主机池占用锁页内存，建议使用空间足够的 tmpfs，例如 `/dev/shm`。本机测试中，ext4 普通文件映射注册失败。启动时若遇到 `cudaHostRegister` 报错，先检查 `host_cache_dir` 的文件系统和可用锁页内存。主机池满时由数据模块[选择可替换的叶子页](data.md#固定容量与溢出)。

## 前向路径

| 批次 | 输入 | 执行 |
|---|---|---|
| 纯 Prefill、分块 Prefill、混合 | [BatchBuilder](../src/data/batch.py) 按真实 token 数打包变长输入和累计长度 | 默认使用 `torch.compile(fullgraph=True, dynamic=True)` |
| 纯 Decode | [DecodeInputs](../src/compute/decode_inputs.py) 每行一个 token，复用固定地址的输入、页表和采样参数 | 默认回放 CUDA Graph |
| Eager | 仍按批次类型选择对应输入布局 | 直接执行模型 |

选择依据是 `plan.decode_only`。即使完整前缀命中后只剩一次查询，仍走 Prefill 路径。纯 Decode 省去 `cu_seqlens_q` 和 `cu_seqlens_k`。分块尚未完成的行只计算隐藏状态和 KV，模型只为本轮需要采样的行计算 logits。

### 分页注意力

[ForwardContext](../src/compute/context.py) 向每层传递页表、写入槽和有效上下文长度。[PagedStore](../src/compute/kv_store.py) 复用各层 KV 视图。正式推理时，每层用一个 [Triton 核](../src/compute/kv_kernel.py) 写入 K、V，负槽位跳过写入。

- 纯 Decode 调用 `flash_attn_with_kvcache`，每行的 `cache_seqlens` 包含本轮刚写入的 token。
- 包含 Prefill 时，[Attention](../src/compute/layers/attention.py) 调用 `flash_attn_varlen_func`。每行只提交本轮的 query，累计 KV 长度覆盖完整上下文，混合批次中的 Decode 行贡献一个 query。编译路径通过 `forge::paged_prefill` 在运行时读取上下文。

### 层内融合和采样

[Qwen3](../src/compute/models/qwen3.py) 合并 Gate/Up 投影。FP16 和 BF16 的 GPU 路径使用 FlashInfer 执行 RMSNorm、残差相加与归一化融合、SiLU 与乘法融合。[Q/K 融合核](../src/compute/layers/qk_kernel.py) 从合并投影直接读取 Q、K，按完整注意力头做 FP32 归约，再用 FP32 正余弦表旋转。[ops.py](../src/compute/layers/ops.py) 注册自定义算子及编译所需的 fake 实现。

[Sampler](../src/compute/sampler.py) 在 CPU 端预先分好算法组，GPU 端处理温度、top-k、top-p、min-p 和贪心行。纯温度采样使用 Gumbel-Max。贪心 Decode 可以直接复用图内的 `argmax` 结果。补位可能改变随机数分配给请求的顺序，比较两次调度结果时宜使用贪心采样。

## Decode 图与页表

[DecodeGraphs](../src/compute/decode_graph.py) 使用 `(桶大小, 页表宽度, 是否在图内推进输入)` 作为缓存键。桶大小从 1 逐次翻倍到 `max_num_seqs`，按真实行数向上取桶。`max_decode_seqs` 和 token 预算只约束本轮真实行数。补齐行读取有效页，写入槽设为 `-1`，不分配新 KV 页。

```text
宽页表列数       = min(num_kv_blocks, ceil(max_model_len / block_size))
常规页表列数     = min(宽页表列数, ceil(context_len / block_size))
```

任一请求超过常规页表宽度时，整批切换到宽页表。引擎从大桶到小桶预捕获不同宽度的图，宽度相同时只捕获一种。各图共享输入存储、图内存池、logits 和贪心输出。`reset_kv()` 保留这些地址。

普通图包含模型前向、LM Head 和逐行 `argmax`。开启 ZOS 时额外捕获稳定贪心图，先读取上轮生成的 ID，在图内推进输入位置、长度与 KV 写入槽，再覆盖贪心输出。含随机采样的批次在图外完成推进和采样。

## GPU 输入更新

[ZOS 调度](control.md#纯-decode-的-zos-异步调度) 允许下一轮在 CPU 确认上一轮前提交。`DecodeInputs` 交替使用两块固定页内存，复用前等待各自的复制事件。[decode_step.py](../src/compute/decode_step.py) 执行以下增量更新。

| 变化 | 如何更新 |
|---|---|
| 首步或常驻输入失效 | 根据已确认的 token、页表和采样参数完整构建输入。仍有上轮 GPU 样本时继续使用该样本 |
| 行序和页不变 | `advance_decode` 原位更新 ID、位置、长度和物理写入槽 |
| 跨页且宽度不变 | 只上传首个至末个跨页行之间的物理页号，核只在页边界读取相应编号 |
| 同桶补位或换行 | `patch_decode` 根据 CPU 传入的记录重建变化行。移动行从上一批采样行取 ID，候补用按位取反编码自己的 token，避免与行号 0 冲突 |
| 换桶、切换页表宽度或从全贪心切到含随机采样 | 完整构建新布局，必要时用 `resolve_slots` 将来源行号还原为真实 token |

已提交的批次可能还在读取旧的 KV 页表。CPU 侧前缀去重时可以让输入失效，旧页在回读事件完成后才会[安全释放](control.md#延迟释放-kv-页)。
