# 分页 FlashAttention

GPU 推理使用 [Dao-AILab FlashAttention 2](https://github.com/Dao-AILab/flash-attention) 和 Triton。运行前确认 PyTorch、CUDA、GPU 架构与扩展匹配。此版本的分页接口要求 `block_size` 为 256 的正整数倍。默认值为 256，Hash 和 Radix 都按完整页复用前缀。每轮 token 预算仍可小于一页。

## 安装

已有 CUDA 版 PyTorch 和配套 Triton 时，可以安装匹配的 FlashAttention 2 扩展。

```bash
python -m pip install ninja einops packaging
python -m pip install --no-build-isolation flash-attn==2.8.3.post2
```

本项目使用的 PyTorch 2.14.1+cu130 需要 C++20。若没有匹配的 wheel，可以在临时目录下载源码包，调整构建选项后编译。以下命令针对本机 RTX 4090 D，其他架构需要相应调整 `FLASH_ATTN_CUDA_ARCHS`。

```bash
python -m pip download --no-deps --no-build-isolation --no-binary=flash-attn flash-attn==2.8.3.post2
tar -xf flash_attn-2.8.3.post2.tar.gz
cd flash_attn-2.8.3.post2
sed -i 's/-std=c++17/-std=c++20/g' setup.py
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80 NVCC_THREADS=1 MAX_JOBS=4 \
  python -m pip install --no-build-isolation --no-deps .
```

## 执行与验证

正式推理时，`PagedStore` 复用初始化时创建的各层 KV 视图。每层用一个 Triton kernel 把当前批次的 K 和 V 写入页池。完整命中的最后一个 token 只重算查询，写入槽位为 -1，保持共享页只读。

- 纯 Decode 调用 `flash_attn_with_kvcache`。每条请求的 `cache_seqlens` 包含本轮刚写入的 token。
- 有 Prefill 的批次调用 `flash_attn_varlen_func`。每条请求只提交本轮的 query，页表和累计 KV 长度覆盖完整上下文。混合批中的 Decode 贡献一个 query。

在项目根目录运行下列命令。GPU 测试会对照 FP32 SDPA 检查跨页、变长和 GQA 的计算结果。

```bash
python -m unittest discover -s tests -v
python run.py --batch --max-num-batched-tokens 7 --max-new-tokens 10
```
