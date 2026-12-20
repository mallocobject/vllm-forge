# Qwen3 层内算子融合

## 环境

在已配置 [分页 FlashAttention](flash-attention.md) 的环境中安装 FlashInfer。项目使用 Python 3.12、PyTorch 2.14.1+cu130、CUDA Toolkit 13.0 和 RTX 4090 D 验证过以下版本。

```bash
python -m pip install flashinfer-python==0.7.8 cuda-bindings==13.4.4
python -m pip check
```

首次运行可能触发 FlashInfer 和 Triton 编译。测量吞吐时先在同一进程预热，避免将加载权重和首次编译计入推理耗时。CPU 和 FP32 参考路径使用 PyTorch，可以在没有 FlashInfer 的环境中导入。

## 执行路径

| 模块 | CUDA FP16 / BF16 推理 |
|---|---|
| RMSNorm | 首层输入使用 FlashInfer RMSNorm。后续连续输入通过 [fused_add_rmsnorm](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html) 同时更新残差和归一化结果。调用方须允许覆盖这两个缓冲区。 |
| Gate/Up 投影 | 按 gate、up 顺序拼接两份 HF 权重。`gate_up_proj` 用一次 GEMM 计算两组投影。 |
| SiLU + Mul | FlashInfer [silu_and_mul](https://docs.flashinfer.ai/generated/flashinfer.activation.silu_and_mul.html) 直接读取合并投影，用一个核计算 `silu(gate) * up`。 |
| Q/K Norm 与 RoPE | 对 Q、K 视图分别执行 FlashInfer RMSNorm，再调用一次 [apply_rope_with_cos_sin_cache](https://docs.flashinfer.ai/generated/flashinfer.rope.apply_rope_with_cos_sin_cache.html)，使用 FP32 正余弦表在一个核中旋转 Q 和 K。V 和 KV 分页写入路径保持不变。 |

`src/compute/layers/ops.py` 注册四个 `forge::` 自定义算子及 fake 实现。残差融合算子声明对 `x`、`residual` 的原地修改。GPU 推理按[批次类型选择执行方式](execution.md)。

## 验证

```bash
python -m unittest discover -s tests -p test_fused_layers.py -v
python run.py --batch --temperature 0 --max-num-batched-tokens 7 --max-new-tokens 6
```

测试覆盖权重切片顺序、非连续 Q/K 视图、不同 token 数、混合精度和动态形状全图编译。与旧版比较时需要固定历史 token。融合改变了部分中间结果的舍入时机，候选分数接近时贪心结果可能改变。
