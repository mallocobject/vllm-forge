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
| Q/K Norm 与 RoPE | Qwen3 的扁平批次使用 [Triton 融合核](../src/compute/layers/qk_kernel.py) 直接读取合并投影中的 Q、K 视图。按头做 FP32 RMSNorm，舍入到模型精度后使用 FP32 正余弦表做 NeoX 旋转。V 和 KV 分页写入路径保持不变。独立调用和部分旋转维度保留 FlashInfer 路径。 |

`src/compute/layers/ops.py` 注册包括 `forge::qk_norm_rope` 在内的自定义算子及 fake 实现。残差融合算子声明对 `x`、`residual` 的原地修改。GPU 推理按[批次类型选择执行方式](execution.md)。

## 验证

```bash
python -m unittest discover -s tests -p test_fused_layers.py -v
python run.py --batch --temperature 0 --max-num-batched-tokens 7 --max-new-tokens 6
```

测试覆盖权重切片顺序、非连续 Q/K 视图、64、96 和 128 维注意力头、不同 token 数、混合精度和动态形状全图编译。

Q/K 融合核先按完整注意力头归约平方和，再将归一化结果拆成两半做旋转。提前把两个半头对应通道的平方相加会改变浮点加法顺序，误差可能在多层计算后改变贪心采样结果。比较不同实现时需要固定历史 token，详见 [v3 对照结果](v3.md)。
