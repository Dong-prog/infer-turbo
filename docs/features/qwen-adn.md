# Qwen ADN 定制算子

ADN W8A8 量化矩阵乘、ADN QKV Norm 与 MRoPE 融合和 [MegaGDN](mega-gdn.md) 各有独立开关，**默认全部关闭**。仅当对应环境变量的值为 `1` 时才尝试启用。安装算子包不会自动开启特性。

在各 worker 的环境中安装 [infer-turbo](../../README.md) 和与 CANN、torch_npu 匹配的 `adn_custom_ops`。若使用 `VLLM_PLUGINS`，在原有名单中加入 `infer_turbo`。启动前将所选开关传给服务及所有 worker。修改后重启这些进程。

## ADN W8A8 量化矩阵乘

仅开启量化矩阵乘时，保留其他开关的默认值并执行

```bash
export INFER_TURBO_ENABLE_ADN_QBMM=1
```

需要 `adn_custom_ops.adn_qbmm_qwen`。启用后替换 `AscendW8A8DynamicLinearMethod.apply`，影响所有使用该方法的线性层。支持普通输入和已量化的 `PreparedLinearInput`，仅当激活量化类型为 INT8 时传入 bias。关闭或无法导入该符号时沿用 Ascend 的 `torch_npu.npu_quant_matmul` 路径。

## ADN QKV Norm 与 MRoPE 融合

仅开启融合算子时，保留其他开关的默认值并执行

```bash
export INFER_TURBO_ENABLE_ADN_MROPE=1
```

需要 `adn_custom_ops.adn_rope_qkv_norm_mrope` 和 Ascend 的 Qwen worker 补丁。仅在多模态 RoPE 的非编译路径调用融合算子，要求 QKV 为连续 BF16 张量且有 1～72 行。其他多模态输入使用原 Triton 算子，普通注意力沿用上游 forward。关闭或无法导入该符号时保留上游实现。

## 验证与回滚

可以同时设置两个变量为 `1`。两个符号独立导入，遇到 `ImportError` 或 `OSError` 时仅跳过对应算子。对照验证时保持模型和请求相同，每次只改变一个开关。使用设备侧算子跟踪核对实际调用，并比较解码、预填充和 72/73 行边界的输出。

要关闭其中一项，只执行对应的一行并重启服务和所有 worker。也可以取消设置该变量，无需卸载扩展。

```bash
export INFER_TURBO_ENABLE_ADN_QBMM=0
export INFER_TURBO_ENABLE_ADN_MROPE=0
```

[插件测试](../../tests/ut/infer_turbo/test_qwen_ops.py) 使用模拟接口覆盖默认关闭、三个开关的 8 种组合、两个符号的独立导入、普通与预量化输入及 RoPE 边界。设备端精度和性能需使用匹配的 ADN 算子包单独验证。[验证报告](../../tests/reports/qwen-adn-megagdn.md)
