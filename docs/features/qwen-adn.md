# Qwen3.6 ADN 定制算子

适用于 vLLM / vLLM Ascend 0.30.0。在各 worker 环境中部署与 CANN、torch_npu 匹配的 `adn_custom_ops`，安装[从本次源码构建的插件](../../README.md#2-实现并验证特性)并重启服务。若显式设置了 `VLLM_PLUGINS`，将 `infer_turbo` 加入已有名单。插件分别检测两个可选算子，遇到 `ImportError` 或 `OSError` 时沿用对应的上游实现。MegaGDN 使用独立开关和 xllm_ops 依赖。

| 调用点 | ADN 路径触发条件 | 其他情况 |
| --- | --- | --- |
| W8A8 动态量化线性层 | `adn_qbmm_qwen` 可导入。支持普通输入及已经量化的 `PreparedLinearInput`，仅在激活量化类型为 INT8 时传 bias。此条件作用于使用该方法的线性层。 | 上游 `torch_npu.npu_quant_matmul`。 |
| Qwen 多模态 RoPE | worker 启用了上游 Qwen patch，层满足上游多模态 RoPE 判断，且 `adn_rope_qkv_norm_mrope` 可导入。QKV 必须是连续 BF16 张量，行数为 1 到 72，且处于非编译模式。 | 多模态路径使用原 Triton 算子，其他注意力层沿用上游 forward。 |

## 验证与回滚

在同一台 NPU 上以相同模型和请求对照基线，覆盖解码、预填充及 72/73 行边界。用设备侧算子跟踪核对实际调用，并比较输出。关闭 ADN 时切换到未安装 `adn_custom_ops` 的环境，重启服务及所有 worker。

[插件测试](../../tests/ut/infer_turbo/test_qwen_ops.py) 使用替身检查两个算子独立导入、普通与预量化输入、RoPE 边界及 MegaGDN 注册。设备端性能需按实际 ADN 算子包单独测量。[完整包验证记录](../../tests/reports/qwen-adn-megagdn.md)
