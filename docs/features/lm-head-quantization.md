# 目标模型 LM Head 在线量化

适用于 vLLM / vLLM Ascend 0.30.0 的 Model Runner V2。Atlas A2/A3 使用动态 INT8，Atlas A5 使用 MXFP8。权重随模型加载时量化，使用原 checkpoint 启动。此特性默认关闭。[上游 PR #21706](https://github.com/vllm-project/vllm-ascend/pull/21706)

## 启用

安装包含该特性的 infer-turbo wheel，在各服务进程和 worker 使用相同环境。若部署设置了 `VLLM_PLUGINS`，请在已有名单中追加 `infer_turbo`。

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /path/to/model \
  --additional-config '{"lm_head_quantization":"w8a8_dynamic"}'
```

把 `lm_head_quantization` 合入已有的 `--additional-config` JSON，可和 `quantized_all_reduce_config` 一起使用。保留 checkpoint 所需的参数，例如 ModelSlim 模型的 `--quantization ascend`。

插件在 Ascend 解析配置前注册参数，并在启用时自动选择继承自标准 `NPUWorker` 的 `TurboNPUWorker`。worker 在原模型加载流程中接入 LM head 量化。使用标准的 vLLM Ascend 安装包即可部署。

- 在线转换要求 FP16/BF16 输出头。支持浮点 checkpoint、ModelSlim 中标记为 `FLOAT` 的头和 compressed-tensors 配置中显式排除的头。支持 `lm_head`、`head` 及其嵌套前缀。
- ModelSlim 的 `W8A8_DYNAMIC` 和 A5 上的 `W8A8_MXFP8` 沿用 checkpoint 方法。compressed-tensors 中未被显式排除的头沿用基线的加载行为。未知或冲突的格式会报错。
- 在线转换要求 LM head 与输入词嵌入使用独立权重。Runner V1、Atlas 310P、Xlite 和自定义 worker 会拒绝启用。
- 独立加载的 draft head 沿用其 checkpoint 方法。如果投机解码加载器把目标模型的 head 共享给 draft，两者使用同一个量化 head。

## 验证与回滚

在 worker 日志中查找 `infer_turbo quantized target LM head weights online with INT8` 或 `MXFP8`。这表示权重后处理已完成。若使用了预量化 checkpoint 的 head，依照原 checkpoint 方法核对。用 NPU profiler 确认 logits 投影执行 `npu_dynamic_quant` 或 `npu_dynamic_mx_quant` 及 `npu_quant_matmul`。

使用相同的 checkpoint、并行配置和请求集对照测试，记录任务精度、TPOT 和显存。要关闭特性，移除 `lm_head_quantization` 或将其设为 `null`，然后重启服务和 worker。
