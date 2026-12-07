# INT8 AllReduce 通信量化

此特性适用于 vLLM / vLLM Ascend 0.30.0 和 Atlas A2，随 infer-turbo 0.2.0 起提供。首次部署建议使用 0.2.2。先完成插件安装，再按下文启用。 [下载与安装指南](../../README.md#使用指南)

## 启用条件与配置

通信量化将符合条件的 BF16 张量量化为 INT8 后执行 AllReduce，再返回 BF16 结果。对 Atlas A2 上的四卡服务，可用以下命令启动。将 `/path/to/model` 换成模型路径。已有 `--additional-config` 时，只把 `quantized_all_reduce_config` 字段合入原 JSON，保留其他设置。

```bash
vllm serve /path/to/model --tensor-parallel-size 4 \
  --additional-config '{"quantized_all_reduce_config":{"enable":true,"min_numel":16777216}}'
```

| 配置或条件 | 对服务的影响 |
| --- | --- |
| `enable` | 默认 `false`。改为 `true` 后重启服务和全部 worker。部署若设置了 `VLLM_PLUGINS`，请在各进程已有名单中追加 `infer_turbo`。 |
| `min_numel` | 按**单次 AllReduce 的元素数**判断。默认 16,777,216 个 BF16 元素，即 32 MiB。小于门限的调用使用原精度。 |
| 设备与并行度 | 量化路径支持 Atlas A2、2～8 个 rank 的通信组。其他设备上显式启用可能导致启动报错。启用量化时 TP 最大为 8，更大的非 TP 通信组使用原精度。 |
| 张量与通信路径 | 输入须为 BF16、至少二维，且最后一维至少 64。FlashComm1/SP 替代 TP AllReduce 时，插件会关闭此项优化。融合通信也可能绕过该入口。 |

## 验证与回滚

先在 worker 日志中查找 `Quantized AllReduce enabled`，确认通信器已启用量化。再发送有代表性的推理请求，查找 `infer_turbo PR19000 INT8 AllReduce executed`。这是通信器首次实际执行量化的记录。若只有第一条日志，优先检查单次通信是否达到门限、输入是否为 BF16，以及请求是否经过该通信器。

用同一模型、并行配置和请求集分别在开关关闭和开启时测试，比较输出质量、吞吐和延迟。要关闭量化，将已有配置中的 `enable` 改为 `false` 并重启。要卸载插件，在每个运行环境中执行 `python -m pip uninstall infer-turbo`，从显式插件名单中移除 `infer_turbo`，移除启动参数中的通信量化配置，然后重启。

## 开发与测试

以通信量化为例，按调用顺序可以找到以下接入点。[上游 PR #19000](https://github.com/vllm-project/vllm-ascend/pull/19000)

| 接入点 | 实现位置 |
| --- | --- |
| 插件发现与配置 | 平台插件入口提前注册配置，使独立启动的 EngineCore 能解析量化字段。通用插件入口注册通信器。[plugin.py](../../src/plugin.py) · [ascend_config.py](../../src/ascend_config.py) |
| 平台与通信器选择 | 平台返回 Turbo 通信器子类。子类读取配置并在 `all_reduce()` 中选择执行路径。[platform.py](../../src/platform.py) · [npu_communicator.py](../../src/distributed/device_communicators/npu_communicator.py) |
| 通信算子 | 对满足门限的张量计算各 rank 共享的逐通道缩放因子，执行 INT8 求和，再反量化。新增优化若共用此入口，需定义选择顺序并测试回退行为。[quantized_all_reduce.py](../../src/distributed/device_communicators/quantized_all_reduce.py) |

从仓库根目录运行以下命令。在装有对应 vLLM Ascend 基线的 Atlas A2 环境中安装同一 wheel 后，可分别验证独立进程的配置加载，以及四卡 HCCL 通信的数值和耗时。第二条命令比较同一组 80 MiB BF16 输入的原精度与量化 AllReduce 延迟。

```bash
python tests/e2e/infer_turbo/test_spawn_config.py
torchrun --standalone --nproc-per-node=4 tests/e2e/infer_turbo/bench_quantized_all_reduce.py
```
