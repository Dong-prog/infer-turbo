# Qwen MegaGDN

infer-turbo 可在 Qwen GDN 层调用 xllm_ops，将宽度为 4 的因果卷积、递归注意力和带 SiLU 门控的 RMSNorm 合并执行。prefill 和 decode 共享持久化的 BF16 或 FP32 `[K,V]` 状态。推测验证直接使用每个请求的物理页表、query 起点和已接受 token 数，算子在 UB 中压缩活跃行。卷积与 SSM 缓存允许槽位之间有 padding。

## 安装

在与 worker 的 Linux、CANN、torch 和 torch-npu 匹配的构建环境中生成 xllm_ops wheel。该集成对应基线 `01619aa` 之上的提交 `8d1e03f24f9fbc7192b812cf9a220fa702a92399`。[算子源码](https://github.com/Sinle4Cat/xllm-ops/tree/8d1e03f24f9fbc7192b812cf9a220fa702a92399)

```bash
git clone https://github.com/Sinle4Cat/xllm-ops.git
cd xllm-ops
git checkout --detach 8d1e03f24f9fbc7192b812cf9a220fa702a92399
git submodule update --init --recursive
# A2 使用 ascend910b，A3 使用 ascend910_93
XLLM_OPS_SOC=ascend910b bash python/build_whl.sh
python -m pip install ./dist/xllm_ops-*.whl
```

在包含本特性的 infer-turbo 源码根目录构建插件。将这两个 wheel 安装到每个 worker 使用的 vLLM / vLLM Ascend 0.30.0 环境。

```bash
wheel_dir=$(mktemp -d)
python -m pip wheel --no-deps -w "$wheel_dir" .
python -m pip install --force-reinstall --no-deps "$wheel_dir"/infer_turbo-*.whl
python -c 'import xllm_ops; xllm_ops.initialize()'
```

## 运行与核对

完整插件中的 MegaGDN 和两个 [ADN 算子](qwen-adn.md) 均默认关闭，只有对应变量的值为 `1` 时才尝试启用。若只启用 MegaGDN，启动前为服务和所有 worker 设置以下环境变量。

```bash
export INFER_TURBO_ENABLE_MEGA_GDN=1
export INFER_TURBO_ENABLE_ADN_QBMM=0
export INFER_TURBO_ENABLE_ADN_MROPE=0
```

如果设置了 `VLLM_PLUGINS`，在名单中加入 `infer_turbo`。使用 BF16 模型和卷积缓存。要节省 SSM 显存，显式指定 `--mamba-ssm-cache-dtype bfloat16` 并重启 worker。Qwen3.5 的 `auto` 会读取模型的 `mamba_ssm_dtype`，部分权重指定 FP32。每个 SSM 状态元素从 4 字节降至 2 字节。需要复用 FP32 配置时可指定 `--mamba-ssm-cache-dtype float32`。输入和输出投影沿用 Ascend 实现。

worker 在显存 profiling 时调用 `xllm_ops.prepare_device(device, conv_dim=conv_dim, nv=nv)`，传入本 rank 的卷积宽度和 V 头数。metadata builder 复用同一套预热逻辑。相同设备和形状只需初始化一次，算子包管理工作区容量。本文所用的 xllm_ops 0.1.0 默认预留 160 MiB Prefill 工作区和 256 行 Decode 临时缓冲。更大的头数、批次或图捕获规模可能触发运行时扩容，部署时应按实际配置验证。

框架仍按 `max_num_batched_tokens` 预分配打包输入和输出缓冲，每个执行流在各 GDN 层之间复用。A2/A3 上，框架将完整序列按输入顺序分组，多序列组最多包含 8192 个 token。更长的单序列交给算子按 8192 个 token 的窗口流式处理。各层复用同一批次的分组偏移。混合批的推测请求排列在前时，框架按 token 范围切片，交错排列时按索引分组。验证区和 prefill 区依次使用持久缓冲，避免少量验证 token 的视图延长整批投影或输出存储的生命周期。

- **层配置**　K 和 V 头维均为 128，卷积使用 SiLU，门控 RMSNorm 的 epsilon 为 `1e-6`。每个 TP rank 的 K 头数为 1、2、4、8 或 16，V 头数是 K 头数的 1 至 4 倍，投机窗口最多含 16 个草稿 token。
- **缓存配置**　PCP 和 DCP 均为 1，关闭 KV transfer。槽位 0 是空页。改变开关后重启 worker 并重新建立缓存，确保整个请求使用相同的状态布局。
- **生效信号**　发送包含 prefill 和后续 decode 的请求，检查 worker 日志 `infer-turbo MegaGDN active (xllm_ops paged KV)`。日志中的 `SSM cache dtype=torch.bfloat16` 表示算子收到了 BF16 状态缓存。在执行模型的同一进程中，`xllm_ops.get_stats()` 分别统计 `paged_prefill` 和 `paged_decode` 的 Python 调用次数，图重放不会增加计数。
- **设备验证**　在装好两个 wheel 的 A2/A3 环境从插件仓根目录运行 `python tests/ut/ascend/test_mega_gdn_paged.py`，对照 PyTorch 递推结果检查门控输出、跨阶段状态、离散页和槽位 padding。
- **关闭**　执行 `export INFER_TURBO_ENABLE_MEGA_GDN=0` 或取消设置该变量，重启服务和所有 worker 并重建缓存。

- [公开预热接口的 S2 复测与工作区复用检查](../../tests/reports/megagdn-s2-warmup.md)
- [早期工作区优化、五场景性能和输出一致性验证](../../tests/reports/qwen-adn-megagdn.md#megagdn-实机性能)
