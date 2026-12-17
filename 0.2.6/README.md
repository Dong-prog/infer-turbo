# infer-turbo 0.2.6 双包归档

**infer-turbo 0.2.6 与 infer-ops 0.1.0** 适配 vLLM 和 vLLM Ascend 0.30.0。主插件从团队 [0.2.6 分支](https://github.com/NAIE-lab/infer-turbo/tree/0.2.6)的 [`33ca3f2`](https://github.com/NAIE-lab/infer-turbo/commit/33ca3f27b46097b300db14b5580f681fe33195d3) 构建。

### 下载

| 文件 | 用途 |
| --- | --- |
| [infer_turbo-0.2.6-py3-none-any.whl](./infer_turbo-0.2.6-py3-none-any.whl) | 推理插件，Python ≥ 3.10 |
| [infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl](./infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl) | GDN 算子依赖，Python 3.12、Linux aarch64、Ascend 910B（A2） |
| [SHA256SUMS.txt](./SHA256SUMS.txt) | 两个 wheel 的 SHA-256 校验清单 |

### 安装与配置

先在每个节点加载 CANN，确认已安装 vLLM 0.30.0、vLLM Ascend 0.30.0、匹配的 PyTorch、torch_npu 和 packaging ≥ 21。按使用场景选择安装包。

| 要使用的特性 | 需要安装的包 |
| --- | --- |
| ① INT8 AllReduce、② LM Head 在线量化 | 只需 `infer-turbo` 主插件 |
| ③ ADN W8A8、④ ADN QKV Norm 与 MRoPE 融合 | 主插件 + 另行安装与 CANN、torch_npu 匹配的 `adn_custom_ops` |
| ⑤ xllm_ops MegaGDN | 主插件 + 另行安装与设备匹配的 `xllm_ops` |
| ⑥ infer-ops GDN（本版新增） | 本页发布的 `infer-turbo 0.2.6` + `infer-ops 0.1.0` 双包 |

**使用 infer-ops GDN** 时，在 Python 3.12、Linux aarch64、Ascend 910B（A2）环境中，将本页两个 wheel 和校验清单下载到同一目录后执行。若装过同名实验包，请核对 SHA-256 并强制重装。

```bash
sha256sum -c SHA256SUMS.txt &&
python -m pip install --no-index --no-deps --force-reinstall \
  ./infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl \
  ./infer_turbo-0.2.6-py3-none-any.whl
```

**不使用 infer-ops GDN** 时，可只下载主插件和校验清单，再按上表补齐所选特性的依赖。

```bash
grep -F '  infer_turbo-0.2.6-py3-none-any.whl' SHA256SUMS.txt | sha256sum -c - &&
python -m pip install --no-index --no-deps --force-reinstall ./infer_turbo-0.2.6-py3-none-any.whl
```

### 特性与适用范围

**六项优化默认全部关闭。** 第 1、2 项通过 `--additional-config` 启用。若已有此参数，请将所需字段合入原 JSON。第 3～6 项仅在环境变量值为 `1` 时尝试启用。两项 ADN 可同时开启。两种 GDN 只能选一种，两个开关都为 `1` 时优先使用 xllm_ops。

将示例中的 `/path/to/model` 换成模型目录，保留原有的量化、并行和图模式参数。环境变量须在服务和所有 worker 启动前统一设置。若显式配置了 `VLLM_PLUGINS`，请在原名单中保留 `ascend` 和 `infer_turbo`。修改配置后重启服务和全部 worker。

#### 1. [INT8 AllReduce 通信量化](https://github.com/NAIE-lab/infer-turbo/blob/v0.30.0-infer-turbo-v0.2.6/docs/features/quantized-allreduce.md)

在 Atlas A2 上，先将满足条件的 BF16 张量量化为 INT8 做跨卡求和，再恢复为 BF16。适合多卡推理中单次通信量较大的场景。以下以 TP4 为例。

```bash
vllm serve /path/to/model --tensor-parallel-size 4 --dtype bfloat16 \
  --additional-config '{"quantized_all_reduce_config":{"enable":true,"min_numel":16777216}}'
```

- **触发条件**为 2～8 个 rank，输入至少二维、末维至少 64。`min_numel` 按单次通信的元素数计算，默认 16,777,216 个 BF16 元素（32 MiB）。小于门限或形状不符时保留原精度。
- FlashComm1/SP 替代 TP AllReduce 时此项自动关闭。其他设备或 TP 大于 8 时显式启用可能导致启动失败。
- **确认命中**时查找 worker 日志 `infer_turbo PR19000 INT8 AllReduce executed`。`Quantized AllReduce enabled` 只表示已启用。预热也可能触发首次调用，指定请求可对比 `quantized_ar.quantized_calls` 增量。

#### 2. [目标模型 LM Head 在线量化](https://github.com/NAIE-lab/infer-turbo/blob/v0.30.0-infer-turbo-v0.2.6/docs/features/lm-head-quantization.md)

模型加载时量化输出层权重，无需改写原始 checkpoint。使用标准 Ascend worker 和 Model Runner V2。A2/A3 使用动态 INT8，A5 使用 MXFP8，配置值均为 `w8a8_dynamic`。

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /path/to/model \
  --additional-config '{"lm_head_quantization":"w8a8_dynamic"}'
```

- 在线转换要求输出头为 FP16/BF16，且与输入词嵌入不共享权重。兼容的预量化输出头沿用 checkpoint 的加载方式。Runner V1、310P、Xlite 和自定义 worker 不支持该配置。
- **确认命中**时查找 `infer_turbo quantized target LM head weights online with INT8` 或末尾为 `MXFP8` 的日志。使用 ModelSlim 模型时保留 `--quantization ascend`。
- 在 A2 上同时启用第 1、2 项时，保留 V2 设置，将启动参数合并为 `--additional-config '{"quantized_all_reduce_config":{"enable":true},"lm_head_quantization":"w8a8_dynamic"}'`。

#### 3. [ADN W8A8 动态量化矩阵乘](https://github.com/NAIE-lab/infer-turbo/blob/v0.30.0-infer-turbo-v0.2.6/docs/features/qwen-adn.md#adn-w8a8-量化矩阵乘)

适用于使用 `AscendW8A8DynamicLinearMethod` 的线性层。普通输入先动态量化，已量化的 `PreparedLinearInput` 复用量化结果和缩放因子。启动前执行以下命令检查依赖并开启。

```bash
python -c 'from adn_custom_ops import adn_qbmm_qwen' &&
export INFER_TURBO_ENABLE_ADN_QBMM=1
```

沿用模型原有的 W8A8 启动命令。若 worker 无法导入该符号，保留 Ascend 的 `npu_quant_matmul` 路径。可用算子跟踪检查目标线性层是否调用 `adn_qbmm_qwen`。

#### 4. [ADN QKV Norm 与 MRoPE 融合](https://github.com/NAIE-lab/infer-turbo/blob/v0.30.0-infer-turbo-v0.2.6/docs/features/qwen-adn.md#adn-qkv-norm-与-mrope-融合)

在 Qwen 多模态 RoPE 路径中融合 QKV 拆分、Q/K 归一化与旋转位置编码。需要 Ascend 的 Qwen worker 补丁，启动前执行以下命令。

```bash
python -c 'from adn_custom_ops import adn_rope_qkv_norm_mrope' &&
export INFER_TURBO_ENABLE_ADN_MROPE=1
```

仅在未处于编译过程、QKV 为连续 BF16 张量且有 **1～72 行**时命中。其他多模态输入走原 Triton 算子，普通注意力沿用原实现。可用 72 行和 73 行输入对照跟踪 `adn_rope_qkv_norm_mrope` 的调用。两项 ADN 独立加载，导入其中一个失败不影响另一个。

#### 选择 GDN 实现前先检查模型配置

第 5、6 项均要求 K/V 头维为 128，每个 TP 分片有 1、2、4、8 或 16 个 K 头，每个 K 头对应 1～4 个 V 头。卷积宽度为 4、无偏置，使用 SiLU 激活和 BF16 卷积缓存，先做 RMSNorm（ε=1e-6）再门控。PCP 和 DCP 均为 1，关闭 KV 传输，最多 16 个草稿 token。

#### 5. [xllm_ops MegaGDN](https://github.com/NAIE-lab/infer-turbo/blob/v0.30.0-infer-turbo-v0.2.6/docs/features/mega-gdn.md)

适用于 A2/A3 上的 Qwen GDN 层，将因果卷积、递归注意力和门控 RMSNorm 融合执行。支持分页预填充、解码和推测验证，复用持久化的 `[K,V]` 状态。本版兼容带或不带 `batch_shared_cache` 参数的 Ascend 元数据接口。

另行安装按 [`8d1e03f`](https://github.com/Sinle4Cat/xllm-ops/tree/8d1e03f24f9fbc7192b812cf9a220fa702a92399) 构建的 `xllm_ops`，先检查初始化，再选择此实现。

```bash
python -c 'import xllm_ops; xllm_ops.initialize()' &&
export INFER_TURBO_ENABLE_INFER_OPS_GDN=0 &&
export INFER_TURBO_ENABLE_MEGA_GDN=1 &&
vllm serve /path/to/model --dtype bfloat16 --mamba-ssm-cache-dtype bfloat16
```

- 使用 BF16 模型及卷积缓存。SSM 支持 BF16、FP32。示例显式使用 BF16 状态缓存，以降低显存占用。
- **确认命中**时查找 `infer-turbo MegaGDN active (xllm_ops paged KV)`，随后可看到 SSM 缓存类型。缺少 xllm_ops 或层配置不兼容时可能直接报错，不会自动切换到第 6 项。

#### 6. [infer-ops GDN（新增）](https://github.com/NAIE-lab/infer-turbo/blob/v0.30.0-infer-turbo-v0.2.6/docs/features/infer-ops-gdn.md)

使用本页双包，在 Ascend 910B（A2）上按批次选择 GDN 算子。以下以四卡 Qwen3.6-27B W8A8（ModelSlim）为例，模型目录请替换为本地路径。

```bash
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
vllm serve /path/to/Qwen3.6-27B-w8a8 \
  --tensor-parallel-size 4 --quantization ascend \
  --dtype bfloat16 --mamba-ssm-cache-dtype bfloat16
```

| 双包可调用的算子 | 适用阶段与主要条件 |
| --- | --- |
| `MegaGdnPrefillOp` | 分页预填充。支持离散页表，可与解码请求同批运行。 |
| `MegaGdnFullDecode` | 纯解码或纯推测验证。最多 64 个请求、1,024 行，QKV/Z 使用动态量化 INT8 NZ 权重，BA 为 BF16，输入宽度为 64 的倍数且不超过 65,472。 |
| `MegaGdnMtpDecode` | 其余满足分页条件的解码和推测验证。每次最多 64 个请求，每请求最多 17 列，支持填充和已接受 token 数。 |

- 使用 infer-ops GDN 还要求输入为连续 BF16 张量，且关闭 LoRA 和动态权重传输。SSM 支持 BF16、FP16、FP32。缓存槽内连续，槽间可有填充，外步幅按 32 字节对齐。
- **未命中完整融合时**，仍可使用分页解码。设备、依赖、层或批次不满足分页条件时保留 Ascend 实现。算子下发后的错误直接抛出，避免重复写入状态。
- **确认命中**时用 NPU Profiler 查看目标请求的设备时间线，按上表核对算子。只看到插件加载或开关为 `1` 不能证明命中。图重放时 Python 调用计数可能不增加。

本次仅接入 infer-ops 的 GDN 领域。双包不包含桥接扩展，未安装桥接时跳过独立 `MegaGdnDecode`，独立 chunk 调用使用 Ascend 实现。若环境已安装 `infer_turbo_aclnn`，插件可能自动加载它。要复现双包配置，请使用没有该扩展的环境。

#### 关闭与回退

将 `quantized_all_reduce_config.enable` 改为 `false`，或移除 `lm_head_quantization`，可分别关闭前两项。第 3～6 项将对应环境变量设为 `0` 或取消设置。关闭配置后重启服务和全部 worker。若要恢复 Ascend 原生 GDN，请先同时关闭两个 GDN 开关，重启时重建缓存。

### 发布校验

在 Python 3.12、Linux aarch64 的隔离容器中安装上述两个 wheel，确认无桥接扩展。53 项插件 CPU 单元测试和 8 项发布与安装测试全部通过。两包的 CRC 和 RECORD 校验均通过。本次未进行整模型性能测试。

```text
fef4b76eed8cee9935515881e967077ab7c450c5f030209f266d02108d59b5b2  infer_turbo-0.2.6-py3-none-any.whl
7118f4e4454682ff50facc85c030a3ef8bd39df3d09015d4c92a52094783f59a  infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl
```

[GitHub 正式发布](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.6) · [版本清单](manifest.json)
