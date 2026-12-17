# infer-turbo 0.2.6 的 infer-ops GDN

0.2.6 提供六项可选优化，包括 INT8 AllReduce、LM Head 在线量化、ADN W8A8、ADN QKV Norm 与 MRoPE、xllm_ops MegaGDN 和 infer-ops GDN。所有开关默认关闭。本版本只接入 infer-ops 的 GDN 领域，归档中的两个包可用三个 GDN 入口。

## 安装和启用

从 [GitHub Release](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.6) 或[团队归档](https://github.com/NAIE-lab/infer-turbo/tree/wheel/0.2.6)获取两个 wheel 和校验文件，也可以使用[自动安装](../../README.md#自动化安装)。

使用 Linux aarch64、Python 3.12 和 Ascend 910B（A2）。请先加载 CANN，确认各节点已安装 vLLM 和 vLLM Ascend 0.30.0、匹配的 PyTorch 与 torch_npu，以及 packaging ≥ 21。实测环境为 Ascend 910B4、PyTorch 2.10.0、torch_npu 2.10.0.post7。

在包含两个 wheel 和 `SHA256SUMS.txt` 的目录执行以下命令。主插件可能与已有实验包同名同版本，使用 `--force-reinstall` 确保替换同版本文件。`--no-deps` 保留已配置的推理环境。

```bash
sha256sum -c SHA256SUMS.txt &&
python -m pip install --no-index --no-deps --force-reinstall \
  ./infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl \
  ./infer_turbo-0.2.6-py3-none-any.whl
```

要复现双包环境，请选择未安装桥接扩展的环境。重装这两个包会保留已有扩展，插件可自动加载它。用下面的命令核对版本、GDN 模块和扩展状态。

```bash
python - <<'PY'
from importlib.metadata import version
from importlib.util import find_spec
assert version("infer-turbo") == "0.2.6"
assert version("infer-ops") == "0.1.0"
assert find_spec("infer_turbo.infer_ops.gdn") is not None
assert find_spec("infer_turbo_aclnn") is None, "当前环境另有桥接扩展，请使用干净的双包环境"
print("infer-turbo 0.2.6 + infer-ops 0.1.0")
PY
```

所有优化默认关闭。请在服务和所有 worker 启动前统一配置以下变量，同时开启两种 GDN 时旧版 xllm_ops 优先。

```bash
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
```

如已设置 `VLLM_PLUGINS`，请在原有名单中保留 `ascend` 和 `infer_turbo`。修改后重启服务和所有 worker。回退到 Ascend 原生 GDN 时，将两个开关均设为 `0` 并重启。

## 调度与回退

[注册入口](../../src/qwen_ops.py)与[图模式注册](../../src/plugin.py)使用相同的选择顺序。旧开关为 `1` 时优先选择 xllm_ops。两者都关闭时保留 Ascend 实现。新开关单独开启后，插件先检查设备、算子库和框架入口，再按层和批次检查输入、权重、缓存和元数据。条件不满足时沿用原实现。算子下发后发生的错误直接抛出，避免重复写入状态。

### [双包支持的 GDN 算子](../../src/infer_ops/gdn.py)

预热时按设备、流和本地投影形状预留一组 BF16 分页预填充缓冲区，行数取 `max_num_batched_tokens`。不同层在同一流上依次复用，避免算子记录流时延长整批投影底层存储的生命周期。纯解码不经过这组拷贝。显存规划需要计入这些常驻张量。混合批次只在 CPU 侧掩码确认推测请求连续排在开头时直接切片，其他顺序仍按原索引分组和回填。

分页路径要求 Q/K 和 V 头维均为 128，K 头数为 1、2、4、8 或 16，每组 1–4 个 V 头，卷积宽度 4、无偏置、SiLU、先 RMSNorm 后门控、ε=1e-6。PCP=DCP=1，无 KV 传输、LoRA 或动态权重传输。卷积缓存 BF16，SSM 为 BF16、FP16 或 FP32，槽位内部连续，外步幅可填充且按 32 字节对齐。预热调用公开的 `gdn.prepare_device`。持久状态按 [K,V] 保存，单步退回 Ascend 时转换相关槽位并在返回后恢复布局。

| 算子 | 选择条件和执行方式 |
| --- | --- |
| `MegaGdnPrefillOp` | 按 Ascend 预填充分区、累计长度和离散页表处理完整序列，复用分页调度逻辑，可和解码同批运行。 |
| `MegaGdnFullDecode` | 纯解码或纯推测验证，最多 64 个请求、1024 行，每请求 1–17 列。QKV/Z 为 INT8 NZ 动态量化权重，BA 为 BF16，输入宽度为 64 的倍数且不超过 65472。支持非交错的合并或分离投影。 |
| `MegaGdnMtpDecode` | 其余合法分页解码与推测验证，每次最多 64 个请求、每请求最多 17 列，支持填充、接受长度及离散页表。 |

归档不含桥接扩展。未命中完整融合时，跳过独立 `MegaGdnDecode`，满足分页条件的请求走 `MegaGdnMtpDecode`。独立 chunk 调用沿用 Ascend 实现，不启用 `MegaChunkGdn`。双包路径仍需满足模型、数据类型和布局条件。

## 验证

安装并启用双包后，在 `0.2.6` 分支源码根目录执行以下命令。设备测试使用空闲的逻辑 0 号卡。

```bash
python -m unittest discover -s tests/ut/infer_turbo -p 'test_*.py'
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
python tests/ut/ascend/test_mega_gdn_paged.py -v
```

单元测试覆盖开关优先级、依赖缺失和算子回退。分页测试核对预填充、变长推测解码以及 BF16、FP16、FP32 三种缓存的输出和状态。要判断模型请求是否实际命中，请在设备时间线上检查表中算子。以上步骤不提供整模型吞吐或时延数据。
