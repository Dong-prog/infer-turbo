# infer-turbo 0.2.5 与 infer-ops 0.1.0

本目录配套提供两个 wheel。插件基于[团队 0.2.5 正式版](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.5)的 `e4f36c8`，从 `47cd26858e61ad972b149c2ddf77b253c3d8e4ee` 构建。它保留 INT8 AllReduce、LM Head 在线量化、ADN W8A8、ADN QKV Norm 与 MRoPE、xllm_ops MegaGDN，仅新增 infer-ops GDN。原有优化按需另配各自依赖。

| 文件 | 用途 |
| --- | --- |
| [infer_turbo-0.2.5-py3-none-any.whl](infer_turbo-0.2.5-py3-none-any.whl) | vLLM Ascend 插件，控制 GDN 调度与回退 |
| [infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl](infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl) | 配套 Ascend 算子库 |
| [SHA256SUMS.txt](SHA256SUMS.txt) | 两个 wheel 的 SHA-256 校验值 |

## 获取归档

已解压或下载上述文件时，直接进入[安装和启用](#安装和启用)。也可以在有仓库读取权限的环境中，执行以下命令获取同一提交中的文件。请使用 `wheel` 分支的 `0.2.5/` 目录。`latest/` 和原 Release 有独立的发布流程。

```bash
git clone --depth 1 --single-branch --branch wheel https://github.com/NAIE-lab/infer-turbo.git infer-turbo-wheels
cd infer-turbo-wheels/0.2.5
```

## 安装和启用

使用 Linux aarch64、Python 3.12 和 Ascend 910B（A2）。请先加载 CANN，确认各节点已安装 vLLM 和 vLLM Ascend 0.30.0、匹配的 PyTorch 与 torch_npu，以及 packaging ≥ 21。实测环境为 Ascend 910B4、PyTorch 2.10.0、torch_npu 2.10.0.post7。

在包含两个 wheel 和 `SHA256SUMS.txt` 的目录执行以下命令。主插件和原正式包同名同版本，使用 `--force-reinstall` 确保替换同版本文件。`--no-deps` 保留已配置的推理环境。

```bash
sha256sum -c SHA256SUMS.txt &&
python -m pip install --no-index --no-deps --force-reinstall \
  ./infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl \
  ./infer_turbo-0.2.5-py3-none-any.whl
```

要复现双包环境，请选择未安装桥接扩展的环境。重装这两个包会保留已有扩展，插件可自动加载它。用下面的命令核对版本、GDN 模块和扩展状态。

```bash
python - <<'PY'
from importlib.metadata import version
from importlib.util import find_spec
assert version("infer-turbo") == "0.2.5"
assert version("infer-ops") == "0.1.0"
assert find_spec("infer_turbo.infer_ops.gdn") is not None
assert find_spec("infer_turbo_aclnn") is None, "当前环境另有桥接扩展，请使用干净的双包环境"
print("infer-turbo 0.2.5 + infer-ops 0.1.0")
PY
```

所有优化默认关闭。请在服务和所有 worker 启动前统一配置以下变量，同时开启两种 GDN 时旧版 xllm_ops 优先。

```bash
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
```

如已设置 `VLLM_PLUGINS`，请在原有名单中保留 `ascend` 和 `infer_turbo`。修改后重启服务和所有 worker。回退到 Ascend 原生 GDN 时，将两个开关均设为 `0` 并重启。

## 双包覆盖范围

归档不含桥接扩展。设备、模型、数据类型、形状和布局符合条件时，可用以下三个算子。未满足条件时沿用原有实现。

| 入口 | 行为 |
| --- | --- |
| `MegaGdnPrefillOp` | 使用分页预填充，支持离散页表和混合批次 |
| `MegaGdnMtpDecode` | 使用分页解码，处理普通单步解码或推测验证 |
| `MegaGdnFullDecode` | 投影格式和批次满足条件时走完整融合解码 |

双包环境跳过独立的 `MegaGdnDecode`，完整融合未命中时，符合分页条件的请求走分页解码。独立 chunk 调用保留 Ascend 实现，不启用 `MegaChunkGdn`。

## 验证结果

2026-12-17 在 Ascend 910B4 单卡上用独立容器验证，仅安装本目录的两个 wheel，已确认桥接模块不存在。

- vLLM 成功注册 Qwen GDN 和图模式入口，三个算子接口可用。
- 分页预填充接变长推测解码测试通过，覆盖 BF16、FP16 和 FP32 状态缓存。
- FullDecode 通过 22 项数值测试和 13 项边界回归。批量为 1、4、8 时各回放 ACLGraph 100 次，输出、卷积缓存和状态缓存均无逐位差异。

[双包实机日志](verification/smoke-no-bridge-47cd268.log)记录了注册、分页和算子测试。日志中原生 Triton 卷积接口缺失，原生回退路径在完整解码图捕获时可能引入同步。本次未测量整模型吞吐和时延。
