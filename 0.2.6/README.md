# infer-turbo 0.2.6 双包归档

**infer-turbo 0.2.6 与 infer-ops 0.1.0** 适配 vLLM 和 vLLM Ascend 0.30.0。主插件从团队 [0.2.6 分支](https://github.com/NAIE-lab/infer-turbo/tree/0.2.6)的 [`33ca3f2`](https://github.com/NAIE-lab/infer-turbo/commit/33ca3f27b46097b300db14b5580f681fe33195d3) 构建。

### 下载

| 文件 | 用途 |
| --- | --- |
| [infer_turbo-0.2.6-py3-none-any.whl](./infer_turbo-0.2.6-py3-none-any.whl) | 推理插件，Python ≥ 3.10 |
| [infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl](./infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl) | GDN 算子依赖，Python 3.12、Linux aarch64、Ascend 910B（A2） |
| [SHA256SUMS.txt](./SHA256SUMS.txt) | 两个 wheel 的 SHA-256 校验清单 |

### 特性与适用范围

本版保留 INT8 AllReduce、LM Head 在线量化、ADN W8A8、ADN QKV Norm 与 MRoPE、xllm_ops MegaGDN，新增 **infer-ops GDN**。旧版 MegaGDN 兼容带或不带 `batch_shared_cache` 参数的 Ascend 元数据构建接口。所有优化默认关闭。

- 双包按输入条件选择 `MegaGdnPrefillOp`、`MegaGdnMtpDecode` 或 `MegaGdnFullDecode`。其他六个 infer-ops 领域不在本次发布范围内。
- 本次不发布桥接扩展。双包环境跳过独立 `MegaGdnDecode`，符合条件时使用分页解码。独立 chunk 调用保留 Ascend 实现。
- ADN 和旧版 MegaGDN 各自依赖 `adn_custom_ops` 和 `xllm_ops`。只使用原有功能时可单独安装主插件。

### 安装与启用 GDN

在所有节点加载 CANN，先确认已有匹配的 vLLM、vLLM Ascend、PyTorch、torch_npu 和 packaging。请在同一目录下载并校验双包。若之前使用过同名实验包，请按校验值区分并强制重装。

```bash
sha256sum -c SHA256SUMS.txt &&
python -m pip install --no-index --no-deps --force-reinstall \
  ./infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl \
  ./infer_turbo-0.2.6-py3-none-any.whl
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
```

服务和所有 worker 使用相同配置并重启。两个开关同时开启时 xllm_ops 优先。已安装的桥接扩展可能被自动加载，复现双包配置时请使用干净环境。[安装检查与回退](https://github.com/NAIE-lab/infer-turbo/blob/0.2.6/docs/features/infer-ops-gdn.md) · [六项优化的使用方式](https://github.com/NAIE-lab/infer-turbo/blob/0.2.6/README.md#优化特性)

### 发布校验

在 Python 3.12、Linux aarch64 的隔离容器中安装上述两个 wheel，确认无桥接扩展。53 项插件 CPU 单元测试和 8 项发布与安装测试全部通过。两包的 CRC 和 RECORD 校验均通过。本次未进行整模型性能测试。

```text
fef4b76eed8cee9935515881e967077ab7c450c5f030209f266d02108d59b5b2  infer_turbo-0.2.6-py3-none-any.whl
7118f4e4454682ff50facc85c030a3ef8bd39df3d09015d4c92a52094783f59a  infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl
```

[GitHub 正式发布](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.6) · [版本清单](manifest.json)
