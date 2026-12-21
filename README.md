# infer-turbo 安装包

| 版本 | 文件与安装方式 |
| --- | --- |
| [0.2.7 正式版](0.2.7/) | [infer-turbo 0.2.7](0.2.7/infer_turbo-0.2.7-py3-none-any.whl) 与 [infer-ops 0.1.0](0.2.7/infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl) · [SHA-256](0.2.7/SHA256SUMS.txt) · [发布说明与离线 ZIP](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.7) |
| [0.2.6 正式版](0.2.6/) | [infer-turbo 0.2.6](0.2.6/infer_turbo-0.2.6-py3-none-any.whl) 与 [infer-ops 0.1.0](0.2.6/infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl) · [SHA-256](0.2.6/SHA256SUMS.txt) · [发布说明](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.6) |
| [0.2.5 分支双包](0.2.5/) | 已归档的 GDN 分支构建，与 [0.2.5 原正式版](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.5) 同名同版本，校验值不同 |
| [最新正式版](latest/) | 固定别名供自动化安装。根据同一提交中的 [manifest.json](latest/manifest.json) 校验并恢复原始文件名。 |

在 [main](https://github.com/NAIE-lab/infer-turbo/tree/main) 或 [0.2.7](https://github.com/NAIE-lab/infer-turbo/tree/0.2.7) 源码根目录运行 `python scripts/latest_wheel.py install --with-infer-ops` 即可安装最新双包。只安装主插件时省略 `--with-infer-ops`。固定使用 0.2.7 时，按[版本目录中的说明](0.2.7/README.md)校验和安装。

0.2.7 适配 vLLM 和 vLLM Ascend 0.30.0。配套算子包适用于 CPython 3.12、Linux aarch64 和 Ascend 910B（A2）。7 个 infer-ops 领域默认关闭，24 个算子中有 12 个需要在目标机单独编译[桥接扩展](0.2.7/native/infer_ops/)。[接入指南](0.2.7/docs/features/infer-ops.md)列出了具体约束。
