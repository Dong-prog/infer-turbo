# infer-turbo 安装包

| 版本 | 文件与安装方式 |
| --- | --- |
| [0.2.6 正式版](0.2.6/) | [infer-turbo 0.2.6](0.2.6/infer_turbo-0.2.6-py3-none-any.whl) 与 [infer-ops 0.1.0](0.2.6/infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl) · [SHA-256](0.2.6/SHA256SUMS.txt) · [发布说明](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.6) |
| [0.2.5 分支双包](0.2.5/) | 已归档的 GDN 分支构建，与 [0.2.5 原正式版](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.5) 同名同版本，校验值不同 |
| [最新正式版](latest/) | 固定别名供自动化安装。根据同一提交中的 [manifest.json](latest/manifest.json) 校验并恢复原始文件名。 |

在 [main](https://github.com/NAIE-lab/infer-turbo/tree/main) 或 [0.2.6](https://github.com/NAIE-lab/infer-turbo/tree/0.2.6) 源码根目录运行 `python scripts/latest_wheel.py install --with-infer-ops` 可安装最新配套双包。只需要插件时省略 `--with-infer-ops`。固定使用 0.2.6 时，按[版本目录中的安装说明](0.2.6/README.md)操作。

双包适用于 Python 3.12、Linux aarch64、vLLM 和 vLLM Ascend 0.30.0、Ascend 910B。GDN 默认关闭，双包不包含桥接扩展。
