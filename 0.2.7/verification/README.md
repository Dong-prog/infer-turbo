# infer-turbo 0.2.7 构建验证

源码取自 `0.2.7` 分支提交 `ddd53a398dfc2990c6001375ccab6979c6cdd6c2`。使用 Git 快照构建，排除工作区未跟踪文件。两次独立构建使用相同的 `SOURCE_DATE_EPOCH`，生成的主插件逐字节相同。工具版本见 [manifest.json](../manifest.json)。

| 检查 | 结果 |
| --- | --- |
| [安装与加载](smoke.txt) | 独立安装目录内加载 0.2.7，识别 vLLM 通用插件和平台插件入口 |
| [CPU 单元测试](unit.txt) | 92 项通过，PyTorch 2.10.0+cpu |
| [发布脚本测试](release.txt) | 8 项通过，测试使用模拟的历史发布数据 |
| 主包内容 | 32 个 Python 文件与 Git 源码逐字节一致，未混入编译产物 |
| 双包完整性 | 两个 wheel 的 RECORD 清单、文件长度、摘要和 ZIP CRC 均通过 |
| 算子静态检查 | 复用 0.2.6 配套的 infer-ops 0.1.0，核对其历史 SHA-256，并确认 AArch64 动态库导出 24 对 ACLNN 执行与工作区查询符号 |

本次构建使用 Windows CPU 环境。未编译可选桥接扩展，未启动 vLLM Ascend 服务，未运行 NPU 精度、多卡通信或性能测试。目标机复测命令见[验证与边界](../docs/features/infer-ops.md#验证与边界)。

| 文件 | SHA-256 |
| --- | --- |
| `infer_turbo-0.2.7-py3-none-any.whl` | `ee424487f0c31b14e0f098844e210a1e1c60b851f43417e1bdc7983283abe25c` |
| `infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl` | `7118f4e4454682ff50facc85c030a3ef8bd39df3d09015d4c92a52094783f59a` |
