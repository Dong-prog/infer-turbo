#!/usr/bin/env bash
set -euo pipefail

# 复制本模板，在副本中填写实际配置，再用 bash 启动该副本。
# 验证日期 / infer-turbo、vLLM、vLLM Ascend 版本：
# 测试环境（设备、节点数或镜像版本）：
# 适用场景 / 本次启用的特性：

# 填写模型路径或模型 ID。
model=''
if [[ -z "$model" ]]; then
    echo '请先在验证脚本中填写 model。' >&2
    exit 2
fi

# 在此记录服务启动所需的环境变量与环境初始化命令。

# 按实际启动方式填写参数，每个选项与对应值分别作为数组元素。
# 多个特性共用 --additional-config 时，将它们写在同一个 JSON 中。
serve_args=(
    # --tensor-parallel-size 4
    # --max-model-len 32768
    # --host 127.0.0.1
    # --port 8000
    # --additional-config '{}'
)

exec vllm serve "$model" "${serve_args[@]}"
