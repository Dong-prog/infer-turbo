# infer-turbo 0.2.7 发布说明

[正式版与离线 ZIP](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.7) · [主插件](infer_turbo-0.2.7-py3-none-any.whl) · [算子包](infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl) · [SHA-256](SHA256SUMS.txt) · [源码](https://github.com/NAIE-lab/infer-turbo/tree/v0.30.0-infer-turbo-v0.2.7)

2026-12-21 · 适配 vLLM 0.30.0 与 vLLM Ascend 0.30.0

从 0.2.6 升级时，建议先替换主插件，保持原配置做回归。已有相同 SHA-256 的 infer-ops 0.1.0 可继续使用。原 GDN 开关也控制新增的两个桥接入口，安装桥接扩展后请重新验证 GDN 工作负载。

[构建验证与校验值](verification/README.md) · [构建清单](manifest.json) · [安装步骤](#选择安装方式)

## 相比 0.2.6 的变化

- 保留 INT8 AllReduce、LM Head 在线量化、ADN W8A8、ADN QKV Norm 与 MRoPE、xllm_ops MegaGDN 五项基础优化。加上七个 infer-ops 领域，合计 **12 个开关，默认全部关闭**。
- infer-ops 从 3 个 GDN 入口扩展至 **24 个算子**。其中 12 个使用算子包公开接口，另 12 个需要桥接。下表的后缀统一加前缀 `INFER_TURBO_ENABLE_INFER_OPS_`，设为 `1` 启用。
- 启用 `lm_head_quantization` 后，若 Qwen3 DSpark 的缩减词表草稿提供 `d2t` 且缺少 `lm_head.weight`，可在量化前从目标模型的 BF16 或 FP16 输出头取行。已有草稿头保持原样。此功能与 DSPARK 融合算子开关独立。
- QUANT 同时控制 W8A8 投影和 Qwen MTP 首批预填充优化。在符合条件的 910B 稠密 Qwen3.5/3.6 单层 MTP、TP4、MTP5 场景中，第一步保留全部输入，后四步仅处理有效前缀。图捕获、回放或元数据不匹配时沿用原路径。

| 开关后缀 | 算子数 | 其中需桥接 | 主要用途 |
| --- | ---: | ---: | --- |
| `GDN` | 5 | 2 | 分页预填充、解码、推测验证、分块计算 |
| `COMM_NORM` | 5 | 1 | 通信与残差归一化融合、动态量化、词表聚合 |
| `ATTENTION` | 4 | 3 | QKV、旋转位置编码、分页解码与 MLA 合并 |
| `MOE` | 4 | 4 | 专家路由、解码和结果合并 |
| `SPLIT` | 2 | 2 | GDN 投影拆分 |
| `DSPARK` | 3 | 0 | 草稿 KV、QKV 和贪心提议 |
| `QUANT` | 1 | 0 | W8A8 动态量化矩阵乘 |

MOE 和 SPLIT 的所有入口都依赖桥接。逐项条件见[算子接入指南](docs/features/infer-ops.md)，权重要求见 [LM Head 量化指南](docs/features/lm-head-quantization.md#dspark-缩减词表)。

## 选择安装方式

在各节点准备好上述两个 0.30.0 依赖并加载 CANN。主插件要求 Python ≥ 3.10。配套算子仅适用于 CPython 3.12、Linux aarch64、Ascend 910B（A2），需匹配 PyTorch、torch_npu 与 CANN。离线包不包含这些基础依赖、adn_custom_ops 或 xllm_ops。各节点需使用相同的包和配置。

### 只装主插件

将主插件和 `SHA256SUMS.txt` 放在同一目录。若只拿到 wheel，请先将 `sha256sum` 的输出与交付方提供的摘要比对。`scripts/latest_wheel.py` 跟随远端 latest，固定版本时使用本地文件。

```bash
grep '  infer_turbo-0.2.7-py3-none-any.whl$' SHA256SUMS.txt | sha256sum -c - &&
python -m pip install --no-index --no-deps --force-reinstall ./infer_turbo-0.2.7-py3-none-any.whl
```

### 安装双包

将 ZIP 和同名 `.sha256` 文件放在同一目录，在空目录中解压。校验失败时停止安装。

```bash
set -e
sha256sum -c infer-turbo-0.2.7-infer-ops-0.1.0.zip.sha256
unzip infer-turbo-0.2.7-infer-ops-0.1.0.zip
cd release-0.2.7
sha256sum -c SHA256SUMS.txt
python -m pip install --no-index --no-deps --force-reinstall \
  ./infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl \
  ./infer_turbo-0.2.7-py3-none-any.whl
```

需要桥接入口时，在目标机准备好 C++ 编译器、setuptools、torch_npu 头文件和 `ASCEND_HOME_PATH`，在含 `native` 的目录中执行以下命令。双包内提供桥接源码，编译结果与目标机环境有关。

```bash
python -m pip install --no-index --no-deps --no-build-isolation --force-reinstall ./native/infer_ops
python -c 'import torch, torch_npu, infer_turbo_aclnn'
```

使用随包的 SHMEM 库时，将库路径加入每个 worker 的环境。以下示例仅开启 infer-ops GDN。若同时启用旧 MegaGDN，xllm_ops 优先。

```bash
export LD_LIBRARY_PATH="$(python -c 'import infer_ops; print(infer_ops.get_shmem_lib_dir())'):$LD_LIBRARY_PATH"
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
```

## 部署验收

1. 在服务实际使用的 Python 环境执行下列检查。使用双包时另查 `python -m pip show infer-ops`，版本应为 0.1.0。
2. 若配置了 `VLLM_PLUGINS`，保留 `ascend` 和 `infer_turbo`。同步各 rank 的环境并重启服务和 worker。先关闭优化执行固定输入，再逐项开启。检查日志或设备跟踪，确认实际调用了目标算子。
3. 固定模型、采样、并发和输入长度，对比输出、TTFT、TPOT、吞吐和显存。算子下发前不符合条件时可回退，下发后发生的执行错误会抛出。历史性能记录不代表本次 wheel 的实机结果。

```bash
python - <<'PY'
from importlib.metadata import distribution, version
pkg = distribution("infer-turbo")
assert pkg.version == "0.2.7", pkg.version
assert version("vllm") == version("vllm-ascend") == "0.30.0"
plugins = {ep.group: ep.value for ep in pkg.entry_points if ep.name == "infer_turbo"}
assert plugins["vllm.general_plugins"] == "infer_turbo.plugin:register"
assert plugins["vllm.platform_plugins"] == "infer_turbo.plugin:register_platform_config"
print(pkg.version, pkg.locate_file("infer_turbo"), plugins)
PY
```

## 回退到 0.2.6

先关闭新增开关，移除依赖 0.2.7 的配置。若 DSpark 草稿依赖补入的输出头，先准备完整权重或关闭该推测配置。从 [0.2.6 归档](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.6) 取得旧主包和对应清单，在独立目录校验并重装，重启所有进程。仅为本次安装的桥接扩展可按需卸载。

```bash
grep '  infer_turbo-0.2.6-py3-none-any.whl$' SHA256SUMS.txt | sha256sum -c - &&
python -m pip install --no-index --no-deps --force-reinstall ./infer_turbo-0.2.6-py3-none-any.whl
```
