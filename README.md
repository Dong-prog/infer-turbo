# infer-turbo

**infer-turbo 是面向 vLLM / vLLM Ascend 的性能优化插件。** 它把基线之外的优化打成独立 wheel，安装到已有推理环境后由 vLLM 加载。当前发布版适配 vLLM **0.30.0** 与 vLLM Ascend **0.30.0**，提供 Atlas A2 上的 **INT8 AllReduce 通信量化**。这项优化针对多卡间的大张量通信，默认关闭。

## 下载列表

以下三个版本均适配上述 0.30.0 基线。首次部署可直接安装 **0.2.2**，其中已包含前两版的通信量化和配置修复。请先用有仓库读取权限的 GitHub 账号登录。

| 插件版本 | 版本说明 | 下载 |
| --- | --- | --- |
| **0.2.2** | 从独立的增量插件仓库构建，包含 0.2.1 的通信量化实现。 | [下载 wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.2/infer_turbo-0.2.2-py3-none-any.whl) · [发布说明与 SHA-256](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.2) |
| 0.2.1 | 修复独立启动的 EngineCore 进程读取通信量化配置的问题。 | [下载 wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.1/infer_turbo-0.2.1-py3-none-any.whl) · [发布说明与 SHA-256](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.1) |
| 0.2.0 | 将上游 PR #19000 的 INT8 AllReduce 回移到 0.30.0 基线。 | [下载 wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.0/infer_turbo-0.2.0-py3-none-any.whl) · [发布说明与 SHA-256](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.0) |

## 使用指南

```mermaid
flowchart TD
    A["核对 vLLM、vLLM Ascend 版本和设备型号"] --> B["下载匹配的 wheel，在所有推理节点安装"]
    B --> C["将通信量化开关合入服务启动参数"]
    C --> D["重启服务和全部 worker，发送代表性请求"]
    D --> E{"worker 日志出现 INT8 执行记录？"}
    E -->|是| F["对照关闭量化时的输出质量、吞吐和延迟"]
    E -->|否| G["检查通信组、张量大小和 FlashComm1/SP 配置"]
```

### 1. 在推理环境中安装

在启动服务和运行 worker 的各个 Python 环境中，确认 `vllm` 和 `vllm-ascend` 均为 `0.30.0`。从上表下载 wheel，将它复制到每个节点，并与发布页的 SHA-256 对照。以下命令以 Linux 和插件 0.2.2 为例。

```bash
python -m pip show vllm vllm-ascend
sha256sum infer_turbo-0.2.2-py3-none-any.whl
python -m pip install ./infer_turbo-0.2.2-py3-none-any.whl
python -m pip check
python -m pip show infer-turbo
```

### 2. 启用通信量化

通信量化将符合条件的 BF16 张量量化为 INT8 后执行 AllReduce，再返回 BF16 结果。对 Atlas A2 上的四卡服务，可用以下命令启动。将 `/path/to/model` 换成模型路径。已有 `--additional-config` 时，只把 `quantized_all_reduce_config` 字段合入原 JSON，保留其他设置。

```bash
vllm serve /path/to/model --tensor-parallel-size 4 \
  --additional-config '{"quantized_all_reduce_config":{"enable":true,"min_numel":16777216}}'
```

| 配置或条件 | 对服务的影响 |
| --- | --- |
| `enable` | 默认 `false`。改为 `true` 后重启服务和全部 worker。部署若设置了 `VLLM_PLUGINS`，请在各进程已有名单中追加 `infer_turbo`。 |
| `min_numel` | 按**单次 AllReduce 的元素数**判断。默认 16,777,216 个 BF16 元素，即 32 MiB。小于门限的调用使用原精度。 |
| 设备与并行度 | 量化路径支持 Atlas A2、2～8 个 rank 的通信组。其他设备上显式启用可能导致启动报错。启用量化时 TP 最大为 8，更大的非 TP 通信组使用原精度。 |
| 张量与通信路径 | 输入须为 BF16、至少二维，且最后一维至少 64。FlashComm1/SP 替代 TP AllReduce 时，插件会关闭此项优化。融合通信也可能绕过该入口。 |

### 3. 验证效果与回滚

先在 worker 日志中查找 `Quantized AllReduce enabled`，确认通信器已启用量化。再发送有代表性的推理请求，查找 `infer_turbo PR19000 INT8 AllReduce executed`。这是通信器首次实际执行量化的记录。若只有第一条日志，优先检查单次通信是否达到门限、输入是否为 BF16，以及请求是否经过该通信器。

用同一模型、并行配置和请求集分别在开关关闭和开启时测试，比较输出质量、吞吐和延迟。要关闭量化，将已有配置中的 `enable` 改为 `false` 并重启。要卸载插件，在每个运行环境中执行 `python -m pip uninstall infer-turbo`，从显式插件名单中移除 `infer_turbo`，移除启动参数中的通信量化配置，然后重启。

## 开发指南

```mermaid
flowchart TD
    A["Fork 团队仓库，从 main 创建特性分支"] --> B["在 src 增加优化并补充测试"]
    B --> C["构建并安装 wheel，运行 CPU 与目标设备测试"]
    C --> D["向团队 main 提交 PR 并合入"]
    D --> E{"该特性需要交付到哪个基线？"}
    E -->|暂不发布| F["保留在 main，可下载 Actions 测试包"]
    E -->|例如 0.30.0| G["挑选 main 提交，向 releases/v0.30.0 提回移 PR"]
    G --> H["在目标基线验证并合入"]
    H --> I["新插件版本通过 CI 后发布 Release wheel"]
```

### 1. 从 main 开发增量特性

先创建或复用个人私有 fork。`origin` 指向个人 fork，`team` 指向团队仓库。把 `YOUR_GITHUB_LOGIN` 和示例分支名换成自己的值。[创建 fork](https://github.com/NAIE-lab/infer-turbo/fork)

```bash
git clone https://github.com/YOUR_GITHUB_LOGIN/infer-turbo.git
cd infer-turbo
git remote add team https://github.com/NAIE-lab/infer-turbo.git
git fetch team
git switch --no-track -c feat/my-optimization team/main
```

当前基线是上游 `releases/v0.30.0` 的 `8ffce5a`。先定位基线中的调用点，再把新增逻辑或适配器放在 `src/` 下。对应上游模块时沿用相对路径，例如 `vllm_ascend/platform.py` 对应 `src/platform.py`。setuptools 将 `src/` 映射为 wheel 内的 `infer_turbo` 包。[上游基线提交](https://github.com/vllm-project/vllm-ascend/commit/8ffce5a1715102102d91ceb56129e93d3307dcf2) · [打包配置](pyproject.toml)

以通信量化为例，按调用顺序可以找到以下接入点。[上游 PR #19000](https://github.com/vllm-project/vllm-ascend/pull/19000)

| 接入点 | 实现位置 |
| --- | --- |
| 插件发现与配置 | 平台插件入口提前注册配置，使独立启动的 EngineCore 能解析量化字段。通用插件入口注册通信器。[plugin.py](src/plugin.py) · [ascend_config.py](src/ascend_config.py) |
| 平台与通信器选择 | 平台返回 Turbo 通信器子类。子类读取配置并在 `all_reduce()` 中选择执行路径。[platform.py](src/platform.py) · [npu_communicator.py](src/distributed/device_communicators/npu_communicator.py) |
| 通信算子 | 对满足门限的张量计算各 rank 共享的逐通道缩放因子，执行 INT8 求和，再反量化。新增优化若共用此入口，需定义选择顺序并测试回退行为。[quantized_all_reduce.py](src/distributed/device_communicators/quantized_all_reduce.py) |

### 2. 用构建出的 wheel 验证改动

在仓库根目录使用独立的 Python 3.12 环境执行以下命令。CPU 测试从临时目录加载已安装的 wheel，检查插件入口、包内路径、量化数值和回退行为。`--no-deps` 仅用于此 CPU 测试环境。

```bash
REPO=$(pwd)
TEST_DIR=$(mktemp -d)
python -m pip install build
python -m build --wheel --outdir "$TEST_DIR/dist" .
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --force-reinstall "$TEST_DIR"/dist/*.whl
(cd "$TEST_DIR" && python "$REPO/tests/ut/infer_turbo/test_quant_allreduce.py")
```

在装有对应 vLLM Ascend 基线的 Atlas A2 环境中安装同一 wheel 后，可分别验证独立进程的配置加载，以及四卡 HCCL 通信的数值和耗时。第二条命令比较同一组 80 MiB BF16 输入的原精度与量化 AllReduce 延迟。

```bash
python tests/e2e/infer_turbo/test_spawn_config.py
torchrun --standalone --nproc-per-node=4 tests/e2e/infer_turbo/bench_quantized_all_reduce.py
```

### 3. 先合入 main，按需回移

将特性提交并推到个人 fork。PR 的目标选 `NAIE-lab/infer-turbo:main`，说明适用基线、启用方式、回退条件，并附上测试结果。性能改动同时记录硬件、负载和开关前后的对照数据。私有 fork 的 PR 若未触发 Actions，可在 PR 中附上本地 wheel 测试结果供评审。[团队 main 分支](https://github.com/NAIE-lab/infer-turbo/tree/main)

```bash
git add src tests
git diff --cached --stat
git commit -s -m "Add incremental inference optimization"
git push -u origin feat/my-optimization
```

特性合入 `main` 后，如需交付到 0.30.0，从团队的 `releases/v0.30.0` 新建回移分支。以下示例适用于已 squash 为单个提交的特性，将 `MAIN_COMMIT_SHA` 换成其在 `main` 上的提交号。

```bash
git fetch team
git switch --no-track -c backport/my-optimization-v0.30.0 team/releases/v0.30.0
git cherry-pick -x MAIN_COMMIT_SHA
git push -u origin backport/my-optimization-v0.30.0
```

向 `releases/v0.30.0` 提交回移 PR，关联原 PR，在目标基线上验证后合入。适配新的上游基线时，发布分支与上游同名，并同步更新依赖版本、基线提交和下载列表。

### 4. 获取测试包与发布正式版本

- 验证某次提交时，在 Actions 中按分支和提交号选择成功运行，从摘要下载 ZIP 并解压。例如 `infer-turbo-0.2.2-py3-none-any.zip` 内含可用 pip 安装的 `infer_turbo-0.2.2-py3-none-any.whl`。[wheel 构建记录](https://github.com/NAIE-lab/infer-turbo/actions/workflows/infer_turbo_wheel.yml)
- 发布新版本时，在发布改动中更新 `pyproject.toml` 的插件版本和本页下载列表。发布分支收到推送后，CI 核对分支名与 wheel 声明的 vLLM Ascend 基线，测试通过后以 `v<基线版本>-infer-turbo-v<插件版本>` 创建 Release。已有同名 Release 时，该次构建的 wheel 可从 Actions 获取。[发布工作流](.github/workflows/infer_turbo_wheel.yml) · [所有正式版本](https://github.com/NAIE-lab/infer-turbo/releases)
