# vLLM Ascend v0.30.0 推理性能记录

## 五项特性验证汇总

2026-12-12 在 125 环境（Ascend 910B4、Python 3.12、vLLM 和 vLLM Ascend 0.30.0）分别验证了 [PR #7](https://github.com/NAIE-lab/infer-turbo/pull/7) 和[回移 PR #8](https://github.com/NAIE-lab/infer-turbo/pull/8) 的源码构建包。每个包均通过 35 项插件单测、1 项独立进程配置测试和 1 项 MegaGDN 设备测试。这两次验证均使用对应 PR 的源码构建包，复测时请按提交选择源码，避免误用此前发布的同版本 wheel。

| 特性 | 完整插件验证范围 | 性能和精度依据 |
| --- | --- | --- |
| [INT8 AllReduce](../docs/features/quantized-allreduce.md) | 配置注册、默认值、量化条件和回退 | [0.2.0 四卡专项测试](../docs/features/quantized-allreduce.md#性能验证)记录 TTFT、TPOT 和各场景的 INT8 调用次数 |
| [LM Head 在线量化](../docs/features/lm-head-quantization.md) | 独立进程配置校验，模拟设备接口验证分块量化、预量化权重选择、INT8 和 MXFP8 转换及重复加载 | 下方 0.2.2 测试同时启用多项优化，无法据此分离 LM Head 的收益 |
| [ADN W8A8 矩阵乘](../docs/features/qwen-adn.md#adn-w8a8-量化矩阵乘) | 模拟普通和预量化输入，核对量化参数、bias 与输出类型 | 仍需使用原生扩展验证精度和吞吐 |
| [ADN QKV Norm 与 MRoPE 融合](../docs/features/qwen-adn.md#adn-qkv-norm-与-mrope-融合) | 模拟 1、72、73 行输入，覆盖非连续张量、编译路径和回退 | 仍需使用原生扩展验证精度和吞吐 |
| [分页 MegaGDN](../docs/features/mega-gdn.md) | 设备端对照 PyTorch，验证 BF16/FP32 状态、离散页、槽位填充和变长推测解码 | [公开预热接口 S2 复测](reports/megagdn-s2-warmup.md) · [独立包 S1～S5、工作区优化与输出差异](reports/qwen-adn-megagdn.md#megagdn-实机性能) |

两个 ADN 算子和 MegaGDN 默认关闭。注册测试交叉覆盖 8 种开关组合和 4 种 ADN 接口可用情况。见[本分支的完整插件测试及复现命令](reports/qwen-adn-megagdn.md#完整插件验证)。

### 如何比较历史数据

各次测试使用的包和负载不同。例如 AllReduce 专项的 S1 为 8K 输入、8K 输出，下面组合测试的 S1 为 8K 输入、2K 输出。请按各报告的负载和基线解读，不要按场景编号直接比较或相加收益。**专项报告的正值表示时延下降，下表的负值表示时延下降。**

## 2026/12/7 · infer-turbo 0.2.2

| 验证日期 | infer-turbo 版本 | 对比基线 | 本次验证的优化特性 | 对应的 vLLM / vLLM Ascend 版本 | 服务脚本配置 |
| --- | --- | --- | --- | --- | --- |
| 2026/12/7 | 0.2.2 | vLLM Ascend v0.30.0 / Dspark K8 | static kernel、[all reduce 通信量化](../docs/features/quantized-allreduce.md)、lm head 量化 | vLLM 0.30.0 / vLLM Ascend 0.30.0 | 原启动脚本为空，未留存具体参数 |

TTFT 为首个 token 的延迟，TPOT 为每个输出 token 的耗时，单位均为秒。对比列按 `（优化后耗时 − 基线耗时）/ 基线耗时 × 100%` 计算。对比列中，绿色负值表示延迟下降（性能提升），红色正值表示延迟上升（性能劣化）。

| 序号 | 场景 | 基线 TTFT（s） | 基线 TPOT（s） | 优化后 TTFT（s） | TTFT 对比 | 优化后 TPOT（s） | TPOT 对比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 8K+2K/8并发/64请求 | 2.799 | 0.0243 | 2.658 | $`\color{green}{-5.04\%}`$ | 0.0236 | $`\color{green}{-2.88\%}`$ |
| S2 | 20K+300/4并发/32请求 | 7.391 | 0.0313 | 7.216 | $`\color{green}{-2.37\%}`$ | 0.0285 | $`\color{green}{-8.95\%}`$ |
| S3 | GSM8K/8并发/64请求 | 0.57 | 0.0191 | 0.638 | $`\color{red}{11.93\%}`$ | 0.017 | $`\color{green}{-10.99\%}`$ |
| S4 | LongBench/4并发/24请求 | 2.951 | 0.0358 | 2.301 | $`\color{green}{-22.03\%}`$ | 0.0347 | $`\color{green}{-3.07\%}`$ |
| S5 | 20K+300/1并发/8请求 | 2.861 | 0.0166 | 2.891 | $`\color{red}{1.05\%}`$ | 0.0163 | $`\color{green}{-1.81\%}`$ |
| S6 | 2K+2k/32并发/200请求 | 37.5195 | 0.0437 | 31.78 | $`\color{green}{-15.30\%}`$ | 0.0381 | $`\color{green}{-12.81\%}`$ |
| S7 | 2K+2k/32并发/800请求 | 36.8142 | 0.0411 | 34.54 | $`\color{green}{-6.18\%}`$ | 0.0417 | $`\color{red}{1.46\%}`$ |
| S8 | 8K+8k/8并发/200请求 | 1.5335 | 0.0158 | 1.693 | $`\color{red}{10.40\%}`$ | 0.0149 | $`\color{green}{-5.70\%}`$ |
| S9 | 8K+8k/8并发/800请求 | 1.271 | 0.0154 | 1.258 | $`\color{green}{-1.02\%}`$ | 0.015 | $`\color{green}{-2.60\%}`$ |

## 归档服务启动配置

每次验证前，将[启动脚本模板](service-configs/serve-template.sh)复制到同目录，按 `插件版本-YYYYMMDD.sh` 命名。在副本中填写模型、环境变量和实际启动参数，用该副本启动服务。

将实际使用的脚本与性能记录一同提交。在该次验证的“服务脚本配置”单元格中，用相对链接指向脚本，例如 `[启动配置](service-configs/插件版本-YYYYMMDD.sh)`。如果基线组、优化组或不同场景使用了不同配置，可按组别或场景建子目录，分别保存同名脚本，并在单元格中注明各链接对应的配置。

## 下个版本特性路标

| 序号 | 计划特性 | 验证重点 | 参考资料 |
| --- | --- | --- | --- |
| 1 | 将 xLLM 框架接入的 ATB 算子迁移到 vLLM Ascend | 选定待迁移算子和对应的模型调用点，先对齐算子输出，再对比接入前后的算子耗时及端到端延迟。 | [xLLM 的 ATB 算子实现](https://github.com/xLLM-AI/xllm/tree/main/xllm-kernel/csrc/atb) |
| 2 | 将 DFlash2 最新优化合入 infer-turbo | 以 v0.30.0 已有的 DFlash2 实现为基线，确定要回移的上游提交。在相同模型、草稿模型和请求集下，对比平均接受长度、TPOT 和吞吐。 | [v0.30.0 DFlash2 使用指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/speculative_decoding.html#speculating-using-dflash2) · [上游已合入的 DFlash2 PR](https://github.com/vllm-project/vllm-ascend/pulls?q=is%3Apr+is%3Amerged+DFlash2+in%3Atitle) |
| 3 | 对比 Atlas A2 池化场景下的 layerWise 与 KVH1 压缩编码方案 | 固定模型、缓存容量和请求集，在相同的前缀复用条件下，对比两种方案的缓存占用、输出质量、TTFT 和 TPOT。 | [vLLM Ascend 分层 KV 池化说明（layerWise）](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.html) |
| 4 | 在 infer-turbo 中接入 MegaGDN 算子 | 适配基线中的 Gated DeltaNet 预填充路径，对齐算子输出，并用相同输入长度与并发数对比接入前后的 TTFT。 | [MegaGDN 中文技术介绍](https://github.com/huawei-csl/megagdn-pto/blob/main/blog/mega_gdn_zh.md) · [vLLM Ascend 接入 PR](https://github.com/vllm-project/vllm-ascend/pull/8872) |
