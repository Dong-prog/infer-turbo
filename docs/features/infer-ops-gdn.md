# 0.2.5 分支的 infer-ops GDN

本分支基于[团队 0.2.5 正式版](https://github.com/NAIE-lab/infer-turbo/tree/v0.30.0-infer-turbo-v0.2.5)（`e4f36c8`），保留 INT8 AllReduce、LM Head 在线量化、ADN W8A8、ADN QKV Norm 与 MRoPE、xllm_ops MegaGDN。仅从团队主干移植 infer-ops 的五个 GDN 算子，其他六个领域的开关均无效。所有优化默认关闭。

## 安装和启用

基线为 vLLM 和 vLLM Ascend 0.30.0。以下示例适用于 Ascend 910B（A2）、Python 3.12、Linux aarch64。请在各节点加载 CANN，并安装与本机 torch、torch_npu 和 CANN 匹配的算子包。外部 `infer_ops` 提供算子库，主插件保持为纯 Python wheel。由于本分支和原正式包版本号相同，请核对交付的 SHA-256 后强制重装本分支包。

```bash
python -m pip install --no-deps ./infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl
python -m pip install --no-deps --force-reinstall ./infer_turbo-0.2.5-py3-none-any.whl
# 仅下表的两项桥接算子需要此扩展
python -m pip install --no-deps ./infer_turbo_aclnn-0.1.0+gdn-cp312-cp312-linux_aarch64.whl
```

桥接扩展也可以在本仓库根目录用 `python -m pip install --no-deps --no-build-isolation ./native/infer_ops` 构建。需要 C++ 编译器、torch_npu 头文件和 `ASCEND_HOME_PATH`。缺少扩展时仍可使用分页预填充、分页解码和完整融合解码。

```bash
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
```

服务和所有 worker 使用相同环境。设置了 `VLLM_PLUGINS` 时保留 `ascend` 和 `infer_turbo`。若外部算子包依赖 SHMEM，请将包内的动态库目录加入 `LD_LIBRARY_PATH`。每次修改后重启服务和所有 worker。

## 调度与回退

[注册入口](../../src/qwen_ops.py)与[图模式注册](../../src/plugin.py)使用相同的选择顺序。旧开关为 `1` 时优先选择 xllm_ops。两者都关闭时保留 Ascend 实现。新开关单独开启后，插件先检查设备、算子库和框架入口，再按层和批次检查输入、权重、缓存和元数据。条件不满足时沿用原实现。算子下发后发生的错误直接抛出，避免重复写入状态。

### [GDN](../../src/infer_ops/gdn.py) 和 [独立 GDN 路径](../../src/infer_ops/standalone.py)

预热时按设备、流和本地投影形状预留一组 BF16 分页预填充缓冲区，行数取 `max_num_batched_tokens`。不同层在同一流上依次复用，避免算子记录流时延长整批投影底层存储的生命周期。纯解码不经过这组拷贝。显存规划需要计入这些常驻张量。混合批次只在 CPU 侧掩码确认推测请求连续排在开头时直接切片，其他顺序仍按原索引分组和回填。

分页路径要求 Q/K 和 V 头维均为 128，K 头数为 1、2、4、8 或 16，每组 1–4 个 V 头，卷积宽度 4、无偏置、SiLU、先 RMSNorm 后门控、ε=1e-6。PCP=DCP=1，无 KV 传输、LoRA 或动态权重传输。卷积缓存 BF16，SSM 为 BF16、FP16 或 FP32，槽位内部连续，外步幅可填充且按 32 字节对齐。预热调用公开的 `gdn.prepare_device`。持久状态按 [K,V] 保存，单步退回 Ascend 时转换相关槽位并在返回后恢复布局。

| 算子 | 选择条件和执行方式 |
| --- | --- |
| `MegaGdnPrefillOp` | 按 Ascend 预填充分区、累计长度和离散页表处理完整序列，复用分页调度逻辑，可和解码同批运行。 |
| `MegaGdnFullDecode` | 纯解码或纯推测验证，最多 64 个请求、1024 行，每请求 1–17 列。QKV/Z 为 INT8 NZ 动态量化权重，BA 为 BF16，输入宽度为 64 的倍数且不超过 65472。支持非交错的合并或分离投影。 |
| `MegaGdnDecode` **桥接** | 未选中完整融合时，普通单步解码，1–32 个活动请求，无填充、无捕图，至多 1024 个连续槽位，卷积状态 3 行。 |
| `MegaGdnMtpDecode` | 其余合法分页解码与推测验证，每次最多 64 个请求、每请求最多 17 列，支持填充、接受长度及离散页表。 |
| `MegaChunkGdn` **桥接** | Ascend 独立 chunk helper 被调用时，单序列 1–8192 行、头维 128、V 头数不超过 64 且为 K 头数的整数倍、BF16 初始状态。转换状态布局并仅对输出乘 1/√128。 |

## 验证

安装本分支的 wheel 后，在仓库根目录执行以下命令。设备测试使用空闲的逻辑 0 号卡。最后一项需要桥接扩展。

```bash
python -m unittest discover -s tests/ut/infer_turbo -p 'test_*.py'
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
python tests/ut/ascend/test_mega_gdn_paged.py -v
python tests/ut/ascend/check_infer_ops_gdn.py
```

分页测试对照 CPU 参考值检查预填充、变长推测解码、缓存更新以及 BF16、FP16、FP32 三种状态类型。桥接测试比较单步解码、chunk 输出和状态。实际模型命中情况请通过 profiling 核对表中算子名。

关闭新路径时将 `INFER_TURBO_ENABLE_INFER_OPS_GDN` 设为 `0` 并重启。需要回到原正式包时，请对照[原发布说明](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.5)校验文件，再用 `--force-reinstall --no-deps` 安装。
