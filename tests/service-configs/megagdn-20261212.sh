#!/bin/bash
set -euo pipefail
arm=$1
base=/wheel-env
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 VLLM_HOST_IP=127.0.0.1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HCCL_DETERMINISTIC=true HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
case "$arm" in
    off) ;;
    on)
        export VLLM_PLUGINS="$VLLM_PLUGINS,infer_turbo"
        export PYTHONPATH="$PWD/packages:$base/packages:${PYTHONPATH:-}"
        export ASCEND_CUSTOM_OPP_PATH="$base/packages/xllm_ops/opp/vendors/custom_xllm_gdn_xllm_math${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        python -c 'import torch_npu, xllm_ops; from importlib.metadata import version; assert version("infer-turbo") == "0.2.4+megagdn.6.only"; xllm_ops.initialize()'
        ;;
    *) exit 2 ;;
esac
cmd=(vllm serve /model --host 127.0.0.1 --port 39061 --served-model-name qwen36 \
    --quantization ascend --dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --tensor-parallel-size 4 \
    --max-model-len 75808 --max-num-seqs 8 --max-num-batched-tokens 32768 \
    --gpu-memory-utilization 0.9 --enable-prefix-caching --mamba-cache-mode align \
    --enable-chunked-prefill --enable-prompt-tokens-details --trust-remote-code \
    --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16,20,24,28,32,36,40,44,48]}' \
    --language-model-only --seed 42 --disable-uvicorn-access-log --cudagraph-metrics)
mkdir -p "$arm"
python -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${cmd[@]}" > "$arm/command.json"
exec "${cmd[@]}"
