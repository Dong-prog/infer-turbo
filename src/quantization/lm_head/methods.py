# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Quantize floating-point vocabulary shards during model loading."""

import torch
import torch_npu
from vllm.logger import init_logger
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

logger = init_logger(__name__)

_WEIGHT_QUANT_CHUNK_ROWS = 4096
_MX_GROUP_SIZE = 32


def _check_weight_dtype(dtype: torch.dtype) -> None:
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Online LM head quantization requires float16 or bfloat16 weights.")


class OnlineInt8LMHeadMethod(AscendW8A8DynamicLinearMethod):
    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, torch.Tensor]:
        _check_weight_dtype(params_dtype)
        return {"weight": torch.empty(output_size, input_size, dtype=params_dtype)}

    def get_perchannel_param(self, output_size: int, params_dtype: torch.dtype) -> dict[str, torch.Tensor]:
        return super().get_perchannel_param(output_size, torch.float32)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight = layer.weight.data
        _check_weight_dtype(weight.dtype)
        quantized = torch.empty_like(weight, dtype=torch.int8)
        scales = torch.empty(weight.shape[0], device=weight.device, dtype=torch.float32)
        for start in range(0, weight.shape[0], _WEIGHT_QUANT_CHUNK_ROWS):
            end = min(start + _WEIGHT_QUANT_CHUNK_ROWS, weight.shape[0])
            chunk, scale = torch_npu.npu_dynamic_quant(weight[start:end].contiguous(), dst_type=torch.int8)
            quantized[start:end].copy_(chunk)
            scales[start:end].copy_(scale)
            del chunk

        layer.weight.data = quantized
        del weight, quantized
        layer.weight_scale.data = scales
        layer.weight_offset.data.zero_()
        super().process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True
        logger.info_once("infer_turbo quantized target LM head weights online with INT8.")


class OnlineMXFP8LMHeadMethod(AscendW8A8MXFP8DynamicLinearMethod):
    def __init__(self):
        super().__init__()
        # The checkpoint's group size describes its other layers.
        self.group_size = _MX_GROUP_SIZE

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, torch.Tensor]:
        _check_weight_dtype(params_dtype)
        return {"weight": torch.empty(output_size, input_size, dtype=params_dtype)}

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight = layer.weight.data
        _check_weight_dtype(weight.dtype)
        quantized = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
        scales = torch.empty_like(layer.weight_scale, device=weight.device)
        for start in range(0, weight.shape[0], _WEIGHT_QUANT_CHUNK_ROWS):
            end = min(start + _WEIGHT_QUANT_CHUNK_ROWS, weight.shape[0])
            chunk, scale = torch_npu.npu_dynamic_mx_quant(
                weight[start:end].contiguous(),
                dst_type=torch.float8_e4m3fn,
                block_size=self.group_size,
                scale_alg=self.dynamic_mx_quant_scale_alg,
            )
            quantized[start:end].copy_(chunk)
            # The kernel pads to an even number of groups. The base method
            # applies its own padding when building the matmul scale layout.
            scales[start:end].copy_(scale.reshape(end - start, -1)[:, : scales.shape[1]])
            del chunk

        layer.weight.data = quantized
        del weight, quantized
        layer.weight_scale.data = scales
        # Layerwise reload has materialized a fresh floating-point shard. vLLM
        # preserves the previous kernel storage after postprocessing.
        layer._mxfp8_transformed = False
        super().process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True
        logger.info_once("infer_turbo quantized target LM head weights online with MXFP8.")
