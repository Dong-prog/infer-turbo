# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import torch
import torch_npu
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


def make_adn_apply(adn_qbmm_qwen):
    def apply(self, layer, x, bias=None, tp_rank=0):
        if isinstance(x, PreparedLinearInput):
            quantized_x = x.quantized
            assert x.scale is not None
            pertoken_scale = x.scale
            output_dtype = x.output_dtype
        else:
            quantized_x, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type=self.act_quant_type)
            output_dtype = x.dtype
        if pertoken_scale.dim() == 2:
            quantized_x = quantized_x.squeeze(dim=1)
            pertoken_scale = pertoken_scale.squeeze(dim=1)

        return adn_qbmm_qwen(
            quantized_x,
            layer.weight,
            layer.weight_scale,
            pertoken_scale,
            bias=bias if self.act_quant_type == torch.int8 else None,
            output_dtype=output_dtype,
        )

    return apply
