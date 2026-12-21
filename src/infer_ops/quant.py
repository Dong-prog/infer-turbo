# SPDX-License-Identifier: Apache-2.0
"""Keep Ascend's NZ weight and materialize one packed projection at a time."""

import torch

from .runtime import hook


def projection(n, k):
    return (k == 5120 and n in (34816, 17408, 8704, 16384, 8192, 4096, 14336, 7168, 3584)) or (
        n == 5120 and k in (17408, 8704, 4352, 6144, 3072, 1536)
    )


def use_packed(rows, n, k):
    # Small 910B4 decode batches are faster on the stock NZ path. The
    # narrower TP4 attention output needs more rows to amortize packing.
    minimum = 4096 if (n, k) == (5120, 1536) else 1024
    return minimum <= rows <= 2**31 - 1


def pack_kn(weight):
    """Pack dense [K,N] as [N/128,K/32,128,32] for the current projection."""
    k, n = weight.shape
    # Two simple transposes beat a 4-D permutation on 910B4. The second
    # transpose moves contiguous 32-byte blocks, matching the vendor packer.
    nk = weight.t().contiguous()
    del weight
    return nk.view(n // 128, 128, k // 32, 32).transpose(1, 2).contiguous()


def _pack_projection(weight, fmt):
    import torch_npu

    return pack_kn(torch_npu.npu_format_cast(weight, 2) if fmt == 29 else weight)


def dispatch_quant(data, weight, scale, token, matmul):
    import torch_npu

    k, n = weight.shape
    if use_packed(data.shape[0], n, k):
        fmt = torch_npu.get_npu_format(weight)
        if fmt in (0, 2, 29):
            try:
                packed = _pack_projection(weight, fmt)
            except torch.OutOfMemoryError:
                # Only conversion is optional. Never retry a dispatched kernel.
                pass
            else:
                return matmul(data, packed, scale, token)
    return torch_npu.npu_quant_matmul(data, weight, scale, pertoken_scale=token, output_dtype=torch.bfloat16)


def install_quant(provider):
    import torch_npu
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
        AscendW8A8DynamicLinearMethod as Method,
    )
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    if not provider.has("XllmW8a8QuantMatmul"):
        return
    matmul = provider.ops.w8a8_quant_matmul

    # A Python shape guard outside the op can be frozen by vLLM's shared
    # prefill/decode trace. Select using the real rows at execution/capture.
    @torch.library.custom_op("infer_turbo::dynamic_w8a8", mutates_args=())
    def dynamic_w8a8(
        data: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, token: torch.Tensor
    ) -> torch.Tensor:
        return dispatch_quant(data, weight, scale, token, matmul)

    @dynamic_w8a8.register_fake
    def fake(data, weight, scale, token):
        return data.new_empty((data.shape[0], weight.shape[1]), dtype=torch.bfloat16)

    @hook(Method, "process_weights_after_loading")
    def process(original, self, layer):
        w = layer.weight
        eligible = (
            self.act_quant_type == torch.int8
            and w.device.type == "npu"
            and w.dtype == torch.int8
            and w.ndim == 2
            and projection(*w.shape)
            and layer.weight_scale.dtype == torch.bfloat16
            and w.is_contiguous()
            and torch_npu.get_npu_format(w) in (0, 2)
            and getattr(layer, "bias", None) is None
        )
        shape = tuple(w.shape)
        result = original(self, layer)
        layer._turbo_w8a8_shape = shape if eligible else None
        return result

    @hook(Method, "apply")
    def apply(original, self, layer, x, bias=None, tp_rank=0):
        shape = getattr(layer, "_turbo_w8a8_shape", None)
        if shape is not None and bias is None and self.act_quant_type == torch.int8:
            weight, scale = layer.weight, layer.weight_scale
            prepared = isinstance(x, PreparedLinearInput)
            data = x.quantized if prepared else x
            dtype = x.output_dtype if prepared else x.dtype
            token = x.scale if prepared else None
            n, k = shape
            if (
                dtype == torch.bfloat16
                and data.dtype == (torch.int8 if prepared else torch.bfloat16)
                and data.device == weight.device == scale.device
                and data.device.type == "npu"
                and data.ndim == 2
                and data.shape[1] == k
                and (torch.compiler.is_compiling() or use_packed(data.shape[0], n, k))
                and data.is_contiguous()
                and scale.is_contiguous()
                and scale.dtype == torch.bfloat16
                and scale.shape == (n,)
                and weight.shape == (k, n)
                and weight.dtype == torch.int8
                and weight.is_contiguous()
                and (
                    not prepared
                    or (
                        token is not None
                        and token.device == data.device
                        and token.dtype == torch.float32
                        and token.is_contiguous()
                        and token.shape == (data.shape[0],)
                    )
                )
            ):
                if not prepared:
                    data, token = torch_npu.npu_dynamic_quant(data, dst_type=torch.int8)
                return dynamic_w8a8(data, weight, scale, token)
        return original(self, layer, x, bias, tp_rank)

    from .mtp import install_mtp

    install_mtp()
