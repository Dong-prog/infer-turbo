# SPDX-License-Identifier: Apache-2.0
"""Decode-only local experts and shared SwiGLU for the dense BF16 TP2 layout."""

import torch

from .extra import top8
from .runtime import bf16, hook, same


def decode_layer(layer, config):
    pc = config.parallel_config
    return (
        layer.tp_size == 2
        and layer.n_routed_experts == 256
        and not layer.is_sequence_parallel
        and not layer.enable_eplb
        and not layer.replicate_shared_expert
        and layer.shared_expert is not None
        and not pc.enable_expert_parallel
        and pc.data_parallel_size == pc.pipeline_parallel_size == 1
        and not config.lora_config
        and config.quant_config is None
        and config.model_config.hf_text_config.hidden_size == 2048
        and config.model_config.hf_text_config.moe_intermediate_size == 512
        and config.model_config.hf_text_config.shared_expert_intermediate_size == 512
        and config.model_config.hf_text_config.hidden_act == "silu"
    )


def install_decode(vendor, block):
    import torch_npu
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter

    @hook(block, "__init__")
    def init(original, self, vllm_config, *args, **kwargs):
        original(self, vllm_config, *args, **kwargs)
        self._turbo_decode = decode_layer(self, vllm_config)

    @hook(block, "forward")
    def forward(original, self, hidden_states, already_sequence_parallel=False):
        x = hidden_states
        experts = getattr(self.experts, "routed_experts", None)
        router = getattr(experts, "router", None)
        if (
            not self._turbo_decode
            or already_sequence_parallel
            or torch.compiler.is_compiling()
            or not bf16(x, 2048)
            or x.size(0) > 128
            or not isinstance(router, AscendFusedTopKRouter)
            or not top8(router)
            or experts.apply_router_weight_on_input
        ):
            return original(self, x, already_sequence_parallel)
        a, b = getattr(experts, "w13_weight", None), getattr(experts, "w2_weight", None)
        shared = self.shared_expert
        if (
            not same(x, a, b)
            or a.shape != (256, 2048, 512)
            or b.shape != (256, 256, 2048)
            or any(w.storage_offset() or torch_npu.get_npu_format(w) != 29 for w in (a, b))
            or shared.down_proj.reduce_results
            or shared.expert_gate is None
            or getattr(experts, "w13_bias", None) is not None
            or getattr(experts, "w2_bias", None) is not None
        ):
            return original(self, x, already_sequence_parallel)
        gate_up = shared.gate_up_proj(x)[0]
        logits = self.gate(x)[0]
        if not (same(x, gate_up, logits) and gate_up.shape == (len(x), 512) and logits.shape == (len(x), 256)):
            return original(self, x, already_sequence_parallel)
        activation, weights = x.new_empty((len(x), 256)), x.new_empty((len(x), 8))
        ids = torch.empty_like(weights, dtype=torch.int32)
        vendor.run("XllmMoeSwigluGating", [torch.cat((gate_up, logits), -1), activation, weights, ids], 0.0, 0, 0)
        routed = torch.empty_like(x)
        vendor.run("XllmFusedMoeDecode", [x, ids, weights, a, b, routed], 0.0, 0, 0)
        local = shared.down_proj(activation)[0] * shared.expert_gate(x)[0].sigmoid()
        return tensor_model_parallel_all_reduce(routed + local)
