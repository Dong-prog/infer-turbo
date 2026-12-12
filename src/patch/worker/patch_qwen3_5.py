# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import torch


def make_adn_forward(adn_rope_qkv_norm_mrope, qwen_patch):
    ascend_forward = qwen_patch.AscendQwen3NextAttention.forward

    def forward(self, positions, hidden_states, output=None):
        if not qwen_patch._uses_multimodal_rope(self):
            return ascend_forward(self, positions, hidden_states, output)

        qkv, _ = self.qkv_proj(hidden_states)
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)

        rows = qkv.shape[0]
        if (
            qkv.dtype == torch.bfloat16
            and qkv.is_contiguous()
            and not torch.compiler.is_compiling()
            and 0 < rows <= 72
        ):
            positions = positions.to(device=qkv.device, dtype=torch.int64).contiguous()
            q, k, v, gate = adn_rope_qkv_norm_mrope(
                qkv, self.q_norm.weight, self.k_norm.weight, self.rotary_emb.cos_sin_cache, positions
            )
        else:
            cos_sin = self.rotary_emb.cos_sin_cache[positions].to(device=qkv.device, dtype=qkv.dtype)
            q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
                qkv=qkv,
                q_weight=1.0 + self.q_norm.weight,
                k_weight=1.0 + self.k_norm.weight,
                cos_sin=cos_sin,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                eps=self.config.rms_norm_eps,
                mrope_section=self.rotary_emb.mrope_section,
                is_interleaved=self.rotary_emb.mrope_interleaved,
                rope_dim=self.rotary_emb.rotary_dim,
                has_gate=self.attn_output_gate,
            )

        attn_output = self.attn(q, k, v)
        if self.attn_output_gate:
            attn_output = attn_output * torch.sigmoid(gate)
        out, _ = self.o_proj(attn_output)
        if output is not None:
            output[:] = out
        return out

    return forward
