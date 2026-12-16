# SPDX-License-Identifier: Apache-2.0
"""ACLNN routes for compiled operators missing from infer_ops._fused_ext."""

import torch

from .runtime import bf16, hook, same


def vendor_for(provider):
    try:
        import infer_turbo_aclnn
    except (ImportError, OSError):
        return None
    return infer_turbo_aclnn.Vendor(provider.path)


def install_extra(domain, provider, qwen):
    from .runtime import logger

    vendor = vendor_for(provider)
    if vendor is None:
        logger.warning("infer-ops %s needs infer-turbo-aclnn, retaining Ascend operators", domain)
        return
    if domain == "MOE":
        install_moe(provider, vendor)
        if qwen is not None and provider.has("XllmFusedMoeDecode") and provider.has("XllmMoeSwigluGating"):
            from .moe import install_decode

            install_decode(vendor, qwen.Qwen3NextSparseMoeBlock)
    elif qwen is not None:
        install_split(provider, vendor, qwen._GDN_PATCH_TARGET)


def install_split(provider, vendor, target):
    if provider.has("XllmSplitBa"):

        @hook(target, "_split_ba_for_tp")
        def split(original, self, ba):
            if (
                not torch.compiler.is_compiling()
                and bf16(ba, 32)
                and self.num_v_heads == self.tp_size * 16
                and not (self.disable_tp_for_ba_proj and self.tp_size > 1)
            ):
                b, a = ba.new_empty((len(ba), 16)), ba.new_empty((len(ba), 16))
                vendor.run("XllmSplitBa", [ba, b, a], 0.0, 0, 0)
                return b, a
            return original(self, ba)

    if provider.has("XllmSplitQkvzba"):

        def packed_split(self, packed, ba):
            if (
                torch.compiler.is_compiling()
                or self.gqa_interleaved_layout
                or self.head_k_dim != 128
                or self.head_v_dim != 128
                or self.num_k_heads != 8 * self.tp_size
                or self.num_v_heads != 16 * self.tp_size
                or (self.disable_tp_for_ba_proj and self.tp_size > 1)
                or not bf16(packed, 6144)
                or not same(packed, ba)
                or ba.shape != (len(packed), 32)
            ):
                return None
            fused = torch.cat((packed, ba), dim=1)
            out = [packed.new_empty((len(packed), cols)) for cols in (4096, 2048, 16, 16)]
            vendor.run("XllmSplitQkvzba", [fused, *out], 0.0, 0, 0)
            return tuple(out)

        target._turbo_split = packed_split

        # Ascend has no combined split helper for non-interleaved checkpoint weights.
        # The paged and legacy GDN paths call project_gdn themselves.
        if target.forward.__module__ == "vllm_ascend.ops.gdn":
            from infer_turbo.ops.mega_gdn import project_gdn

            @hook(target, "forward")
            def forward(original, self, hidden_states, output=None):
                x = hidden_states
                if (
                    torch.compiler.is_compiling()
                    or self.gqa_interleaved_layout
                    or hasattr(self, "in_proj_qkv")
                    or self.head_k_dim != 128
                    or self.head_v_dim != 128
                    or self.num_k_heads != 8 * self.tp_size
                    or self.num_v_heads != 16 * self.tp_size
                    or (self.disable_tp_for_ba_proj and self.tp_size > 1)
                    or not bf16(x, self.hidden_size)
                ):
                    return original(self, x, output)
                qkv, z, b, a = project_gdn(self, x)
                out = torch.zeros_like(z, memory_format=torch.contiguous_format)
                torch.ops.vllm.qwen_gdn_attention_core(qkv, b.contiguous(), a.contiguous(), out, self.prefix, False)
                out = self.norm(out.view(-1, 128), z.reshape(-1, 128)).reshape(len(qkv), -1)
                result = self.out_proj(out)[0]
                if output is not None:
                    output[: len(result)] = result
                return result


def top8(router):
    return (
        router.top_k == 8
        and router.num_logical_experts == 256
        and router.renormalize
        and router.scoring_func == "softmax"
        and router.routed_scaling_factor == 1
        and not router.use_grouped_topk
        and router.topk_group in (None, 1)
        and router.num_expert_group in (None, 1)
        and router.custom_routing_function is None
        and router.e_score_correction_bias is None
        and router.bias_vl is None
        and router.tid2eid is None
    )


def install_moe(provider, vendor):
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
    from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather

    if provider.has("XllmMoeGatingTopk8"):

        @hook(AscendFusedTopKRouter, "_compute_routing")
        def route(original, self, hidden_states, router_logits, indices_type, *, input_ids=None):
            x = router_logits
            if (
                not torch.compiler.is_compiling()
                and bf16(x, 256)
                and top8(self)
                and indices_type in (None, torch.int32)
                and input_ids is None
            ):
                weights = x.new_empty((len(x), 8))
                ids = torch.empty_like(weights, dtype=torch.int32)
                vendor.run("XllmMoeGatingTopk8", [x, weights, ids], 0.0, 0, 0)
                return weights.float(), ids
            return original(self, hidden_states, x, indices_type, input_ids=input_ids)

    if provider.has("XllmMoeCombineSharedGate"):

        @hook(TokenDispatcherWithAllGather, "token_combine")
        def combine(original, self, hidden_states, combine_metadata, bias=None):
            x, meta = hidden_states, combine_metadata
            w, ids = meta.topk_weights, meta.expanded_row_idx
            if (
                not torch.compiler.is_compiling()
                and bias is None
                and bf16(x, 2048)
                and w.ndim == 2
                and w.shape[1] == 8
                and w.shape[0] > 0
                and ids.numel() == w.numel()
                and w.dtype in (torch.bfloat16, torch.float32)
                and ids.dtype == torch.int32
                and w.device == ids.device == x.device
                and ids.is_contiguous()
                and ids.ndim == 1
                and x.shape[0] == w.numel()
            ):
                out = x.new_empty((len(w), 2048))
                vendor.run("XllmMoeCombineSharedGate", [x, ids, w.bfloat16().contiguous(), out], 0.0, 0, 0)
                return out.view(meta.restore_shape) if len(meta.restore_shape) == 3 else out
            return original(self, x, meta, bias)


def install_norm(provider):
    from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm

    vendor = vendor_for(provider)
    if vendor is not None and provider.has("XllmGammaAddRmsNorm"):

        @hook(AscendGemmaRMSNorm, "forward_oot")
        def norm(original, self, x, residual=None):
            if (
                not torch.compiler.is_compiling()
                and bf16(x, 2048)
                and same(x, residual, self.weight)
                and residual.shape == x.shape
                and self.weight.shape == (2048,)
            ):
                y, r = torch.empty_like(x), torch.empty_like(x)
                vendor.run("XllmGammaAddRmsNorm", [x, residual, self.weight, y, r], self.variance_epsilon, 0, 0)
                return y, r
            return original(self, x, residual)


def install_lse(provider, vendor):
    from vllm_ascend.attention import mla_v1

    if not provider.has("XllmLseMergeBshTnd"):
        return

    @hook(mla_v1, "merge_prefill_chunks")
    def merge(original, out_list, lse_list, lse_anchor, *, return_lse):
        if len(out_list) == len(lse_list) == 2 and lse_anchor is None and not return_lse:
            a, b = out_list
            u, v = lse_list
            # Ascend flattens T and heads. Each group of eight is independent.
            if (
                bf16(a, 256)
                and a.shape[0] % 8 == 0
                and same(a, b)
                and b.shape == a.shape
                and u.dtype == v.dtype == torch.float32
                and u.device == v.device == a.device
                and u.shape == v.shape == (a.shape[0],)
            ):
                out = torch.empty_like(a)
                vendor.run(
                    "XllmLseMergeBshTnd",
                    [
                        a.view(-1, 8, 256),
                        u.reshape(-1, 8).t().contiguous(),
                        b.view(-1, 8, 256),
                        v.contiguous().view(-1, 8),
                        out.view(-1, 8, 256),
                    ],
                    0.0,
                    0,
                    0,
                )
                return out, None, None
        return original(out_list, lse_list, lse_anchor, return_lse=return_lse)


def install_cascade(provider, vendor):
    from vllm_ascend.attention.attention_v1 import (
        _EXTRA_CTX,
        AscendAttentionBackendImpl,
        AscendAttentionState,
    )

    if not provider.has("CascadeFlashDecode"):
        return

    @hook(AscendAttentionBackendImpl, "forward_paged_attention")
    def decode(original, self, query, attn_metadata, output=None):
        m, q, k, v = attn_metadata, query, self.key_cache, self.value_cache
        bt, seq = m.block_tables, m.seq_lens
        if (
            not _EXTRA_CTX.capturing
            and m.attn_state == AscendAttentionState.DecodeOnly
            and m.causal
            and self.sliding_window is None
            and self.alibi_slopes is None
            and not self.pcp_enabled
            and not self.use_bnsd_kv_cache
            and self.num_heads == 8
            and self.num_kv_heads == 1
            and q.device.type == "npu"
            and q.dtype == torch.bfloat16
            and q.is_contiguous()
            and q.ndim == 3
            and q.shape[1:] == (8, 256)
            and 1 <= len(q) <= 128
            and same(q, k, v, output)
            and k.shape == v.shape
            and k.shape[1:] == (128, 1, 256)
            and k.shape[0] > 0
            and output.numel() == q.numel()
            and isinstance(seq, torch.Tensor)
            and isinstance(bt, torch.Tensor)
            and seq.dtype == bt.dtype == torch.int32
            and seq.device == bt.device == q.device
            and bt.ndim == 2
            and bt.size(0) >= len(q)
            and 1 <= bt.size(1) <= (2**31 - 1) // 128
            and seq.shape == (len(q),)
        ):
            vendor.run(
                "CascadeFlashDecode", [q, k, v, bt.contiguous(), seq.contiguous(), output.view_as(q)], self.scale, 0, 0
            )
            return output
        return original(self, q, m, output)
