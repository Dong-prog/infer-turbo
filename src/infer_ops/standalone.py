# SPDX-License-Identifier: Apache-2.0
"""Standalone GDN variants for dense banks and the Ascend chunk helper."""

from functools import cache, wraps

import torch


def dense_decode(vendor, meta, inputs, state, out):
    if vendor is None or meta.num_prefills or meta.num_spec_decodes:
        return False
    weight, conv, log, bias, ssm, norm = state
    rows = len(out)
    if not (
        1 <= rows <= 32
        and rows == meta.num_decodes == meta.num_actual_tokens
        and conv.shape[1] == 3
        and len(conv) <= 1024
        and conv.is_contiguous()
        and ssm.is_contiguous()
        and not torch.npu.is_current_stream_capturing()
    ):
        return False
    ids = meta.non_spec_decode_metadata.causal_conv1d.cache_indices
    if ids.ndim == 2 and ids.size(1):
        ids = ids[:, 0]
    if ids.ndim != 1 or ids.numel() != rows:
        return False
    # No global-null support in the standalone ABI. Require the scheduler's
    # unpadded, one-token-per-live-sequence decode and dense banks.
    ids = ids.contiguous()
    args = [t.contiguous() for t in (*inputs, weight, conv, log, bias, ssm, ids, ids, norm)]
    vendor.run("MegaGdnDecode", [*args, torch.empty_like(args[0]), out], 0.0, 0, 0)
    return True


@cache
def masks(device):
    idx = torch.arange(128, device=device)
    minus = -torch.eye(128, dtype=torch.bfloat16, device=device)
    return (idx[:, None] > idx).float(), (idx[:, None] >= idx).float(), torch.stack([minus, minus])


def install_chunk(vendor):
    from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention as Layer
    from vllm_ascend.ops.gdn import l2norm_fwd

    original = Layer._chunk_gated_delta_rule_fused

    @wraps(original)
    def chunk(q, k, v, g, beta, initial_state, cu_seqlens, scale):
        if not (
            q.device.type == "npu"
            and q.ndim == v.ndim == 4
            and q.shape == k.shape
            and q.shape[:2] == v.shape[:2]
            and q.shape[0] == 1
            and 1 <= q.shape[1] <= 8192
            and q.shape[-1] == v.shape[-1] == 128
            and 1 <= q.shape[2] <= v.shape[2] <= 64
            and v.shape[2] % q.shape[2] == 0
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and g.dtype in (torch.bfloat16, torch.float32)
            and beta.dtype in (torch.bfloat16, torch.float32)
            and g.shape == beta.shape == v.shape[:-1]
            and scale == 128**-0.5
            and cu_seqlens.shape == (2,)
            and cu_seqlens.dtype == torch.int32
            and initial_state.shape == (1, v.shape[2], 128, 128)
            and initial_state.dtype == torch.bfloat16
            and all(t.device == q.device for t in (k, v, g, beta, initial_state, cu_seqlens))
            and not torch.npu.is_current_stream_capturing()
        ):
            return original(q, k, v, g, beta, initial_state, cu_seqlens, scale)
        _, rows, heads, _ = v.shape
        count = ((rows + 127) // 128) * heads
        # Ascend's fused chunk helper stores [V,K]. MegaChunkGdn consumes [K,V].
        state = initial_state.transpose(-2, -1).contiguous()
        args = [
            l2norm_fwd(q.contiguous()).contiguous(),
            l2norm_fwd(k.contiguous()).contiguous(),
            v.contiguous(),
            g.float().contiguous(),
            beta.bfloat16().contiguous(),
            *masks(q.device),
            cu_seqlens.contiguous(),
            state,
        ]
        empty = v.new_empty
        out = [
            empty(v.shape),
            empty(g.shape, dtype=torch.float32),
            empty((heads, rows), dtype=torch.float32),
            empty((heads, rows)),
            empty(v.shape),
            empty(v.shape, dtype=torch.float32),
            empty(v.shape),
            empty(v.shape),
            empty(v.shape),
            empty((count, 128, 128)),
            empty(v.shape),
            empty((heads, 128, 128)),
        ]
        vendor.run("MegaChunkGdn", args + out, 0.0, count, 0)
        # The ACLNN ABI has no query scale. Scale the output (not the recurrent state).
        return out[0] * scale, out[-1].view_as(state).transpose(-2, -1).contiguous()

    Layer._chunk_gated_delta_rule_fused = staticmethod(chunk)
