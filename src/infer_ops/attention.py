# SPDX-License-Identifier: Apache-2.0
"""Keep Qwen's Attention, gate, output projection and optional output buffer."""

import torch

from .runtime import bf16, hook, same


def gemma_delta(weight):
    # AscendQwen3NextAttention passes BF16 (1 + weight) to Triton. The
    # vendor kernel instead adds 1 in FP32. Preserve the original rounding
    # before translating the effective scale back to its delta ABI.
    return (weight + 1.0) - 1.0


def pattern(sections, interleaved):
    t, h, w = sections
    if interleaved:
        planes = [1 if i % 3 == 1 and i < 3 * h else 2 if i % 3 == 2 and i < 3 * w else 0 for i in range(32)]
    else:
        planes = [0] * t + [1] * h + [2] * w
    # The vendor gather expects offsets in bytes relative to each [3, 64] row.
    return [2 * (64 * p + i) for i, p in enumerate(planes * 2)]


def valid_rope(layer, x, pos, draft=False, general=False):
    rope = layer.rotary_emb
    dim, rotary, max_q, max_k = (128, 128, 32, 16) if draft else (256, 64, 16, 4)
    cache = getattr(rope, "cos_sin_cache", None)
    q = getattr(getattr(layer, "q_norm", None), "weight", None)
    k = getattr(getattr(layer, "k_norm", None), "weight", None)
    if not (
        layer.head_dim == dim
        and 1 <= layer.num_heads <= max_q
        and 1 <= layer.num_kv_heads <= max_k
        and getattr(rope, "is_neox_style", False)
        and rope.rotary_dim == rotary
        and bf16(cache, rotary)
        and same(x, cache, q, k)
        and q.shape == k.shape == (dim,)
        and layer.q_norm.variance_epsilon == layer.k_norm.variance_epsilon
        and isinstance(pos, torch.Tensor)
        and pos.device == x.device
    ):
        return False
    if draft:
        return pos.dtype in (torch.int32, torch.int64) and pos.shape == (x.shape[0],)
    if not layer.attn_output_gate or pos.dtype != torch.int64 or getattr(layer, "dual_chunk_attention_config", None):
        return False
    if pos.shape == (x.shape[0],):
        return True
    sections = tuple(getattr(rope, "mrope_section", None) or ())
    return (
        pos.shape == (3, x.shape[0])
        and len(sections) == 3
        and min(sections) > 0
        and sum(sections) == 32
        and (general or (getattr(rope, "mrope_interleaved", False) and sections == (11, 11, 10)))
    )


def install_attention(provider, qwen):
    from .extra import install_cascade, install_lse, vendor_for

    vendor = vendor_for(provider)
    if vendor is not None:
        install_cascade(provider, vendor)
        install_lse(provider, vendor)
    general = vendor is not None and provider.has("XllmSplitQkvRmsnormMrope")
    if not provider.has("XllmQwen38SplitQkvRmsnormRope"):
        return
    op = provider.ops.split_qkv_rmsnorm_rope

    @torch.library.custom_op("infer_turbo::qwen_rope", mutates_args=())
    def split(
        x: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        cs: torch.Tensor,
        pos: torch.Tensor,
        eps: float,
        nq: int,
        nk: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return op(x, gemma_delta(qw), gemma_delta(kw), cs, pos, eps, nq, nk)

    @split.register_fake
    def fake(x, qw, kw, cs, pos, eps, nq, nk):
        return tuple(x.new_empty((x.shape[0], heads * 256)) for heads in (nq, nk, nk, nq))

    @hook(qwen.Qwen3NextAttention, "forward")
    def forward(original, self, positions, hidden_states, output=None):
        x = hidden_states
        if not (
            bf16(x, self.hidden_size)
            and valid_rope(self, x, positions, general=general and not torch.compiler.is_compiling())
        ):
            return original(self, positions, x, output)
        packed, _ = self.qkv_proj(x)
        nq, nk = self.num_heads, self.num_kv_heads
        if not bf16(packed, (nq + nk) * 512) or packed.shape[0] != x.shape[0] or packed.device != x.device:
            return original(self, positions, x, output)
        if general and not valid_rope(self, x, positions):
            rope = self.rotary_emb
            offsets = pattern(rope.mrope_section, getattr(rope, "mrope_interleaved", False))
            gather = torch.tensor(offsets, device=x.device, dtype=torch.int32)
            qg, kv = packed.split((nq * 512, nk * 512), dim=-1)
            q, gate = qg.view(-1, nq, 512).chunk(2, dim=-1)
            grouped = torch.cat([q.flatten(1), gate.flatten(1), kv], dim=1)
            cs = rope.cos_sin_cache[positions.t()].reshape(-1, 192)
            outputs = [x.new_empty((x.size(0), h * 256)) for h in (nq, nk, nk, nq)]
            vendor.run(
                "XllmSplitQkvRmsnormMrope",
                [grouped, self.q_norm.weight + 1, self.k_norm.weight + 1, cs, gather, *outputs],
                self.q_norm.variance_epsilon,
                nq,
                nk,
            )
            q, k, v, gate = outputs
        else:
            q, k, v, gate = split(
                packed,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary_emb.cos_sin_cache,
                positions,
                self.q_norm.variance_epsilon,
                nq,
                nk,
            )
        out, _ = self.o_proj(self.attn(q, k, v) * gate.sigmoid())
        if output is not None:
            output[:] = out
        return out
