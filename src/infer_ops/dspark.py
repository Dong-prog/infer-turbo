# SPDX-License-Identifier: Apache-2.0
"""DSpark-only routes. The DFlash base class and sampling policy stay untouched."""

import torch
import torch.nn.functional as F

from .attention import valid_rope
from .runtime import bf16, hook, same


def markov_ready(draft, model, indices):
    steps = draft.num_speculative_tokens
    head = getattr(model.model, "markov_head", None)
    if not (
        head
        and draft.method == "dspark"
        and draft.parallel_drafting
        and 1 <= steps <= 16
        and indices.ndim == 1
        and 0 < indices.numel() <= 32 * steps
        and indices.numel() % steps == 0
        and not draft._enable_probabilistic_draft_probs
        and not draft._share_mtp_indices
        and not getattr(draft, "use_dflash2_selector", False)
        and draft.dynamic_spec is None
        and model.logits_processor.soft_cap is None
        and model.logits_processor.scale == 1.0
    ):
        return False
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    mapping = getattr(model, "draft_id_to_target_id", None)
    size = model.logits_processor.org_vocab_size
    return (
        w1.ndim == 2
        and w1.shape[1] in (64, 128, 192, 256)
        and bf16(w1, w1.shape[1])
        and bf16(w2, w1.shape[1])
        and w2.shape[0] >= size > 0
        and same(w1, w2)
        and draft._dspark_seed_buffer.ndim == 1
        and draft._dspark_seed_buffer.numel() >= indices.numel() // steps
        and draft._dspark_seed_buffer.dtype == torch.int64
        and draft._dspark_seed_buffer.device == w1.device
        and (
            mapping is None
            or (
                mapping.device == w1.device and mapping.shape == (size,) and mapping.dtype in (torch.int32, torch.int64)
            )
        )
    )


def install_dspark(provider):
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkModel
    from vllm_ascend.spec_decode.dspark_proposer import AscendDSparkProposer
    from vllm_ascend.spec_decode.llm_base_proposer import _split_draft_outputs
    from vllm_ascend.utils import lmhead_tp_enable

    ops = provider.ops
    context = provider.has("XllmDsparkContextKvNormRope")
    query = provider.has("XllmDsparkSplitQkvRmsnormRope")
    markov = provider.has("XllmDsparkMarkovDecode")

    @hook(Qwen3DSparkModel, "__init__")
    def init(original, self, *args, **kwargs):
        original(self, *args, **kwargs)
        for layer in self.layers:
            layer.self_attn._turbo_dspark = True

    @hook(DFlashQwen3Attention, "forward")
    def forward(original, self, positions, hidden_states):
        x = hidden_states
        if (
            query
            and getattr(self, "_turbo_dspark", False)
            and not torch.compiler.is_compiling()
            and bf16(x, self.hidden_size)
            and valid_rope(self, x, positions, draft=True)
        ):
            packed, _ = self.qkv_proj(x)
            if (
                bf16(packed, self.q_size + self.kv_size * 2)
                and packed.shape[0] == x.shape[0]
                and packed.device == x.device
            ):
                q, k, v = ops.dspark_split_qkv_rmsnorm_rope(
                    packed,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.rotary_emb.cos_sin_cache,
                    positions,
                    self.q_norm.variance_epsilon,
                    self.num_heads,
                    self.num_kv_heads,
                )
                return self.o_proj(self.attn(q, k, v))[0]
        return original(self, positions, x)

    @hook(Qwen3DSparkModel, "precompute_and_store_context_kv")
    def precompute(original, self, context_states, context_positions, context_slot_mapping=None):
        x, pos, slots = context_states, context_positions, context_slot_mapping
        count = getattr(self, "_num_attn_layers", 0)
        if not (
            context
            and 1 <= count <= 16
            and not torch.compiler.is_compiling()
            and hasattr(self, "_fused_kv_weight")
            and hasattr(self, "_k_norm_weights")
            and self._head_dim == 128
            and 1 <= self._num_kv_heads <= 16
            and self._rope_is_neox
            and bf16(x, self._fused_kv_weight.shape[-1])
            and bf16(self._rope_cos_sin_cache, 128)
            and same(x, self._k_norm_weights, self._fused_kv_weight, self._rope_cos_sin_cache)
            and self._fused_kv_weight.shape == (count * 2 * self._num_kv_heads * 128, x.shape[1])
            and self._k_norm_weights.shape == (count, 128)
            and pos.device == x.device
            and pos.dtype in (torch.int32, torch.int64)
            and pos.shape == (x.shape[0],)
            and all(a.self_attn.rotary_emb.rotary_dim == 128 for a in self.layers)
        ):
            return original(self, x, pos, slots)
        kv = F.linear(self.hidden_norm(x), self._fused_kv_weight, self._fused_kv_bias)
        keys, values = ops.dspark_context_kv_norm_rope(
            kv, self._k_norm_weights, self._rope_cos_sin_cache, pos, self._rms_norm_eps, count, self._num_kv_heads
        )
        for i, attn in enumerate(self._attn_layers):
            mapping = slots[i] if isinstance(slots, (tuple, list)) else slots
            if mapping is not None:
                attn.impl.do_kv_cache_update(attn, keys[i], values[i], attn.kv_cache, mapping)

    @hook(AscendDSparkProposer, "_run_merged_draft")
    def merged(
        original,
        self,
        num_input_tokens,
        batch_size,
        token_indices_to_sample,
        target_positions,
        inputs_embeds,
        multi_steps_attn_metadata,
        num_tokens,
        is_prefill=None,
        sampling_metadata=None,
    ):
        idx = token_indices_to_sample
        if not (
            markov
            and not lmhead_tp_enable()
            and isinstance(getattr(self.model, "model", None), Qwen3DSparkModel)
            and markov_ready(self, self.model, idx)
        ):
            return original(
                self,
                num_input_tokens,
                batch_size,
                idx,
                target_positions,
                inputs_embeds,
                multi_steps_attn_metadata,
                num_tokens,
                is_prefill,
                sampling_metadata,
            )
        self._last_draft_probs = None
        pos = self._get_positions(num_input_tokens)
        self.build_model_inputs_first_pass(num_input_tokens, self._context_slot_mapping_buffers)
        hidden, _ = _split_draft_outputs(
            self.model(input_ids=self.input_ids[:num_input_tokens], positions=pos, inputs_embeds=inputs_embeds)
        )
        # Keep vLLM's original vocab gather. Key 1 consumes full-vocabulary logits on each rank.
        logits = self.model.compute_draft_logits(hidden[idx])
        b, k = idx.numel() // self.num_speculative_tokens, self.num_speculative_tokens
        logits = logits.view(b, k, -1)
        size = logits.size(-1)
        head = self.model.model.markov_head
        d2t = getattr(self.model, "draft_id_to_target_id", None)
        seed = self._dspark_seed_buffer[:b]
        if logits.dtype == torch.bfloat16 and size == self.model.logits_processor.org_vocab_size:
            return ops.dspark_markov_decode(
                logits.contiguous(),
                seed,
                head.markov_w1.weight,
                head.markov_w2.weight[:size],
                None if d2t is None else d2t.long(),
            )
        # Context has already been written. Only execute the original greedy loop.
        ids = self._dspark_draft_buffer[:b]
        ids[:, 0].copy_(seed)
        for i in range(k):
            bias = self.model.markov_bias(self.model.markov_embed(ids[:, i]))
            ids[:, i + 1].copy_(self.model.map_draft_to_target((logits[:, i] + bias).argmax(-1)))
        return ids[:, 1:]
