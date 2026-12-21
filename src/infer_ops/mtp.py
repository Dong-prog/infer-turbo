# SPDX-License-Identifier: Apache-2.0
"""Avoid packing and projecting inactive Qwen MTP rows during chunked prefill."""

import torch

from .runtime import bf16, hook


def draft_rows(ctx):
    """Prove that only the leading one-token queries can read or write KV."""
    live = getattr(ctx, "num_accept_tokens", None)
    steps = getattr(ctx, "draft_attn_metadatas", None)
    current = getattr(ctx, "attn_metadata", None)
    if not (
        getattr(ctx, "is_draft_model", False)
        and not getattr(ctx, "capturing", True)
        and not getattr(ctx, "in_profile_run", True)
        and type(live) is int and 1 <= live <= 8
        and isinstance(steps, (list, tuple)) and len(steps) == 5
        and isinstance(current, dict) and current
        and current is not steps[0] and any(current is step for step in steps[1:])
    ):
        return None
    expected = list(range(1, live + 1))
    for meta in current.values():
        lengths = getattr(meta, "actual_seq_lengths_q", None)
        if not (
            type(getattr(meta, "max_query_len", None)) is int and meta.max_query_len == 1
            and type(getattr(meta, "num_actual_tokens", None)) is int and meta.num_actual_tokens == live
            and isinstance(lengths, list) and all(type(i) is int for i in lengths) and lengths == expected
            and getattr(getattr(meta, "slot_mapping", None), "shape", None) == (live,)
        ):
            return None
    return live


def compact_inputs(kwargs, rows, live):
    """Slice only the four known proposer arguments. Never trim step zero."""
    if kwargs.keys() != {"input_ids", "positions", "hidden_states", "inputs_embeds"}:
        return kwargs
    ids, pos = kwargs["input_ids"], kwargs["positions"]
    x, embeds = kwargs["hidden_states"], kwargs["inputs_embeds"]
    if not (
        type(rows) is int and rows >= 1024
        and bf16(x, 5120) and x.shape[0] == rows
        and isinstance(ids, torch.Tensor) and ids.shape == (rows,)
        and isinstance(pos, torch.Tensor) and pos.shape in ((rows,), (3, rows))
        and ids.device == pos.device == x.device
        and ids.dtype in (torch.int32, torch.int64) and pos.dtype in (torch.int32, torch.int64)
        and (embeds is None or (bf16(embeds, 5120) and embeds.device == x.device and embeds.shape == x.shape))
    ):
        return kwargs
    return dict(
        input_ids=ids[:live],
        # Match _get_positions(live), including the fixed M-RoPE row stride.
        positions=pos[..., :live],
        hidden_states=x[:live],
        inputs_embeds=None if embeds is None else embeds[:live],
    )


def install_mtp():
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MTP
    from vllm_ascend.utils import enable_sp, lmhead_tp_enable

    # Guard outside the compiled forward. The proposer uses arange[:batch_size]
    # for logits and retains hidden_states[:batch_size] for its next iteration.
    @hook(Qwen3_5MTP, "__call__")
    def call(original, self, *args, **kwargs):
        if (args or type(self) is not Qwen3_5MTP or torch.compiler.is_compiling()
                or not is_forward_context_available()):
            return original(self, *args, **kwargs)
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE:
            return original(self, **kwargs)
        live = draft_rows(ctx)
        if live is None:
            return original(self, **kwargs)
        cfg = self.vllm_config
        pc = cfg.parallel_config
        layers = self.model.layers
        if (
            pc.tensor_parallel_size == 4
            and pc.pipeline_parallel_size == pc.data_parallel_size == 1
            and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
            and not cfg.lora_config and not cfg.kv_transfer_config
            and not enable_sp(cfg) and not lmhead_tp_enable()
            and len(layers) == 1
            and getattr(getattr(layers[0].mlp, "gate_up_proj", None), "_turbo_w8a8_shape", None) is not None
        ):
            kwargs = compact_inputs(kwargs, getattr(ctx, "num_tokens", None), live)
        return original(self, **kwargs)
