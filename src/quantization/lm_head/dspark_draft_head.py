# SPDX-License-Identifier: Apache-2.0
"""Supply a missing reduced-vocabulary DSpark head before draft validation."""

from contextlib import contextmanager
from pathlib import Path

import torch

_FLOAT_DTYPES = (torch.float16, torch.bfloat16)
_HEAD_NAMES = ("language_model.lm_head.weight", "lm_head.weight", "language_model.head.weight", "head.weight")


def _resolve_target_token_ids(d2t, draft_size, target_size):
    if d2t.shape != (draft_size,) or d2t.dtype not in (torch.int32, torch.int64):
        raise ValueError("DSpark d2t must have one integer offset per draft token.")
    offsets = d2t.to(device="cpu", dtype=torch.long)
    ids = torch.arange(draft_size, device="cpu") + offsets
    if ids.min() < 0 or ids.max() >= target_size or ids.unique().numel() != draft_size:
        raise ValueError("DSpark d2t must map draft tokens to distinct, in-range target IDs.")
    return ids


def _prune_before_quantization(config, name, weight):
    """Gather from the global checkpoint tensor before the target loader consumes it."""
    draft = config.speculative_config.draft_model_config
    if draft is None:
        return None
    hf = draft.hf_config
    architectures = getattr(hf, "architectures", None) or ()
    supported = {"Qwen3DSparkModel", "Qwen3OmniDSparkModel", "Glm5DSparkForCausalLM"}
    if getattr(hf, "model_type", None) == "qwen3":
        supported.add("DSparkDraftModel")
    if supported.isdisjoint(architectures):
        return None
    draft_size = getattr(hf, "draft_vocab_size", None) or getattr(hf, "vocab_size", None)
    target_size = config.model_config.get_vocab_size()
    if not draft_size or not 0 < draft_size < target_size:
        return None
    root = Path(draft.model)
    if not root.is_dir():
        return None

    from safetensors import safe_open
    from vllm.logger import init_logger
    from vllm_ascend.models.llama_eagle3 import _find_safetensors_weight
    from vllm_ascend.utils import get_rotation_path

    # Check the whole checkpoint, since d2t and lm_head can live in different shards.
    try:
        _find_safetensors_weight(root, ("lm_head.weight",))
    except KeyError:
        pass
    else:
        return None
    try:
        path, key = _find_safetensors_weight(root, ("d2t",))
    except KeyError:
        return None
    if get_rotation_path(config) is not None:
        raise ValueError("QuaRot requires a DSpark head in the draft hidden basis. Supply draft lm_head.weight.")
    if weight.ndim != 2 or weight.shape[0] < target_size:
        raise ValueError("DSpark pruning requires the global target vocabulary.")
    with safe_open(path, framework="pt", device="cpu") as shard:
        ids = _resolve_target_token_ids(shard.get_tensor(key), draft_size, target_size)
    # index_select gives the draft separate storage. Keep no reference to the
    # target checkpoint tensor after the upstream loader has consumed it.
    head = weight.detach().index_select(0, ids.to(weight.device)).cpu()
    init_logger(__name__).info_once(
        "infer_turbo derived %d DSpark draft rows from %s before target quantization.", ids.numel(), name
    )
    return ids, head


def _gather_checkpoint_rows(weight, ids, dtype, recipe, read_aux, group_size):
    """Read logical checkpoint rows before Ascend transposes or packs them."""
    if weight.dtype in _FLOAT_DTYPES and recipe in (None, "FLOAT"):
        return weight.index_select(0, ids).to(dtype)

    vocab, hidden = weight.shape
    if recipe == "W8A8_DYNAMIC" and weight.dtype == torch.int8:
        scale, offset = read_aux("weight_scale"), read_aux("weight_offset")
        if (
            scale.shape not in ((vocab,), (vocab, 1))
            or offset.shape != scale.shape
            or not scale.is_floating_point()
            or offset.index_select(0, ids).count_nonzero()
        ):
            raise ValueError("DSpark requires symmetric per-row W8A8_DYNAMIC weights.")
        scale = scale.view(vocab, 1)
    elif recipe == "W8A8_MXFP8" and weight.dtype == torch.float8_e4m3fn:
        scale = read_aux("weight_scale")
        if group_size != 32 or scale.dtype != torch.uint8 or scale.shape != (vocab, (hidden + 31) // 32):
            raise ValueError("DSpark requires unpacked E8M0 scales per group of 32 MXFP8 values.")
    else:
        raise ValueError(f"Unsupported DSpark target head {recipe!r} ({weight.dtype}). Supply draft lm_head.weight.")

    result = torch.empty((ids.numel(), hidden), dtype=dtype, device="cpu")
    for start in range(0, ids.numel(), 2048):
        rows = ids[start : start + 2048]
        factors = scale.index_select(0, rows)
        if recipe == "W8A8_MXFP8":
            factors = factors.view(torch.float8_e8m0fnu).float().repeat_interleave(group_size, dim=1)[:, :hidden]
        # Index bytes so CPU kernels need no float8 index_select implementation.
        values = weight.view(torch.uint8).index_select(0, rows).view(weight.dtype)
        decoded = (values.float() * factors.float()).to(dtype)
        if not decoded.isfinite().all():
            raise ValueError("Invalid dequantized DSpark head rows.")
        result[start : start + rows.numel()].copy_(decoded)
    return result


def _derive_draft_head(config, draft, d2t, prepared):
    ids = _resolve_target_token_ids(d2t, draft.lm_head.org_vocab_size, draft.target_vocab_size)
    dtype = draft.lm_head.weight.dtype
    if dtype not in _FLOAT_DTYPES:
        raise ValueError("DSpark requires a float16 or bfloat16 draft head.")
    if prepared is not None:
        expected_ids, head = prepared
        if not torch.equal(expected_ids, ids):
            raise ValueError("DSpark d2t changed after target head pruning.")
        if head.shape != (ids.numel(), draft.lm_head.embedding_dim):
            raise ValueError("Incompatible DSpark target and draft head dimensions.")
        return head.to(dtype)

    # Prequantized checkpoints and loaders without a global floating-point
    # target tensor still need the checkpoint path.
    from safetensors import safe_open
    from vllm.logger import init_logger
    from vllm_ascend.models.llama_eagle3 import _find_safetensors_weight
    from vllm_ascend.utils import get_rotation_path

    if get_rotation_path(config) is not None:
        raise ValueError("QuaRot requires a DSpark head in the draft hidden basis. Supply draft lm_head.weight.")
    root = Path(config.model_config.model)

    def read(names):
        path, name = _find_safetensors_weight(root, names)
        with safe_open(path, framework="pt", device="cpu") as shard:
            return name, shard.get_tensor(name)

    key, weight = read(_HEAD_NAMES)
    if weight.ndim != 2 or weight.shape[0] < draft.target_vocab_size or weight.shape[1] != draft.lm_head.embedding_dim:
        raise ValueError("Incompatible DSpark target and draft head dimensions or draft dtype.")
    prefix = key.removesuffix(".weight")
    metadata = getattr(config.quant_config, "quant_description", None) or {}
    recipe = metadata.get(key, metadata.get(prefix))

    def read_aux(suffix):
        return read((f"{prefix}.{suffix}",))[1]

    head = _gather_checkpoint_rows(weight, ids, dtype, recipe, read_aux, metadata.get("group_size", 32))
    init_logger(__name__).info_once(
        "infer_turbo derived %d DSpark draft rows from %s (%s) as %s.", ids.numel(), key, recipe or "FLOAT", dtype
    )
    return head


def _inject_missing_draft_head(weights, config, draft, prepared):
    # Inspect the actual stream. A draft can carry its own head after d2t.
    d2t = None
    has_head = False
    for name, tensor in weights:
        if name == "d2t":
            d2t = tensor
        if name == "lm_head.weight":
            has_head = True
        yield name, tensor
    if not has_head and d2t is not None:
        # Yield a global draft tensor. The standard vocab loader performs TP
        # slicing and padding once, using the draft's own shard indices.
        yield "lm_head.weight", _derive_draft_head(config, draft, d2t, prepared)


@contextmanager
def supply_dspark_draft_head(config):
    if getattr(getattr(config, "speculative_config", None), "method", None) != "dspark":
        yield
        return

    from vllm.compilation import backends
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm_ascend.models.qwen3_dspark import AscendQwen3DSparkForCausalLM

    original = DefaultModelLoader.get_all_weights
    prepared = None

    def target_weights(weights):
        nonlocal prepared
        for name, tensor in weights:
            # The checkpoint tensor still spans the global vocabulary here.
            # Prune before yielding it to TP slicing or layerwise quantization.
            if name in _HEAD_NAMES and tensor.dtype in _FLOAT_DTYPES:
                if prepared is not None:
                    raise ValueError("Multiple target LM heads found while pruning the DSpark draft.")
                prepared = _prune_before_quantization(config, name, tensor)
            yield name, tensor

    def get_all_weights(loader, model_config, model):
        nonlocal prepared
        weights = original(loader, model_config, model)
        if backends.model_tag == "backbone" and model_config is config.model_config:
            return target_weights(weights)
        if (
            backends.model_tag == "dspark_head"
            and isinstance(model, AscendQwen3DSparkForCausalLM)
            and model.draft_id_to_target_id is not None
            and 0 < model.lm_head.org_vocab_size < model.target_vocab_size
        ):
            cached, prepared = prepared, None
            return _inject_missing_draft_head(weights, config, model, cached)
        return weights

    DefaultModelLoader.get_all_weights = get_all_weights
    try:
        yield
    finally:
        DefaultModelLoader.get_all_weights = original
        prepared = None
