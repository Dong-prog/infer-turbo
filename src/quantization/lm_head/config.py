# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Select the target LM head method independently of checkpoint quantization."""

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile


def validate_lm_head_runtime(vllm_config) -> DeviceAdaptorFamily:
    if not vllm_config.use_v2_model_runner:
        raise ValueError("lm_head_quantization requires Model Runner V2.")
    family = get_current_hardware_profile().device_adaptor_family
    if family == DeviceAdaptorFamily.COMPATIBILITY:
        raise ValueError("Online LM head quantization is unsupported on 310P.")
    return family


class OnlineLMHeadConfig:
    """Provide get_quant_method to Ascend's LM head constructor before it allocates weights."""

    def __init__(self, checkpoint_config, vllm_config):
        self.checkpoint_config = checkpoint_config
        self.vllm_config = vllm_config

    def _checkpoint_quant_method(self, layer, prefix):
        from infer_turbo.ops.vocab_parallel_embedding import TurboParallelLMHead
        from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead

        # vLLM compressed-tensors matches module class names against targets.
        # Restore the original class only during checkpoint method selection.
        if type(layer) is TurboParallelLMHead:
            layer.__class__ = AscendParallelLMHead
            try:
                return self.checkpoint_config.get_quant_method(layer, prefix=prefix)
            finally:
                layer.__class__ = TurboParallelLMHead
        return self.checkpoint_config.get_quant_method(layer, prefix=prefix)

    def get_quant_method(self, layer, prefix):
        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
        from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
        from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod

        model_config = self.vllm_config.model_config
        hf_config = getattr(model_config, "hf_config", None)
        hf_text_config = getattr(model_config, "hf_text_config", None)
        family = validate_lm_head_runtime(self.vllm_config)
        use_mxfp8 = family == DeviceAdaptorFamily.FP8_OPTIMIZED

        checkpoint_config = self.checkpoint_config
        checkpoint_method = None
        if isinstance(checkpoint_config, AscendModelSlimConfig):
            model_type = getattr(hf_config, "model_type", None)
            mapped_prefix = checkpoint_config.quant_prefix_mapper(model_type, prefix)
            metadata = checkpoint_config.quant_description
            recipe = metadata.get(f"{mapped_prefix}.weight", metadata.get(mapped_prefix))
            if recipe == "W8A8_DYNAMIC" or (use_mxfp8 and recipe == "W8A8_MXFP8"):
                checkpoint_method = checkpoint_config.get_quant_method(layer, prefix=prefix)
                if checkpoint_method is None or isinstance(checkpoint_method, UnquantizedEmbeddingMethod):
                    raise ValueError(f"The checkpoint method could not load the quantized LM head {prefix!r}.")
                return checkpoint_method
            if recipe is None:
                raise ValueError(f"Cannot determine checkpoint quantization for LM head {prefix!r}.")
            if recipe != "FLOAT":
                raise ValueError(f"lm_head_quantization conflicts with checkpoint LM head format {recipe!r}.")
            checkpoint_method = checkpoint_config.get_quant_method(layer, prefix=prefix)
        elif checkpoint_config is not None:
            if checkpoint_config.get_name() != "compressed-tensors":
                raise ValueError(
                    f"Unsupported checkpoint format for lm_head_quantization: {type(checkpoint_config).__name__}."
                )
            from vllm.model_executor.layers.quantization.compressed_tensors.utils import should_ignore_layer

            checkpoint_method = self._checkpoint_quant_method(layer, prefix)
            if not should_ignore_layer(
                prefix, ignore=checkpoint_config.ignore, fused_mapping=checkpoint_config.packed_modules_mapping
            ):
                return checkpoint_method

        if checkpoint_method is not None and not isinstance(checkpoint_method, UnquantizedEmbeddingMethod):
            raise ValueError(f"LM head {prefix!r} already has an incompatible quantization method.")
        if getattr(hf_config, "tie_word_embeddings", False) or getattr(hf_text_config, "tie_word_embeddings", False):
            raise ValueError("lm_head_quantization requires an LM head that does not share embedding weights.")

        from infer_turbo.quantization.lm_head.methods import OnlineInt8LMHeadMethod, OnlineMXFP8LMHeadMethod

        scheme = OnlineMXFP8LMHeadMethod() if use_mxfp8 else OnlineInt8LMHeadMethod()
        return AscendEmbeddingMethod(scheme)
