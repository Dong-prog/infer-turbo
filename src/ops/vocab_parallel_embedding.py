# SPDX-License-Identifier: Apache-2.0
"""Integrate online LM head quantization with the Ascend vocabulary loader."""

from infer_turbo.quantization.lm_head.config import OnlineLMHeadConfig
from vllm.compilation import backends
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.vocab_parallel_embedding import DEFAULT_VOCAB_PADDING_SIZE
from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead as BaseAscendParallelLMHead


class TurboParallelLMHead(BaseAscendParallelLMHead):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        bias=False,
        params_dtype=None,
        org_num_embeddings=None,
        padding_size=DEFAULT_VOCAB_PADDING_SIZE,
        quant_config=None,
        prefix="",
        *,
        disable_tp=False,
    ):
        vllm_config = get_current_vllm_config_or_none()
        layer_quant_config = quant_config
        if (
            vllm_config is not None
            and (vllm_config.additional_config or {}).get("lm_head_quantization") is not None
            and getattr(vllm_config.model_config, "runner_type", None) != "draft"
            # DSpark keeps the target model config for target-layer metadata.
            and backends.model_tag != "dspark_head"
            and prefix.rsplit(".", 1)[-1] in ("lm_head", "head")
        ):
            layer_quant_config = OnlineLMHeadConfig(quant_config, vllm_config)

        super().__init__(
            num_embeddings,
            embedding_dim,
            bias=bias,
            params_dtype=params_dtype,
            org_num_embeddings=org_num_embeddings,
            padding_size=padding_size,
            quant_config=layer_quant_config,
            prefix=prefix,
            disable_tp=disable_tp,
        )
        # Retain the checkpoint config on the layer for other callers.
        self.quant_config = quant_config
