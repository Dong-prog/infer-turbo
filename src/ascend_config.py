# SPDX-License-Identifier: Apache-2.0
"""Extend the v0.30.0 configuration schema with infer-turbo options."""

import dataclasses
from typing import Literal

from pydantic import ConfigDict, Field
from vllm.logger import init_logger

from vllm_ascend import ascend_config
from vllm_ascend.config_utils import config

logger = init_logger(__name__)


@config(config=ConfigDict(frozen=True))
class QuantizedAllReduceConfig:
    enable: bool = False
    min_numel: int = Field(default=16777216, ge=1)


@config
class TurboAscendConfig(ascend_config.AscendConfig):
    quantized_all_reduce_config: QuantizedAllReduceConfig = dataclasses.field(default_factory=QuantizedAllReduceConfig)
    # Accept explicit settings from wheels prior to 0.2.0.
    infer_turbo_quant_allreduce: bool | None = None
    lm_head_quantization: Literal["w8a8_dynamic"] | None = None

    def derive_and_validate(self, vllm_config):
        result = super().derive_and_validate(vllm_config)
        if self.lm_head_quantization is not None:
            from infer_turbo.platform import select_lm_head_worker

            select_lm_head_worker(vllm_config, xlite_enabled=self.xlite_graph_config.enabled)
        options = self.quantized_all_reduce_config
        if self.infer_turbo_quant_allreduce is not None:
            if "quantized_all_reduce_config" in (vllm_config.additional_config or {}):
                raise ValueError("Use only quantized_all_reduce_config when configuring infer_turbo.")
            options = dataclasses.replace(options, enable=self.infer_turbo_quant_allreduce)
        if options.enable:
            from infer_turbo.distributed.device_communicators.quantized_all_reduce import MAX_VALID_WORLD_SIZE

            from vllm_ascend.utils import _flashcomm_switch_enabled, enable_dense_sp

            parallel = vllm_config.parallel_config
            flashcomm = _flashcomm_switch_enabled(vllm_config) or self.enable_dsa_cp
            if (flashcomm and parallel.use_sequence_parallel_moe) or enable_dense_sp(vllm_config):
                logger.warning_once("FlashComm1/SP replaces TP AllReduce. Disabling quantized AllReduce.")
                options = dataclasses.replace(options, enable=False)
            elif parallel.tensor_parallel_size > MAX_VALID_WORLD_SIZE:
                raise ValueError(f"Quantized AllReduce supports tensor_parallel_size <= {MAX_VALID_WORLD_SIZE}.")
        self.quantized_all_reduce_config = options
        return result


def register_config() -> None:
    # v0.30.0's factory reads this type at call time for both validation and construction.
    ascend_config.AscendConfig = TurboAscendConfig
