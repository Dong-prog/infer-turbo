# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin entry point."""

import os

from infer_turbo.platform import register_communicator


def register_platform_config() -> None:
    """Spawned engine cores validate Ascend settings before loading general plugins."""
    from infer_turbo.ascend_config import register_config

    register_config()
    legacy = os.environ.get("INFER_TURBO_ENABLE_MEGA_GDN") == "1"
    if legacy or os.environ.get("INFER_TURBO_ENABLE_INFER_OPS_GDN") == "1":
        from vllm.config.compilation import CompilationConfig

        # Piecewise graph replay must re-enter the op with this step's metadata.
        op = "vllm::infer_turbo_mega_gdn" if legacy else "vllm::infer_turbo_paged_gdn"
        if op not in CompilationConfig._attention_ops:
            CompilationConfig._attention_ops.append(op)
    # Returning None keeps the upstream Ascend platform as the only provider.


def register() -> None:
    from infer_turbo.qwen_ops import register_worker_ops

    register_platform_config()
    register_communicator()
    register_worker_ops()
