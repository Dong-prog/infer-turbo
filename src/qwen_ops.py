# SPDX-License-Identifier: Apache-2.0
"""Install MegaGDN and optional ADN operators after Ascend's worker patches."""

import os
import sys
from functools import wraps


def _install_worker_ops():
    try:
        from adn_custom_ops import adn_qbmm_qwen
    except (ImportError, OSError):
        adn_qbmm_qwen = None
    if adn_qbmm_qwen is not None:
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

        from infer_turbo.quantization.methods.w8a8.w8a8_dynamic import make_adn_apply

        AscendW8A8DynamicLinearMethod.apply = make_adn_apply(adn_qbmm_qwen)

    # Ascend selects the Qwen patch according to the worker's hardware profile.
    qwen_patch = sys.modules.get("vllm_ascend.patch.worker.patch_qwen3_5")
    if qwen_patch is None:
        return
    if os.environ.get("INFER_TURBO_ENABLE_MEGA_GDN") == "1":
        from infer_turbo.ops.mega_gdn import install_mega_gdn

        install_mega_gdn(qwen_patch)
    try:
        from adn_custom_ops import adn_rope_qkv_norm_mrope
    except (ImportError, OSError):
        return
    if adn_rope_qkv_norm_mrope is not None:
        from infer_turbo.patch.worker.patch_qwen3_5 import make_adn_forward

        qwen_patch.Qwen3NextAttention.forward = make_adn_forward(
            adn_rope_qkv_norm_mrope, qwen_patch
        )


def register_worker_ops():
    from vllm_ascend import utils

    original = utils.adapt_patch
    if getattr(original, "_infer_turbo_qwen_ops", False):
        return

    @wraps(original)
    def adapt_patch(is_global_patch=False):
        result = original(is_global_patch)
        if not is_global_patch:
            _install_worker_ops()
        return result

    adapt_patch._infer_turbo_qwen_ops = True
    utils.adapt_patch = adapt_patch
    if "vllm_ascend.patch.worker" in sys.modules:
        _install_worker_ops()
