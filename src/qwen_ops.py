# SPDX-License-Identifier: Apache-2.0
"""Install MegaGDN and optional ADN operators after Ascend's worker patches."""

import os
import sys
from functools import wraps

from infer_turbo.infer_ops import enabled_domains


def _install_adn_qbmm():
    try:
        from adn_custom_ops import adn_qbmm_qwen
    except (ImportError, OSError):
        return
    if adn_qbmm_qwen is not None:
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

        from infer_turbo.quantization.methods.w8a8.w8a8_dynamic import make_adn_apply

        AscendW8A8DynamicLinearMethod.apply = make_adn_apply(adn_qbmm_qwen)


def _install_adn_mrope(qwen_patch):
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
    qbmm = os.environ.get("INFER_TURBO_ENABLE_ADN_QBMM") == "1"
    mrope = os.environ.get("INFER_TURBO_ENABLE_ADN_MROPE") == "1"
    mega_gdn = os.environ.get("INFER_TURBO_ENABLE_MEGA_GDN") == "1"
    domains = enabled_domains()
    if not (qbmm or mrope or mega_gdn or domains):
        return

    from vllm_ascend import utils

    original = utils.adapt_patch
    if getattr(original, "_infer_turbo_qwen_ops", False):
        return

    installed = False

    def install_worker_ops():
        nonlocal installed
        if installed:
            return
        installed = True
        if qbmm:
            _install_adn_qbmm()

        # Ascend selects the Qwen patch according to the worker's hardware profile.
        qwen_patch = sys.modules.get("vllm_ascend.patch.worker.patch_qwen3_5")
        if qwen_patch is not None and mega_gdn:
            from infer_turbo.ops.mega_gdn import install_mega_gdn

            install_mega_gdn(qwen_patch)
        if qwen_patch is not None and mrope:
            _install_adn_mrope(qwen_patch)
        if domains:
            from infer_turbo.infer_ops.runtime import install

            install(domains, qwen_patch)

    @wraps(original)
    def adapt_patch(is_global_patch=False):
        result = original(is_global_patch)
        if not is_global_patch:
            install_worker_ops()
        return result

    adapt_patch._infer_turbo_qwen_ops = True
    utils.adapt_patch = adapt_patch
    if "vllm_ascend.patch.worker" in sys.modules:
        install_worker_ops()
