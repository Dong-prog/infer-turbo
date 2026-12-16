# SPDX-License-Identifier: Apache-2.0
"""Install only the requested routes, after the upstream worker patches."""

import ctypes
import logging
import os
from functools import wraps

import torch

logger = logging.getLogger(__name__)


def hook(owner, name):
    """Pass the implementation that was installed before us to the wrapper."""

    def install(fn):
        original = getattr(owner, name)
        if getattr(original, "_turbo_infer_ops", False) is True:
            return

        @wraps(original)
        def dispatch(*args, **kwargs):
            return fn(original, *args, **kwargs)

        dispatch._turbo_infer_ops = True
        setattr(owner, name, dispatch)

    return install


def bf16(x, width):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] == width
        and 0 < x.shape[0] <= 2**31 - 1
        and x.is_contiguous()
    )


def same(x, *args):
    return all(
        isinstance(t, torch.Tensor) and t.device == x.device and t.dtype == x.dtype and t.is_contiguous() for t in args
    )


def dynamic(layer):
    method = getattr(layer, "quant_method", None)
    inner = getattr(method, "quant_method", method)
    return (
        type(inner).__name__ == "AscendW8A8DynamicLinearMethod"
        and inner.act_quant_type == torch.int8
        and getattr(layer, "bias", None) is None
    )


class Provider:
    def __init__(self):
        import infer_ops

        infer_ops.bootstrap_opp_env()
        self.ops = infer_ops
        self.path = str(infer_ops.get_opapi_lib_path())
        self.lib = ctypes.CDLL(self.path, mode=ctypes.RTLD_LOCAL)

    def initialize_fused(self):
        from infer_ops.ops.comm_norm import initialize_fused

        # Bind the bundled SHMEM before importing _fused_ext. MemFabric
        # also exports HybmGetInitDeviceId, but uses a different device state.
        if not hasattr(self, "_shmem_libs"):
            libs = []
            for name in ("libshmem_utils.so", "libshmem.so"):
                path = self.ops.get_shmem_lib_dir() / name
                if path.is_file():
                    mode = ctypes.RTLD_LOCAL
                    if name == "libshmem.so":
                        mode |= getattr(os, "RTLD_DEEPBIND", 0)
                    libs.append(ctypes.CDLL(str(path), mode=mode))
            self._shmem_libs = libs
        initialize_fused(self.path)

    def has(self, op):
        return all(hasattr(self.lib, "aclnn" + op + suffix) for suffix in ("", "GetWorkspaceSize"))


def install(domains, qwen):
    try:
        from vllm_ascend.device.device_config import get_ascend_device_type
        from vllm_ascend.device.hardware import AscendDeviceType
    except ImportError as exc:
        logger.warning("Cannot determine infer-ops device support: %s", exc)
        return

    if get_ascend_device_type() != AscendDeviceType.A2:
        logger.warning("infer-ops requires Ascend 910B, retaining Ascend operators")
        return
    try:
        provider = Provider()
    except (OSError, ImportError, RuntimeError, AttributeError) as exc:
        logger.warning("infer-ops unavailable, retaining Ascend operators: %s", exc)
        return

    for domain in sorted(domains):
        try:
            if domain == "GDN":
                if qwen is not None and os.getenv("INFER_TURBO_ENABLE_MEGA_GDN") != "1":
                    from .gdn import install_gdn

                    install_gdn(provider, qwen)
                continue
            if domain in ("MOE", "SPLIT"):
                from .extra import install_extra

                install_extra(domain, provider, qwen)
                continue
            provider.initialize_fused()
            if domain == "QUANT":
                from .quant import install_quant

                install_quant(provider)
            elif domain == "ATTENTION" and qwen is not None:
                from .attention import install_attention

                install_attention(provider, qwen)
            elif domain == "DSPARK":
                from .dspark import install_dspark

                install_dspark(provider)
            elif domain == "COMM_NORM":
                from .comm import install_comm

                install_comm(provider, qwen)
                from .extra import install_norm

                install_norm(provider)
        except (OSError, ImportError, AttributeError, RuntimeError) as exc:
            logger.warning("Cannot install infer-ops %s: %s", domain, exc)
