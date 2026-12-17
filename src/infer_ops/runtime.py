# SPDX-License-Identifier: Apache-2.0
"""Load the optional GDN provider only on supported Ascend workers."""

import ctypes
import logging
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
        self.path = str(infer_ops.get_opapi_lib_path())
        self.lib = ctypes.CDLL(self.path, mode=ctypes.RTLD_LOCAL)

    def has(self, op):
        return all(hasattr(self.lib, "aclnn" + op + suffix) for suffix in ("", "GetWorkspaceSize"))


def vendor_for(provider):
    """Only the two standalone GDN operators require the ACLNN bridge."""
    try:
        import infer_turbo_aclnn

        return infer_turbo_aclnn.Vendor(provider.path)
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None


def install(qwen):
    try:
        from vllm_ascend.device.device_config import get_ascend_device_type
        from vllm_ascend.device.hardware import AscendDeviceType

        if get_ascend_device_type() != AscendDeviceType.A2:
            logger.warning("infer-ops GDN requires Ascend 910B, retaining Ascend operators")
            return
        from .gdn import install_gdn

        install_gdn(Provider(), qwen)
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        logger.warning("Cannot install infer-ops GDN, retaining Ascend operators: %s", exc)
