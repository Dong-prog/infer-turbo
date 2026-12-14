# SPDX-License-Identifier: Apache-2.0
import importlib
import sys

BASE_COMMUNICATOR = "vllm_ascend.distributed.device_communicators.npu_communicator.NPUCommunicator"
TURBO_COMMUNICATOR = "infer_turbo.distributed.device_communicators.npu_communicator.TurboNPUCommunicator"
BASE_WORKER = "vllm_ascend.worker.worker.NPUWorker"
LM_HEAD_WORKER = "infer_turbo.worker.worker.TurboNPUWorker"

_BASE_MODULE = "vllm_ascend.distributed.device_communicators.npu_communicator"
_BASE_SENTINEL = "_INFER_TURBO_BASE_COMMUNICATOR"


def select_lm_head_worker(vllm_config, *, xlite_enabled: bool) -> None:
    from infer_turbo.quantization.lm_head.config import validate_lm_head_runtime

    validate_lm_head_runtime(vllm_config)
    if xlite_enabled:
        raise ValueError("lm_head_quantization requires the standard Ascend worker and is incompatible with Xlite.")

    parallel = vllm_config.parallel_config
    if parallel.worker_cls not in ("auto", BASE_WORKER, LM_HEAD_WORKER):
        raise ValueError(f"lm_head_quantization is incompatible with worker_cls={parallel.worker_cls!r}.")
    parallel.worker_cls = LM_HEAD_WORKER


def register_communicator() -> None:
    """Called by vLLM in each process before TP group construction."""
    from infer_turbo.distributed.device_communicators.npu_communicator import TurboNPUCommunicator
    from vllm_ascend.platform import NPUPlatform

    current = NPUPlatform.get_device_communicator_cls()
    if current not in (BASE_COMMUNICATOR, TURBO_COMMUNICATOR):
        raise RuntimeError(f"infer_turbo cannot replace an unknown communicator: {current}")

    # v0.30.0's GroupCoordinatorPatch binds the class with a top-level
    # from-import and constructs it directly, bypassing the platform factory.
    # Replace every already-loaded vllm_ascend reference so workers
    # instantiate the Turbo subclass no matter which module they import it
    # from.
    bind_patch_communicator(TurboNPUCommunicator)
    NPUPlatform.get_device_communicator_cls = classmethod(lambda cls: TURBO_COMMUNICATOR)


def bind_patch_communicator(turbo_cls) -> None:
    """Swap upstream ``NPUCommunicator`` references for ``turbo_cls``.

    Iterates every imported ``vllm_ascend`` module instead of a fixed module
    list, so any worker patch bundle that captured the base class with a
    top-level ``from ... import NPUCommunicator`` before this plugin loaded is
    covered. A conflicting communicator raises instead of being silently
    skipped, so a broken patch is never masked.
    """
    base_module = importlib.import_module(_BASE_MODULE)

    # Record the true upstream class once, before the first swap, and reuse it
    # on repeat registrations so the patch stays idempotent across processes
    # that re-run the plugin.
    original = getattr(base_module, _BASE_SENTINEL, None)
    if original is None:
        original = turbo_cls.__base__
        setattr(base_module, _BASE_SENTINEL, original)

    for name, module in list(sys.modules.items()):
        if not name.startswith("vllm_ascend"):
            continue
        communicator = getattr(module, "NPUCommunicator", None)
        if communicator is None:
            continue
        if communicator is turbo_cls:
            continue
        if communicator is original:
            module.NPUCommunicator = turbo_cls
            continue
        raise RuntimeError(f"infer_turbo found a conflicting NPUCommunicator in {name}")