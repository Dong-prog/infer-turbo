# SPDX-License-Identifier: Apache-2.0
BASE_COMMUNICATOR = "vllm_ascend.distributed.device_communicators.npu_communicator.NPUCommunicator"
TURBO_COMMUNICATOR = "infer_turbo.distributed.device_communicators.npu_communicator.TurboNPUCommunicator"
BASE_WORKER = "vllm_ascend.worker.worker.NPUWorker"
LM_HEAD_WORKER = "infer_turbo.worker.worker.TurboNPUWorker"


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
    from vllm_ascend.platform import NPUPlatform

    current = NPUPlatform.get_device_communicator_cls()
    if current == TURBO_COMMUNICATOR:
        return
    if current != BASE_COMMUNICATOR:
        raise RuntimeError(f"infer_turbo cannot replace an unknown communicator: {current}")

    NPUPlatform.get_device_communicator_cls = classmethod(lambda cls: TURBO_COMMUNICATOR)
