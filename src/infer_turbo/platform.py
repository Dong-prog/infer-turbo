# SPDX-License-Identifier: Apache-2.0
BASE_COMMUNICATOR = "vllm_ascend.distributed.device_communicators.npu_communicator.NPUCommunicator"
TURBO_COMMUNICATOR = "infer_turbo.distributed.device_communicators.npu_communicator.TurboNPUCommunicator"


def register_communicator() -> None:
    """Called by vLLM in each process before TP group construction."""
    from vllm_ascend.platform import NPUPlatform

    current = NPUPlatform.get_device_communicator_cls()
    if current == TURBO_COMMUNICATOR:
        return
    if current != BASE_COMMUNICATOR:
        raise RuntimeError(f"infer_turbo cannot replace an unknown communicator: {current}")

    NPUPlatform.get_device_communicator_cls = classmethod(lambda cls: TURBO_COMMUNICATOR)
