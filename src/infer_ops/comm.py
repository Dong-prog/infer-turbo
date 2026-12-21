# SPDX-License-Identifier: Apache-2.0
"""Local Qwen attention -> residual norm -> MLP fusion, plus TP logits gather."""

import atexit
import copy

import torch
import torch.distributed as dist

from .runtime import bf16, dynamic, hook, same


def p2p_config(cfg):
    pc = cfg.parallel_config
    return (
        pc.tensor_parallel_size in (2, 4)
        and pc.pipeline_parallel_size == pc.data_parallel_size == 1
        and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
        and getattr(pc, "nnodes_within_dp", 1) == 1
        and not cfg.kv_transfer_config
        and not cfg.lora_config
        and not ((cfg.additional_config or {}).get("quantized_all_reduce_config") or {}).get("enable")
    )


def local_attention(attn):
    """Only the private view skips reduction. The original module remains safe for fallback."""
    partial = copy.copy(attn)
    partial._modules = attn._modules.copy()
    partial.o_proj = copy.copy(attn.o_proj)
    partial.o_proj.reduce_results = False
    return partial


# The device adapter uses two BF16 slots of 8M elements per peer. The
# smaller 4M limit in the host tiler bounds payloads, NOT the ring stride.
_AG_MAX_ELEMENTS = 4 * 1024 * 1024
_AG_CORES = 128
_AG_PEER_BYTES = 2 * (8 * 1024 * 1024) * 2 + _AG_CORES * 8 * 8
_AR_PEER_BYTES = 3956736


def shmem_bytes(world_size, gather):
    # Keep the original 32 MiB reservation (AR plus SHMEM allocator headroom).
    # ACLSHMEM requires whole 2 MiB pages, including peer flags.
    page = 2 << 20
    extra = (world_size - 1) * _AG_PEER_BYTES if gather else 0
    return (32 << 20) + (extra + page - 1) // page * page


class Rings:
    size = 1

    def setup(self, ops, tp, gather):
        from infer_ops.ops.comm_norm import ensure_acl_device

        rank = tp.rank_in_group
        device = torch.npu.current_device()
        ensure_acl_device(device)
        uid = [ops.get_shmem_unique_id() if rank == 0 else b""]
        dist.broadcast_object_list(uid, src=0, group=tp.cpu_group)
        ops.init_shmem(rank, tp.world_size, shmem_bytes(tp.world_size, gather), uid[0])
        atexit.register(ops.finalize_shmem)

        def ring(stride, cores):
            ipc = ops.alloc_shmem_uint8((tp.world_size - 1) * stride, device)
            return ipc, torch.zeros(cores * 8, dtype=torch.int64, device=f"npu:{device}")

        self.ar = ring(_AR_PEER_BYTES, 48)
        if gather:
            self.ag = ring(_AG_PEER_BYTES, _AG_CORES)
        ops.shmem_barrier_all()
        self.size = tp.world_size


def install_comm(provider, qwen):
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
    from vllm_ascend.worker.worker import NPUWorker

    ops = provider.ops
    rings = Rings()
    ar = provider.has("XllmP2pAllreduceAddRmsNorm")
    arq = provider.has("XllmP2pAllreduceAddRmsNormQuant")
    ag = provider.has("XllmP2pAllgatherDim1")
    gamma = provider.has("XllmGammaAddRmsNormQuant")

    @hook(NPUWorker, "load_model")
    def load(original, worker, *args, **kwargs):
        result = original(worker, *args, **kwargs)
        cfg = worker.vllm_config
        if (
            rings.size == 1
            and ops.has_shmem()
            and p2p_config(cfg)
            and torch.npu.device_count() >= cfg.parallel_config.tensor_parallel_size
            and (ar or arq or ag)
            and dist.get_world_size() == get_tp_group().world_size == cfg.parallel_config.tensor_parallel_size
            and getattr(cfg.model_config.hf_text_config, "hidden_size", None) == 5120
        ):
            rings.setup(ops, get_tp_group(), ag)
        return result

    @hook(LogitsProcessor, "_gather_logits")
    def gather(original, self, logits):
        if (
            ag
            and rings.size > 1
            and self.use_all_gather
            and logits.ndim == 2
            and bf16(logits, logits.shape[1])
            and 0 < logits.numel() <= _AG_MAX_ELEMENTS
            and logits.shape[1] % 16 == 0
        ):
            return ops.p2p_allgather_dim1(logits, *rings.ag, rings.size)
        return original(self, logits)

    if qwen is None:
        return

    @hook(qwen.Qwen3_5DecoderLayer, "__init__")
    def init(original, self, vllm_config, layer_type, *args, **kwargs):
        original(self, vllm_config, layer_type, *args, **kwargs)
        self._turbo_norm = (
            not self.layer_scale
            and not getattr(self, "use_attn_reduce_scatter_for_moe", False)
            and not vllm_config.lora_config
            and hasattr(self.mlp, "gate_up_proj")
            and self.post_attention_layernorm.weight.shape == (5120,)
        )
        if self._turbo_norm and layer_type == "full_attention" and p2p_config(vllm_config):
            proj = self.self_attn.o_proj
            if (
                proj.bias is None
                and proj.reduce_results
                and proj.input_is_parallel
                and proj.tp_size == vllm_config.parallel_config.tensor_parallel_size
                and getattr(proj, "custom_op", None) is None
            ):
                # Avoid registering duplicate modules/parameters in the checkpoint tree.
                object.__setattr__(self, "_turbo_local", local_attention(self.self_attn))

    @hook(qwen.Qwen3_5DecoderLayer, "forward")
    def forward(original, self, hidden_states, residual, positions=None, **kwargs):
        x = hidden_states
        norm = self.post_attention_layernorm
        if (
            not self._turbo_norm
            or torch.compiler.is_compiling()
            or not bf16(x, 5120)
            or not same(x, norm.weight)
            or (residual is not None and (not same(x, residual) or residual.shape != x.shape))
        ):
            return original(self, x, residual, positions, **kwargs)
        quant = dynamic(self.mlp.gate_up_proj)
        local = getattr(self, "_turbo_local", None)
        p2p = rings.size > 1 and local is not None and x.shape[0] <= 160 and (arq if quant else ar)
        if not p2p and not (gamma and quant):
            return original(self, x, residual, positions, **kwargs)
        if residual is None:
            x, residual = self.input_layernorm(x), x
        else:
            x, residual = self.input_layernorm(x, residual)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(hidden_states=x)
        else:
            attn = local if p2p else self.self_attn
            x = attn(hidden_states=x, positions=positions)
        if not (bf16(x, 5120) and same(x, residual, norm.weight) and x.shape == residual.shape):
            # Attention has updated KV already. Complete any deferred reduction once.
            if p2p:
                x = tensor_model_parallel_all_reduce(x)
            x, residual = norm(x, residual)
            return self.mlp(x), residual
        eps = norm.variance_epsilon
        if p2p and not quant:
            x, residual = ops.p2p_ar_rmsnorm(x, residual, norm.weight, *rings.ar, eps, 1.0)
        else:
            if p2p:
                data, scale, residual = ops.p2p_ar_rmsnorm_quant(x, residual, norm.weight, *rings.ar, eps, 1.0)
            else:
                data, scale, residual = ops.gamma_add_rmsnorm_quant(x, residual, norm.weight, eps, 1.0)
            x = PreparedLinearInput(data, scale, x.dtype)
        return self.mlp(x), residual
