# SPDX-License-Identifier: Apache-2.0
"""Run TP2 or pass --tp 4 on four idle local NPUs with SHMEM."""

import argparse
import os
import tempfile
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from infer_turbo.infer_ops.comm import Rings
from infer_turbo.infer_ops.runtime import Provider

import infer_ops


def check_gather(rank, size, rings):
    # Cover both ring slots, repeated shape changes, and the real S2 logits
    # width. Distinct rows/columns detect stale data and wrong peer strides.
    generator = torch.Generator().manual_seed(81)
    for rows in (1, 3, 4, 6, 8, 14, 24, 4, 24, 4):
        reference = torch.randn(rows, 248320, generator=generator, dtype=torch.bfloat16)
        x = reference.chunk(size, dim=1)[rank].contiguous().to(f"npu:{rank}")
        y = infer_ops.p2p_allgather_dim1(x, *rings.ag, size)
        torch.testing.assert_close(y.cpu(), reference, atol=0, rtol=0)


def worker(rank, init, size):
    torch.npu.set_device(rank)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=size)
    p = Provider()
    p.initialize_fused()
    rings = Rings()
    print(rank, "before setup")
    rings.setup(infer_ops, NS(rank_in_group=rank, world_size=size, cpu_group=dist.group.WORLD), True)
    print(rank, "ready")
    x = torch.full((6, 5120), float(rank + 1), dtype=torch.bfloat16, device=f"npu:{rank}")
    r = torch.ones_like(x)
    w = torch.zeros_like(r[0])
    y, a = infer_ops.p2p_ar_rmsnorm(x, r, w, *rings.ar, 1.0e-6, 1.0)
    total = 1 + size * (size + 1) // 2
    torch.testing.assert_close(a.cpu(), r.cpu() * total)
    torch.testing.assert_close(y.cpu(), r.cpu())
    qi, s, a = infer_ops.p2p_ar_rmsnorm_quant(x, r, w, *rings.ar, 1.0e-6, 1.0)
    torch.testing.assert_close(a.cpu(), r.cpu() * total)
    torch.testing.assert_close(qi.cpu().float() * s.cpu()[:, None], r.cpu().float())
    check_gather(rank, size, rings)
    print(rank, f"TP{size} PASS")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, choices=(2, 4), default=2)
    tp = parser.parse_args().tp
    with tempfile.TemporaryDirectory() as root:
        torch.multiprocessing.spawn(worker, args=("file://" + os.path.join(root, "dist"), tp), nprocs=tp)
