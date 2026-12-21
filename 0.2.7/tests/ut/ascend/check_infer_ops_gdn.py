# SPDX-License-Identifier: Apache-2.0
"""Numerical checks for an explicitly selected, idle Ascend 910B. See docs/features/infer-ops-gdn.md."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from infer_turbo.infer_ops.extra import vendor_for
from infer_turbo.infer_ops.runtime import Provider


def rand(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16).npu()


def check(name, ref, t, atol=0.025, rtol=0.02):
    ref, t = ref.cpu().float(), t.cpu().float()
    print(name, (ref - t).abs().max().item())
    torch.testing.assert_close(ref, t, atol=atol, rtol=rtol)


def check_decode(vendor):
    from infer_ops.ops import gdn
    from infer_turbo.infer_ops.standalone import dense_decode

    gdn.prepare_device(torch.device("npu:0"), conv_dim=512, nv=2)
    qkv, z, b, a = [rand(*s) for s in [(3, 512), (3, 2, 128), (3, 2), (3, 2)]]
    cw, conv, log, bias, ssm, norm = (
        rand(4, 512),
        rand(8, 3, 512),
        rand(2).float(),
        rand(2).float(),
        rand(8, 2, 128, 128),
        rand(128),
    )
    ids = torch.tensor([1, 3, 6], dtype=torch.int32, device="npu")
    starts = torch.arange(4, dtype=torch.int32, device="npu")
    rc, rs = conv.clone(), ssm.clone()
    ref = gdn.mega_gdn_paged_decode(qkv, z, b, a, cw, rc, log, bias, rs, ids[:, None], starts, None, norm, True)
    out = torch.zeros_like(z)
    meta = NS(
        num_decodes=3,
        num_actual_tokens=3,
        num_spec_decodes=0,
        num_prefills=0,
        non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=ids)),
    )
    assert dense_decode(vendor, meta, (qkv, z, b, a), (cw, conv, log, bias, ssm, norm), out)
    check("decode", ref, out)
    check("conv", rc, conv)
    check("ssm", rs, ssm)


def check_chunk(vendor):
    from infer_turbo.infer_ops.standalone import install_chunk

    class Layer:
        @staticmethod
        def _chunk_gated_delta_rule_fused(*args):
            raise RuntimeError("unexpected fallback")

    module = NS(AscendGatedDeltaNetAttention=Layer, l2norm_fwd=lambda x: F.normalize(x.float(), dim=-1).bfloat16())
    with patch.dict(sys.modules, {"vllm_ascend.ops.gdn": module}):
        install_chunk(vendor)
    T = 128
    q, k, v = rand(1, T, 1, 128), rand(1, T, 1, 128), rand(1, T, 2, 128)
    g = -torch.rand((1, T, 2)).npu()
    beta = torch.rand(1, T, 2).bfloat16().npu()
    s = rand(1, 2, 128, 128) * 0.05
    y, ns = Layer._chunk_gated_delta_rule_fused(
        q, k, v, g, beta, s, torch.tensor([0, T], dtype=torch.int32).npu(), 128**-0.5
    )
    q, k = [F.normalize(x.cpu().float(), dim=-1).bfloat16().float() for x in (q, k)]
    v, g, beta, s = [x.cpu().float() for x in (v, g, beta, s)]
    ref = []
    for i in range(T):
        s = s * g[:, i, :, None, None].exp()
        ki = k[:, i, :, None, :]
        s = s + (v[:, i, :, :, None] - (s * ki).sum(-1, keepdim=True)) * ki * beta[:, i, :, None, None]
        ref.append((s * q[:, i, :, None, :]).sum(-1) * 128**-0.5)
    check("chunk", torch.stack(ref, dim=1), y)
    check("state", s, ns)


if __name__ == "__main__":
    torch.npu.set_device(0)
    p = Provider()
    bridge = vendor_for(p)
    assert bridge is not None
    for case in (check_decode, check_chunk):
        print(case.__name__)
        torch.manual_seed(444)
        case(bridge)
