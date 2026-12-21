# SPDX-License-Identifier: Apache-2.0
"""Numerical checks for an explicitly selected, idle Ascend 910B. See docs/features/infer-ops.md."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu
from infer_turbo.infer_ops.extra import vendor_for
from infer_turbo.infer_ops.runtime import Provider

import infer_ops


def rand(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16).npu()


def check(name, ref, t, atol=0.025, rtol=0.02):
    ref, t = ref.cpu().float(), t.cpu().float()
    print(name, (ref - t).abs().max().item())
    torch.testing.assert_close(ref, t, atol=atol, rtol=rtol)


def check_split_norm_moe_lse(vendor):
    x = rand(5, 32)
    b, a = [x.new_empty((len(x), 16)) for _ in range(2)]
    vendor.run("XllmSplitBa", [x, b, a], 0.0, 0, 0)
    check("ba", x, torch.cat([b, a], 1), 0, 0)
    x = rand(5, 6176)
    outs = [x.new_empty((len(x), c)) for c in [4096, 2048, 16, 16]]
    vendor.run("XllmSplitQkvzba", [x, *outs], 0.0, 0, 0)
    check("qkvzba", x, torch.cat(outs, 1), 0, 0)
    x, r, w = rand(12, 2048), rand(12, 2048), rand(2048)
    y, z = torch.empty_like(x), torch.empty_like(r)
    vendor.run("XllmGammaAddRmsNorm", [x, r, w, y, z], 1.0e-6, 0, 0)
    check("res", x + r, z)
    check("norm", F.rms_norm((x.float() + r.float()), (2048,), 1 + w.float(), 1.0e-6), y, 0.05)
    x = rand(4, 768)
    a = x.new_empty(4, 256)
    w = x.new_empty(4, 8)
    ids = w.new_empty(4, 8, dtype=torch.int32)
    vendor.run("XllmMoeSwigluGating", [x, a, w, ids], 0.0, 0, 0)
    check("swiglu", F.silu(x[:, :256].float()) * x[:, 256:512].float(), a)
    check("route", torch.topk(x[:, 512:].float(), 8).values.softmax(-1), w)
    vendor.run("XllmMoeGatingTopk8", [x[:, 512:].contiguous(), w, ids], 0.0, 0, 0)
    check("top8", torch.topk(x[:, 512:].float(), 8).values.softmax(-1), w)
    check("indices", x[:, 512:].float().gather(1, ids.long()), torch.topk(x[:, 512:].float(), 8).values)
    x = rand(32, 2048)
    idx = torch.randperm(32, dtype=torch.int32).npu()
    y = x.new_empty((4, 2048))
    vendor.run("XllmMoeCombineSharedGate", [x, idx, w, y], 0.0, 0, 0)
    check("combine", (x[idx.long()].view(4, 8, -1).float() * w[:, :, None].float()).sum(1), y)
    x = rand(5, 8, 256)
    b = rand(5, 8, 256)
    u, v = rand(5, 8).float(), rand(5, 8).float()
    y = torch.empty_like(x)
    vendor.run("XllmLseMergeBshTnd", [x, u.t().contiguous(), b, v, y], 0.0, 0, 0)
    check("lse", x.float() * (u - v).sigmoid()[:, :, None] + b.float() * (v - u).sigmoid()[:, :, None], y)


def check_fused(vendor):
    from infer_turbo.infer_ops.attention import pattern

    x = rand(5, 5120)
    r = rand(5, 5120)
    w = rand(5120)
    q, scale, res = infer_ops.gamma_add_rmsnorm_quant(x, r, w)
    check("gamma_res", x + r, res)
    check(
        "gamma_quant",
        F.rms_norm(x.float() + r.float(), (5120,), 1 + w.float(), 1e-6),
        q.float() * scale.reshape(-1, 1),
        0.12,
    )
    pos = torch.tensor([[1, 2, 3], [3, 1, 4], [0, 3, 4]], device="npu", dtype=torch.int64)
    x = rand(3, 3584)
    w, u = rand(256), rand(256)
    cs = rand(6, 64)
    ref = infer_ops.split_qkv_rmsnorm_rope(x, w, u, cs, pos, 1e-6, 6, 1)
    q, g = x[:, :3072].reshape(3, 6, 512).chunk(2, -1)
    x2 = torch.cat((q.flatten(1), g.flatten(1), x[:, 3072:]), 1)
    outs = [torch.empty_like(v) for v in ref]
    pat = torch.tensor(pattern((11, 11, 10), True), device=x.device, dtype=torch.int32)
    vendor.run("XllmSplitQkvRmsnormMrope", [x2, w + 1, u + 1, cs[pos.t()].reshape(3, 192), pat, *outs], 1e-6, 6, 1)
    for i in range(4):
        check("rope " + str(i), ref[i], outs[i], 0.08)
    x = rand(3, 1536)
    cs = rand(6, 128)
    qw, kw = rand(128), rand(128)
    q, k, v = infer_ops.dspark_split_qkv_rmsnorm_rope(x, qw, kw, cs, pos[0], 1e-6, 8, 2)
    kv = rand(3, 5, 512)
    kv[:, 0, :] = x[:, -512:]
    ws = rand(5, 128)
    ws[0] = kw
    keys, values = infer_ops.dspark_context_kv_norm_rope(kv.flatten(1), ws, cs, pos[0], 1e-6, 5, 2)
    check("dspark k", k, keys[0].flatten(1))
    check("dspark v", v, values[0].flatten(1))
    check("dspark v2", v, x[:, -256:])
    logits = rand(2, 5, 512)
    seed = torch.tensor([0, 1], device="npu", dtype=torch.long)
    a, b = rand(512, 64) * 0, rand(512, 64) * 0
    logits[:, :, 0] = 20
    out = infer_ops.dspark_markov_decode(logits, seed, a, b)
    check("markov", logits.float().argmax(-1), out)
    x = rand(3, 5120)
    w = torch.randint(-5, 5, (4096, 5120), dtype=torch.int8).npu()
    sc = rand(4096).abs()
    qx, ps = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
    y = infer_ops.w8a8_quant_matmul(qx, infer_ops.pack_w8a8_weight(w), sc, ps)
    check("W8A8", (qx.cpu().float() @ w.cpu().float().T) * sc.cpu().float() * ps.cpu().view(-1, 1), y, 1.5)
    q = rand(3, 8, 256)
    k, v = rand(4, 128, 1, 256), rand(4, 128, 1, 256)
    bt = torch.tensor([[0, 1], [0, 2], [0, 3]], device=q.device, dtype=torch.int32)
    sl = torch.tensor([130, 132, 140], device=q.device, dtype=torch.int32)
    y = torch.empty_like(q)
    vendor.run("CascadeFlashDecode", [q, k, v, bt, sl, y], 0.0625, 0, 0)
    for i, n in enumerate([130, 132, 140]):
        a, b = [t.cpu()[[0, i + 1]].reshape(-1, 256)[:n].float() for t in (k, v)]
        check("cascade", ((q[i].cpu().float() @ a.T) / 16).softmax(-1) @ b, y[i])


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


def check_local_experts(vendor):
    torch.npu.config.allow_internal_format = True
    x = rand(2, 2048) * 0.25
    ids = torch.arange(16, dtype=torch.int32).reshape(2, 8)
    w = torch.randn(2, 8).softmax(-1).bfloat16()
    a = torch.randn(256, 2048, 512, dtype=torch.bfloat16) * 0.05
    b = torch.randn(256, 256, 2048, dtype=torch.bfloat16) * 0.05
    out = torch.empty_like(x)
    vendor.run(
        "XllmFusedMoeDecode",
        [x, ids.npu(), w.npu(), torch_npu.npu_format_cast(a.npu(), 29), torch_npu.npu_format_cast(b.npu(), 29), out],
        0.0,
        0,
        0,
    )
    ref = []
    for i in range(2):
        gate, up = (x.cpu()[i].float() @ a[ids[i]].float()).chunk(2, dim=-1)
        y = torch.bmm((F.silu(gate) * up).unsqueeze(1), b[ids[i]].float()).squeeze(1)
        ref.append((y * w[i, :, None].float()).sum(0))
    check("moe", torch.stack(ref), out)


if __name__ == "__main__":
    torch.npu.set_device(0)
    p = Provider()
    p.initialize_fused()
    bridge = vendor_for(p)
    assert bridge is not None
    for case in [check_split_norm_moe_lse, check_fused, check_decode, check_chunk, check_local_experts]:
        print(case.__name__)
        torch.manual_seed(444)
        case(bridge)
