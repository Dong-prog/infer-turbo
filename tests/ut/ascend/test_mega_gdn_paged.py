# SPDX-License-Identifier: Apache-2.0
"""Run with xllm_ops by default or select the infer_ops provider on A2."""
import os
import unittest
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

from infer_turbo.ops.mega_gdn import _prefill_buffers, _prepare_device, run_paged_gdn


class TestMegaGDNPagedNPU(unittest.TestCase):
    def test_prefill_to_ragged_spec_decode(self):
        dtypes = (torch.bfloat16, torch.float32)
        if os.getenv("INFER_TURBO_ENABLE_INFER_OPS_GDN") == "1":
            dtypes += (torch.float16,)
        for dtype in dtypes:
            with self.subTest(ssm_dtype=dtype):
                self.check_prefill_to_decode(dtype)

    def check_prefill_to_decode(self, ssm_dtype):
        import torch_npu  # noqa: F401
        use_infer_ops = os.getenv("INFER_TURBO_ENABLE_INFER_OPS_GDN") == "1"
        if use_infer_ops:
            from infer_ops.ops import gdn
            ops = gdn
        else:
            import xllm_ops as ops
            from xllm_ops import gdn

        torch.manual_seed(73)
        d, nv, channels = 128, 2, 512
        length = 9
        qkv, z, b, a = [torch.randn(shape).bfloat16() for shape in
                        ((length, channels), (length, nv, d), (length, nv), (length, nv))]
        weight = torch.randn(4, channels).bfloat16()
        norm = torch.rand(d).bfloat16()
        a_log, bias = torch.randn(nv), torch.randn(nv)
        # Independent dense CPU reference, with one K head shared by both V heads.
        history = torch.zeros(3, channels)
        h = torch.zeros(nv, d, d)
        expected, states = [], []
        for i in range(length - 1):
            window = torch.cat((history, qkv[i:i + 1].float()))
            history = window[1:]
            convolved = F.silu((window * weight.float()).sum(0)).bfloat16().float()
            q, k, v = convolved.split((d, d, nv * d))
            q = q * torch.rsqrt(q.square().sum() + 1e-6) / d**0.5
            k = k * torch.rsqrt(k.square().sum() + 1e-6)
            decay = torch.exp(-a_log.exp() * F.softplus(a[i].float() + bias))
            h = h * decay[:, None, None]
            delta = (v.view(nv, d) - k @ h) * b[i].float().sigmoid()[:, None]
            h = h + k[:, None] * delta[:, None, :]
            core = q @ h
            expected.append(core * torch.rsqrt(core.square().mean(-1, keepdim=True) + 1e-6)
                            * norm.float() * F.silu(z[i].float()))
            states.append(h)

        # Give both banks a nonzero storage offset and a padded outer stride.
        conv_store = torch.full((8, 5 * channels + 64), 11, dtype=torch.bfloat16, device="npu")
        ssm_store = torch.full((8, nv * d * d + 64), 13, dtype=ssm_dtype, device="npu")
        conv = conv_store[:, 32:-32].view(8, 5, channels)
        ssm = ssm_store[:, 32:-32].view(8, nv, d, d)
        state = weight.npu(), conv, a_log.npu(), bias.npu(), ssm, norm.npu()
        inputs = tuple(t.npu() for t in (qkv, z, b, a))
        out = torch.zeros_like(inputs[1])
        key = (out.device, channels, nv)
        if use_infer_ops:
            gdn.prepare_device(out.device, conv_dim=channels, nv=nv)
        else:
            _prepare_device(*key, 1024)
            # Inspect the pinned wheel's buffers without allocating or resizing them.
            prefill_ws = gdn._PREFILL_WS[out.device]
            scratch = gdn._DECODE_SCRATCH[key]
            self.assertGreaterEqual(scratch[0].shape[0], 256)

        def i32(values):
            return torch.tensor(values, device="npu", dtype=torch.int32)

        prefill = NS(num_prefills=1, num_decodes=0, num_decode_tokens=0, spec_decode_metadata=None,
                     prefill_state_indices=i32([5]), prefill_has_initial_state=i32([0]).bool(),
                     prefill_query_start_loc=i32([0, 6]),
                     non_spec_prefill_metadata=NS(chunk=NS(cu_seqlens_host=(0, 6))))
        buffers = None if use_infer_ops else _prefill_buffers(out.device, torch.npu.current_stream(out.device), 1024, channels, nv)
        run_paged_gdn(ops, prefill, tuple(t[:6] for t in inputs), state, out[:6], buffers)
        torch.testing.assert_close(ssm[5].cpu().float(), states[5], rtol=0.04, atol=0.015)
        # Read checkpoint 5, write two successive states to pages 5 and 2.
        # The graph padding row has no tokens and only null/invalid pages.
        spec = NS(cache_indices=i32([[5, 2, 7], [0, -1, -1]]), query_start_loc=i32([0, 2, 2]),
                  num_accepted_tokens=i32([1, 0]))
        decode = NS(num_prefills=0, num_decodes=0, spec_decode_metadata=NS(spec_causal_conv1d=spec))
        run_paged_gdn(ops, decode, tuple(t[6:] for t in inputs), state, out[6:])
        if not use_infer_ops:
            self.assertIs(gdn._PREFILL_WS[out.device], prefill_ws)
            self.assertIs(gdn._DECODE_SCRATCH[key], scratch)
        torch.testing.assert_close(out[:-1].cpu().float(), torch.stack(expected), rtol=0.08, atol=0.06)
        for page, row in [(5, 6), (2, 7)]:
            torch.testing.assert_close(ssm[page].cpu().float(), states[row], rtol=0.04, atol=0.015)
        self.assertTrue((out[-1].cpu() == 0).all())
        self.assertTrue((ssm[[0, 1, 3, 4, 6, 7]].cpu() == 13).all())
        self.assertTrue((conv[[0, 1, 2, 3, 4, 6, 7]].cpu() == 11).all())
        for bank, fill in [(conv_store, 11), (ssm_store, 13)]:
            self.assertTrue((bank[:, :32].cpu() == fill).all())
            self.assertTrue((bank[:, -32:].cpu() == fill).all())


if __name__ == "__main__":
    unittest.main()
