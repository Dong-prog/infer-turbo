# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the infer_ops GDN dispatch and cache layout."""

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from infer_turbo.infer_ops.gdn import (
    full_pages,
    full_weights,
    mark_spec_prefix,
    partitions,
    supported,
    valid_bank,
    with_stock_layout,
)
from infer_turbo.infer_ops.standalone import dense_decode


class TestInferOpsGDN(unittest.TestCase):
    def test_spec_prefix_only_on_cpu_and_in_order(self):
        meta = NS(num_spec_decodes=2, num_prefills=1, num_decodes=0, num_spec_decode_tokens=9)
        mark_spec_prefix(meta, torch.tensor([True, True, False]))
        self.assertEqual(meta._mega_gdn_spec_prefix, 9)
        for mask in (None, torch.tensor([True]), torch.tensor([True, False, True]), torch.empty(3, device="meta")):
            mark_spec_prefix(meta, mask)
            self.assertIsNone(meta._mega_gdn_spec_prefix)

    def test_ssm_slot_stride(self):
        bank = torch.empty(3, 4, 384, dtype=torch.bfloat16)[:, :3]
        ssm = torch.empty(3, 2, 128, 128, dtype=torch.float16)[:, :1]
        self.assertTrue(valid_bank(bank, ssm, bank.device, 384, 1, 1))
        self.assertFalse(valid_bank(bank, ssm, bank.device, 384, 1, 2))
        self.assertFalse(valid_bank(bank, ssm.transpose(-1, -2), bank.device, 384, 1, 1))

        for stride in (128 * 128 - 16, 128 * 128 + 1):
            # Overlapping slots or a misaligned outer stride cannot be bound to the kernel.
            bad = torch.empty_strided(ssm.shape, (stride, 16384, 128, 1), dtype=ssm.dtype)
            self.assertFalse(valid_bank(bank, bad, bank.device, 384, 1, 1))

    def test_stock_fallback_transposes_only_live_slots(self):
        ssm = torch.randn(5, 1, 128, 128)
        before = ssm.clone()
        layer = NS(kv_cache=(None, ssm))
        meta = NS(
            spec_state_indices_tensor=torch.tensor([[1, 2], [0, -1]]),
            non_spec_state_indices_tensor=torch.tensor([2]),
            prefill_state_indices=torch.tensor([3]),
        )

        def stock(layer, arg):
            torch.testing.assert_close(ssm[1:4], before[1:4].transpose(-1, -2))
            torch.testing.assert_close(ssm[4], before[4])
            ssm[2, 0, 1, 3] = arg
            return arg

        self.assertEqual(with_stock_layout(layer, meta, stock, 17), 17)
        before[2, 0, 3, 1] = 17
        torch.testing.assert_close(ssm, before)
        with self.assertRaises(RuntimeError):
            with_stock_layout(layer, meta, Mock(side_effect=RuntimeError()))
        torch.testing.assert_close(ssm, before)

    def test_gdn_layer_guard(self):
        cfg = NS(
            parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1), kv_transfer_config=None
        )
        layer = NS(
            tp_size=4,
            num_k_heads=16,
            num_v_heads=48,
            num_spec=16,
            conv_kernel_size=4,
            head_k_dim=128,
            head_v_dim=128,
            activation="silu",
            conv1d=NS(bias=None),
            norm=NS(activation="silu", norm_before_gate=True, eps=1e-6),
            get_state_dtype=lambda: (torch.bfloat16, torch.bfloat16),
        )
        self.assertTrue(supported(layer, cfg))
        for attr, bad in (
            ("num_spec", 17), ("num_spec", -1), ("num_k_heads", 12),
            ("num_v_heads", 49), ("num_v_heads", 80), ("head_v_dim", 64),
            ("get_state_dtype", lambda: (torch.float16, torch.bfloat16)),
        ):
            with self.subTest(field=attr, value=bad), patch.object(layer, attr, bad):
                self.assertFalse(supported(layer, cfg))
        for attr in ("kv_transfer_config", "lora_config", "weight_transfer_config"):
            with self.subTest(field=attr), patch.object(cfg, attr, object(), create=True):
                self.assertFalse(supported(layer, cfg))

    def test_full_decode_bounds_and_preflight(self):
        pages = torch.ones((64, 17), dtype=torch.int32)
        c = NS(query_start_loc=pages.new_empty(65), cache_indices=pages, num_accepted_tokens=pages.new_empty(64))
        m = NS(num_prefills=0, num_decodes=0, num_spec_decodes=64, spec_decode_metadata=NS(spec_causal_conv1d=c))
        self.assertTrue(partitions(m, pages.device))
        self.assertIs(full_pages(m, 1024)[0], pages)
        self.assertIsNone(full_pages(m, 1025))
        with patch.object(c, "cache_indices", pages.new_empty((65, 17))):
            self.assertIsNone(full_pages(m, 65))
        c.cache_indices = pages.new_empty((64, 18))
        self.assertFalse(partitions(m, pages.device))
        c.cache_indices = pages.long()
        self.assertFalse(partitions(m, pages.device))
        m.num_prefills = 1
        self.assertIsNone(full_pages(m, 8))
        self.assertFalse(partitions(m, pages.device))

    def test_mixed_partitions_validate_each_route_before_dispatch(self):
        def i32(*values):
            return torch.tensor(values, dtype=torch.int32)

        spec = NS(cache_indices=i32([3, 8]), query_start_loc=i32(0, 2), num_accepted_tokens=i32(1))
        normal = NS(cache_indices=i32(9), query_start_loc=i32(0, 1))
        chunk = NS(cu_seqlens_host=(0, 3))
        meta = NS(
            num_spec_decodes=1, num_decodes=1, num_prefills=1,
            spec_decode_metadata=NS(spec_causal_conv1d=spec),
            non_spec_decode_metadata=NS(causal_conv1d=normal),
            non_spec_prefill_metadata=NS(chunk=chunk),
            spec_token_indx=i32(1, 2), non_spec_token_indx=i32(0, 3, 4, 5).long(),
            prefill_query_start_loc=i32(0, 3), prefill_state_indices=i32(7),
            prefill_has_initial_state=torch.tensor([False]),
        )
        device = spec.cache_indices.device
        self.assertTrue(partitions(meta, device))
        self.assertIsNone(full_pages(meta, 6))
        for owner, name, bad in (
            (meta, "num_spec_decodes", 0),
            (meta, "spec_token_indx", i32([1, 2])),
            (meta, "non_spec_token_indx", None),
            (spec, "query_start_loc", i32(0)),
            (spec, "num_accepted_tokens", i32(1, 0)),
            (normal, "cache_indices", i32()),
            (normal, "query_start_loc", i32(0, 1, 2)),
            (chunk, "cu_seqlens_host", (0, 1, 3)),
            (meta, "prefill_state_indices", i32(7).long()),
            (meta, "prefill_has_initial_state", i32(1)),
            (meta, "prefill_query_start_loc", i32(0, 3).to("meta")),
        ):
            with self.subTest(field=name), patch.object(owner, name, bad):
                self.assertFalse(partitions(meta, device))

    def test_normal_decode_uses_only_first_page_per_live_request(self):
        pages = torch.tensor([[5, 2], [1, 6], [-1, -1]], dtype=torch.int32)
        c = NS(cache_indices=pages, query_start_loc=torch.arange(3, dtype=torch.int32))
        meta = NS(num_spec_decodes=0, num_decodes=2, num_prefills=0, non_spec_decode_metadata=NS(causal_conv1d=c))
        self.assertTrue(partitions(meta, pages.device))
        ids, offsets, accepted = full_pages(meta, 2)
        torch.testing.assert_close(ids, pages[:2, :1])
        self.assertIs(offsets, c.query_start_loc)
        self.assertIsNone(accepted)

    def test_full_decode_projection_scales_and_tp_shard(self):
        class AscendW8A8DynamicLinearMethod:
            act_quant_type = torch.int8

        def projection(cols):
            return NS(
                quant_method=NS(quant_method=AscendW8A8DynamicLinearMethod()),
                weight=torch.empty(64, cols, dtype=torch.int8),
                weight_scale=torch.arange(cols, dtype=torch.float32),
            )

        x = torch.zeros(3, 64, dtype=torch.bfloat16)
        ba = torch.arange(8, dtype=torch.bfloat16).expand(64, -1).contiguous()
        layer = NS(
            gqa_interleaved_layout=False, tp_size=2, tp_rank=1, num_v_heads=4,
            disable_tp_for_ba_proj=True, in_proj_ba=NS(weight=ba, bias=None),
        )
        npu = NS(get_npu_format=lambda w: 29 if w.dtype == torch.int8 else 2)
        with patch.dict(sys.modules, {"torch_npu": npu}):
            for separate in (False, True):
                with self.subTest(separate=separate):
                    if separate:
                        layer.in_proj_qkv = qkv = projection(512)
                        layer.in_proj_z = z = projection(256)
                    else:
                        layer.in_proj_qkvz = qkv = z = projection(768)
                    qw, qs, zw, zs, bw = full_weights(layer, x, 512, 2)
                    self.assertIs(qw, qkv.weight)
                    self.assertIs(zw, z.weight)
                    torch.testing.assert_close(qs, qkv.weight_scale[:512])
                    torch.testing.assert_close(zs, z.weight_scale[-256:])
                    torch.testing.assert_close(bw, ba[:, [2, 3, 6, 7]].t())
                    self.assertTrue(bw.is_contiguous())
                    with patch.object(z, "weight_scale", z.weight_scale[:-1]):
                        self.assertIsNone(full_weights(layer, x, 512, 2))
                    with patch.object(npu, "get_npu_format", return_value=2):
                        self.assertIsNone(full_weights(layer, x, 512, 2))
            with patch.object(layer, "gqa_interleaved_layout", True):
                self.assertIsNone(full_weights(layer, x, 512, 2))

    def test_dense_decode_requires_live_rows_and_eager_execution(self):
        vendor = Mock()
        ids = torch.tensor([[3, 4], [2, 1]], dtype=torch.int32)
        c = NS(cache_indices=ids)
        meta = NS(
            num_prefills=0, num_spec_decodes=0, num_decodes=2, num_actual_tokens=2,
            non_spec_decode_metadata=NS(causal_conv1d=c),
        )
        qkv, z, b, a = (torch.empty(shape) for shape in ((2, 384), (2, 1, 128), (2, 1), (2, 1)))
        state = tuple(torch.empty(shape) for shape in ((4, 384), (5, 3, 384), (1,), (1,), (5, 1, 128, 128), (128,)))
        args = vendor, meta, (qkv, z, b, a), state, torch.empty_like(z)
        stream = NS(is_current_stream_capturing=Mock(return_value=False))
        with patch.object(torch, "npu", stream, create=True):
            with patch.object(meta, "num_actual_tokens", 1):
                self.assertFalse(dense_decode(*args))
            stream.is_current_stream_capturing.return_value = True
            self.assertFalse(dense_decode(*args))
            vendor.run.assert_not_called()
            stream.is_current_stream_capturing.return_value = False
            self.assertTrue(dense_decode(*args))
        vendor.run.assert_called_once()
        name, tensors, *_ = vendor.run.call_args.args
        self.assertEqual(name, "MegaGdnDecode")
        for pages in tensors[9:11]:
            torch.testing.assert_close(pages, ids[:, 0])
        self.assertIs(tensors[-1], args[-1])


if __name__ == "__main__":
    unittest.main()
