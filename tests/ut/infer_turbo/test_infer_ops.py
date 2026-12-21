# SPDX-License-Identifier: Apache-2.0
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from infer_turbo.infer_ops import DOMAINS, enabled_domains
from infer_turbo.infer_ops.attention import gemma_delta, pattern, valid_rope
from infer_turbo.infer_ops.comm import _AG_PEER_BYTES, _AR_PEER_BYTES, local_attention, p2p_config, shmem_bytes
from infer_turbo.infer_ops.dspark import markov_ready
from infer_turbo.infer_ops.extra import install_split, top8
from infer_turbo.infer_ops.gdn import (
    full_pages,
    mark_spec_prefix,
    partitions,
    supported,
    valid_bank,
    with_stock_layout,
)
from infer_turbo.infer_ops.quant import dispatch_quant, pack_kn, projection, use_packed
from infer_turbo.infer_ops.runtime import hook
from infer_turbo.qwen_ops import register_worker_ops


class TestInferOps(unittest.TestCase):
    def test_gemma_delta_preserves_ascend_rounding(self):
        w = torch.tensor([-1.1484, -0.9961, -0.26, 0.013, 0.024, 1.9375, 2.0469], dtype=torch.bfloat16)
        effective = (1.0 + w).float()
        self.assertFalse(torch.equal(effective, 1.0 + w.float()))
        self.assertTrue(torch.equal(effective, 1.0 + gemma_delta(w).float()))

    def test_pack_kn_matches_vendor_layout_and_refresh(self):
        w = torch.randint(-127, 128, (256, 512), dtype=torch.int8)
        kn = w.T.contiguous()
        expected = w.view(2, 128, 16, 32).transpose(1, 2).contiguous()
        self.assertTrue(torch.equal(pack_kn(kn), expected))
        kn[0, 0] += 1
        self.assertFalse(torch.equal(pack_kn(kn), expected))

    def test_quant_capture_uses_real_rows_and_preserves_fallback(self):
        npu = NS(get_npu_format=Mock(return_value=29), npu_format_cast=Mock(side_effect=lambda x, _: x),
                 npu_quant_matmul=Mock(return_value="stock"))
        weight = torch.zeros(256, 128, dtype=torch.int8)
        op = Mock(return_value="packed")
        with patch.dict(sys.modules, {"torch_npu": npu}):
            def run(rows):
                return dispatch_quant(torch.empty(rows, 256, dtype=torch.int8), weight, None, None, op)

            self.assertEqual(run(24), "stock")
            npu.npu_format_cast.assert_not_called()
            self.assertEqual(run(20480), "packed")
            npu.npu_format_cast.side_effect = torch.OutOfMemoryError()
            self.assertEqual(run(20480), "stock")
            npu.npu_format_cast.side_effect = lambda x, _: x
            op.side_effect = RuntimeError("kernel failed")
            with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                run(20480)
            self.assertEqual(npu.npu_quant_matmul.call_count, 2)

    def test_spec_prefix_only_on_cpu_and_in_order(self):
        meta = NS(num_spec_decodes=2, num_prefills=1, num_decodes=0, num_spec_decode_tokens=9)
        mark_spec_prefix(meta, torch.tensor([True, True, False]))
        self.assertEqual(meta._mega_gdn_spec_prefix, 9)
        for mask in (None, torch.tensor([True]), torch.tensor([True, False, True]), torch.empty(3, device="meta")):
            mark_spec_prefix(meta, mask)
            self.assertIsNone(meta._mega_gdn_spec_prefix)

    def test_device_ring_and_shmem_alignment(self):
        # Check the device ABI independently of the host tiler's smaller input limit.
        self.assertEqual(_AG_PEER_BYTES, 33562624)
        for size in (2, 4):
            heap = shmem_bytes(size, True)
            self.assertEqual(heap % (2 << 20), 0)
            self.assertGreater(heap, (size - 1) * (_AG_PEER_BYTES + _AR_PEER_BYTES))
            self.assertEqual(shmem_bytes(size, False), 32 << 20)

    def test_quant_route_by_rows(self):
        for rows in (0, 1, 4, 24, 48, 128, 1023, 2**31):
            self.assertFalse(use_packed(rows, 8704, 5120))
        for rows in (1024, 20480, 32768):
            self.assertTrue(use_packed(rows, 8704, 5120))
        self.assertFalse(use_packed(1024, 5120, 1536))
        self.assertTrue(use_packed(4096, 5120, 1536))

    def test_flags_are_independent_and_literal(self):
        self.assertEqual(len(DOMAINS), 7)
        for name in DOMAINS:
            for value in ("", "true", "0", "1", "2"):
                with patch.dict(os.environ, {"INFER_TURBO_ENABLE_INFER_OPS_" + name: value}, clear=True):
                    self.assertEqual(enabled_domains(), {name} if value == "1" else set())

    def test_worker_only_once_after_ascend(self):
        events = []
        utils = NS(adapt_patch=lambda flag: events.append(flag))
        mods = {"vllm_ascend": NS(utils=utils)}
        with (
            patch.dict(sys.modules, mods),
            patch.dict(os.environ, {"INFER_TURBO_ENABLE_INFER_OPS_MOE": "1"}, clear=True),
            patch("infer_turbo.infer_ops.runtime.install") as fn,
        ):
            sys.modules.pop("vllm_ascend.patch.worker", None)
            register_worker_ops()
            utils.adapt_patch(True)
            fn.assert_not_called()
            utils.adapt_patch()
            utils.adapt_patch()
            self.assertEqual(events, [True, False, False])
            self.assertEqual(fn.call_args.args[0], {"MOE"})
            fn.assert_called_once()

    def test_missing_provider_keeps_original(self):
        from infer_turbo.infer_ops.runtime import install

        qwen = NS(_GDN_PATCH_TARGET=NS(forward=object()))
        before = qwen._GDN_PATCH_TARGET.forward
        mods = {
            "infer_ops": None,
            "vllm_ascend.device.device_config": NS(get_ascend_device_type=lambda: 2),
            "vllm_ascend.device.hardware": NS(AscendDeviceType=NS(A2=2)),
        }
        with patch.dict(sys.modules, mods):
            install(DOMAINS, qwen)
        self.assertIs(before, qwen._GDN_PATCH_TARGET.forward)

    def test_no_retry_after_launch(self):
        target = NS(call=Mock())

        @hook(target, "call")
        def wrapper(original, x):
            if x == 1:
                raise RuntimeError("after state mutation")
            return original(x)

        original = target.call.__wrapped__
        with self.assertRaisesRegex(RuntimeError, "mutation"):
            target.call(1)
        original.assert_not_called()
        target.call(0)
        original.assert_called_once_with(0)

    def test_projection_pairs(self):
        for n, k in [(34816, 5120), (8704, 5120), (4096, 5120), (3584, 5120), (5120, 4352), (5120, 1536)]:
            self.assertTrue(projection(n, k))
            self.assertFalse(projection(n + 1, k))
            self.assertFalse(projection(n, k - 1))
        self.assertFalse(projection(5120, 5120))

    def test_local_attention_does_not_mutate_parent(self):
        parent = torch.nn.Module()
        parent.o_proj = torch.nn.Linear(16, 16, bias=False)
        parent.o_proj.reduce_results = True
        partial = local_attention(parent)
        self.assertTrue(parent.o_proj.reduce_results)
        self.assertFalse(partial.o_proj.reduce_results)
        self.assertIs(parent.o_proj.weight, partial.o_proj.weight)

    def test_parallel_guards(self):
        pc = NS(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
        cfg = NS(parallel_config=pc, kv_transfer_config=None, lora_config=None, additional_config={})
        self.assertTrue(p2p_config(cfg))
        cfg.additional_config["quantized_all_reduce_config"] = None
        self.assertTrue(p2p_config(cfg))
        cfg.additional_config["quantized_all_reduce_config"] = {"enable": True}
        self.assertFalse(p2p_config(cfg))
        cfg.additional_config.clear()
        pc.nnodes_within_dp = 2
        self.assertFalse(p2p_config(cfg))
        pc.nnodes_within_dp = 1
        pc.pipeline_parallel_size = 2
        self.assertFalse(p2p_config(cfg))

    def test_split_and_original_identity(self):
        class Layer:
            num_v_heads, tp_size, disable_tp_for_ba_proj = 64, 4, False

            def _split_ba_for_tp(self, ba):
                return ba

        vendor = Mock()
        install_split(NS(has=lambda name: name == "XllmSplitBa"), vendor, Layer)
        x = torch.zeros(3, 32, dtype=torch.bfloat16)
        layer = Layer()
        self.assertIs(layer._split_ba_for_tp(x), x)
        with patch("infer_turbo.infer_ops.extra.bf16", return_value=True):
            layer.disable_tp_for_ba_proj = True
            self.assertIs(layer._split_ba_for_tp(x), x)
            vendor.run.assert_not_called()
            layer.disable_tp_for_ba_proj = False
            self.assertEqual(layer._split_ba_for_tp(x)[0].shape, (3, 16))
            vendor.run.assert_called_once()

    def test_rope_sections(self):
        x = torch.ones((4, 128), dtype=torch.bfloat16)
        norm = NS(weight=x.new_ones(256), variance_epsilon=1e-6)
        rope = NS(
            is_neox_style=True,
            rotary_dim=64,
            cos_sin_cache=x.new_empty((32, 64)),
            mrope_interleaved=True,
            mrope_section=(11, 11, 10),
        )
        layer = NS(
            head_dim=256, num_heads=6, num_kv_heads=1, q_norm=norm, k_norm=norm, attn_output_gate=True, rotary_emb=rope
        )
        with patch("infer_turbo.infer_ops.attention.bf16", return_value=True):
            pos = torch.ones((3, 4), dtype=torch.int64)
            self.assertTrue(valid_rope(layer, x, pos))
            self.assertFalse(valid_rope(layer, x, pos.int()))
            rope.mrope_section = (10, 10, 12)
            self.assertFalse(valid_rope(layer, x, pos))
            self.assertTrue(valid_rope(layer, x, pos, general=True))
            layer.num_heads = 17
            self.assertFalse(valid_rope(layer, x, pos[0]))
        self.assertEqual(pattern((11, 11, 10), True)[:4], [0, 130, 260, 6])
        self.assertEqual(pattern((10, 10, 12), False)[10], 148)

    def test_ssm_slot_stride(self):
        bank = torch.empty(3, 4, 384, dtype=torch.bfloat16)[:, :3]
        ssm = torch.empty(3, 2, 128, 128, dtype=torch.float16)[:, :1]
        self.assertTrue(valid_bank(bank, ssm, bank.device, 384, 1, 1))
        self.assertFalse(valid_bank(bank, ssm, bank.device, 384, 1, 2))
        self.assertFalse(valid_bank(bank, ssm.transpose(-1, -2), bank.device, 384, 1, 1))

    def test_stock_fallback_transposes_only_live_slots(self):
        ssm = torch.randn(5, 1, 128, 128)
        before = ssm.clone()
        layer = NS(kv_cache=(None, ssm))
        meta = NS(
            spec_state_indices_tensor=torch.tensor([[1, 2], [0, -1]]), non_spec_state_indices_tensor=torch.tensor([3])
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
        layer.num_spec = 17
        self.assertFalse(supported(layer, cfg))
        layer.num_spec = 0
        cfg.kv_transfer_config = object()
        self.assertFalse(supported(layer, cfg))

    def test_full_decode_bounds_and_preflight(self):
        pages = torch.ones((64, 17), dtype=torch.int32)
        c = NS(query_start_loc=pages.new_empty(65), cache_indices=pages, num_accepted_tokens=pages.new_empty(64))
        m = NS(num_prefills=0, num_decodes=0, num_spec_decodes=64, spec_decode_metadata=NS(spec_causal_conv1d=c))
        self.assertTrue(partitions(m, pages.device))
        self.assertIs(full_pages(m, 1024)[0], pages)
        self.assertIsNone(full_pages(m, 1025))
        c.cache_indices = pages.new_empty((64, 18))
        self.assertFalse(partitions(m, pages.device))
        c.cache_indices = pages.long()
        self.assertFalse(partitions(m, pages.device))
        m.num_prefills = 1
        self.assertIsNone(full_pages(m, 8))
        self.assertFalse(partitions(m, pages.device))

    def test_markov_sampling_and_batch_guards(self):
        w = NS(weight=torch.empty(128, 64, dtype=torch.bfloat16))
        model = NS(
            model=NS(markov_head=NS(markov_w1=w, markov_w2=w)),
            logits_processor=NS(soft_cap=None, scale=1.0, org_vocab_size=128),
        )
        draft = NS(
            method="dspark",
            parallel_drafting=True,
            num_speculative_tokens=5,
            _enable_probabilistic_draft_probs=False,
            _share_mtp_indices=False,
            dynamic_spec=None,
            _dspark_seed_buffer=torch.arange(32),
        )
        with patch("infer_turbo.infer_ops.dspark.bf16", return_value=True):
            self.assertTrue(markov_ready(draft, model, torch.arange(160)))
            for count in (0, 7, 165):
                self.assertFalse(markov_ready(draft, model, torch.arange(count)))
            draft._enable_probabilistic_draft_probs = True
            self.assertFalse(markov_ready(draft, model, torch.arange(5)))

    def test_top8_constraints(self):
        r = NS(
            top_k=8,
            num_logical_experts=256,
            renormalize=True,
            scoring_func="softmax",
            routed_scaling_factor=1,
            use_grouped_topk=False,
            topk_group=None,
            num_expert_group=None,
            custom_routing_function=None,
            e_score_correction_bias=None,
            bias_vl=None,
            tid2eid=None,
        )
        self.assertTrue(top8(r))
        for key, value in (
            ("scoring_func", "sigmoid"),
            ("top_k", 4),
            ("renormalize", False),
            ("e_score_correction_bias", object()),
            ("use_grouped_topk", True),
        ):
            self.assertFalse(top8(NS(**{**vars(r), key: value})))
