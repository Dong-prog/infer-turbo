# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import torch

from infer_turbo.ops.mega_gdn import (
    _forward, _mega_gdn, _prepare_device, _reserve_workspace, _warmup_builder,
    install_mega_gdn, run_paged_gdn,
)


class TestMegaGDN(unittest.TestCase):
    def setUp(self):
        self.inputs = tuple(torch.arange(140).reshape(140, 1, 1) + 200 * i for i in range(4))
        self.out = torch.zeros_like(self.inputs[0])
        conv = torch.empty_strided((8, 5, 4), (32, 4, 1))
        ssm = torch.empty_strided((8, 1, 4, 4), (32, 16, 4, 1))
        self.state = (None, conv, None, None, ssm, None)
        self.ops = Mock()
        self.config = NS(
            scheduler_config=NS(max_num_batched_tokens=8192),
            compilation_config=NS(static_forward_context={}),
            parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1),
            kv_transfer_config=None,
        )
        self.addCleanup(_reserve_workspace.cache_clear)

    def test_mixed_decode_prefill_chunks_and_initial_pages(self):
        meta = NS(spec_decode_metadata=None, num_decodes=1, num_decode_tokens=1, num_prefills=2,
                  non_spec_decode_metadata=NS(causal_conv1d=NS(query_start_loc=torch.tensor([0, 1, 130, 131]),
                                                              cache_indices=torch.tensor([[5, 3], [4, 2], [1, 7]]))),
                  prefill_state_indices=torch.tensor([4, 1]), prefill_has_initial_state=torch.tensor([False, True]),
                  prefill_query_start_loc=torch.tensor([0, 129, 130]),
                  non_spec_prefill_metadata=NS(chunk=NS(cu_seqlens_host=(0, 129, 130))))
        run_paged_gdn(self.ops, meta, self.inputs, self.state, self.out)
        args, kw = self.ops.mega_gdn_paged_decode.call_args
        self.assertEqual(args[9].tolist(), [[5]])
        self.assertEqual(args[10].tolist(), [0, 1])
        self.assertIsNone(args[11])
        self.assertEqual(kw["out"].shape[0], 1)
        args, kw = self.ops.mega_gdn_paged_prefill.call_args
        self.assertIs(args[5], self.state[1])
        self.assertIs(args[10], self.state[4])
        self.assertEqual(args[8].tolist(), [-1, 1])
        self.assertEqual(args[9].tolist(), [4, 1])
        self.assertEqual(args[13], 3)
        self.assertTrue(kw["global_null"])
        self.assertEqual(kw["out"].storage_offset(), 1)
        self.assertEqual(args[0].flatten().tolist(), list(range(1, 131)))

    def test_spec_and_prefill_restore_token_order(self):
        spec = NS(cache_indices=torch.tensor([[7, 3]]), query_start_loc=torch.tensor([0, 2]),
                  num_accepted_tokens=torch.tensor([2]))
        meta = NS(spec_decode_metadata=NS(spec_causal_conv1d=spec), num_decodes=0, num_decode_tokens=0,
                  num_prefills=1, spec_token_indx=torch.tensor([1, 2]), non_spec_token_indx=torch.tensor([0, 3]),
                  prefill_state_indices=torch.tensor([6]), prefill_has_initial_state=torch.tensor([False]),
                  prefill_query_start_loc=torch.tensor([0, 2]),
                  non_spec_prefill_metadata=NS(chunk=NS(cu_seqlens_host=(0, 2))))

        def decode(*args, out, **kwargs):
            self.assertEqual(args[9].tolist(), [[7, 3]])
            self.assertEqual(args[11].tolist(), [2])
            out.copy_(args[0] + 10)

        self.ops.mega_gdn_paged_decode.side_effect = decode
        self.ops.mega_gdn_paged_prefill.side_effect = lambda *args, out, **kw: out.copy_(args[0] + 20)
        run_paged_gdn(self.ops, meta, self.inputs, self.state, self.out)
        self.assertEqual(self.out[:5].flatten().tolist(), [20, 11, 12, 23, 0])

    def test_leading_spec_decode_writes_directly_to_output(self):
        spec = NS(cache_indices=torch.tensor([[7, 3]]), query_start_loc=torch.tensor([0, 2]),
                  num_accepted_tokens=torch.tensor([2]))
        meta = NS(spec_decode_metadata=NS(spec_causal_conv1d=spec), num_decodes=0, num_decode_tokens=0,
                  num_prefills=1, _mega_gdn_spec_prefix=2, prefill_state_indices=torch.tensor([6]),
                  prefill_has_initial_state=torch.tensor([False]), prefill_query_start_loc=torch.tensor([0, 2]),
                  non_spec_prefill_metadata=NS(chunk=NS(cu_seqlens_host=(0, 2))))
        self.ops.mega_gdn_paged_decode.side_effect = lambda *args, out, **kw: out.copy_(args[0] + 10)
        self.ops.mega_gdn_paged_prefill.side_effect = lambda *args, out, **kw: out.copy_(args[0] + 20)
        run_paged_gdn(self.ops, meta, self.inputs, self.state, self.out)
        self.assertEqual(self.out[:5].flatten().tolist(), [10, 11, 22, 23, 0])
        self.assertEqual(self.ops.mega_gdn_paged_prefill.call_args.kwargs["out"].data_ptr(), self.out[2].data_ptr())

        buffers = tuple(torch.empty_like(self.out) for _ in range(5))
        self.out.zero_()
        run_paged_gdn(self.ops, meta, self.inputs, self.state, self.out, buffers)
        self.assertEqual(self.out[:5].flatten().tolist(), [10, 11, 22, 23, 0])
        for method in (self.ops.mega_gdn_paged_decode, self.ops.mega_gdn_paged_prefill):
            self.assertEqual(method.call_args.args[0].data_ptr(), buffers[0].data_ptr())
            self.assertEqual(method.call_args.kwargs["out"].data_ptr(), buffers[-1].data_ptr())

    def test_warmup_requires_only_public_prepare_device(self):
        device = torch.device("privateuseone:0")
        ops = NS(prepare_device=Mock())
        with patch.dict(sys.modules, {"xllm_ops": ops}):
            _prepare_device(device, 2560, 12, 32768)
            _prepare_device(device, 2560, 12, 8192)
        ops.prepare_device.assert_called_once_with(device, conv_dim=2560, nv=12)

    def test_long_prefill_preserves_whole_sequences_and_page_order(self):
        starts = (0, 129, 8192, 28672, 28673, 28801)
        meta = NS(num_prefills=5, num_decodes=0, num_decode_tokens=0, spec_decode_metadata=None,
                  prefill_state_indices=torch.tensor([7, 1, 6, 3, 2]),
                  prefill_has_initial_state=torch.tensor([False, True, True, False, True]),
                  prefill_query_start_loc=torch.tensor(starts),
                  non_spec_prefill_metadata=NS(chunk=NS(cu_seqlens_host=starts)))
        data = torch.arange(starts[-1]).view(-1, 1, 1)
        buffers = tuple(torch.empty_like(data) for _ in range(5))
        self.ops.mega_gdn_paged_prefill.side_effect = lambda *args, out, **kw: out.copy_(args[0] + 1)
        out = torch.zeros_like(data)
        run_paged_gdn(self.ops, meta, (data,) * 4, self.state, out, buffers)
        calls = self.ops.mega_gdn_paged_prefill.call_args_list
        self.assertEqual([c.args[11].tolist() for c in calls], [[0, 129, 8192], [0, 20480], [0, 1, 129]])
        self.assertEqual([c.args[8].tolist() for c in calls], [[-1, 1], [6], [-1, 2]])
        self.assertEqual([c.args[9].tolist() for c in calls], [[7, 1], [6], [3, 2]])
        self.assertEqual([c.args[13] for c in calls], [65, 160, 2])
        torch.testing.assert_close(out, data + 1)

    def test_large_spec_batch_keeps_absolute_offsets_and_inactive_suffix(self):
        pages = torch.arange(65 * 2).reshape(65, 2).flip(1)
        starts = torch.arange(66) * 2
        starts[-1] = starts[-2]
        spec = NS(cache_indices=pages, query_start_loc=starts, num_accepted_tokens=torch.ones(65))
        meta = NS(spec_decode_metadata=NS(spec_causal_conv1d=spec), num_prefills=0, num_decodes=0)
        run_paged_gdn(self.ops, meta, self.inputs, self.state, self.out)
        first, last = self.ops.mega_gdn_paged_decode.call_args_list
        self.assertEqual(first.args[9].shape, (64, 2))
        self.assertEqual(last.args[9].tolist(), [[129, 128]])
        self.assertEqual(last.args[10].tolist(), [128, 128])
        self.assertIs(last.kwargs["out"], self.out)

    def test_forward_projections_and_fused_norm(self):
        hidden = torch.randn(3, 4)
        packed = torch.randn(3, 8)
        ba = torch.randn(3, 2)
        for separate in (False, True):
            layer = NS(in_proj_ba=lambda h: (ba, None), _split_ba_for_tp=lambda t: t.chunk(2, -1),
                       head_v_dim=2, key_dim=2, value_dim=2, tp_size=1, gqa_interleaved_layout=False,
                       prefix="layer", out_proj=lambda h: (h, None))
            if separate:
                layer.in_proj_qkv = lambda h: (packed[:, :6], None)
                layer.in_proj_z = lambda h: (packed[:, 6:], None)
            else:
                layer.in_proj_qkvz = lambda h: (packed, None)

            def fused(qkv, z, b, a, out, name):
                torch.testing.assert_close(qkv, packed[:, :6])
                torch.testing.assert_close(b, ba[:, :1])
                torch.testing.assert_close(a, ba[:, 1:])
                out.copy_(z)

            dest = torch.zeros(4, 2)
            with patch.object(torch.ops.vllm, "infer_turbo_mega_gdn", fused, create=True):
                result = _forward(layer, hidden, dest)
            torch.testing.assert_close(result, packed[:, 6:])
            torch.testing.assert_close(dest[:3], result)
            self.assertEqual(dest[-1].tolist(), [0, 0])

    def test_profile_and_incompatible_cache_layout(self):
        ctx = NS(attn_metadata=None, no_compile_layers={"layer": NS(_mega_gdn_prefill_rows=8192)})
        mods = {"xllm_ops": self.ops, "vllm.forward_context": NS(get_forward_context=lambda: ctx),
                "vllm.logger": NS(logger=Mock()),
                "vllm_ascend.ops.gdn": NS(_get_packed_conv_weights=lambda layer: None)}
        with patch.dict(sys.modules, mods):
            _mega_gdn(*self.inputs, self.out, "layer")
            ctx.attn_metadata = {"layer": object()}
            ctx.no_compile_layers = {"layer": NS(kv_cache=(self.state[1].transpose(1, 2), self.state[4]))}
            with self.assertRaisesRegex(ValueError, "dense inner"):
                _mega_gdn(*self.inputs, self.out, "layer")
        self.ops.prepare_device.assert_not_called()
        self.ops.mega_gdn_paged_prefill.assert_not_called()
        self.ops.mega_gdn_paged_decode.assert_not_called()

    def test_runtime_passes_original_recurrent_cache_to_decode(self):
        qkv = torch.zeros(1, 8, dtype=torch.bfloat16)
        z = qkv.view(1, 2, 4)
        gate = qkv[:, :2]
        conv = qkv.new_zeros(3, 3, 8)
        layer = NS(A_log=gate[0], dt_bias=gate[0], norm=NS(weight=qkv[0, :4]))
        conv_meta = NS(query_start_loc=torch.tensor([0, 1]), cache_indices=torch.tensor([2]))
        meta = NS(num_prefills=0, num_decodes=1, num_decode_tokens=1, spec_decode_metadata=None,
                  non_spec_decode_metadata=NS(causal_conv1d=conv_meta))
        ctx = NS(no_compile_layers={"layer": layer}, attn_metadata={"layer": meta})
        mods = {"xllm_ops": self.ops, "vllm.forward_context": NS(get_forward_context=lambda: ctx),
                "vllm.logger": NS(logger=Mock()),
                "vllm_ascend.ops.gdn": NS(_get_packed_conv_weights=lambda _: qkv)}
        with patch.dict(sys.modules, mods):
            for dtype in (torch.bfloat16, torch.float32):
                ssm = torch.empty_strided((3, 2, 4, 4), (64, 16, 4, 1), dtype=dtype)
                layer.kv_cache = conv, ssm
                _mega_gdn(qkv, z, gate, gate, torch.empty_like(z), "layer")
                self.assertIs(self.ops.mega_gdn_paged_decode.call_args.args[8], ssm)

    def test_builder_forwards_batch_shared_cache(self):
        class Builder:
            def __init__(self, *args):
                pass

            def build(self, prefix, common, accepted, draft, fast, actual, *, batch_shared_cache):
                return NS(spec_decode_metadata=None, args=(prefix, common, accepted, draft, fast, actual),
                          cache=batch_shared_cache)

        builder = _warmup_builder(Builder)(None, [], self.config, torch.device("cpu"))
        cache = {}
        args = (2, object(), object(), object(), True, 3)
        meta = builder.build(*args, batch_shared_cache=cache)
        self.assertIs(meta.cache, cache)
        self.assertEqual(meta.args, args)
        self.assertIsNone(builder.build(0, None).cache)

    def test_builder_preserves_legacy_build_signature(self):
        class Builder:
            def __init__(self, *args):
                self.spec_sequence_masks_cpu = torch.tensor([True, False])

            def build(self, prefix, common, accepted, draft, fast, actual):
                return NS(spec_decode_metadata=object(), num_prefills=1, num_spec_decodes=1,
                          num_spec_decode_tokens=2)

        builder = _warmup_builder(Builder)(None, [], self.config, torch.device("cpu"))
        self.assertEqual(builder.build(0, None)._mega_gdn_spec_prefix, 2)
        self.assertEqual(builder.build(0, None, batch_shared_cache={})._mega_gdn_spec_prefix, 2)

    def test_builder_and_profile_share_device_preparation(self):
        class Builder:
            def __init__(self, spec, names, config, device):
                self.spec = spec

            def build(self, *args, **kwargs):
                return NS(spec_decode_metadata=None, cache=kwargs["batch_shared_cache"])

        device = torch.device("privateuseone:0")
        spec = NS(shapes=((10, 10240), (48, 128, 128)))
        layer = NS(_mega_gdn_prefill_rows=8192, key_dim=4096, value_dim=12288,
                   tp_size=2, num_v_heads=96)
        self.config.compilation_config.static_forward_context["layer"] = layer
        mods = {"xllm_ops": self.ops, "vllm.forward_context": NS(get_forward_context=lambda: ctx),
                "vllm.logger": NS(logger=Mock()), "vllm_ascend.ops.gdn": NS(_get_packed_conv_weights=Mock())}
        ctx = NS(attn_metadata=None, no_compile_layers={"layer": layer})
        builder = _warmup_builder(Builder)
        self.assertIs(builder, _warmup_builder(Builder))
        with patch.dict(sys.modules, mods):
            _mega_gdn(NS(device=device, shape=(2, 10240)), NS(shape=(2, 48, 128)), None, None, None, "layer")
            instance = builder(spec, ["layer"], self.config, device)
            self.assertIs(instance.spec, spec)
            cache = {}
            self.assertIs(instance.build(0, None, batch_shared_cache=cache).cache, cache)
            builder(NS(), ["layer"], self.config, device)
            self.ops.prepare_device.assert_called_once_with(device, conv_dim=10240, nv=48)
            builder(NS(), [], self.config, device)
            self.ops.prepare_device.assert_called_with(device)

    def test_warmup_retries_and_separates_devices_and_shapes(self):
        device = torch.device("privateuseone:0")
        other = torch.device("privateuseone:1")
        with patch.dict(sys.modules, {"xllm_ops": self.ops}):
            self.ops.prepare_device.side_effect = [RuntimeError("OOM"), None, None, None]
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                _prepare_device(device, 2560, 12, 1024)
            for dev, heads in [(device, 12), (device, 12), (device, 8), (other, 8)]:
                _prepare_device(dev, 2560, heads, 1024)
            for dev in [torch.device("cpu"), torch.device("meta")]:
                _prepare_device(dev, 2560, 8, 1024)
        self.assertEqual(self.ops.prepare_device.call_args_list, [
            call(device, conv_dim=2560, nv=12), call(device, conv_dim=2560, nv=12),
            call(device, conv_dim=2560, nv=8), call(other, conv_dim=2560, nv=8)])

    def test_packing_buffers_still_follow_scheduler_capacity(self):
        device = Mock(type="npu", index=0)
        stream = object()
        npu = NS(current_stream=Mock(return_value=stream))
        with (
            patch.dict(sys.modules, {"xllm_ops": self.ops}),
            patch.object(torch, "npu", npu, create=True),
            patch("infer_turbo.ops.mega_gdn._prefill_buffers") as buffers,
        ):
            _prepare_device(device, 2560, 12, 32768)
            _prepare_device(device, 2560, 12, 8192)
        self.ops.prepare_device.assert_called_once_with(device, conv_dim=2560, nv=12)
        self.assertEqual(buffers.call_args_list, [
            call(device, stream, 32768, 2560, 12), call(device, stream, 8192, 2560, 12)])

    def test_worker_installs_once_and_validates_layer(self):
        class Layer:
            def __init__(self, config, vllm_config, prefix=""):
                self.__dict__.update(vars(config))

            def forward(self, hidden_states):
                raise AssertionError("expected the MegaGDN forward")

            def get_state_dtype(self):
                return torch.bfloat16, self.ssm_dtype

        register = Mock()

        class Builder:
            build = Mock()

        class Backend:
            get_builder_cls = staticmethod(lambda: Builder)

        mods = {"xllm_ops": self.ops,
                "vllm.compilation.breakable_cudagraph": NS(eager_break_during_capture=lambda f: f),
                "vllm.utils.torch_utils": NS(direct_register_custom_op=register),
                "vllm_ascend.device.device_config": NS(get_ascend_device_type=lambda: "A2"),
                "vllm_ascend.device.hardware": NS(AscendDeviceType=NS(A2="A2", A3="A3")),
                "vllm_ascend.ops.gdn_attn_builder": NS(AscendGDNFusedAttentionBackend=Backend)}
        layer_config = NS(num_k_heads=8, num_v_heads=24, tp_size=2, head_k_dim=128, head_v_dim=128,
                          conv_kernel_size=4, conv1d=NS(bias=None), activation="silu", num_spec=7,
                          norm=NS(activation="silu", norm_before_gate=True, eps=1e-6))
        config = self.config
        with patch.dict(sys.modules, mods):
            install_mega_gdn(NS(_GDN_PATCH_TARGET=Layer))
            install_mega_gdn(NS(_GDN_PATCH_TARGET=Layer))
            register.assert_called_once_with(op_name="infer_turbo_mega_gdn", op_func=_mega_gdn, mutates_args=["out"])
            self.ops.initialize.assert_called_once_with()
            self.assertIs(Backend.get_builder_cls(), _warmup_builder(Builder))
            for dtype in (torch.bfloat16, torch.float32):
                layer_config.ssm_dtype = dtype
                layer = Layer(layer_config, config)
                self.assertIs(layer.forward.__func__, _forward)
                self.assertEqual(layer._mega_gdn_prefill_rows, 8192)
            layer_config.ssm_dtype = torch.float16
            with self.assertRaisesRegex(ValueError, "SSM cache"):
                Layer(layer_config, config)
            config.kv_transfer_config = object()
            with self.assertRaisesRegex(ValueError, "KV transfer"):
                Layer(layer_config, config)
