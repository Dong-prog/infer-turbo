# SPDX-License-Identifier: Apache-2.0
import os
import sys
import unittest
from itertools import product
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
from infer_turbo.patch.worker.patch_qwen3_5 import make_adn_forward
from infer_turbo.qwen_ops import register_worker_ops


FLAGS = (
    "INFER_TURBO_ENABLE_ADN_QBMM",
    "INFER_TURBO_ENABLE_ADN_MROPE",
    "INFER_TURBO_ENABLE_MEGA_GDN",
)


class TestQwenOps(unittest.TestCase):
    @patch.dict(os.environ)
    def test_worker_unmodified_by_default_and_non_enabling_values(self):
        original = Mock()
        utils = SimpleNamespace(adapt_patch=original)
        modules = {"vllm_ascend": SimpleNamespace(utils=utils), "adn_custom_ops": Mock()}
        with patch.dict(sys.modules, modules):
            for value in (None, "", "0", "true", "2"):
                with self.subTest(value=value):
                    for key in FLAGS:
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
                    register_worker_ops()
                    self.assertIs(utils.adapt_patch, original)

    @patch.dict(
        os.environ,
        INFER_TURBO_ENABLE_MEGA_GDN="1",
        INFER_TURBO_ENABLE_ADN_QBMM="0",
        INFER_TURBO_ENABLE_ADN_MROPE="1",
    )
    def test_mega_gdn_with_optional_adn_on_loaded_worker(self):
        worker = "vllm_ascend.patch.worker"
        for has_adn in (False, True):
            with self.subTest(has_adn=has_adn):
                original = Mock()
                qwen = SimpleNamespace(
                    AscendQwen3NextAttention=SimpleNamespace(forward=original),
                    Qwen3NextAttention=SimpleNamespace(forward=original),
                )
                utils = SimpleNamespace(adapt_patch=lambda is_global_patch=False: None)
                install = Mock()
                modules = {
                    "vllm_ascend": SimpleNamespace(utils=utils),
                    worker: ModuleType(worker),
                    worker + ".patch_qwen3_5": qwen,
                    "infer_turbo.ops.mega_gdn": SimpleNamespace(install_mega_gdn=install),
                    "adn_custom_ops": SimpleNamespace(adn_rope_qkv_norm_mrope=Mock()) if has_adn else None,
                }
                with patch.dict(sys.modules, modules):
                    register_worker_ops()
                    register_worker_ops()
                    install.assert_called_once_with(qwen)
                    self.assertEqual(qwen.Qwen3NextAttention.forward is not original, has_adn)

    @patch.dict(os.environ)
    def test_worker_registration_and_independent_optional_imports(self):
        original = Mock()
        ascend = SimpleNamespace(utils=SimpleNamespace())
        worker_name = "vllm_ascend.patch.worker"
        qwen_name = worker_name + ".patch_qwen3_5"
        linear_name = "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic"
        for flags, symbols in product(product((0, 1), repeat=3), product((False, True), repeat=2)):
            with self.subTest(flags=flags, symbols=symbols):
                os.environ.update(zip(FLAGS, map(str, flags)))
                qbmm, mrope, mega_gdn = flags
                has_qbmm, has_rope = symbols
                install = Mock()
                ops = ModuleType("adn_custom_ops")
                if has_qbmm:
                    ops.adn_qbmm_qwen = Mock()
                if has_rope:
                    ops.adn_rope_qkv_norm_mrope = Mock()
                old_apply, old_forward = Mock(), Mock()
                linear_cls = SimpleNamespace(apply=old_apply)
                attention_cls = SimpleNamespace(forward=old_forward)
                qwen = SimpleNamespace(
                    Qwen3NextAttention=attention_cls,
                    AscendQwen3NextAttention=SimpleNamespace(forward=old_forward),
                )
                stubs = {
                    "adn_custom_ops": ops,
                    "infer_turbo.ops.mega_gdn": SimpleNamespace(install_mega_gdn=install),
                    "vllm_ascend": ascend,
                    linear_name: SimpleNamespace(AscendW8A8DynamicLinearMethod=linear_cls),
                    "vllm_ascend.quantization.prepared_linear_input": SimpleNamespace(PreparedLinearInput=tuple),
                    "torch_npu": Mock(),
                }
                original.reset_mock()
                with patch.dict(sys.modules, stubs):
                    sys.modules.pop(worker_name, None)
                    sys.modules.pop(qwen_name, None)

                    def adapt_patch(is_global_patch=False):
                        original(is_global_patch)
                        if not is_global_patch:
                            sys.modules[qwen_name] = qwen

                    ascend.utils.adapt_patch = adapt_patch
                    register_worker_ops()
                    wrapped = ascend.utils.adapt_patch
                    register_worker_ops()
                    self.assertIs(ascend.utils.adapt_patch, wrapped)
                    wrapped(True)
                    install.assert_not_called()
                    self.assertIs(linear_cls.apply, old_apply)
                    self.assertIs(attention_cls.forward, old_forward)
                    wrapped()
                    self.assertEqual(linear_cls.apply is not old_apply, bool(qbmm and has_qbmm))
                    self.assertEqual(attention_cls.forward is not old_forward, bool(mrope and has_rope))
                    if mega_gdn:
                        install.assert_called_once_with(qwen)
                    else:
                        install.assert_not_called()
                    self.assertEqual(original.call_count, 2)

    def test_linear_arguments_and_prepared_input(self):
        npu = Mock()
        stubs = {
            "torch_npu": npu,
            "vllm_ascend.quantization.prepared_linear_input": SimpleNamespace(PreparedLinearInput=SimpleNamespace),
        }
        with patch.dict(sys.modules, stubs):
            from infer_turbo.quantization.methods.w8a8.w8a8_dynamic import make_adn_apply

        op = Mock()
        apply = make_adn_apply(op)
        layer = SimpleNamespace(weight=object(), weight_scale=object())
        x = torch.ones(2, 1, 4, dtype=torch.bfloat16)
        quantized = x.to(torch.int8)
        scale = torch.ones(2, 1)
        npu.npu_dynamic_quant.return_value = (quantized, scale)
        bias = torch.ones(4)
        for prepared, act_type in [(False, torch.int8), (True, torch.int8), (True, torch.float8_e4m3fn)]:
            with self.subTest(prepared=prepared, act_type=act_type):
                value = SimpleNamespace(quantized=quantized, scale=scale, output_dtype=x.dtype) if prepared else x
                self.assertIs(apply(SimpleNamespace(act_quant_type=act_type), layer, value, bias), op.return_value)
                values, kwargs = op.call_args
                torch.testing.assert_close(values[0], quantized.squeeze(1))
                self.assertEqual(values[1:3], (layer.weight, layer.weight_scale))
                torch.testing.assert_close(values[3], scale.squeeze(1))
                self.assertIs(kwargs["bias"], bias if act_type == torch.int8 else None)
                self.assertEqual(kwargs["output_dtype"], x.dtype)
        npu.npu_dynamic_quant.assert_called_once_with(x, dst_type=torch.int8)

    def test_rope_dispatch_and_output(self):
        for rows, dtype, contiguous, compiling, use_adn in [
            (1, torch.bfloat16, True, False, True),
            (72, torch.bfloat16, True, False, True),
            (0, torch.bfloat16, True, False, False),
            (73, torch.bfloat16, True, False, False),
            (8, torch.float16, True, False, False),
            (8, torch.bfloat16, False, False, False),
            (8, torch.bfloat16, True, True, False),
        ]:
            with self.subTest(rows=rows, dtype=dtype, contiguous=contiguous, compiling=compiling):
                qkv = torch.ones(rows, 8, dtype=dtype)
                if not contiguous:
                    qkv = qkv[:, ::2]
                positions = torch.arange(rows, dtype=torch.int32)
                if rows == 72:
                    positions = positions.expand(3, -1).clone()
                    positions[1] = positions[1].flip(0)
                cache = torch.ones(rows, 4)
                norm = SimpleNamespace(weight=torch.ones(4))
                attn = SimpleNamespace(
                    qkv_proj=Mock(return_value=(qkv, None)), q_norm=norm, k_norm=norm,
                    rotary_emb=SimpleNamespace(
                        cos_sin_cache=cache, mrope_section=[1], mrope_interleaved=True, rotary_dim=4
                    ),
                    num_heads=1, num_kv_heads=1, head_dim=4, config=SimpleNamespace(rms_norm_eps=1e-6),
                    attn_output_gate=True, attn=lambda q, k, v: v, o_proj=lambda x: (x, None),
                )
                parts = (qkv, qkv, qkv, torch.zeros_like(qkv))
                adn = Mock(return_value=parts)
                triton = Mock(return_value=parts)
                qwen = SimpleNamespace(_uses_multimodal_rope=lambda _: True, AscendQwen3NextAttention=Mock())
                forward = make_adn_forward(adn, qwen)
                output = torch.empty_like(qkv)
                with (
                    patch.object(torch.compiler, "is_compiling", return_value=compiling),
                    patch.object(torch.ops.vllm, "triton_split_qkv_rmsnorm_mrope", triton, create=True),
                ):
                    result = forward(attn, positions, qkv, output)
                attn.qkv_proj.assert_called_once()
                torch.testing.assert_close(result, qkv * 0.5)
                torch.testing.assert_close(output, result)
                self.assertEqual(adn.call_count, int(use_adn))
                self.assertEqual(triton.call_count, int(not use_adn))
                if use_adn:
                    projected, qw, kw, table, planes = adn.call_args.args
                    self.assertIs(projected, qkv)
                    self.assertIs(qw, norm.weight)
                    self.assertIs(kw, norm.weight)
                    self.assertIs(table, cache)
                    self.assertTrue(planes.is_contiguous())
                    torch.testing.assert_close(planes, positions.expand(3, -1).long())
                else:
                    kwargs = triton.call_args.kwargs
                    torch.testing.assert_close(kwargs["q_weight"], norm.weight + 1.0)
                    torch.testing.assert_close(kwargs["cos_sin"], cache[positions.expand(3, -1)].to(dtype))

    def test_non_multimodal_attention_delegates_to_ascend(self):
        baseline = Mock()
        qwen = SimpleNamespace(
            _uses_multimodal_rope=lambda _: False, AscendQwen3NextAttention=SimpleNamespace(forward=baseline)
        )
        args = (object(), object(), object(), object())
        self.assertIs(make_adn_forward(Mock(), qwen)(*args), baseline.return_value)
        baseline.assert_called_once_with(*args)
