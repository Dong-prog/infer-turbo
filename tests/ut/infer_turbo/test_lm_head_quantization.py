# SPDX-License-Identifier: Apache-2.0
import importlib
import subprocess
import sys
import unittest
from enum import Enum, auto
from importlib.metadata import distribution
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch


class DeviceFamily(Enum):
    STANDARD = auto()
    FP8_OPTIMIZED = auto()
    COMPATIBILITY = auto()


class UnquantizedEmbeddingMethod:
    pass


class ModelSlimConfig:
    def __init__(self, metadata, method=None):
        self.quant_description = metadata
        self.get_quant_method = MagicMock(return_value=method)

    def quant_prefix_mapper(self, model_type, prefix):
        return f"mapped.{prefix}"


class AscendEmbeddingMethod:
    def __init__(self, scheme):
        self.quant_method = scheme


class AscendParallelLMHead(torch.nn.Module):
    name = "ParallelLMHead"

    def __init__(self, num_embeddings, embedding_dim, *, quant_config, prefix, **kwargs):
        super().__init__()
        self.quant_config = quant_config
        self.quant_method = None if quant_config is None else quant_config.get_quant_method(self, prefix=prefix)


class NPUWorker:
    def __init__(self, vllm_config, load):
        self.vllm_config = vllm_config
        self.load = load

    def load_model(self):
        self.load()


class Int8LinearMethod:
    def get_perchannel_param(self, output_size, params_dtype):
        return {
            "weight_scale": torch.empty(output_size, 1, dtype=params_dtype),
            "weight_offset": torch.empty(output_size, 1, dtype=params_dtype),
        }

    def process_weights_after_loading(self, layer):
        layer.weight.data = layer.weight.data.T.contiguous()


class MXFP8LinearMethod:
    def __init__(self):
        self.group_size = 128
        self.dynamic_mx_quant_scale_alg = 1

    def process_weights_after_loading(self, layer):
        layer.weight.data = layer.weight.data.T.contiguous()
        scales = layer.weight_scale.data
        scales = torch.nn.functional.pad(scales, (0, scales.shape[-1] % 2))
        layer.weight_scale.data = scales.reshape(scales.shape[0], -1, 2).transpose(0, 1).contiguous()
        layer._mxfp8_transformed = True


class TestLMHeadQuantization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the installed wheel with CPU tensors and stubs for the Ascend-specific imports.
        cls.family = MagicMock(return_value=SimpleNamespace(device_adaptor_family=DeviceFamily.STANDARD))
        cls.current_config = MagicMock()
        cls.npu = MagicMock()
        cls.registry = {}
        cls.utils = SimpleNamespace(REGISTERED_ASCEND_OPS={})
        cls.backends = SimpleNamespace(model_tag="backbone")
        cls.should_ignore = MagicMock()
        cls.modules = {
            "torch_npu": cls.npu,
            "vllm.compilation": SimpleNamespace(backends=cls.backends),
            "vllm.config": SimpleNamespace(get_current_vllm_config_or_none=cls.current_config),
            "vllm.logger": MagicMock(),
            "vllm.model_executor.custom_op": SimpleNamespace(op_registry_oot=cls.registry),
            "vllm.model_executor.layers.vocab_parallel_embedding": SimpleNamespace(
                DEFAULT_VOCAB_PADDING_SIZE=64, UnquantizedEmbeddingMethod=UnquantizedEmbeddingMethod
            ),
            "vllm.model_executor.layers.quantization.compressed_tensors.utils": SimpleNamespace(
                should_ignore_layer=cls.should_ignore
            ),
            "vllm_ascend": SimpleNamespace(utils=cls.utils),
            "vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=NPUWorker),
            "vllm_ascend.device.hardware_profile": SimpleNamespace(
                DeviceAdaptorFamily=DeviceFamily, get_current_hardware_profile=cls.family
            ),
            "vllm_ascend.ops.vocab_parallel_embedding": SimpleNamespace(AscendParallelLMHead=AscendParallelLMHead),
            "vllm_ascend.quantization.configs.modelslim_config": SimpleNamespace(
                AscendModelSlimConfig=ModelSlimConfig
            ),
            "vllm_ascend.quantization.method_adapters": SimpleNamespace(AscendEmbeddingMethod=AscendEmbeddingMethod),
            "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic": SimpleNamespace(
                AscendW8A8DynamicLinearMethod=Int8LinearMethod
            ),
            "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8": SimpleNamespace(
                AscendW8A8MXFP8DynamicLinearMethod=MXFP8LinearMethod
            ),
        }
        with patch.dict(sys.modules, cls.modules):
            cls.methods = importlib.import_module("infer_turbo.quantization.lm_head.methods")
            cls.selector = importlib.import_module("infer_turbo.quantization.lm_head.config")
            head_module = importlib.import_module("infer_turbo.ops.vocab_parallel_embedding")
            cls.head = head_module.TurboParallelLMHead
            worker_module = importlib.import_module("infer_turbo.worker.worker")
            cls.worker = worker_module.TurboNPUWorker
            for module in (cls.methods, cls.selector, head_module, worker_module):
                cls.modules[module.__name__] = module

    def setUp(self):
        module_patch = patch.dict(sys.modules, self.modules)
        module_patch.start()
        self.addCleanup(module_patch.stop)
        self.family.return_value.device_adaptor_family = DeviceFamily.STANDARD
        self.current_config.return_value = self.runtime()
        self.backends.model_tag = "backbone"
        self.npu.reset_mock(side_effect=True)
        self.should_ignore.reset_mock()

    def runtime(self, *, enabled=True, role="generate", use_v2=True, hf_config=None, text_config=None):
        return SimpleNamespace(
            additional_config={"lm_head_quantization": "w8a8_dynamic"} if enabled else {},
            use_v2_model_runner=use_v2,
            model_config=SimpleNamespace(runner_type=role, hf_config=hf_config, hf_text_config=text_config),
        )

    def test_platform_plugin_registers_schema_in_fresh_process(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
from importlib.metadata import distribution
from types import SimpleNamespace
from unittest.mock import MagicMock

from pydantic import ConfigDict, ValidationError
from pydantic.dataclasses import dataclass

def config(cls=None, *, config=None):
    if cls is None:
        return lambda target: dataclass(target, config=config)
    return dataclass(cls, config=ConfigDict(extra="forbid"))

@config
class BaseAscendConfig:
    pass

upstream = SimpleNamespace(AscendConfig=BaseAscendConfig)
sys.modules.update({
    "vllm.logger": MagicMock(),
    "vllm_ascend": SimpleNamespace(ascend_config=upstream),
    "vllm_ascend.config_utils": SimpleNamespace(config=config),
})
(entry,) = distribution("infer_turbo").entry_points.select(group="vllm.platform_plugins", name="infer_turbo")
assert entry.load()() is None
assert upstream.AscendConfig().lm_head_quantization is None
options = upstream.AscendConfig(
    lm_head_quantization="w8a8_dynamic",
    quantized_all_reduce_config={"enable": True},
)
assert options.lm_head_quantization == "w8a8_dynamic"
assert options.quantized_all_reduce_config.enable
try:
    upstream.AscendConfig(lm_head_quantization="int8")
except ValidationError:
    pass
else:
    raise AssertionError("Unexpected LM head quantization mode accepted")
""",
            ],
            check=True,
            timeout=60,
        )

    def test_installed_wheel_and_worker_registration(self):
        (entry,) = distribution("infer_turbo").entry_points.select(group="vllm.general_plugins", name="infer_turbo")
        self.assertEqual(entry.load().__name__, "register")
        self.registry["ParallelLMHead"] = AscendParallelLMHead
        self.utils.REGISTERED_ASCEND_OPS["ParallelLMHead"] = AscendParallelLMHead

        def check_registration(expected):
            self.assertIs(self.registry["ParallelLMHead"], expected)
            self.assertIs(self.utils.REGISTERED_ASCEND_OPS["ParallelLMHead"], expected)

        self.worker(self.runtime(enabled=False), lambda: check_registration(AscendParallelLMHead)).load_model()
        self.worker(self.runtime(), lambda: check_registration(self.head)).load_model()
        check_registration(AscendParallelLMHead)

        def fail_load():
            check_registration(self.head)
            raise ValueError("weight loading failed")

        with self.assertRaisesRegex(ValueError, "weight loading failed"):
            self.worker(self.runtime(), fail_load).load_model()
        check_registration(AscendParallelLMHead)
        self.assertEqual(self.head.__name__, "TurboParallelLMHead")

    def test_select_worker_only_for_standard_worker(self):
        from infer_turbo.platform import BASE_WORKER, LM_HEAD_WORKER, select_lm_head_worker

        config = self.runtime()
        config.parallel_config = parallel = SimpleNamespace(worker_cls="auto")
        for current in ("auto", BASE_WORKER, LM_HEAD_WORKER):
            parallel.worker_cls = current
            select_lm_head_worker(config, xlite_enabled=False)
            self.assertEqual(parallel.worker_cls, LM_HEAD_WORKER)
        parallel.worker_cls = "other.Worker"
        with self.assertRaisesRegex(ValueError, "other.Worker"):
            select_lm_head_worker(config, xlite_enabled=False)
        with self.assertRaisesRegex(ValueError, "Xlite"):
            select_lm_head_worker(config, xlite_enabled=True)

    def test_head_selection_respects_config_prefix_and_model_role(self):
        for prefix in ("lm_head", "head", "language_model.lm_head", "language_model.head"):
            with self.subTest(prefix=prefix):
                head = self.head(65, 96, prefix=prefix)
                self.assertIsInstance(head.quant_method.quant_method, self.methods.OnlineInt8LMHeadMethod)
                self.assertIsNone(head.quant_config)
        self.assertIsNone(self.head(65, 96, prefix="markov_head").quant_method)
        for config in (self.runtime(role="draft"), self.runtime(enabled=False), None):
            self.current_config.return_value = config
            checkpoint = ModelSlimConfig({}, method=object())
            head = self.head(65, 96, prefix="lm_head", quant_config=checkpoint)
            self.assertIs(head.quant_config, checkpoint)
            self.assertIs(head.quant_method, checkpoint.get_quant_method.return_value)

    def test_dspark_draft_uses_checkpoint_method_with_target_config(self):
        self.backends.model_tag = "dspark_head"
        checkpoint = ModelSlimConfig({}, method=object())
        head = self.head(64, 96, prefix="lm_head", quant_config=checkpoint)
        self.assertIs(head.quant_method, checkpoint.get_quant_method.return_value)
        self.assertIsNone(self.head(64, 96, prefix="lm_head").quant_method)

    def test_configuration_errors(self):
        for config in (
            self.runtime(hf_config=SimpleNamespace(tie_word_embeddings=True)),
            self.runtime(text_config=SimpleNamespace(tie_word_embeddings=True)),
        ):
            self.current_config.return_value = config
            with self.assertRaisesRegex(ValueError, "does not share embedding weights"):
                self.head(64, 96, prefix="lm_head")
        with self.assertRaisesRegex(ValueError, "requires Model Runner V2"):
            self.selector.validate_lm_head_runtime(self.runtime(use_v2=False))
        self.family.return_value.device_adaptor_family = DeviceFamily.COMPATIBILITY
        with self.assertRaisesRegex(ValueError, "310P"):
            self.selector.validate_lm_head_runtime(self.runtime())

    def test_modelslim_checkpoint_dispatch(self):
        base_method = object()
        for family, recipe in (
            (DeviceFamily.STANDARD, "W8A8_DYNAMIC"),
            (DeviceFamily.FP8_OPTIMIZED, "W8A8_DYNAMIC"),
            (DeviceFamily.FP8_OPTIMIZED, "W8A8_MXFP8"),
        ):
            self.family.return_value.device_adaptor_family = family
            config = ModelSlimConfig({"mapped.lm_head.weight": recipe}, method=base_method)
            self.assertIs(self.head(64, 96, quant_config=config, prefix="lm_head").quant_method, base_method)
        config = ModelSlimConfig({"mapped.lm_head": "FLOAT"}, method=UnquantizedEmbeddingMethod())
        head = self.head(64, 96, quant_config=config, prefix="lm_head")
        self.assertIsInstance(head.quant_method.quant_method, self.methods.OnlineMXFP8LMHeadMethod)
        self.assertEqual(head.quant_method.quant_method.group_size, 32)
        for metadata, message in [
            ({}, "Cannot determine checkpoint quantization"),
            ({"mapped.lm_head.weight": "W4A8"}, "conflicts with checkpoint"),
            ({"mapped.lm_head": "W8A8_DYNAMIC"}, "could not load the quantized LM head"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                self.head(64, 96, quant_config=ModelSlimConfig(metadata), prefix="lm_head")

    def test_compressed_tensors_requires_explicit_exclusion(self):
        checkpoint_method = object()
        config = SimpleNamespace(
            get_name=lambda: "compressed-tensors",
            get_quant_method=MagicMock(return_value=checkpoint_method),
            ignore=["nested.head"],
            packed_modules_mapping={},
        )
        self.should_ignore.return_value = False
        self.assertIs(self.head(64, 96, quant_config=config, prefix="nested.head").quant_method, checkpoint_method)
        self.should_ignore.assert_called_once_with("nested.head", ignore=config.ignore, fused_mapping={})
        self.should_ignore.return_value = True
        with self.assertRaisesRegex(ValueError, "incompatible quantization method"):
            self.head(64, 96, quant_config=config, prefix="nested.head")
        config.get_quant_method.return_value = None
        head = self.head(64, 96, quant_config=config, prefix="nested.head")
        self.assertIsInstance(head.quant_method.quant_method, self.methods.OnlineInt8LMHeadMethod)

    def test_compressed_tensors_matching_uses_original_head_class(self):
        matching_method = object()
        seen = []

        def get_quant_method(layer, prefix):
            seen.append(layer)
            return matching_method if type(layer).__name__ == "AscendParallelLMHead" else None

        config = SimpleNamespace(
            get_name=lambda: "compressed-tensors",
            get_quant_method=get_quant_method,
            ignore=[],
            packed_modules_mapping={},
        )
        self.should_ignore.return_value = False
        head = self.head(64, 96, quant_config=config, prefix="lm_head")
        self.assertIs(head.quant_method, matching_method)
        self.assertIs(seen[0], head)
        self.assertIs(type(head), self.head)

        def fail(layer, prefix):
            seen.append(layer)
            raise ValueError("checkpoint matching failed")

        config.get_quant_method = fail
        layer = object.__new__(self.head)
        selector = self.selector.OnlineLMHeadConfig(config, self.runtime())
        with self.assertRaisesRegex(ValueError, "checkpoint matching failed"):
            selector._checkpoint_quant_method(layer, "lm_head")
        self.assertIs(type(layer), self.head)
        self.assertIs(seen[-1], layer)

    def test_int8_chunks_scales_bias_and_reload(self):
        method = self.methods.OnlineInt8LMHeadMethod()
        weight = torch.ones(4098, 64, dtype=torch.bfloat16)
        weight[-1].zero_()
        bias = torch.ones(4098, dtype=weight.dtype)
        layer = SimpleNamespace(
            weight=torch.nn.Parameter(weight, requires_grad=False),
            weight_scale=torch.nn.Parameter(torch.empty(4098), requires_grad=False),
            weight_offset=torch.nn.Parameter(torch.empty(4098), requires_grad=False),
            bias=bias,
        )
        self.npu.npu_dynamic_quant.side_effect = lambda value, dst_type: (value.to(dst_type), value[:, 0].float())

        method.process_weights_after_loading(layer)
        method.process_weights_after_loading(layer)
        self.assertEqual([call.args[0].shape[0] for call in self.npu.npu_dynamic_quant.call_args_list], [4096, 2])
        self.assertEqual(layer.weight.dtype, torch.int8)
        torch.testing.assert_close(layer.weight, weight.T.to(torch.int8))
        torch.testing.assert_close(layer.weight_scale, weight[:, 0].float())
        torch.testing.assert_close(layer.weight_offset, torch.zeros_like(layer.weight_offset))
        self.assertIs(layer.bias, bias)

        del layer._already_called_process_weights_after_loading
        layer.weight.data = weight * 2
        method.process_weights_after_loading(layer)
        torch.testing.assert_close(layer.weight, (weight.T * 2).to(torch.int8))

    def test_mxfp8_padded_scales_chunks_and_repeated_processing(self):
        method = self.methods.OnlineMXFP8LMHeadMethod()
        weight = torch.ones(4098, 96, dtype=torch.float16)
        weight[-1].zero_()
        bias = torch.ones(4098, dtype=weight.dtype)
        layer = SimpleNamespace(
            weight=torch.nn.Parameter(weight, requires_grad=False),
            weight_scale=torch.nn.Parameter(torch.empty(4098, 3, dtype=torch.uint8), requires_grad=False),
            bias=bias,
        )

        def mx_quant(value, *, dst_type, block_size, scale_alg):
            self.assertEqual((dst_type, block_size, scale_alg), (torch.float8_e4m3fn, 32, 1))
            scale = torch.tensor([[11, 12], [13, 127]], dtype=torch.uint8).repeat(value.shape[0], 1, 1)
            return value.to(dst_type), scale

        self.npu.npu_dynamic_mx_quant.side_effect = mx_quant
        method.process_weights_after_loading(layer)
        method.process_weights_after_loading(layer)
        self.assertEqual([call.args[0].shape[0] for call in self.npu.npu_dynamic_mx_quant.call_args_list], [4096, 2])
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(layer.weight.float(), weight.T.float())
        expected_scales = torch.tensor([[11, 12], [13, 0]], dtype=torch.uint8).unsqueeze(1).expand(-1, 4098, -1)
        torch.testing.assert_close(layer.weight_scale, expected_scales)
        self.assertEqual(layer.weight_scale.device, layer.weight.device)
        self.assertIs(layer.bias, bias)

        del layer._already_called_process_weights_after_loading
        layer.weight.data = weight * 2
        layer.weight_scale.data = torch.empty(4098, 3, dtype=torch.uint8)
        method.process_weights_after_loading(layer)
        torch.testing.assert_close(layer.weight.float(), (weight.T * 2).float())
        torch.testing.assert_close(layer.weight_scale, expected_scales)

    def test_online_methods_require_floating_checkpoint_weights(self):
        for scheme in (self.methods.OnlineInt8LMHeadMethod(), self.methods.OnlineMXFP8LMHeadMethod()):
            with self.assertRaisesRegex(ValueError, "float16 or bfloat16"):
                scheme.get_weight(64, 64, torch.float32)


if __name__ == "__main__":
    unittest.main()
