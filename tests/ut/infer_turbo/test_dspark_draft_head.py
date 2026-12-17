# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from infer_turbo.quantization.lm_head.dspark_draft_head import (
    _gather_checkpoint_rows,
    _resolve_target_token_ids,
    supply_dspark_draft_head,
)


class TestDSparkDraftHead(unittest.TestCase):
    def test_float_rows_are_exact_and_in_draft_order(self):
        ids = _resolve_target_token_ids(torch.tensor([6, -1, 2, -2], dtype=torch.int32), 4, 7)
        self.assertEqual(ids.tolist(), [6, 0, 4, 1])
        for dtype in (torch.bfloat16, torch.float16):
            weight = torch.arange(24).view(8, 3).to(dtype)
            actual = _gather_checkpoint_rows(weight, ids, dtype, "FLOAT", None, 32)
            self.assertTrue(torch.equal(actual, weight[[6, 0, 4, 1]]))
            weight.zero_()
            self.assertNotEqual(actual.count_nonzero(), 0)

    def test_invalid_mapping(self):
        for offsets in ([0], [[0, 0]], [0.0, 1.0], [0, -1], [-1, 0], [0, 6]):
            with self.subTest(offsets=offsets), self.assertRaisesRegex(ValueError, "d2t"):
                _resolve_target_token_ids(torch.tensor(offsets), 2, 7)

    def test_int8_row_scales_across_chunks(self):
        weight = torch.tensor([[4, -6], [-3, 9]], dtype=torch.int8).repeat(1025, 1)
        aux = {
            "weight_scale": torch.tensor([[0.5], [2.0]]).repeat(1025, 1),
            "weight_offset": torch.zeros((2050, 1)),
        }
        ids = torch.arange(2049, -1, -1)
        actual = _gather_checkpoint_rows(weight, ids, torch.bfloat16, "W8A8_DYNAMIC", aux.get, 32)
        expected = torch.tensor([[-6, 18], [2, -3]], dtype=torch.bfloat16).repeat(1025, 1)
        self.assertTrue(torch.equal(actual, expected))
        aux["weight_offset"][0] = 1
        with self.assertRaisesRegex(ValueError, "symmetric"):
            _gather_checkpoint_rows(weight, ids, torch.bfloat16, "W8A8_DYNAMIC", aux.get, 32)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            _gather_checkpoint_rows(weight, ids, torch.bfloat16, None, aux.get, 32)

    def test_mxfp8_row_and_group_scales(self):
        weight = torch.tensor([1.0, -2.0, 3.0]).view(3, 1).repeat(1, 67).to(torch.float8_e4m3fn)
        scale = torch.tensor([[126, 127, 128], [128, 127, 126], [129, 128, 127]], dtype=torch.uint8)
        ids = torch.tensor([2, 0])
        actual = _gather_checkpoint_rows(weight, ids, torch.float16, "W8A8_MXFP8", lambda _: scale, 32)
        expected = torch.tensor([[12] * 32 + [6] * 32 + [3] * 3, [0.5] * 32 + [1] * 32 + [2] * 3])
        self.assertTrue(torch.equal(actual, expected.half()))
        with self.assertRaisesRegex(ValueError, "E8M0"):
            _gather_checkpoint_rows(weight, ids, torch.float16, "W8A8_MXFP8", lambda _: scale.T, 64)


class TestDSparkDraftHeadLoadOrder(unittest.TestCase):
    def setUp(self):
        class Draft:
            draft_id_to_target_id = torch.zeros(2, dtype=torch.long)
            target_vocab_size = 7
            lm_head = SimpleNamespace(org_vocab_size=2, embedding_dim=3, weight=torch.empty(2, 3, dtype=torch.bfloat16))

        class Loader:
            def get_all_weights(self, model_config, model):
                return iter(self.weights)

        self.original = Loader.get_all_weights
        self.tag = SimpleNamespace(model_tag="dspark_head")
        self.find = MagicMock(side_effect=[KeyError(), ("draft.safetensors", "d2t")])
        self.open = MagicMock()
        self.d2t = torch.tensor([6, -1])
        self.open.return_value.__enter__.return_value.get_tensor.return_value = self.d2t
        modules = {
            "safetensors": SimpleNamespace(safe_open=self.open),
            "vllm.compilation": SimpleNamespace(backends=self.tag),
            "vllm.logger": MagicMock(),
            "vllm.model_executor.model_loader.default_loader": SimpleNamespace(DefaultModelLoader=Loader),
            "vllm_ascend.models.qwen3_dspark": SimpleNamespace(AscendQwen3DSparkForCausalLM=Draft),
            "vllm_ascend.models.llama_eagle3": SimpleNamespace(_find_safetensors_weight=self.find),
            "vllm_ascend.utils": SimpleNamespace(get_rotation_path=lambda _: None),
        }
        module_patch = patch.dict(sys.modules, modules)
        module_patch.start()
        self.addCleanup(module_patch.stop)
        hf = SimpleNamespace(draft_vocab_size=2, architectures=["Qwen3DSparkModel"])
        self.config = SimpleNamespace(
            model_config=SimpleNamespace(get_vocab_size=lambda: 7),
            speculative_config=SimpleNamespace(
                method="dspark", draft_model_config=SimpleNamespace(hf_config=hf, model=".")
            ),
        )
        self.loader, self.draft = Loader(), Draft()

    def load_target(self, weight):
        self.tag.model_tag = "backbone"
        self.loader.weights = [("language_model.lm_head.weight", weight)]
        stream = self.loader.get_all_weights(self.config.model_config, object())
        _, tensor = next(stream)
        self.assertIs(tensor, weight)
        # Simulate an immediate, destructive layerwise conversion on first yield.
        tensor.zero_()
        self.assertEqual(list(stream), [])
        self.tag.model_tag = "dspark_head"

    def test_prune_before_first_yield_without_rereading_target(self):
        weight = torch.arange(21, dtype=torch.bfloat16).view(7, 3)
        reference = weight[[6, 0]]
        with supply_dspark_draft_head(self.config):
            self.load_target(weight)
            self.loader.weights = [("d2t", self.d2t)]
            result = dict(self.loader.get_all_weights(None, self.draft))
            self.assertTrue(torch.equal(result["lm_head.weight"], reference))
            self.open.assert_called_once_with("draft.safetensors", framework="pt", device="cpu")

    def test_changed_mapping_rejected(self):
        with supply_dspark_draft_head(self.config):
            self.load_target(torch.ones(7, 3, dtype=torch.float16))
            self.loader.weights = [("d2t", torch.tensor([0, 1]))]
            with self.assertRaisesRegex(ValueError, "d2t changed"):
                dict(self.loader.get_all_weights(None, self.draft))

    def test_missing_mapping_leaves_upstream_validation_in_place(self):
        self.find.side_effect = [KeyError(), KeyError()]
        with supply_dspark_draft_head(self.config):
            self.load_target(torch.ones(7, 3, dtype=torch.bfloat16))
            self.loader.weights = []
            self.assertEqual(list(self.loader.get_all_weights(None, self.draft)), [])
            self.open.assert_not_called()

    def test_failed_pruning_restores_loader(self):
        with self.assertRaisesRegex(ValueError, "global target vocabulary"), supply_dspark_draft_head(self.config):
            self.load_target(torch.ones(4, 3, dtype=torch.bfloat16))
        self.assertIs(type(self.loader).get_all_weights, self.original)

    def test_own_head_in_another_shard_skips_pruning(self):
        self.find.side_effect = [("second.safetensors", "lm_head.weight")]
        with supply_dspark_draft_head(self.config):
            self.load_target(torch.ones(7, 3, dtype=torch.float16))
            self.open.assert_not_called()
            own = torch.ones(2, 3)
            self.loader.weights = [("d2t", self.d2t), ("lm_head.weight", own)]
            self.assertIs(dict(self.loader.get_all_weights(None, self.draft))["lm_head.weight"], own)

    def test_full_vocab_and_prequantized_target_skip_early_read(self):
        with supply_dspark_draft_head(self.config):
            self.load_target(torch.ones(7, 3, dtype=torch.int8))
            self.config.speculative_config.draft_model_config.hf_config.draft_vocab_size = 7
            self.load_target(torch.ones(7, 3, dtype=torch.bfloat16))
            self.find.assert_not_called()

    def test_only_missing_reduced_draft_head_and_restore_on_error(self):
        config, loader, draft, tag = self.config, self.loader, self.draft, self.tag
        d2t, own, derived = torch.tensor([3, 5]), torch.ones(2, 3), torch.zeros(2, 3)
        with patch(
            "infer_turbo.quantization.lm_head.dspark_draft_head._derive_draft_head", return_value=derived
        ) as build:
            with self.assertRaisesRegex(RuntimeError, "test failure"), supply_dspark_draft_head(config):
                loader.weights = [("d2t", d2t), ("lm_head.weight", own)]
                self.assertIs(dict(loader.get_all_weights(None, draft))["lm_head.weight"], own)
                loader.weights = []
                self.assertEqual(list(loader.get_all_weights(None, draft)), [])
                loader.weights = [("d2t", d2t)]
                draft.draft_id_to_target_id = None
                self.assertNotIn("lm_head.weight", dict(loader.get_all_weights(None, draft)))
                draft.draft_id_to_target_id = d2t
                tag.model_tag = "backbone"
                self.assertNotIn("lm_head.weight", dict(loader.get_all_weights(None, draft)))
                build.assert_not_called()
                tag.model_tag = "dspark_head"
                self.assertIs(dict(loader.get_all_weights(None, draft))["lm_head.weight"], derived)
                build.assert_called_once_with(config, draft, d2t, None)
                raise RuntimeError("test failure")
        self.assertIs(type(loader).get_all_weights, self.original)
