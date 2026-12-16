# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from infer_turbo.infer_ops import mtp


class TestMtpPrefill(unittest.TestCase):
    def setUp(self):
        self.meta = NS(num_actual_tokens=2, max_query_len=1, actual_seq_lengths_q=[1, 2], slot_mapping=torch.arange(2))
        self.steps = [{"layer": self.meta} for _ in range(5)]
        self.ctx = NS(
            num_accept_tokens=2, num_tokens=1024, draft_attn_metadatas=self.steps,
            attn_metadata=self.steps[1], is_draft_model=True, capturing=False,
            in_profile_run=False, cudagraph_runtime_mode="NONE",
        )

    def inputs(self):
        return dict(
            input_ids=torch.arange(1024), hidden_states=torch.empty(1024, 5120, dtype=torch.bfloat16),
            positions=torch.arange(3 * 1025, dtype=torch.int32).view(3, -1)[:, :1024], inputs_embeds=None,
        )

    def test_only_later_steps_by_identity(self):
        for step in self.steps[1:]:
            self.ctx.attn_metadata = step
            self.assertEqual(mtp.draft_rows(self.ctx), 2)
        for step in (self.steps[0], self.steps[1].copy(), {}, None):
            self.ctx.attn_metadata = step
            self.assertIsNone(mtp.draft_rows(self.ctx))

    def test_reject_unsafe_metadata(self):
        for field, value in (
            ("num_accept_tokens", 0), ("num_accept_tokens", 9), ("num_accept_tokens", torch.tensor(2)),
            ("is_draft_model", False), ("capturing", True), ("in_profile_run", True),
        ):
            with self.subTest(field=field), patch.object(self.ctx, field, value):
                self.assertIsNone(mtp.draft_rows(self.ctx))
        for field, value in (
            ("num_actual_tokens", 3), ("max_query_len", 2), ("actual_seq_lengths_q", [2, 2]),
            ("actual_seq_lengths_q", torch.tensor([1, 2])), ("slot_mapping", torch.arange(3)),
        ):
            with self.subTest(field=field), patch.object(self.meta, field, value):
                self.assertIsNone(mtp.draft_rows(self.ctx))
        self.ctx.attn_metadata["other"] = NS()
        self.assertIsNone(mtp.draft_rows(self.ctx))

    def test_compact_keeps_values_and_source_buffers(self):
        x = self.inputs()
        self.assertIs(mtp.compact_inputs(x, 1024, 2), x)  # CPU
        x["inputs_embeds"] = x["hidden_states"]
        with patch.object(mtp, "bf16", return_value=True):
            y = mtp.compact_inputs(x, 1024, 2)
            self.assertEqual(x["hidden_states"].shape[0], 1024)
            for key in ("input_ids", "hidden_states", "inputs_embeds"):
                self.assertEqual(y[key].data_ptr(), x[key].data_ptr())
                self.assertEqual(y[key].shape[0], 2)
            self.assertEqual(y["positions"].stride(), x["positions"].stride())
            self.assertTrue(torch.equal(y["positions"], x["positions"][:, :2]))
            x["positions"] = x["positions"][0]
            x["inputs_embeds"] = None
            y = mtp.compact_inputs(x, 1024, 1)
            self.assertEqual(y["positions"].shape, (1,))
            self.assertIsNone(y["inputs_embeds"])

    def test_reject_unknown_signatures_and_misaligned_rows(self):
        x = self.inputs()
        with patch.object(mtp, "bf16", return_value=True):
            for change in (
                dict(extra=None), dict(positions=torch.arange(3)), dict(input_ids=None),
                dict(inputs_embeds=x["hidden_states"][:1]), dict(positions=torch.ones(1024)),
            ):
                bad = dict(x, **change)
                self.assertIs(mtp.compact_inputs(bad, 1024, 2), bad)
            self.assertIs(mtp.compact_inputs(x, 1023, 2), x)

    def test_tensor_row_count_falls_back_without_device_read(self):
        x = self.inputs()
        # A scalar meta tensor fails if converted to a Python bool or int.
        rows = torch.empty((), dtype=torch.int64, device="meta")
        with patch.object(mtp, "bf16", return_value=True):
            self.assertIs(mtp.compact_inputs(x, rows, 2), x)

    def test_wrapper_bypasses_graph_and_calls_original_once(self):
        calls = []

        class Model:
            def __call__(self, **kwargs):
                calls.append(kwargs["input_ids"].shape[0])
                return kwargs["hidden_states"]

        model = Model()
        model.model = NS(layers=[NS(mlp=NS(gate_up_proj=NS(_turbo_w8a8_shape=(8704, 5120))))])
        pc = NS(tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1,
                prefill_context_parallel_size=1, decode_context_parallel_size=1)
        model.vllm_config = NS(parallel_config=pc, lora_config=None, kv_transfer_config=None)
        modules = {
            "vllm.config": NS(CUDAGraphMode=NS(NONE="NONE")),
            "vllm.forward_context": NS(get_forward_context=lambda: self.ctx, is_forward_context_available=lambda: True),
            "vllm.model_executor.models.qwen3_5_mtp": NS(Qwen3_5MTP=Model),
            "vllm_ascend.utils": NS(enable_sp=lambda cfg: False, lmhead_tp_enable=lambda: False),
        }
        with patch.dict(sys.modules, modules), patch.object(mtp, "bf16", return_value=True):
            mtp.install_mtp()
            mtp.install_mtp()
            x = self.inputs()
            self.assertEqual(model(**x).shape[0], 2)
            with patch.object(self.ctx, "cudagraph_runtime_mode", "FULL"):
                model(**x)
            with patch.object(pc, "data_parallel_size", 2):
                model(**x)
            self.ctx.attn_metadata = self.steps[0]
            model(**x)
            self.assertEqual(calls, [2, 1024, 1024, 1024])
