# SPDX-License-Identifier: Apache-2.0
"""Check GDN provider selection alongside the other infer-ops domains."""

import os
import sys
import unittest
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from infer_turbo import plugin, qwen_ops
from infer_turbo.infer_ops import extra, runtime


LEGACY = "INFER_TURBO_ENABLE_MEGA_GDN"
GDN = "INFER_TURBO_ENABLE_INFER_OPS_GDN"


class TestGdnRegistration(unittest.TestCase):
    def test_disabled_or_unrelated_switches_keep_original_worker(self):
        def original(is_global_patch=False):
            pass

        utils = NS(adapt_patch=original)
        for flag in (None, "0", "true", "2"):
            flags = {"INFER_TURBO_ENABLE_INFER_OPS_UNKNOWN": "1"}
            if flag is not None:
                flags[GDN] = flag
            with self.subTest(flag=flag), patch.dict(os.environ, flags, clear=True), patch.dict(
                sys.modules, {"vllm_ascend": NS(utils=utils)}
            ):
                qwen_ops.register_worker_ops()
                self.assertIs(utils.adapt_patch, original)

    def test_graph_and_worker_select_the_same_provider_once(self):
        for legacy, gdn, preloaded in product((False, True), repeat=3):
            flags = {LEGACY: str(int(legacy)), GDN: str(int(gdn))}
            ops = []
            qwen = NS()
            worker = "vllm_ascend.patch.worker"
            utils = NS(adapt_patch=lambda is_global_patch=False: None)
            old, new = Mock(), Mock()
            modules = {
                "infer_turbo.ascend_config": NS(register_config=Mock()),
                "vllm.config.compilation": NS(CompilationConfig=NS(_attention_ops=ops)),
                "vllm_ascend": NS(utils=utils),
                "infer_turbo.ops.mega_gdn": NS(install_mega_gdn=old),
                "infer_turbo.infer_ops.runtime": NS(install=new),
                worker + ".patch_qwen3_5": qwen,
            }
            with self.subTest(**flags, preloaded=preloaded), patch.dict(
                os.environ, flags, clear=True
            ), patch.dict(sys.modules, modules):
                if preloaded:
                    sys.modules[worker] = NS()
                else:
                    sys.modules.pop(worker, None)
                for _ in range(2):
                    plugin.register_platform_config()
                    qwen_ops.register_worker_ops()
                utils.adapt_patch(True)
                if not preloaded:
                    old.assert_not_called()
                    new.assert_not_called()
                utils.adapt_patch()
                utils.adapt_patch()
                if gdn:
                    new.assert_called_once_with(frozenset({"GDN"}), qwen)
                else:
                    new.assert_not_called()
                if legacy:
                    old.assert_called_once_with(qwen)
                    self.assertEqual(ops, ["vllm::infer_turbo_mega_gdn"])
                elif gdn:
                    old.assert_not_called()
                    self.assertEqual(ops, ["vllm::infer_turbo_paged_gdn"])
                else:
                    old.assert_not_called()
                    self.assertEqual(ops, [])

    def test_legacy_gdn_skips_only_the_gdn_domain(self):
        qwen, gdn, dspark = NS(), Mock(), Mock()
        modules = {
            "vllm_ascend.device.device_config": NS(get_ascend_device_type=lambda: "A2"),
            "vllm_ascend.device.hardware": NS(AscendDeviceType=NS(A2="A2")),
            "infer_turbo.infer_ops.gdn": NS(install_gdn=gdn),
            "infer_turbo.infer_ops.dspark": NS(install_dspark=dspark),
        }
        with patch.dict(os.environ, {LEGACY: "1"}), patch.dict(sys.modules, modules), patch.object(
            runtime, "Provider"
        ) as provider:
            runtime.install({"GDN", "DSPARK"}, qwen)
            gdn.assert_not_called()
            dspark.assert_called_once_with(provider.return_value)

    def test_worker_ignores_missing_runtime_and_non_a2_device(self):
        for device, available in (("A3", True), ("A2", False), ("A2", True)):
            qwen, route, provider = NS(), Mock(), Mock()
            if not available:
                provider.side_effect = ImportError("infer_ops")
            modules = {
                "vllm_ascend.device.device_config": NS(get_ascend_device_type=lambda: device),
                "vllm_ascend.device.hardware": NS(AscendDeviceType=NS(A2="A2")),
                "infer_turbo.infer_ops.gdn": NS(install_gdn=route),
            }
            with self.subTest(device=device, available=available), patch.dict(
                sys.modules, modules
            ), patch.object(runtime, "Provider", provider):
                with patch.dict(os.environ, {LEGACY: "0"}):
                    runtime.install({"GDN"}, qwen)
                if device != "A2":
                    provider.assert_not_called()
                if device == "A2" and available:
                    route.assert_called_once_with(provider.return_value, qwen)
                else:
                    route.assert_not_called()

    def test_missing_optional_bridge_keeps_paged_provider(self):
        with patch.dict(sys.modules, {"infer_turbo_aclnn": None}):
            self.assertIsNone(extra.vendor_for(NS(path="unused")))
