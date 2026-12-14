# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed plugin without requiring CANN on the test host."""

import sys
import unittest
from types import ModuleType
from unittest.mock import patch

from infer_turbo.platform import BASE_COMMUNICATOR, TURBO_COMMUNICATOR, register_communicator


class TestCommunicatorBinding(unittest.TestCase):
    def setUp(self):
        class Native:
            pass

        class Turbo(Native):
            pass

        class Platform:
            @classmethod
            def get_device_communicator_cls(cls):
                return BASE_COMMUNICATOR

        base = BASE_COMMUNICATOR.rsplit(".", 1)[0]
        turbo = TURBO_COMMUNICATOR.rsplit(".", 1)[0]
        worker = "vllm_ascend.patch.worker.patch_distributed"
        names = [base, turbo, worker, "vllm_ascend.platform", "other_plugin"]
        modules = {name: ModuleType(name) for name in names}
        modules[base].NPUCommunicator = Native
        # GroupCoordinatorPatch captures this reference before plugin registration.
        modules[worker].NPUCommunicator = Native
        modules["other_plugin"].NPUCommunicator = Native
        modules[turbo].TurboNPUCommunicator = Turbo
        modules["vllm_ascend.platform"].NPUPlatform = Platform
        context = patch.dict(sys.modules, modules)
        context.start()
        self.addCleanup(context.stop)
        self.base, self.worker = modules[base], modules[worker]
        self.native, self.turbo, self.platform = Native, Turbo, Platform

    def test_direct_constructor_and_platform_factory(self):
        register_communicator()
        self.assertIs(type(self.worker.NPUCommunicator()), self.turbo)
        self.assertIs(self.base.NPUCommunicator, self.turbo)
        self.assertEqual(self.platform.get_device_communicator_cls(), TURBO_COMMUNICATOR)
        self.assertIs(sys.modules["other_plugin"].NPUCommunicator, self.native)

    def test_repeat_registration_updates_late_worker(self):
        register_communicator()
        late = ModuleType("vllm_ascend.patch.worker.late")
        late.NPUCommunicator = self.native
        sys.modules[late.__name__] = late
        register_communicator()
        self.assertIs(late.NPUCommunicator, self.turbo)
        self.assertIs(self.turbo.__base__, self.native)

    def test_conflicting_worker_is_not_overwritten(self):
        self.worker.NPUCommunicator = object
        with self.assertRaisesRegex(RuntimeError, "conflicting NPUCommunicator"):
            register_communicator()
        self.assertIs(self.worker.NPUCommunicator, object)
