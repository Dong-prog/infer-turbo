# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import latest_wheel as mirror


class TestLatestWheel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.alias = self.directory / mirror.ALIAS
        self.operator = self.directory / mirror.OPERATOR_ALIAS
        self.asset = {
            "id": 3, "name": "infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl",
            "state": "uploaded", "digest": "sha256:" + hashlib.sha256(b"ops").hexdigest(),
        }
        self.manifest = self.directory / mirror.MANIFEST
        self.alias.write_bytes(b"original")
        self.manifest.write_text('{"published_at":"2026-12-14T00:00:00Z"}')
        self.release = {
            "id": 1, "draft": False, "prerelease": False,
            "tag_name": "v0.30.0-infer-turbo-v0.2.4",
            "published_at": "2026-12-15T00:00:00Z",
            "assets": [{
                "id": 2, "name": "infer_turbo-0.2.4-py3-none-any.whl",
                "state": "uploaded", "digest": "sha256:" + hashlib.sha256(b"new").hexdigest(),
            }],
        }

    @patch.object(mirror, "api")
    def test_official_release_replaces_seed_once_even_at_same_version(self, api):
        pages = json.dumps([[dict(self.release, draft=True, id=3)], [self.release]])
        api.side_effect = [pages, b"new", pages]
        mirror.sync(self.directory)
        mirror.sync(self.directory)
        self.assertEqual(api.call_count, 3)
        self.assertEqual(self.alias.read_bytes(), b"new")
        self.assertEqual(json.loads(self.manifest.read_bytes())["source"], self.release["tag_name"])
        self.assertEqual(list(self.directory.glob("*.whl")), [self.alias])

    @patch.object(mirror, "api")
    def test_skip_older_and_unpublished(self, api):
        api.return_value = json.dumps([[
            dict(self.release, published_at="2026-12-13T00:00:00Z"),
            dict(self.release, prerelease=True), dict(self.release, draft=True),
            dict(self.release, tag_name="unrelated"),
        ]])
        mirror.sync(self.directory)
        api.assert_called_once()
        self.assertEqual(self.alias.read_bytes(), b"original")

    @patch.object(mirror, "api")
    def test_bad_digest_or_missing_asset_preserves_previous_snapshot(self, api):
        old = self.manifest.read_bytes()
        for release in (self.release, dict(self.release, assets=[])):
            api.side_effect = [json.dumps([[release]]), b"bad"]
            with self.assertRaises(ValueError):
                mirror.sync(self.directory)
            self.assertEqual(self.alias.read_bytes(), b"original")
            self.assertEqual(self.manifest.read_bytes(), old)

    def test_reject_path_in_manifest(self):
        with self.assertRaises(ValueError):
            mirror.check_wheel(b"", {"filename": "../infer_turbo-1-py3-none-any.whl"})

    def dual_release(self):
        self.release["id"] += 1
        self.release["published_at"] = "2026-12-17T00:00:00Z"
        self.release["tag_name"] = "v0.30.0-infer-turbo-v0.2.6"
        self.release["assets"][0]["name"] = "infer_turbo-0.2.6-py3-none-any.whl"
        self.release["assets"].append(self.asset)

    @patch.object(mirror, "api")
    def test_dual_release_then_return_to_single_wheel(self, api):
        self.dual_release()
        pages = json.dumps([[self.release]])
        api.side_effect = [pages, b"new", b"ops"]
        mirror.sync(self.directory)
        manifest = json.loads(self.manifest.read_bytes())
        self.assertEqual(manifest["filename"], "infer_turbo-0.2.6-py3-none-any.whl")
        self.assertEqual(manifest["operator"], {
            "filename": self.asset["name"], "sha256": hashlib.sha256(b"ops").hexdigest(),
        })
        self.assertEqual(self.operator.read_bytes(), b"ops")
        self.release["assets"].pop()
        # Editing an existing release must not change a published snapshot.
        api.side_effect = [json.dumps([[self.release]])]
        mirror.sync(self.directory)
        self.assertEqual(json.loads(self.manifest.read_bytes()), manifest)
        self.assertEqual(self.operator.read_bytes(), b"ops")
        self.release["id"] += 1
        self.release["tag_name"] = "v0.30.0-infer-turbo-v0.2.7"
        self.release["assets"][0]["name"] = "infer_turbo-0.2.7-py3-none-any.whl"
        api.side_effect = [json.dumps([[self.release]]), b"new"]
        mirror.sync(self.directory)
        self.assertFalse(self.operator.exists())
        self.assertNotIn("operator", json.loads(self.manifest.read_bytes()))

    @patch.object(mirror, "api")
    def test_bad_operator_preserves_previous_snapshot(self, api):
        self.operator.write_bytes(b"original operator")
        old = self.manifest.read_bytes()
        for ops in ([self.asset, dict(self.asset, id=4)], [dict(self.asset, state="new")],
                    [dict(self.asset, name="infer_ops-1/evil.whl")], [self.asset]):
            release = dict(self.release, assets=self.release["assets"] + ops)
            api.side_effect = [json.dumps([[release]]), b"new", b"bad"]
            with self.assertRaises(ValueError):
                mirror.sync(self.directory)
            self.assertEqual(self.alias.read_bytes(), b"original")
            self.assertEqual(self.operator.read_bytes(), b"original operator")
            self.assertEqual(self.manifest.read_bytes(), old)

    def fake_run(self, command, *, check):
        self.assertTrue(check)
        if command[0] == "git":
            self.assertEqual(command[1], "clone")
            shutil.copytree(self.directory, Path(command[-1]) / "latest")
            return
        self.assertEqual(command[1:4], ["-m", "pip", "install"])
        for flag in ("--no-index", "--no-deps", "--force-reinstall"):
            self.assertIn(flag, command)
        self.installs.append({Path(arg).name: Path(arg).read_bytes() for arg in command if arg.endswith(".whl")})

    @patch.object(mirror, "api")
    def test_install_defaults_to_plugin_and_can_require_both_in_one_call(self, api):
        self.installs = []
        plugin = {self.release["assets"][0]["name"]: b"new"}
        api.side_effect = [json.dumps([[self.release]]), b"new"]
        mirror.sync(self.directory)
        with patch.object(mirror.subprocess, "run", self.fake_run):
            mirror.install()
            with self.assertRaisesRegex(ValueError, "infer_ops"):
                mirror.install(with_infer_ops=True)
            self.dual_release()
            api.side_effect = [json.dumps([[self.release]]), b"new", b"ops"]
            mirror.sync(self.directory)
            mirror.install()
            mirror.install(with_infer_ops=True)
        newer = {"infer_turbo-0.2.6-py3-none-any.whl": b"new"}
        self.assertEqual(self.installs, [plugin, newer, {**newer, self.asset["name"]: b"ops"}])

    @patch.object(mirror, "api")
    def test_install_rejects_bad_pair_before_pip(self, api):
        self.installs = []
        self.dual_release()
        api.side_effect = [json.dumps([[self.release]]), b"new", b"ops"]
        mirror.sync(self.directory)
        with patch.object(mirror.subprocess, "run", self.fake_run):
            for wheel in (self.alias, self.operator):
                data = wheel.read_bytes()
                wheel.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    mirror.install(with_infer_ops=True)
                wheel.write_bytes(data)
            manifest = json.loads(self.manifest.read_bytes())
            for name in ("../" + self.asset["name"], "infer_ops-1/evil.whl", manifest["filename"]):
                manifest["operator"]["filename"] = name
                self.manifest.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "filename"):
                    mirror.install(with_infer_ops=True)
            self.operator.unlink()
            with self.assertRaisesRegex(ValueError, "infer_ops"):
                mirror.install(with_infer_ops=True)
        self.assertEqual(self.installs, [])
