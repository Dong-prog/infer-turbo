# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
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
