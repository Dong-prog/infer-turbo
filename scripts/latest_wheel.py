# SPDX-License-Identifier: Apache-2.0
"""Mirror a verified GitHub Release, or install the fixed-name wheel from a single snapshot."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "NAIE-lab/infer-turbo"
ALIAS = "infer_turbo.whl"
MANIFEST = "manifest.json"


def check_wheel(data, manifest):
    name = manifest["filename"]
    if not re.fullmatch(r"infer_turbo-[0-9][A-Za-z0-9_.+!]*-py3-none-any\.whl", name):
        raise ValueError(f"Unexpected wheel filename: {name}")
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("Wheel SHA-256 mismatch")


def api(path, *options):
    return subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}", *options])


def sync(directory):
    # Re-read Releases after acquiring the workflow lock, even for an old rerun.
    pages = json.loads(api("releases?per_page=100", "--paginate", "--slurp"))
    releases = (
        r for page in pages for r in page
        if not r["draft"] and not r["prerelease"]
        and re.fullmatch(r"v[0-9.]+-infer-turbo-v[0-9].*", r["tag_name"])
    )
    release = max(releases, key=lambda r: (r["published_at"], r["id"]), default=None)
    if not release:
        return
    current = json.loads((directory / MANIFEST).read_bytes())
    if (release["published_at"], release["id"]) <= (current["published_at"], current.get("id", 0)):
        return
    tag = release["tag_name"]
    version = tag.split("-infer-turbo-v", 1)[1]
    filename = f"infer_turbo-{version}-py3-none-any.whl"
    assets = [a for a in release["assets"] if a["name"] == filename and a["state"] == "uploaded"]
    if len(assets) != 1:
        raise ValueError(f"Expected one uploaded {filename} in {tag}")
    asset = assets[0]
    manifest = {
        "filename": filename,
        "sha256": asset["digest"].removeprefix("sha256:"),
        "source": tag,
        "published_at": release["published_at"],
        "id": release["id"],
    }
    data = api(f"releases/assets/{asset['id']}", "-H", "Accept: application/octet-stream")
    check_wheel(data, manifest)
    (directory / ALIAS).write_bytes(data)
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {filename} from {tag}")


def install():
    with tempfile.TemporaryDirectory() as temp:
        # One shallow clone pins both files to the same commit during a concurrent update.
        subprocess.run(
            ["git", "clone", "--quiet", "--depth=1", "--branch", "wheel",
             f"https://github.com/{REPO}.git", temp],
            check=True,
        )
        directory = Path(temp) / "latest"
        manifest = json.loads((directory / MANIFEST).read_bytes())
        wheel = directory / ALIAS
        check_wheel(wheel.read_bytes(), manifest)
        target = wheel.rename(directory / manifest["filename"])
        print(f"Installing {target.name} from {manifest['source']}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(target)],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("install", help="Install into an existing compatible vLLM Ascend environment")
    commands.add_parser("sync", help="CI only: stage a new Release").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "install":
        install()
    else:
        sync(args.directory)
