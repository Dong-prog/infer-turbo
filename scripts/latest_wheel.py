# SPDX-License-Identifier: Apache-2.0
"""Mirror a verified GitHub Release, or install its wheels from a single snapshot."""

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
OPERATOR_ALIAS = "infer_ops.whl"
MANIFEST = "manifest.json"


def check_wheel(data, manifest, *, operator=False):
    name = manifest["filename"]
    pattern = (r"infer_ops-[0-9][A-Za-z0-9_.+!]*(?:-[0-9][A-Za-z0-9_]*)?"
               r"-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+\.whl"
               if operator else r"infer_turbo-[0-9][A-Za-z0-9_.+!]*-py3-none-any\.whl")
    if not re.fullmatch(pattern, name):
        raise ValueError(f"Unexpected wheel filename: {name}")
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("Wheel SHA-256 mismatch")


def api(path, *options):
    return subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}", *options])


def download(asset, entry, *, operator=False):
    data = api(f"releases/assets/{asset['id']}", "-H", "Accept: application/octet-stream")
    check_wheel(data, entry, operator=operator)
    return data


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
    operators = [a for a in release["assets"] if a["name"].startswith("infer_ops-") and a["name"].endswith(".whl")]
    if operators:
        if len(operators) != 1 or operators[0]["state"] != "uploaded":
            raise ValueError(f"Expected one uploaded infer_ops wheel in {tag}")
        manifest["operator"] = {
            "filename": operators[0]["name"],
            "sha256": operators[0]["digest"].removeprefix("sha256:"),
        }
    data = download(asset, manifest)
    operator = download(operators[0], manifest["operator"], operator=True) if operators else None
    # Verify the entire snapshot before changing either alias.
    (directory / ALIAS).write_bytes(data)
    if operator is None:
        (directory / OPERATOR_ALIAS).unlink(missing_ok=True)
    else:
        (directory / OPERATOR_ALIAS).write_bytes(operator)
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {filename} from {tag}")


def install(with_infer_ops=False):
    with tempfile.TemporaryDirectory() as temp:
        # One shallow clone pins all files to the same commit during a concurrent update.
        subprocess.run(
            ["git", "clone", "--quiet", "--depth=1", "--branch", "wheel",
             f"https://github.com/{REPO}.git", temp],
            check=True,
        )
        directory = Path(temp) / "latest"
        manifest = json.loads((directory / MANIFEST).read_bytes())
        wheels = [(ALIAS, manifest)]
        if with_infer_ops:
            if not manifest.get("operator"):
                raise ValueError("This snapshot does not include an infer_ops wheel")
            wheels.append((OPERATOR_ALIAS, manifest["operator"]))
        targets = []
        for alias, entry in wheels:
            wheel = directory / alias
            if wheel.is_symlink() or not wheel.is_file():
                raise ValueError(f"Expected a local wheel file: {alias}")
            check_wheel(wheel.read_bytes(), entry, operator=alias == OPERATOR_ALIAS)
            targets.append(wheel.rename(directory / entry["filename"]))
        print(f"Installing {', '.join(t.name for t in targets)} from {manifest['source']}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--force-reinstall",
             *(str(t) for t in targets)],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    install_parser = commands.add_parser("install", help="Install into an existing compatible vLLM Ascend environment")
    install_parser.add_argument("--with-infer-ops", action="store_true", help="Require and install infer_ops too")
    commands.add_parser("sync", help="CI only: stage a new Release").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "install":
        install(with_infer_ops=args.with_infer_ops)
    else:
        sync(args.directory)
