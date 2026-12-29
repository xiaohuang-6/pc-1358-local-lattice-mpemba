#!/usr/bin/env python3
"""Build or verify SHA-256 manifest.json for PC-1358."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from common import REPO_ROOT


def compute_files(repo: Path) -> dict[str, dict[str, object]]:
    files: dict[str, dict[str, object]] = {}
    for p in sorted(repo.rglob("*")):
        if (
            not p.is_file()
            or ".git" in p.parts
            or p.name == "manifest.json"
            or p.suffix == ".pyc"
            or "__pycache__" in p.parts
        ):
            continue
        raw = p.read_bytes()
        files[str(p.relative_to(repo))] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return files


def build_manifest(repo: Path = REPO_ROOT) -> int:
    files = compute_files(repo)
    data = {"schema": "pc-manifest/1", "problem": "PC-001358", "files": files}
    (repo / "manifest.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return len(files)


def verify_manifest(repo: Path = REPO_ROOT) -> int:
    mp = repo / "manifest.json"
    if not mp.is_file():
        raise AssertionError("manifest.json is missing")
    data = json.loads(mp.read_text(encoding="utf-8"))
    if data.get("schema") != "pc-manifest/1" or data.get("problem") != "PC-001358":
        raise AssertionError("manifest.json header mismatch")
    expected = data["files"]
    actual = compute_files(repo)
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    if missing:
        raise AssertionError(f"manifest missing files: {sorted(missing)}")
    if extra:
        raise AssertionError(f"manifest extra untracked files: {sorted(extra)}")
    for rel, meta in sorted(expected.items()):
        if actual[rel]["bytes"] != meta["bytes"] or actual[rel]["sha256"] != meta["sha256"]:
            raise AssertionError(f"manifest SHA-256 mismatch for {rel}")
    return len(expected)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        n = verify_manifest(REPO_ROOT)
        print(f"MANIFEST_OK={n}")
    else:
        n = build_manifest(REPO_ROOT)
        print(f"MANIFEST_BUILT={n}")


if __name__ == "__main__":
    main()
