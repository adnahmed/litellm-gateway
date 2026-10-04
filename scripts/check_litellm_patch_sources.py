"""Refuse to patch an unrecognized LiteLLM tree, and verify the final tree.

This uses distribution metadata/find_spec, not ``import litellm``: checking
source identity must not initialize the gateway or fetch a model catalog.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path


def check_sources(root: Path, manifest_path: Path, phase: str, version: str) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if version != manifest["version"]:
        raise RuntimeError(f"Expected LiteLLM {manifest['version']}; found {version}. Do not bypass the source guard.")
    errors = []
    for name, identities in manifest["files"].items():
        path = root / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
        if actual != identities[phase]:
            errors.append(f"{name}: expected {identities[phase]}, found {actual}")
    for name, expected in manifest["patches"].items():
        # Git/PowerShell may check text out as CRLF; GNU patch strips those CRs.
        data = (manifest_path.parent / name).read_bytes().replace(b"\r\n", b"\n")
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            errors.append(f"Patch changed: {name}: expected {expected}, found {actual}")
    if errors:
        raise RuntimeError(
            f"LiteLLM source verification ({phase}) FAILED. The image or patches differ from the verified input.\n"
            + "\n".join(errors)
            + f"\nExpected base image: {manifest['image']}\nDo not increase fuzz or ignore a failed patch."
        )
    print(f"Verified {phase} hashes for {len(manifest['files'])} LiteLLM source files and {len(manifest['patches'])} patches", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("before", "after"))
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.find_spec("litellm")
    if spec is None or spec.origin is None:
        raise SystemExit("LiteLLM is not installed; no patch was attempted")
    try:
        check_sources(Path(spec.origin).parent, args.manifest, args.phase, importlib.metadata.version("litellm"))
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
