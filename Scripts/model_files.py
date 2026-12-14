"""Read and verify the exact files used by the Swift engine."""

import hashlib
import json
from pathlib import Path

MANIFEST = json.loads((Path(__file__).resolve().parents[1] / "Sources" / "QwenEngine" / "model-manifest.json").read_text())


def check_file(path, entry):
    if not path.is_file():
        raise ValueError(f"Expected a regular model file: {path}")
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Incorrect size: {path}")


def verify_file(path, entry):
    check_file(path, entry)
    if "sha256" in entry:
        hasher = hashlib.sha256()
        expected = entry["sha256"]
    else:
        hasher = hashlib.sha1(f"blob {entry['bytes']}\0".encode())
        expected = entry["git_blob"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {path}")
