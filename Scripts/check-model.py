"""Verify the exact model revision, including the SHA-256 of every LFS shard."""
import hashlib
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
manifest = json.loads(Path(__file__).with_name("model-manifest.json").read_text())
for entry in manifest["files"]:
    path = directory / entry["name"]
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Incorrect size: {path}")
    if "sha256" in entry:
        with path.open("rb") as stream:
            hasher = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                hasher.update(chunk)
            digest = hasher.hexdigest()
        expected = entry["sha256"]
    else:
        data = path.read_bytes()
        digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        expected = entry["git_blob"]
    if digest != expected:
        raise ValueError(f"Digest mismatch: {path}")
    print("verified", path.name, flush=True)

