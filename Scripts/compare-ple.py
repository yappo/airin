"""Compare SSD embedding rows and the residual after the dilated PLE convolution."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from omlx.utils.model_loading import maybe_apply_pre_load_patches

TOKENS = [248045, 9312, 26, 1221, 912, 17, 248044, 248044, 123, 935, 17, 248046]

def main():
    root = Path(sys.argv[1]).resolve()
    maybe_apply_pre_load_patches(str(root), SimpleNamespace(qwen4_ple_ssd_offload=True, mtp_enabled=False), for_vlm=True)
    from mlx_vlm.utils import load_model
    text = load_model(root, lazy=True).language_model
    ple = text.model.layers[1].ple
    lookup, convolution = text.make_cache()[1], text.make_cache()[1]
    rows = []
    for token in TOKENS:
        ids = mx.array([[token]], dtype=mx.int32)
        x = mx.tile(text.model.embed_tokens(ids), (1, 1, 4))
        embedded = ple.ple_embedding(ids, lookup)
        outgoing = x + ple(x, ids, convolution, None)
        rows.extend(np.array(a.astype(mx.float32)).reshape(-1) for a in (embedded, outgoing))
    cli = Path(".build/release/qwen-agent").resolve()
    native = json.loads(subprocess.check_output([cli, "ple", root, json.dumps(TOKENS)]))
    if len(native) != len(rows): raise ValueError("Incorrect number of PLE outputs")
    for i, token in enumerate(TOKENS):
        embedding = np.array(native[2*i], dtype=np.float32)
        np.testing.assert_array_equal(embedding, rows[2*i])
        ref = rows[2*i+1]
        relative = np.linalg.norm(np.array(native[2*i+1]) - ref) / max(np.linalg.norm(ref), 1e-20)
        print(f"position {i}, token {token}: embedding exact; residual relative L2 {relative:.6f}", flush=True)
        if not np.isfinite(relative) or relative > 0.001: raise ValueError("PLE residual differs")

if __name__ == "__main__": main()
