"""Check the native Metal affine kernels against MLX using actual checkpoint rows."""
import json
from pathlib import Path
import subprocess
import sys
import mlx.core as mx
import numpy as np

directory = Path(sys.argv[1])
cli = Path(sys.argv[2] if len(sys.argv) > 2 else ".build/release/qwen-agent").resolve()
weights = mx.load(str(directory / "sample.safetensors"))
quant = json.loads((directory / "config.json").read_text())["quantization"]
for key in sorted(weights):
    if not key.endswith(".weight"):
        continue
    name = key.removesuffix(".weight")
    options = quant.get(name, quant)
    bits, group = options["bits"], options["group_size"]
    w = weights[key]
    x = mx.array([(i % 17 - 8) / 32 for i in range(w.shape[1] * 32 // bits)])[None]
    expected = mx.quantized_matmul(x, w, scales=weights[name + ".scales"].astype(mx.float32),
        biases=weights[name + ".biases"].astype(mx.float32), bits=bits, group_size=group)
    actual = json.loads(subprocess.check_output([cli, "projection", directory, name], text=True))
    ref = np.array(expected)[0]
    err = np.max(np.abs(np.asarray(actual) - ref))
    print(f"{bits}-bit {name}: {len(actual)} rows, max absolute error {err:.8g}", flush=True)
    np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-5)
    row = json.loads(subprocess.check_output([cli, "row", directory, name, "0"], text=True))
    ref_row = mx.dequantize(w[:1], scales=weights[name+".scales"][:1], biases=weights[name+".biases"][:1], group_size=group, bits=bits)
    np.testing.assert_array_equal(np.array(row,dtype=np.float32), np.array(ref_row.astype(mx.float32))[0])

