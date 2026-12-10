"""Fetch real rows (not entire shards) for an early Metal vs MLX projection check."""
import json
import re
import struct
import sys
from pathlib import Path
from urllib.request import Request, urlopen

REV = "b2ba2a33a33b9885ec2795ad418bcf54735499d1"
BASE = f"https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/resolve/{REV}"
root, target = map(Path, sys.argv[1:3])
target.mkdir(parents=True, exist_ok=True)
config = json.loads((root / "config.json").read_text())
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
headers = {}
def fetch(file, lo, hi):
    path = root / file
    if path.exists():
        with path.open("rb") as f:
            f.seek(lo)
            return f.read(hi - lo)
    request = Request(f"{BASE}/{file}?bytes={lo}-{hi-1}", headers={"Range": f"bytes={lo}-{hi-1}"})
    with urlopen(request, timeout=60) as response:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/\d+", response.headers.get("Content-Range",""))
        if response.status != 206 or not match or tuple(map(int,match.groups())) != (lo,hi-1):
            raise RuntimeError("Unexpected byte range for " + file)
        data = response.read(hi-lo+1)
    if len(data) != hi-lo:
        raise RuntimeError("Incomplete byte range")
    return data
def tensor(name):
    file = index[name]
    if file not in headers:
        size = struct.unpack("<Q", fetch(file,0,8))[0]
        headers[file] = (8+size,json.loads(fetch(file,8,8+size)))
    start, tensors = headers[file]
    t = tensors[name]
    shape = t["shape"]
    rows = min(16,shape[-2])
    stride = (t["data_offsets"][1]-t["data_offsets"][0]) // (shape[-2] * (shape[0] if len(shape)==3 else 1))
    pos = start + t["data_offsets"][0]
    return t["dtype"], [rows, shape[-1]], fetch(file,pos,pos+rows*stride)

# Store the small subset using the same safetensors header conventions, including BF16.
selected = {}
found = set()
for name in index:
    if not name.startswith("language_model.") or not name.endswith(".scales"):
        continue
    prefix = name.removesuffix(".scales")
    quant = config["quantization"].get(prefix, config["quantization"])
    kind = (quant["bits"], quant["group_size"])
    if kind in found:
        continue
    for suffix in [".weight",".scales",".biases"]:
        selected[prefix+suffix] = tensor(prefix+suffix)
    found.add(kind)
    if len(found) == 5:
        break
assert found == {(4,32),(4,64),(6,64),(8,64),(8,128)}, found
manifest, offset = {}, 0
for name,(dtype,shape,raw) in selected.items():
    manifest[name] = {"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+len(raw)]}
    offset += len(raw)
header = json.dumps(manifest).encode()
header += b" " * (-len(header)%8)
shard = "sample.safetensors"
with (target/shard).open("wb") as out:
    out.write(struct.pack("<Q",len(header)) + header)
    for _,_,raw in selected.values(): out.write(raw)
(target/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{k:shard for k in selected}}))
(target/"config.json").write_text(json.dumps(config))
for name in selected:
    if name.endswith(".weight"): print(name.removesuffix(".weight"))

