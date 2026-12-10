"""Extract real weights for the first attention branch without loading a whole model."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import sys
from urllib.request import Request, urlopen

root, out = map(Path,sys.argv[1:3])
moe = len(sys.argv) > 3 and sys.argv[3] == "moe"
hashes = len(sys.argv) > 3 and sys.argv[3] == "ngram"
layer = 0 if len(sys.argv)<4 or moe or hashes else int(sys.argv[3])
out.mkdir(parents=True,exist_ok=True)
manifest = json.loads(Path(__file__).with_name("model-manifest.json").read_text())
entries = {e["name"]:e for e in manifest["files"]}
index = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
prefix = f"language_model.model.layers.{layer}."
names = [k for k in index if k.startswith((prefix+"attn_hyper_connection.", prefix+("self_attn." if layer%4==3 else "linear_attn.")))]
if moe: names = [k for k in index if k.startswith(prefix+"mlp.")]
if hashes: names = [k for k in index if k.startswith("language_model.") and k.endswith(("ple_embedding.layer_multipliers","ple_embedding.ngram_heads_vocab_sizes","ple_embedding.ngram_heads_offsets"))]

def read(file, start, count):
    path = root/file
    if not path.exists():
        files = list((root/".cache/huggingface/download").glob("*."+entries[file]["sha256"]+".*.incomplete"))
        path = files[0] if files else path
    if path.exists() and path.stat().st_size >= start+count:
        with path.open("rb") as f:
            try: hole = os.lseek(f.fileno(),start,os.SEEK_HOLE)
            except OSError: hole = 0
            if hole >= start+count:
                f.seek(start)
                return f.read(count)
    end = start + count - 1
    request = Request("https://huggingface.co/"+manifest["model"]+"/resolve/"+manifest["revision"]+f"/{file}?range={start}-{end}",headers={"Range":f"bytes={start}-{end}"})
    with urlopen(request,timeout=180) as response:
        if response.status!=206 or response.headers["Content-Range"]!=f"bytes {start}-{end}/{entries[file]['bytes']}": raise ValueError("Wrong byte range")
        data = response.read(count+1)
        if len(data)!=count: raise ValueError("Incomplete response")
        return data
headers = {}
for file in set(index[n] for n in names):
    length = struct.unpack("<Q",read(file,0,8))[0]
    headers[file] = (8+length,json.loads(read(file,8,length)))
def describe(name):
    start,h = headers[index[name]]
    spec = h[name]
    lo,hi = spec["data_offsets"]
    return spec,start+lo,hi-lo

experts = []
if moe:
    import numpy as np
    from mlx import core as mx
    key = prefix+"mlp.gate.weight"
    spec,start,count = describe(key)
    gate = np.frombuffer(read(index[key],start,count),dtype="<u2").astype(np.uint32)
    gate = mx.array((gate<<16).view(np.float32).reshape(256,2048)).astype(mx.bfloat16)
    x = mx.array([[((i*13+t*7)%61-30)/128 for i in range(2048)] for t in range(4)]).astype(mx.bfloat16)
    probs = mx.softmax(x @ gate.T,precise=True)
    experts = sorted(set(mx.argsort(-probs,axis=-1)[:,:16].flatten().tolist()))
    (out/"selected-experts.json").write_text(json.dumps(experts))

offset=0;header={};segments=[]
for name in names:
    spec,start,size=describe(name)
    header[name]=dict(spec,data_offsets=[offset,offset+size])
    if moe and ".switch_mlp." in name:
        stride=size//spec["shape"][0]
        for expert in experts: segments.append((index[name],start+stride*expert,stride,offset+stride*expert))
    else: segments.append((index[name],start,size,offset))
    offset+=size
raw=json.dumps(header).encode()
raw+=b" "*((3-len(raw))%8)
base=8+len(raw)
with (out/"block.safetensors").open("w+b") as f:
    f.write(struct.pack("<Q",len(raw))+raw);f.flush();f.truncate(base+offset)
    def transfer(segment):
        file,start,size,offset=segment
        data=read(file,start,size)
        if os.pwrite(f.fileno(),data,base+offset)!=size: raise OSError("Short write")
    with ThreadPoolExecutor(max_workers=6) as pool: list(pool.map(transfer,segments))
(out/"config.json").write_bytes((root/"config.json").read_bytes())
(out/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{k:"block.safetensors" for k in names}}))
print(f"{len(names)} tensors, {sum(s[2] for s in segments)} populated bytes, {len(experts)} selected expert planes")
