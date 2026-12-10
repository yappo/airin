"""Compare the routed and shared MoE output on real selected expert planes."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import json
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from omlx.utils.model_loading import maybe_apply_pre_load_patches

root = Path(sys.argv[1]).resolve()
maybe_apply_pre_load_patches(str(root),SimpleNamespace(qwen4_ple_ssd_offload=True,mtp_enabled=False),for_vlm=True)
from mlx_vlm.models.qwen4_exp.language import TextConfig,Qwen3_5MoeSparseMoeBlock
cfg = json.loads((root/"config.json").read_text())
prefix = "language_model.model.layers.0.mlp."
weights = {k.removeprefix(prefix):v for k,v in mx.load(str(root/"block.safetensors")).items()}
experts = set(json.loads((root/"selected-experts.json").read_text()))
model = Qwen3_5MoeSparseMoeBlock(TextConfig.from_dict(cfg["text_config"]))
def quant(path,m):
    if path+".scales" not in weights: return False
    q=cfg["quantization"].get(prefix+path,cfg["quantization"])
    return {k:q[k] for k in ("bits","group_size","mode")}
nn.quantize(model,class_predicate=quant); model.load_weights(list(weights.items())); model.eval()
native = json.loads(subprocess.check_output([Path(".build/release/qwen-agent").resolve(),"experts",root,"4"],text=True))
for t in range(4):
    x=mx.array([[((i*13+t*7)%61-30)/128 for i in range(2048)]],dtype=mx.bfloat16)
    scores=mx.softmax(model.gate(x),precise=True)
    reference_order=mx.argpartition(scores,kth=-8,axis=-1)[0,-8:].tolist()
    native_order=list(map(int,native[2*t]))
    ids=set(reference_order)
    chosen=set(native_order)
    if not ids.issubset(experts) or not chosen.issubset(experts): raise ValueError(f"Missing expert planes: native {sorted(chosen-experts)}, reference {sorted(ids-experts)}; native {sorted(chosen)}, reference {sorted(ids)}")
    ref=np.array(model(x).astype(mx.float32))[0]
    err=np.linalg.norm(native[2*t+1]-ref)/np.linalg.norm(ref)
    print(f"token {t}: expert overlap {len(ids&chosen)}/8, relative L2 {err:.6f}, reference {sorted(ids)}, native {sorted(chosen)}",flush=True)
    if native_order!=reference_order or not np.isfinite(err) or err>0.001: raise ValueError("Expert routing order or output differs")

