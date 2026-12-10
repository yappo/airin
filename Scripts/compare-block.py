"""Compare native Metal's mixed residual input and recurrent output to the pinned oMLX layer."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import subprocess
import numpy as np
import mlx.core as mx
from mlx import nn
from omlx.utils.model_loading import maybe_apply_pre_load_patches

directory = Path(sys.argv[1]).resolve()
settings = SimpleNamespace(qwen4_ple_ssd_offload=True,mtp_enabled=False)
maybe_apply_pre_load_patches(str(directory),settings,for_vlm=True)
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedResidual,Qwen4ExpGatedDeltaNet,Qwen4ExpAttention,QSAKVCache,TextConfig
from mlx_vlm.models.cache import ArraysCache
cfg = json.loads((directory/"config.json").read_text())
config = TextConfig.from_dict(cfg["text_config"])
mix = Qwen4ExpGatedResidual(config)
all_weights = mx.load(str(directory/"block.safetensors"))
recurrent = any(".linear_attn." in k for k in all_weights)
layer = 0 if recurrent else 3
module = Qwen4ExpGatedDeltaNet(config) if recurrent else Qwen4ExpAttention(config)
def load(mod, name):
    prefix = f"language_model.model.layers.{layer}."+name+"."
    weights = {key[len(prefix):]:w for key,w in all_weights.items() if key.startswith(prefix)}
    def predicate(path,m):
        if path+".scales" not in weights: return False
        q = cfg["quantization"].get(prefix+path,cfg["quantization"])
        return {k:q[k] for k in ("bits","group_size","mode")}
    nn.quantize(mod,class_predicate=predicate)
    mod.load_weights(list(weights.items()))
    mod.eval()
load(mix,"attn_hyper_connection"); load(module,"linear_attn" if recurrent else "self_attn")
steps = int(sys.argv[2]) if len(sys.argv)>2 else 4
if not 1<=steps<=32768: raise ValueError("Expected 1 to 32768 positions")
positions = list(range(steps)) if steps<=16 else sorted({i for i in (0, 2047, 2048, 2051, 2052, steps-1) if i<steps})
columns = np.arange(8192,dtype=np.int32)
cache = ArraysCache(2) if recurrent else QSAKVCache()
reference = [[],[],[]]
for step in range(steps):
    row = ((columns*13+step*7)%61-30).astype(np.float32)/128
    mixed,_,gate = mix(mx.array(row).astype(mx.bfloat16).reshape(1,1,8192))
    branch = module(mixed,cache=cache)
    mx.eval(branch)
    if step not in positions: continue
    for group,value in zip(reference,(mixed,gate,branch)):
        group.append(np.array(value.astype(mx.float32)).reshape(-1))
cli = Path(".build/release/qwen-agent").resolve()
native = json.loads(subprocess.check_output([cli,"recurrent" if recurrent else "attention",directory,str(steps),json.dumps(positions)],text=True))
for n,t in enumerate(positions):
    for i,label in enumerate(("mixed","injection","delta" if recurrent else "attention")):
        actual = np.array(native[n*3+i])
        ref = reference[i][n].reshape(-1)
        err = np.linalg.norm(actual-ref) / max(np.linalg.norm(ref),1e-8)
        print(f"token {t} {label}: relative L2 {err:.6f}, max abs {np.max(np.abs(actual-ref)):.6f}",flush=True)
        # Covers the measured 4,096-token baseline on the M4, while catching
        # a change in BF16 reduction order or a prematurely rounded mixer.
        tolerance = 0.004 if label in ("attention","delta") else 0.0002
        if not np.isfinite(err) or err > tolerance: raise ValueError(f"Numerical mismatch in {label}: {err}")

