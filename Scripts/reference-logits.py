"""Run only the oMLX oracle. Do not run this concurrently with the native decoder on 32 GB."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
p.add_argument("tokens", help="input token IDs as a JSON array")
p.add_argument("--output", required=True, type=Path)
p.add_argument("--layers", type=Path, help="Save the four residual streams after each layer for the final token")
p.add_argument("--greedy",type=Path,help="Save an autoregressive continuation as token IDs")
p.add_argument("--steps",type=int,default=32)
args = p.parse_args()
path = args.model.resolve()
ids = json.loads(args.tokens)
import mlx.core as mx
from omlx.utils.model_loading import maybe_apply_pre_load_patches

config = SimpleNamespace(qwen4_ple_ssd_offload=True, mtp_enabled=False)
maybe_apply_pre_load_patches(str(path), config, for_vlm=True)
from mlx_vlm.utils import load_model
model = load_model(path, lazy=True)
text = model.language_model
layers = []
if args.layers:
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer, _hc_write
    original = Qwen4ExpDecoderLayer.__call__
    def capture(self, *a, **kw):
        output = original(self,*a,**kw)
        if collecting:
            hidden = _hc_write(*output) if isinstance(output,tuple) else output
            layers.append(hidden[0,-1].astype(mx.float32))
        return output
    Qwen4ExpDecoderLayer.__call__ = capture
cache = text.make_cache()
for position, token in enumerate(ids):
    collecting = position == len(ids)-1
    output = text(mx.array([[token]],dtype=mx.int32),cache=cache)
    mx.eval(output.logits)
logits = output.logits[0,-1].astype(mx.float32)
mx.eval(logits)
top = mx.argsort(-logits)[:20].tolist()
args.output.parent.mkdir(parents=True, exist_ok=True)
mx.save(str(args.output), logits)
if args.layers: mx.save(str(args.layers),mx.stack(layers))
print(json.dumps({"tokens": ids, "top": [[i, logits[i].item()] for i in top], "peak_bytes": mx.get_peak_memory()}))
if args.greedy:
    collecting = False
    layers.clear()
    suffix = []
    for _ in range(args.steps):
        next_id = mx.argmax(logits).item()
        if next_id in (248044,248046): break
        suffix.append(next_id)
        logits = text(mx.array([[next_id]],dtype=mx.int32),cache=cache).logits[0,-1].astype(mx.float32)
    args.greedy.write_text(json.dumps(suffix))

