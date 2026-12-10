"""Compare saved final-token residuals and logits, retaining ranked token IDs."""
import json
from pathlib import Path
import sys
import numpy as np
native, reference = sys.argv[1:3]
n = np.fromfile(native+".layers.f32",dtype="<f4").reshape(40,8192)
r = np.load(reference+".layers.npy").reshape(n.shape)
def metrics(x,y):
    return float(np.linalg.norm(x-y)/max(1e-20,np.linalg.norm(y))),float(np.max(np.abs(x-y)))
for i in range(40):
    rel,worst = metrics(n[i],r[i])
    print(f"layer {i:2}: relative L2 {rel:.5f}, max abs {worst:.5f}")
n = np.fromfile(native+".logits.f32",dtype="<f4")
r = np.load(reference+".logits.npy")
if n.shape!=r.shape or not np.isfinite(n).all(): raise ValueError("Invalid native logits")
top_native,top_ref = np.argsort(-n)[:10],np.argsort(-r)[:10]
print(json.dumps({"native_top10":top_native.tolist(),"reference_top10":top_ref.tolist(),
                  "top10_overlap":len(set(top_native)&set(top_ref)),"errors":metrics(n,r)}))
if top_native[0]!=top_ref[0]: raise SystemExit("Greedy next token differs")

