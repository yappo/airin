"""Execute oMLX and Swift+Metal serially with identical prompt IDs and greedy decoding."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from qwen_reference import load_tokenizer

p = argparse.ArgumentParser()
p.add_argument("model",type=Path)
p.add_argument("output",type=Path)
p.add_argument("--prompt",default="Swiftのforループで1から5までを表示するコードを書いてください。")
p.add_argument("--steps",type=int,default=32)
args = p.parse_args()
if not 1 <= args.steps <= 512: p.error("steps must be 1 to 512")
root = args.model.resolve()
out = args.output
out.mkdir(parents=True,exist_ok=True)
tok = load_tokenizer(root)
tokens = tok.apply_chat_template([{"role":"user","content":args.prompt}],tokenize=True,add_generation_prompt=True,reasoning_effort="off")
if isinstance(tokens,dict) or hasattr(tokens,"input_ids"): tokens=tokens["input_ids"]
ids = json.dumps(list(tokens))
(out/"input.json").write_text(ids)
subprocess.run([sys.executable,Path(__file__).with_name("reference-logits.py"),root,ids,
                "--output",out/"reference.npy","--greedy",out/"reference.json","--steps",str(args.steps)],check=True)
with (out/"native.json").open("w") as target:
    subprocess.run([Path(".build/release/qwen-agent").resolve(),"continuation",root,ids,str(args.steps)],stdout=target,check=True)
native,ref = [json.loads((out/f).read_text()) for f in ("native.json","reference.json")]
equal = next((i for i,(a,b) in enumerate(zip(native,ref)) if a!=b),min(len(native),len(ref)))
print(json.dumps({"matching_prefix":equal,"native_ids":native,"reference_ids":ref,
                  "native_text":tok.decode(native),"reference_text":tok.decode(ref)},ensure_ascii=False))
if native!=ref: raise SystemExit("Greedy continuations diverged")

