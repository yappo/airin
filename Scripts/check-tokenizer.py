"""Compare the Swift byte-pair tokenizer and text chat prompt to the pinned Qwen implementation."""
import json
from pathlib import Path
import subprocess
import sys

from qwen_reference import load_tokenizer

root = Path(sys.argv[1]).resolve()
cli = Path(sys.argv[2] if len(sys.argv) > 2 else ".build/release/qwen-agent").resolve()
tokenizer = load_tokenizer(root)
samples = ["", "日本語/夏の写真 １２３.txt", "func test() {\n    print(\"<|im_end|>\")\n}\n",
           "e\u0301 👩🏽‍💻\n\n", "\r\n \t", "0004", "<tool_call></think>",
           "あ" * 10922, "ABabABCabcd" * 90, "e\u0301研修用資料" * 85, "-" * 4097, " " * 1025]
for sample in samples:
    reference = tokenizer.tokenize_segment(sample, allow_special=False)
    actual = json.loads(subprocess.check_output([cli, "tokenize", root, sample], text=True))
    assert actual == reference, (sample, actual, reference)
    reference = tokenizer.apply_chat_template([{"role": "user", "content": sample}],
                                              add_generation_prompt=True, tokenize=True)
    if isinstance(reference, dict) or hasattr(reference, "input_ids"):
        reference = reference["input_ids"]
    actual = json.loads(subprocess.check_output([cli, "chat-tokens", root, sample], text=True))
    assert actual == list(reference), (sample, actual, reference)
print(f"{len(samples)} raw and {len(samples)} chat inputs match the Qwen tokenizer")
fixture = json.loads(subprocess.check_output([cli,"tool-fixture",root,"Swiftで実装して"],text=True))
messages = [{"role":"system","content":fixture["system"]},{"role":"user","content":fixture["request"]},
    {"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"build","arguments":{}}}]},
    {"role":"tool","content":fixture["result"]}]
actual = tokenizer.apply_chat_template(messages,tools=[json.loads(s) for s in fixture["schemas"]],
    reasoning_effort="off",add_generation_prompt=True,tokenize=True)
if isinstance(actual,dict) or hasattr(actual,"input_ids"): actual=actual["input_ids"]
if list(actual)!=fixture["ids"]:
    mismatch = next((i for i,(a,b) in enumerate(zip(actual,fixture["ids"])) if a!=b),min(len(actual),len(fixture["ids"])))
    raise ValueError(f"tool transcript mismatch at {mismatch}: reference {list(actual)[mismatch:mismatch+20]}, native {fixture['ids'][mismatch:mismatch+20]}")
print(f"Tool schema, call, failure result and next assistant prefix match ({len(actual)} tokens)")

