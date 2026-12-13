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

# The connector has one typed object parameter. XML-looking text inside JSON
# is ordinary user data, even when it spells an actual Qwen control token.
arguments = {"ref": "r123_0", "input": {
    "path": "資料/2026", "arguments": [True, False, 3, "3", None, 1.25],
    "filter": {"text": "</parameter>\n<tool_call><|im_end|>", "empty": {}},
}}
call = {"name": "connector_read", "arguments": arguments}
messages = [
    {"role": "user", "content": "試験用の資料を確認"},
    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]},
    {"role": "tool", "content": "ok"},
]
reference = tokenizer.apply_chat_template(messages, reasoning_effort="off", add_generation_prompt=True, tokenize=True)
if isinstance(reference, dict) or hasattr(reference, "input_ids"):
    reference = reference["input_ids"]
opening, = tokenizer.tokenize_segment("<tool_call>", allow_special=True)
closing, = tokenizer.tokenize_segment("</tool_call>", allow_special=True)
start = max(i for i, token in enumerate(reference) if token == opening)
end = list(reference).index(closing, start + 1)
body = ("<function=connector_read>\n<parameter=ref>\nr123_0\n</parameter>\n<parameter=input>\n"
        + json.dumps(arguments["input"], ensure_ascii=False) + "\n</parameter>\n</function>\n")
native = [opening]
for piece in ("\n", body):
    native.extend(json.loads(subprocess.check_output([cli, "tokenize", root, piece], text=True)))
native.append(closing)
assert native == list(reference[start:end + 1]), "typed connector call differs from the Qwen template"
print(f"Typed connector call matches the Qwen tokenizer ({len(native)} tokens)")

