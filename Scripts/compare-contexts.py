"""Compare real coding trials at different context lengths with one recorded request and seed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluate import TASKS

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
p.add_argument("original_workspace", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--reuse-8k", type=Path, help="Completed evaluation directory for the same 8K trial.")
args = p.parse_args()
source = args.original_workspace/".qwen-agent"
config = json.loads(next(source.glob("configuration-*.json")).read_text())
request = (source/"request.txt").read_text()
task = next((name for name,text in TASKS.items() if text == request),None)
if task is None:
    p.error("the original request is not one of the evaluation tasks")
args.output.mkdir(parents=True,exist_ok=True)
rows = []
for size in (8192,16384,32768):
    if size == 8192 and args.reuse_8k:
        trial = args.reuse_8k
    else:
        destination = args.output/str(size)
        if destination.exists():
            p.error(f"output already exists: {destination}")
        run = subprocess.run([sys.executable,Path(__file__).with_name("evaluate.py"),args.model,
            "--task",task,"--trials","1","--effort",config["effort"],"--context-tokens",str(size),
            "--output",destination],env={**os.environ,"QWEN_AGENT_SEED":config["sampler_seed"]})
        if run.returncode not in (0,1):
            raise RuntimeError(f"evaluation failed to run at {size} tokens")
        trial = next(destination.iterdir())
    lines = (trial/"trials.jsonl").read_text().splitlines()
    if len(lines) != 1: raise ValueError("expected one independent trial per window")
    result = json.loads(lines[0])
    state = trial/result["workspace"]/".qwen-agent"
    actual = json.loads(next(state.glob("configuration-*.json")).read_text())
    for key in ("sampler_seed","config_sha256","target_revision","system","tool_schemas","effort"):
        if config[key] != actual[key]: raise ValueError(f"{key} changed at {size}")
    if actual["context_tokens"] != size or (state/"request.txt").read_text() != request:
        raise ValueError("context or request differed")
    metrics = json.loads(next(state.glob("metrics-*.json")).read_text()) if list(state.glob("metrics-*.json")) else {}
    rows.append({"context_tokens":size,"passed":result["passed"],"error":result.get("error"),
                 "elapsed_seconds":result["elapsed_seconds"],"first_tool_seconds":result.get("first_tool_seconds"),
                 "workspace":str(state.parent.resolve()),"metrics":metrics})
    (args.output/"comparison.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
