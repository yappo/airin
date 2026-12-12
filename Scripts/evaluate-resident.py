"""Grade a sequence of fresh projects and conversations with one resident M4 decoder."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

from evaluate import OFFLINE, default_m4_monitor

ROOT = Path(__file__).resolve().parents[1]
chat = runpy.run_path(str(ROOT / "Scripts/evaluate-chat.py"))
projects = chat["projects"]
ORDER = ("python", "javascript", "chat", "c", "swift", "python-library", "chat")


def work(model, output, seconds, cycles, executable, order=ORDER):
    command = ["/usr/bin/sandbox-exec", "-p", OFFLINE, executable, model, output]
    active = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as engine:
        try:
            for i in range(cycles * len(order) if cycles else 1000):
                job_id = f"{i:03}"
                name = order[i % len(order)]
                is_chat = name == "chat"
                prompts = chat["PROMPTS"] if is_chat else [projects["request_for"](name)]
                job = dict(id=job_id, prompts=prompts, chat=is_chat)
                engine.stdin.write(json.dumps(job).encode() + b"\n")
                engine.stdin.flush()
                data = engine.stdout.readline()
                if not data:
                    raise RuntimeError(f"Worker terminated before job {job_id} finished")
                (output / f"{job_id}.json").write_bytes(data)
                result = json.loads(data)
                if result["id"] != job_id or result["pid"] != engine.pid:
                    raise RuntimeError("Unexpected worker or trial")
                if is_chat:
                    replies = result["replies"]
                    checks = chat["check"]([r["text"] for r in replies])
                    metrics = [r["metrics"] for r in replies]
                else:
                    score = projects["collect"](output / job_id, name, result["end"] - result["start"], 0, None, job_id)
                    checks = [score["completed"], score.get("hidden_passes") == 25]
                    metrics = [json.loads(next((output / job_id / ".qwen-agent").glob("metrics-*.json")).read_bytes())]
                active += result["end"] - max(result["ready"], result["start"])
                tokens = sum(m["generatedTokens"] for m in metrics)
                elapsed = sum(m["decodeSeconds"] for m in metrics)
                row = dict(id=job_id, task=name, pid=result["pid"], start=result["start"], end=result["end"],
                           ready=result["ready"], active=active, checks=checks, output_tokens=tokens,
                           decode_seconds=elapsed, decode_tps=tokens/elapsed,
                           input_tokens=sum(m["inputTokens"] for m in metrics),
                           cached_tokens=sum(m.get("cachedInputTokens", 0) for m in metrics),
                           restore_seconds=sum(m.get("prefixRestoreSeconds", 0) for m in metrics),
                           prefill_seconds=sum(m["prefillSeconds"] for m in metrics),
                           metal_bytes=max(m["metalAllocatedBytes"] for m in metrics))
                if not is_chat:
                    row.update(hidden_passes=score.get("hidden_passes"), source_sha256=score["source_sha256"])
                    for field in ("failed_case_numbers", "grade_error"):
                        if field in score:
                            row[field] = score[field]
                with (output / "jobs.jsonl").open("a") as log:
                    print(json.dumps(row), file=log)
                print(job_id, name, checks, round(row["decode_tps"], 2), round(active, 1), flush=True)
                if not cycles and active >= seconds:
                    break
            if not cycles and active < seconds:
                raise RuntimeError("Insufficient resident work time")
        finally:
            engine.stdin.close()
        if engine.wait() != 0:
            raise RuntimeError("Worker exited with an error")


def summarize(output, rows, order=ORDER):
    if len({r["pid"] for r in rows}) != 1:
        raise ValueError("Multiple worker processes")
    samples = projects["json_lines"](output / "host.counters")
    host = projects["json_lines"](output / "host.system")
    windows = []
    for r in rows:
        if r["task"] == "chat":
            data = json.loads((output / (r["id"] + ".json")).read_bytes())
            metrics = [reply["metrics"] for reply in data["replies"]]
        else:
            path, = (output / r["id"] / ".qwen-agent").glob("metrics-*.json")
            metrics = [json.loads(path.read_bytes())]
        for m in metrics:
            if m["generatedTokens"] != sum(w["confirmedTokens"] for w in m["decodeMeasurements"]):
                raise ValueError("Decode measurements are incomplete")
            windows.extend(dict(w, task=r["task"], job=r["id"]) for w in m["decodeMeasurements"])
    start, end = rows[0]["ready"], rows[-1]["end"]
    bandwidth = runpy.run_path(str(ROOT / "Scripts/summarize-bandwidth.py"))
    resident = [w for w in windows if start <= w["startUptime"] and w["endUptime"] <= end]
    options = dict(peak_gb_s=120, target_tok_s=50)
    result = dict(jobs=rows, active_seconds=rows[-1]["active"],
                  all=projects["BANDWIDTH"](samples, resident, **options),
                  timeline=bandwidth["resident_timeline"](samples, resident, start, end, **options),
                  headroom_min=min(s["system_memory_free_percent"] for s in host),
                  pressure=sorted({s["system_memory_pressure_level"] for s in host}),
                  thermal=sorted({s["thermal_state"] for s in host}),
                  xcode_min=min(s["xcode_instances"] for s in host),
                  swapout_pages=host[-1]["system_swapout_pages_total"]-host[0]["system_swapout_pages_total"],
                  swap_bytes_delta=host[-1]["system_swap_bytes"]-host[0]["system_swap_bytes"])
    for name, selected in [("projects", [w for w in resident if w["task"] != "chat"]),
                           ("chat", [w for w in resident if w["task"] == "chat"])]:
        if selected:
            result[name] = projects["BANDWIDTH"](samples, selected, **options)
    # Compare identical mixes, including the first 128 tokens of every cycle,
    # independently of the warmup boundary used for the sustained measurement.
    result["cycles"] = []
    for i in range(0, len(rows) - len(order) + 1, len(order)):
        cycle = rows[i:i + len(order)]
        if tuple(r["task"] for r in cycle) != order:
            raise ValueError("Unexpected task order")
        ids = {r["id"] for r in cycle}
        subset = [w for w in windows if w["job"] in ids]
        result["cycles"].append(dict(
            first=cycle[0]["id"], last=cycle[-1]["id"],
            work_seconds=sum(r["end"] - r["start"] for r in cycle),
            prefill_seconds=sum(r["prefill_seconds"] for r in cycle),
            cached_tokens=sum(r["cached_tokens"] for r in cycle),
            decode=projects["BANDWIDTH"](samples, subset, **options)))
    bandwidth["write_thermal_csv"](output / "thermal.csv", samples, windows)
    (output / "summary.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--seconds", type=int, default=1800)
    length.add_argument("--cycles", type=int, help="Run exactly this many complete project and chat sequences")
    parser.add_argument("--bin", type=Path, default=ROOT / ".build/release")
    parser.add_argument("--order", nargs="+", choices=[*projects["PROJECTS"], "chat"], default=ORDER,
                        help="Repeat these tasks in order. Start with a project to establish the warmup boundary.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    order = tuple(args.order)
    if order[0] == "chat":
        parser.error("Start with a project to establish the warmup boundary")
    output = args.output.resolve()
    if args.seconds < 1 or (args.cycles is not None and args.cycles < 1):
        parser.error("Expected a positive duration or cycle count")
    if args.worker:
        work(args.model, output, args.seconds, args.cycles, args.worker, order)
        return
    output.mkdir(parents=True)
    bandwidth = default_m4_monitor(output)
    if bandwidth is None:
        parser.error("This monitor requires an Apple M4")
    system = output / "monitor-mac"
    subprocess.run(["xcrun", "swiftc", "-O", ROOT / "Scripts/monitor-mac.swift", "-o", system], check=True)
    binary = args.bin.resolve()
    worker = output / "resident"
    subprocess.run(["xcrun", "swiftc", "-O", "-I", binary, ROOT / "Scripts/Resident.swift",
                    binary / "QwenEngine.o", "-o", worker], check=True)
    (output / "NewCodingAgent_QwenEngine.bundle").symlink_to(binary / "NewCodingAgent_QwenEngine.bundle",
                                                           target_is_directory=True)
    env = dict(os.environ, QWEN_AGENT_SEED="207196387", QWEN_EXPERT_WEIGHTS="mapped",
               QWEN_CONTEXT_TOKENS="32768", QWEN_AGENT_DECODING="verified", QWEN_MEASURE_GPU="1")
    length_args = ["--cycles", str(args.cycles)] if args.cycles else ["--seconds", str(args.seconds)]
    command = [sys.executable, __file__, args.model.resolve(), output, *length_args, "--worker", worker, "--order", *order]
    timeout = args.cycles * 1800 if args.cycles else args.seconds + 1800
    with (output / "worker.log").open("x") as log:
        status = projects["monitored_run"](command, env, log, (system, bandwidth), output, "host",
                                            duration=timeout)
    if not (output / "jobs.jsonl").is_file():
        raise SystemExit(f"No jobs finished, see {output}/worker.log")
    rows = projects["json_lines"](output / "jobs.jsonl")
    if rows:
        summarize(output, rows, order)
    finished = len(rows) == args.cycles * len(order) if args.cycles else rows and rows[-1]["active"] >= args.seconds
    if status or not finished or not all(all(r["checks"]) for r in rows):
        raise SystemExit(f"Check job results in {output}")
    print(len(rows), "jobs passed,", rows[-1]["active"], "seconds of resident work")


if __name__ == "__main__":
    main()
