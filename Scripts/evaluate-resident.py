"""Grade a sequence of fresh projects and conversations with one resident M4 decoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

from evaluate import M4_PEAK_GB_S, OFFLINE, default_m4_monitor, format_decode_memory

ROOT = Path(__file__).resolve().parents[1]
chat = runpy.run_path(str(ROOT / "Scripts/evaluate-chat.py"))
projects = chat["projects"]
ORDER = ("python", "javascript", "chat", "c", "swift", "python-library", "chat")
DEFAULT_SEED = 207196387


def resident_executable(binary):
    # Building just QwenEngine.o with swiftc misses package dependencies,
    # C module maps and link flags. Build before starting the monitors.
    if binary is None:
        build = ["swift", "build", "-c", "release"]
        subprocess.run([*build, "--product", "qwen-resident"], cwd=ROOT, check=True)
        binary = Path(subprocess.check_output([*build, "--show-bin-path"], cwd=ROOT, text=True).strip())
    worker = binary.resolve() / "qwen-resident"
    if not worker.is_file() or not os.access(worker, os.X_OK):
        raise FileNotFoundError(f"Expected {worker}. Build with swift build -c release --product qwen-resident")
    return worker


def warmup_end(metrics):
    # The decoder stops verification batches at each 128-token boundary
    # across the whole project, including when a tool starts a new response.
    tokens = 0
    for window in metrics["decodeMeasurements"]:
        tokens += window["confirmedTokens"]
        if tokens == 128:
            return window["endUptime"]
        if tokens > 128:
            break
    raise ValueError("Missing decode boundary at the first 128 confirmed tokens")


def read_project_metrics(folder):
    files = list((folder / ".qwen-agent").glob("metrics-*.json"))
    if len(files) > 1:
        raise ValueError(f"Multiple metrics files for one project in {folder}")
    return [json.loads(p.read_bytes()) for p in files]


def work(model, output, seconds, cycles, executable, order=ORDER):
    command = ["/usr/bin/sandbox-exec", "-p", OFFLINE, executable, model, output]
    active = 0
    ready = None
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
                    metrics = read_project_metrics(output / job_id)
                if ready is None and metrics and not is_chat:
                    ready = warmup_end(metrics[0])
                    if not result["start"] <= ready < result["end"]:
                        raise ValueError("Warmup timestamp is outside the first measured project")
                if ready is not None and metrics:
                    active += result["end"] - max(ready, result["start"])
                row = dict(id=job_id, task=name, pid=result["pid"], start=result["start"], end=result["end"],
                           ready=ready, active=active, checks=checks)
                if metrics:
                    tokens = sum(m["generatedTokens"] for m in metrics)
                    elapsed = sum(m["decodeSeconds"] for m in metrics)
                    row.update(output_tokens=tokens, decode_seconds=elapsed, decode_tps=tokens/elapsed,
                               input_tokens=sum(m["inputTokens"] for m in metrics),
                               cached_tokens=sum(m.get("cachedInputTokens", 0) for m in metrics),
                               restore_seconds=sum(m.get("prefixRestoreSeconds", 0) for m in metrics),
                               prefill_seconds=sum(m["prefillSeconds"] for m in metrics),
                               metal_bytes=max(m["metalAllocatedBytes"] for m in metrics))
                else:
                    # A response without a persistent project can leave no measurements.
                    # Keep the failure in the sequence, with no invented token count.
                    row["measurement_error"] = "No decode metrics"
                if not is_chat:
                    row["project_action"] = result.get("projectAction")
                    row.update(hidden_passes=score.get("hidden_passes"), source_sha256=score["source_sha256"])
                    for field in ("failed_case_numbers", "grade_error"):
                        if field in score:
                            row[field] = score[field]
                with (output / "jobs.jsonl").open("a") as log:
                    print(json.dumps(row), file=log)
                rate = round(row["decode_tps"], 2) if metrics else row["measurement_error"]
                print(job_id, name, checks, rate, round(active, 1), flush=True)
                if not cycles and active >= seconds:
                    break
                if not cycles and i + 1 == len(order) and ready is None:
                    raise RuntimeError("No measured project in the first cycle")
            if not cycles and active < seconds:
                raise RuntimeError("Insufficient resident work time")
        finally:
            engine.stdin.close()
        if engine.wait() != 0:
            raise RuntimeError("Worker exited with an error")


def project_output(windows):
    """Count only committed work in each phase, keeping mixed rounds separate."""
    groups = {}
    for window in windows:
        if window["task"] != "chat":
            groups.setdefault(window.get("outputKind", "unclassified"), []).append(window)
    return {name: projects["measure"](group) for name, group in groups.items()}


def summarize(output, rows, order=ORDER, seed=DEFAULT_SEED):
    if len({r["pid"] for r in rows}) != 1:
        raise ValueError("Multiple worker processes")
    samples = projects["json_lines"](output / "host.counters")
    host = projects["json_lines"](output / "host.system")
    windows = []
    for r in rows:
        if "measurement_error" in r:
            continue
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
    start = next((r["ready"] for r in rows if r["ready"] is not None), None)
    if start is None:
        raise ValueError("No measured project reached the warmup boundary")
    end = rows[-1]["end"]
    bandwidth = runpy.run_path(str(ROOT / "Scripts/summarize-bandwidth.py"))
    resident = [w for w in windows if start <= w["startUptime"] and w["endUptime"] <= end]
    options = dict(peak_gb_s=M4_PEAK_GB_S, target_tok_s=50)
    result = dict(jobs=rows, sampler_seed=str(seed), active_seconds=rows[-1]["active"],
                  project_output=project_output(resident),
                  all=projects["BANDWIDTH"](samples, resident, **options),
                  timeline=bandwidth["resident_timeline"](samples, resident, start, end, **options),
                  headroom_min=min(s["system_memory_free_percent"] for s in host),
                  pressure=sorted({s["system_memory_pressure_level"] for s in host}),
                  thermal=sorted({s["thermal_state"] for s in host}),
                  xcode_min=min(s["xcode_instances"] for s in host),
                  swapout_pages=host[-1]["system_swapout_pages_total"]-host[0]["system_swapout_pages_total"],
                  swap_bytes_delta=host[-1]["system_swap_bytes"]-host[0]["system_swap_bytes"])
    # Wall time includes input, tool execution, and the external grader between jobs.
    confirmed = result["all"]["confirmed_tokens"]
    result["confirmed_per_wall_second"] = confirmed / (end - start)
    result["warmup_tokens_excluded"] = sum(r["output_tokens"] for r in rows
                                            if r["ready"] is not None and "measurement_error" not in r) - confirmed
    if result["warmup_tokens_excluded"] != 128:
        raise ValueError("Sustained measurement must exclude exactly 128 confirmed tokens")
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
        if any("measurement_error" in r for r in cycle):
            continue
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
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--seconds", type=int, default=1800)
    length.add_argument("--cycles", type=int, help="Run exactly this many complete project and chat sequences")
    parser.add_argument("--bin", type=Path, help="Use this prebuilt release directory containing qwen-resident")
    parser.add_argument("--seed", type=projects["sampler_seed"], default=DEFAULT_SEED,
                        help="Use the same sampling seed for all jobs")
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
    worker = resident_executable(args.bin)
    output.mkdir(parents=True)
    (output / "worker.sha256").write_text(hashlib.sha256(worker.read_bytes()).hexdigest() + "\n")
    bandwidth = default_m4_monitor(output)
    if bandwidth is None:
        parser.error("This monitor requires an Apple M4")
    system = output / "monitor-mac"
    subprocess.run(["xcrun", "swiftc", "-O", ROOT / "Scripts/monitor-mac.swift", "-o", system], check=True)
    env = projects["benchmark_environment"](os.environ, args.seed, use_defaults=False)
    length_args = ["--cycles", str(args.cycles)] if args.cycles else ["--seconds", str(args.seconds)]
    command = [sys.executable, __file__, args.model.resolve(), output, *length_args, "--worker", worker, "--order", *order]
    timeout = args.cycles * 1800 if args.cycles else args.seconds + 1800
    with (output / "worker.log").open("x") as log:
        status = projects["monitored_run"](command, env, log, (system, bandwidth), output, "host",
                                            duration=timeout)
    if not (output / "jobs.jsonl").is_file():
        raise SystemExit(f"No jobs finished, see {output}/worker.log")
    rows = projects["json_lines"](output / "jobs.jsonl")
    if not rows:
        raise SystemExit(f"No job records, see {output}/worker.log")
    missing = [r["id"] for r in rows if "measurement_error" in r]
    if missing:
        print(f'Jobs without measurements: {", ".join(missing)}. Rates cover measured jobs only.')
    if all(r["ready"] is None for r in rows):
        raise SystemExit(f"No measured project reached warmup, see {output}/jobs.jsonl")
    result = summarize(output, rows, order, args.seed)
    finished = len(rows) == args.cycles * len(order) if args.cycles else rows and rows[-1]["active"] >= args.seconds
    passed = not status and finished and not missing and all(all(r["checks"]) for r in rows)
    print(f'{len(rows)} jobs {"passed" if passed else "recorded"}, {rows[-1]["active"]:.1f} seconds of resident work')
    for name, record in [("All", result["all"]), ("Projects", result.get("projects")),
                         ("Chat", result.get("chat")), ("Second half", result["timeline"]["after_half_wall_time"]),
                         ("Last five minutes", result["timeline"]["last_five_wall_minutes"])]:
        if record and record.get("confirmed_tokens"):
            print(f'{name}  {record["confirmed_tokens_per_second"]:.2f} confirmed tok/s during decode, '
                  f'{format_decode_memory(record)}')
    print(f'Including input, tools and grading  {result["confirmed_per_wall_second"]:.2f} confirmed tok/s')
    if not passed:
        raise SystemExit(f"Check job results in {output}")


if __name__ == "__main__":
    main()
