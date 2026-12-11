"""Summarize a completed resident project suite from its markers and hardware counters."""
import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
from statistics import median

bandwidth = runpy.run_path(str(Path(__file__).with_name("summarize-bandwidth.py")))


def load(file):
    return json.loads(file.read_bytes())


def json_lines(file):
    return [json.loads(line) for line in file.read_bytes().splitlines()]


def digest(file):
    with file.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def report(directory, engine_commit):
    status = load(directory / "status.json")
    trials = load(directory / "trials.json")
    ready = load(directory / "resident-ready.json")
    if not status["finished_normally"] or status["completed"] != len(trials):
        raise ValueError("Incomplete resident run")
    if not all(t["passed"] and t["pid"] == ready["pid"] == status["pid"]
               and t["engine"] == trials[0]["engine"] and t["created"] == (i == 0)
               for i, t in enumerate(trials)):
        raise ValueError("Workspaces did not share one model instance or grading failed")

    start, end = ready["uptime"], trials[-1]["end"]
    active = sum(max(0, t["end"] - max(start, t["start"])) for t in trials)
    if active < 1800:
        raise ValueError("Under thirty minutes of resident project work")
    rounds = []
    prefill_seconds = 0.0
    settings = None
    for trial in trials:
        folder = directory / trial["name"] / ".qwen-agent"
        config_path, = folder.glob("configuration-*.json")
        config = load(config_path)
        current = {k: config[k] for k in ("expert_weight_mode", "context_tokens", "sampler_seed", "generation_mode",
                                          "effort", "sampler", "top_k", "top_p", "config_sha256")}
        if (settings is not None and settings != current) or current["expert_weight_mode"] != "mapped":
            raise ValueError("Model residency or generation settings changed during the run")
        settings = current
        metrics_path, = folder.glob("metrics-*.json")
        metrics = load(metrics_path)
        measured = metrics["decodeMeasurements"]
        if trial["generated_tokens"] != sum(row["confirmedTokens"] for row in measured):
            raise ValueError(f"Missing output records in {folder}")
        trial["metrics_sha256"] = digest(metrics_path)
        trial["peak_context_tokens"] = metrics["peakContextTokens"]
        prefill_seconds += metrics["prefillSeconds"]
        rounds.extend(measured)
    rounds.sort(key=lambda w: w["startUptime"])
    resident = [w for w in rounds if start <= w["startUptime"] and w["endUptime"] <= end]
    counters = json_lines(directory / "gpu.jsonl")
    system = [s for s in json_lines(directory / "system.jsonl") if start <= s["uptime"] <= end]
    options = dict(peak_gb_s=120, target_tok_s=50)
    summary = bandwidth["summarize"](counters, resident, **options)
    timeline = bandwidth["resident_timeline"](counters, rounds, start, end, **options)
    memory = {}
    for field in ("system_memory_free_percent", "system_free_page_bytes", "system_compressor_bytes",
                  "system_wired_bytes", "system_swap_bytes", "xcode_instances", "safari_instances"):
        values = [s[field] for s in system]
        memory[field] = dict(min=min(values), median=median(values), max=max(values))
    for field in ("system_swapout_pages_total", "system_swapin_pages_total", "system_swap_bytes"):
        memory[field + "_delta"] = system[-1][field] - system[0][field]
    for field in ("thermal_state", "system_memory_pressure_level", "power_source"):
        memory[field] = dict(Counter(s[field] for s in system))
    windows = [("full", start, end), ("later", (start + end) / 2, end), ("last5min", end - 300, end)]
    sections = {}
    for name, left, right in windows:
        group = [w for w in resident if left <= w["startUptime"] < right]
        by_kind = {}
        for kind in sorted({w["outputKind"] for w in group}):
            subset = [w for w in group if w["outputKind"] == kind]
            tokens = sum(w["confirmedTokens"] for w in subset)
            seconds = sum(w["endUptime"] - w["startUptime"] for w in subset)
            by_kind[kind] = dict(tokens=tokens, seconds=seconds, tok_s=tokens / seconds)
        # macOS exposes the utilization gauge at a different rate from the AMC counters.
        starts = [w["startUptime"] for w in group]
        gauge = []
        for sample in system:
            stamp = sample["uptime"]
            i = bisect_right(starts, stamp) - 1
            if i >= 0 and stamp < group[i]["endUptime"]:
                gauge.append(sample["system_gpu_device_utilization_percent"])
        sections[name] = dict(output=by_kind, gpu_device_utilization_median_percent=median(gauge) if gauge else None,
                              gpu_device_utilization_samples=len(gauge))
    return dict(model="Qwen4-35B-A3B-oQ4e-mtp", engine_commit=engine_commit, target_layers_GPU=40,
                machine="MacBook Air M4 32 GB", settings=settings,
                start_uptime=start, end_uptime=end, active_resident_project_seconds=active,
                run_directory=str(directory), telemetry_file_sha256={name: digest(directory / name)
                    for name in ("gpu.jsonl", "system.jsonl", "trials.json", "resident-ready.json", "status.json")},
                system_samples=len(system), memory=memory, peak_metal_allocated_bytes=max(t["metal_bytes"] for t in trials),
                all_project_input_tokens=sum(t["input_tokens"] for t in trials), all_project_prefill_seconds=prefill_seconds,
                all_project_output_tokens=sum(t["generated_tokens"] for t in trials),
                hidden_checks_passed=sum(t["hidden_passes"] for t in trials), projects=trials,
                measurement="One process, one model instance. Ready after 128 confirmed outputs. Tools, build and tests count toward resident wall time. Each repeated task uses the same seed and external inputs in a fresh directory. GPU and DRAM gauges cover the machine. The memory percentage is the macOS headroom indicator. Builds and short tool regression tests also ran on this Mac.",
                resident_decode=summary, timeline=timeline, output_and_utilization=sections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--engine-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.run, args.engine_commit), indent=2))
