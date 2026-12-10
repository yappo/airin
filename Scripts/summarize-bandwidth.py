"""Join AMC counter samples to the engine's confirmed decode intervals on the same Mac boot."""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path

COUNTERS = ("GFX DCS RD", "GFX DCS WR", "DCS RD", "DCS WR")


def summarize(samples, windows, *, peak_gb_s=None, target_tok_s=None):
    times = [row["uptime"] for row in samples]
    if len(times) < 2 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("At least two strictly increasing AMC timestamps are required")
    states = tuple(sorted(k for k in samples[0] if k.startswith("GPUPH ")))
    state_names = set(states)
    if (states and "GPUPH OFF" not in states) or any(
        {k for k in row if k.startswith("GPUPH ")} != state_names for row in samples[1:]
    ):
        raise ValueError("GPU performance states changed during sampling")
    channels = COUNTERS + states
    for name in channels:
        values = [row[name] for row in samples]
        if any(b < a for a, b in zip(values, values[1:])):
            raise ValueError(f"Counter reset during recording: {name}")

    def interpolate(t, key):
        if not times[0] <= t <= times[-1]:
            raise ValueError("AMC samples do not cover all decode intervals")
        index = min(bisect_right(times, t) - 1, len(times) - 2)
        fraction = (t - times[index]) / (times[index + 1] - times[index])
        a, b = samples[index][key], samples[index + 1][key]
        # Subtract the initial counter as an integer before converting to float.
        return (a - samples[0][key]) + (b - a) * fraction

    total = dict.fromkeys(channels, 0.0)
    seconds = gpu = 0.0
    tokens = missing = 0
    previous_end = None
    for row in windows:
        start, end = row["startUptime"], row["endUptime"]
        if start >= end or (previous_end is not None and start < previous_end) or row["confirmedTokens"] < 1:
            raise ValueError("Invalid or overlapping decode intervals")
        for key in channels:
            total[key] += interpolate(end, key) - interpolate(start, key)
        seconds += end - start
        tokens += row["confirmedTokens"]
        if row.get("gpuSeconds") is None:
            missing += 1
        else:
            if not math.isfinite(row["gpuSeconds"]) or row["gpuSeconds"] < 0:
                raise ValueError("Invalid GPU command duration")
            gpu += row["gpuSeconds"]
        previous_end = end
    if not tokens:
        raise ValueError("No confirmed decode intervals in the requested window")
    gpu_bytes = total["GFX DCS RD"] + total["GFX DCS WR"]
    system_bytes = total["DCS RD"] + total["DCS WR"]
    result = {
        "confirmed_tokens": tokens,
        "decode_seconds": seconds,
        "confirmed_tokens_per_second": tokens / seconds,
        "gpu_command_time_fraction": None if missing else gpu / seconds,
        "gpu_command_ms_per_confirmed_token": None if missing else 1000 * gpu / tokens,
        "tokens_per_second_at_current_gpu_time_alone": tokens / gpu if gpu > 0 and not missing else None,
        "gpu_intervals_missing": missing,
        "dram_GB_per_second": {key: total[key] / seconds / 1e9 for key in COUNTERS},
        "gpu_dram_GB_per_confirmed_token": gpu_bytes / 1e9 / tokens,
        "gpu_dram_GB_per_second": gpu_bytes / 1e9 / seconds,
        "system_dram_GB_per_second": system_bytes / 1e9 / seconds,
    }
    if states:
        ticks = sum(total[s] for s in states)
        if ticks <= 0:
            raise ValueError("GPU residency counter did not advance")
        result["gpu_reported_state_fraction"] = {s.removeprefix("GPUPH "): total[s] / ticks for s in states}
        result["gpu_reported_active_fraction"] = 1.0 - total["GPUPH OFF"] / ticks
        result["gpu_state_seconds_accounted"] = ticks / 24e6
    if peak_gb_s is not None:
        if not math.isfinite(peak_gb_s) or peak_gb_s <= 0:
            raise ValueError("Peak bandwidth must be positive and finite")
        result["rated_shared_memory_GB_per_second"] = peak_gb_s
        result["gpu_dram_fraction_of_rated_bandwidth"] = result["gpu_dram_GB_per_second"] / peak_gb_s
        result["system_dram_fraction_of_rated_bandwidth"] = result["system_dram_GB_per_second"] / peak_gb_s
    if target_tok_s is not None:
        if not math.isfinite(target_tok_s) or target_tok_s <= 0:
            raise ValueError("Target throughput must be positive and finite")
        result["target_confirmed_tokens_per_second"] = target_tok_s
        result["required_gpu_dram_GB_per_second_at_measured_bytes_per_token"] = result["gpu_dram_GB_per_confirmed_token"] * target_tok_s
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counters", type=Path)
    parser.add_argument("metrics", type=Path, nargs="+")
    parser.add_argument("--after", type=float, default=0,
                        help="Only include complete intervals starting this many seconds after first decode")
    parser.add_argument("--peak-gb-s", type=float, help="Rated shared DRAM bandwidth in decimal GB/s")
    parser.add_argument("--target-tok-s", type=float, help="Calculate required bandwidth at the observed traffic per confirmed token")
    parser.add_argument("--include-late", action="store_true",
                        help="Also report complete rounds starting after half the cumulative decode time")
    args = parser.parse_args()
    try:
        rows = [json.loads(line) for line in args.counters.read_text().splitlines()]
        windows = sorted((w for f in args.metrics for w in json.loads(f.read_text())["decodeMeasurements"]),
                         key=lambda w: w["startUptime"])
        start = windows[0]["startUptime"] if windows else 0
        selected = [w for w in windows if w["startUptime"] >= start + args.after]
        options = dict(peak_gb_s=args.peak_gb_s, target_tok_s=args.target_tok_s)
        report = summarize(rows, selected, **options)
        if args.include_late:
            elapsed = 0.0
            half = report["decode_seconds"] / 2
            late = []
            for window in selected:
                if elapsed >= half:
                    late.append(window)
                elapsed += window["endUptime"] - window["startUptime"]
            report = {"full_decode": report, "after_half_decode_time": summarize(rows, late, **options) if late else None}
        print(json.dumps(report, indent=2))
    except (KeyError, ValueError) as e:
        parser.exit(1, f"Cannot summarize bandwidth: {e}\n")
