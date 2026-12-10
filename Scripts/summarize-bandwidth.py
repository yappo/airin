"""Join AMC counter samples to the engine's confirmed decode intervals on the same Mac boot."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path

COUNTERS = ("GFX DCS RD", "GFX DCS WR", "DCS RD", "DCS WR")


def summarize(samples, windows):
    times = [row["uptime"] for row in samples]
    if len(times) < 2 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("At least two strictly increasing AMC timestamps are required")
    for name in COUNTERS:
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

    total = dict.fromkeys(COUNTERS, 0.0)
    seconds = gpu = 0.0
    tokens = missing = 0
    previous_end = None
    for row in windows:
        start, end = row["startUptime"], row["endUptime"]
        if start >= end or (previous_end is not None and start < previous_end) or row["confirmedTokens"] < 1:
            raise ValueError("Invalid or overlapping decode intervals")
        for key in COUNTERS:
            total[key] += interpolate(end, key) - interpolate(start, key)
        seconds += end - start
        tokens += row["confirmedTokens"]
        if row.get("gpuSeconds") is None:
            missing += 1
        else:
            gpu += row["gpuSeconds"]
        previous_end = end
    if not tokens:
        raise ValueError("No confirmed decode intervals in the requested window")
    return {
        "confirmed_tokens": tokens,
        "decode_seconds": seconds,
        "confirmed_tokens_per_second": tokens / seconds,
        "gpu_command_time_fraction": None if missing else gpu / seconds,
        "gpu_intervals_missing": missing,
        "dram_GB_per_second": {key: value / seconds / 1e9 for key, value in total.items()},
        "gpu_dram_GB_per_confirmed_token": (total["GFX DCS RD"] + total["GFX DCS WR"]) / 1e9 / tokens,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counters", type=Path)
    parser.add_argument("metrics", type=Path, nargs="+")
    parser.add_argument("--after", type=float, default=0,
                        help="Only include complete intervals starting this many seconds after first decode")
    args = parser.parse_args()
    try:
        rows = [json.loads(line) for line in args.counters.read_text().splitlines()]
        windows = sorted((w for f in args.metrics for w in json.loads(f.read_text())["decodeMeasurements"]),
                         key=lambda w: w["startUptime"])
        start = windows[0]["startUptime"] if windows else 0
        print(json.dumps(summarize(rows, (w for w in windows if w["startUptime"] >= start + args.after)), indent=2))
    except (KeyError, ValueError) as e:
        parser.exit(1, f"Cannot summarize bandwidth: {e}\n")
