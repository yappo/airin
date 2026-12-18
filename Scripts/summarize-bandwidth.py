"""Join AMC counter samples to the engine's confirmed decode intervals on the same Mac boot."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

COUNTERS = ("GFX DCS RD", "GFX DCS WR", "DCS RD", "DCS WR")
CPU_COUNTERS = tuple(f"{cluster} DCS {op}" for cluster in ("PCPU", "ECPU") for op in ("RD", "WR"))


def _gpu_residency(a, b, key, dt):
    """Validate the time base before using these optional M4 driver counters."""
    ca, cb = a.get(key), b.get(key)
    if not ca or not cb or ca.keys() != cb.keys():
        return None
    if key == "gpu_cltm_24Mticks":
        if not {"NO_CLTM", "OFF"} <= ca.keys() or not any(k.startswith("P") and k[1:].isdigit() for k in ca):
            return None
    elif "PWR_ZONE" not in ca:
        return None
    ticks = {k: cb[k] - ca[k] for k in ca}
    total = sum(ticks.values())
    if min(ticks.values()) < 0 or not math.isclose(total / 24e6, dt, rel_tol=0.05):
        return None
    return {k: v / total for k, v in ticks.items() if v}


def thermal_during_decode(samples, windows):
    """Estimate the thermal readings over ordered, disjoint generation windows only."""
    rows = [r["thermal"] for r in samples if "thermal" in r]
    if len(rows) < 2:
        return None
    seconds = sum(w["endUptime"] - w["startUptime"] for w in windows)
    measured, totals, peaks = Counter(), Counter(), Counter()
    states = defaultdict(Counter)
    i = 0
    for a, b in zip(rows, rows[1:]):
        left, right = a["uptime"], b["uptime"]
        dt = right - left
        if not 0 < dt <= 1.75:  # Don't extrapolate across missing one-second readings.
            continue
        while i < len(windows) and windows[i]["endUptime"] <= left:
            i += 1
        overlap = moment = 0.0
        j = i
        while j < len(windows) and windows[j]["startUptime"] < right:
            lo = max(left, windows[j]["startUptime"])
            hi = min(right, windows[j]["endUptime"])
            overlap += hi - lo
            # Integrate linear temperature interpolation over the intersection.
            moment += (hi - lo) * ((lo - left) + (hi - left)) / (2 * dt)
            j += 1
        if overlap <= 0:
            continue
        if "state" in a:
            states["macos_thermal_state"][str(a["state"])] += overlap
        if "low_power_mode" in a:
            states["low_power_mode"]["on" if a["low_power_mode"] else "off"] += overlap
        for group in ("gpu_cltm", "gpu_power"):
            fractions = _gpu_residency(a, b, group + "_24Mticks", dt)
            for k, fraction in (fractions or {}).items():
                states[group][k] += fraction * overlap
        for group, prefixes in (("gpu", ("Tg",)), ("cpu", ("Te", "Tp"))):
            start, end = [
                {k: v for k, v in row.get("sensors_c", {}).items() if k.startswith(prefixes) and 0 < v < 140}
                for row in (a, b)
            ]
            if not start or start.keys() != end.keys():
                continue
            totals[group] += (overlap - moment) * mean(start.values()) + moment * mean(end.values())
            measured[group] += overlap
            peaks[group] = max(peaks[group], max(start.values()), max(end.values()))

    result = {key + "_sensors": dict(coverage=duration / seconds, mean_c=totals[key] / duration,
                                     peak_neighboring_sample_c=peaks[key])
              for key, duration in measured.items()}
    for group, counts in states.items():
        duration = sum(counts.values())
        fractions = {k: v / duration for k, v in counts.items()}
        result[group] = dict(coverage=duration / seconds, fractions=fractions)
        if group == "gpu_cltm":
            result[group]["p_state_fraction"] = sum(
                v for k, v in fractions.items() if k.startswith("P") and k[1:].isdigit())
    return result or None


def sampled_bandwidth(samples, overlap_seconds, peak_gb_s, states=()):
    """Weight each hardware sampling interval by its overlap with confirmed decode."""
    intervals = []
    state_bands = {}
    for index, overlap in enumerate(overlap_seconds):
        if overlap <= 0:
            continue
        a, b = samples[index], samples[index + 1]
        duration = b["uptime"] - a["uptime"]
        gpu, system = (
            ((b[read] - a[read]) + (b[write] - a[write])) / duration / 1e9
            for read, write in (COUNTERS[:2], COUNTERS[2:])
        )
        intervals.append((gpu, system, overlap, duration))
        if states:
            ticks = {state: b[state] - a[state] for state in states}
            most = max(ticks, key=ticks.get)
            total_ticks = sum(ticks.values())
            label = "unreported"
            if total_ticks:
                label = most.removeprefix("GPUPH ") if 10 * ticks[most] >= 9 * total_ticks else "mixed"
            band = state_bands.setdefault(label, dict(intervals=0, seconds=0.0, gpu_GB=0.0, system_GB=0.0))
            band["intervals"] += 1
            band["seconds"] += overlap
            band["gpu_GB"] += overlap * gpu
            band["system_GB"] += overlap * system

    total = sum(row[2] for row in intervals)
    result = {
        "intervals_overlapping_decode": len(intervals),
        "decode_seconds_covered": total,
        "longest_counter_interval_seconds": max(row[3] for row in intervals),
    }
    for index, label in enumerate(("gpu", "system")):
        ordered = sorted((row[index], row[2]) for row in intervals)
        cumulative = 0.0
        rates = {}
        for rate, seconds in ordered:
            cumulative += seconds
            for name, fraction in (("p50_GB_s", 0.5), ("p95_GB_s", 0.95)):
                if name not in rates and cumulative >= total * fraction:
                    rates[name] = rate
        if peak_gb_s is not None:
            rates["fraction_of_decode_time_at_or_above_rated_percent"] = {
                str(percent): sum(seconds for rate, seconds in ordered if rate >= peak_gb_s * percent / 100) / total
                for percent in (80, 90, 100)
            }
        result[label] = rates
    if state_bands:
        # IOReport exposes residency per sampling interval, not the state of each memory transaction.
        result["by_dominant_gpu_state"] = {
            state: {"intervals": b["intervals"], "decode_seconds": b["seconds"],
                    "fraction_of_decode_time": b["seconds"] / total,
                    "gpu_GB_s": b["gpu_GB"] / b["seconds"], "system_GB_s": b["system_GB"] / b["seconds"]}
            for state, b in state_bands.items()
        }
        result["dominant_state_minimum_residency"] = 0.90
    return result


def decode_budget(tokens, gpu_bytes, target_tok_s, peak_gb_s, gpu_seconds, target_seconds, positions,
                  system_bytes, decode_seconds):
    """Conditional limits for the observed work mix, independent of hardware occupancy."""
    seconds_available = tokens / target_tok_s
    budget = {"wall_ms_per_confirmed_token": 1000 / target_tok_s}
    if peak_gb_s is not None:
        byte_budget = peak_gb_s * seconds_available * 1e9
        budget["shared_dram_GB_available_per_token_at_rated_peak"] = peak_gb_s / target_tok_s
        budget["fraction_of_shared_peak_needed_at_measured_gpu_bytes_per_token"] = gpu_bytes / byte_budget
        # AMC's system counters already include the GPU. Keep the remaining
        # traffic at its observed rate when projecting load at the target speed.
        if system_bytes >= gpu_bytes:
            other_rate = (system_bytes - gpu_bytes) / decode_seconds / 1e9
            total_rate = gpu_bytes / seconds_available / 1e9 + other_rate
            budget["observed_non_gpu_dram_GB_per_second"] = other_rate
            budget["system_GB_per_second_at_target_and_observed_non_gpu_rate"] = total_rate
            budget["fraction_of_shared_peak_at_target_and_observed_non_gpu_rate"] = total_rate / peak_gb_s
    if gpu_seconds is not None and gpu_seconds > 0:
        # Even assigning the entire wall-time budget to serial GPU commands,
        # commands alone can exceed the time available to deliver the target.
        budget["minimum_fraction_of_gpu_command_time_to_remove"] = max(0.0, 1 - seconds_available / gpu_seconds)
    if positions and target_seconds is not None and target_seconds > 0:
        # Hold the same block widths and target/state-commit execution time fixed.
        # A perfect proposer could confirm every position evaluated in these rounds.
        budget["tok_s_if_every_position_confirmed_and_only_target_gpu_time_counted"] = positions / target_seconds
    return budget


def summarize(samples, windows, *, peak_gb_s=None, target_tok_s=None):
    windows = list(windows)
    times = [row["uptime"] for row in samples]
    if len(times) < 2 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("At least two strictly increasing AMC timestamps are required")
    states = tuple(sorted(k for k in samples[0] if k.startswith("GPUPH ")))
    state_names = set(states)
    if (states and "GPUPH OFF" not in states) or any(
        {k for k in row if k.startswith("GPUPH ")} != state_names for row in samples[1:]
    ):
        raise ValueError("GPU performance states changed during sampling")
    # Old recordings and some devices have only the GPU and system counters.
    cpu = CPU_COUNTERS if all(all(k in row for k in CPU_COUNTERS) for row in samples) else ()
    channels = COUNTERS + states + cpu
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
    overlap_seconds = [0.0] * (len(times) - 1)
    seconds = gpu = 0.0
    tokens = missing = 0
    proposal = history = 0.0
    phase_rounds = rounds = 0
    target_positions = proposal_rounds = 0
    offered_positions = 0
    batch_counts = {}
    by_width = {}
    previous_end = None
    for row in windows:
        start, end = row["startUptime"], row["endUptime"]
        if start >= end or (previous_end is not None and start < previous_end) or row["confirmedTokens"] < 1:
            raise ValueError("Invalid or overlapping decode intervals")
        delta = {key: interpolate(end, key) - interpolate(start, key) for key in channels}
        index = bisect_right(times, start) - 1
        while index < len(overlap_seconds) and times[index] < end:
            overlap_seconds[index] += min(end, times[index + 1]) - max(start, times[index])
            index += 1
        for key, value in delta.items():
            total[key] += value
        seconds += end - start
        tokens += row["confirmedTokens"]
        rounds += 1
        if (drafts := row.get("proposedDraftTokens")) is not None:
            if type(drafts) is not int or 1 + drafts < row["confirmedTokens"]:
                raise ValueError("Invalid draft count for the confirmed round")
            widths = row.get("targetBatchWidths", [1 + drafts])
            if (not isinstance(widths, list) or not widths or
                    any(type(w) is not int or w < 1 for w in widths)):
                raise ValueError("Invalid target batch widths")
            width = sum(widths)
            if not row["confirmedTokens"] <= width <= 1 + drafts:
                raise ValueError("Evaluated position count outside confirmed and offered bounds")
            for batch_width in widths:
                batch_counts[batch_width] = batch_counts.get(batch_width, 0) + 1
            offered_positions += 1 + drafts
            target_positions += width
            proposal_rounds += 1
            bucket = by_width.setdefault(width, dict(rounds=0, tokens=0, seconds=0.0,
                                                      gpu_bytes=0.0, system_bytes=0.0, gpu_seconds=0.0,
                                                      timed=0, target_seconds=0.0, target_timed=0))
            bucket["rounds"] += 1
            bucket["tokens"] += row["confirmedTokens"]
            bucket["seconds"] += end - start
            bucket["gpu_bytes"] += delta["GFX DCS RD"] + delta["GFX DCS WR"]
            bucket["system_bytes"] += delta["DCS RD"] + delta["DCS WR"]
            if row.get("gpuSeconds") is not None:
                bucket["gpu_seconds"] += row["gpuSeconds"]
                bucket["timed"] += 1
        if row.get("gpuSeconds") is None:
            missing += 1
        else:
            if not math.isfinite(row["gpuSeconds"]) or row["gpuSeconds"] < 0:
                raise ValueError("Invalid GPU command duration")
            gpu += row["gpuSeconds"]
            if (phases := row.get("draftGPUTime")) is not None:
                p, h = phases["proposing"], phases["updatingHistory"]
                if not all(math.isfinite(x) and x >= 0 for x in (p, h)) or p + h > row["gpuSeconds"] + 1e-8:
                    raise ValueError("Draft GPU time exceeds the measured round or is invalid")
                proposal += p
                history += h
                phase_rounds += 1
                if drafts is not None:
                    bucket["target_seconds"] += max(0.0, row["gpuSeconds"] - p - h)
                    bucket["target_timed"] += 1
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
        "system_dram_GB_per_confirmed_token": system_bytes / 1e9 / tokens,
    }
    if proposal_rounds == rounds:
        result["evaluated_target_positions"] = target_positions
        result["offered_positions_including_anchors"] = offered_positions
        result["target_batches_by_width"] = dict(sorted(batch_counts.items()))
        result["confirmed_fraction_of_target_positions"] = tokens / target_positions
        result["by_evaluated_target_width"] = [
            {
                "width": width,
                "rounds": b["rounds"],
                "confirmed_tokens": b["tokens"],
                "decode_seconds": b["seconds"],
                "confirmed_tokens_per_round": b["tokens"] / b["rounds"],
                "confirmed_tokens_per_second": b["tokens"] / b["seconds"],
                "gpu_dram_GB_per_second": b["gpu_bytes"] / 1e9 / b["seconds"],
                "system_dram_GB_per_second": b["system_bytes"] / 1e9 / b["seconds"],
                "gpu_dram_GB_per_confirmed_token": b["gpu_bytes"] / 1e9 / b["tokens"],
                "gpu_command_time_fraction": b["gpu_seconds"] / b["seconds"] if b["timed"] == b["rounds"] else None,
                "target_gpu_ms_per_evaluated_position": (
                    1000 * b["target_seconds"] / (width * b["rounds"]) if b["target_timed"] == b["rounds"] else None
                ),
            }
            for width, b in sorted(by_width.items())
        ]
    if phase_rounds == rounds:
        target_ms = 1000 * max(0.0, gpu - proposal - history)
        result["gpu_command_ms_per_confirmed_token_by_phase"] = {
            "target_and_state_commit": target_ms / tokens,
            "draft_proposal": 1000 * proposal / tokens,
            "draft_history_update": 1000 * history / tokens,
        }
        if proposal_rounds == rounds:
            result["target_gpu_ms_per_evaluated_position"] = target_ms / target_positions
    thermal = thermal_during_decode(samples, windows)
    if thermal:
        result["thermal"] = thermal
    if cpu:
        result["cpu_cluster_dram_GB_per_second"] = {
            cluster: (total[f"{cluster} DCS RD"] + total[f"{cluster} DCS WR"]) / 1e9 / seconds
            for cluster in ("PCPU", "ECPU")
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
        result["target_budget"] = decode_budget(
            tokens, gpu_bytes, target_tok_s, peak_gb_s, gpu if not missing else None,
            max(0.0, gpu - proposal - history) if phase_rounds == rounds else None,
            target_positions if proposal_rounds == rounds else None,
            system_bytes, seconds,
        )
        for row in result.get("by_evaluated_target_width", []):
            b = by_width[row["width"]]
            row["target_budget"] = decode_budget(
                b["tokens"], b["gpu_bytes"], target_tok_s, peak_gb_s,
                b["gpu_seconds"] if b["timed"] == b["rounds"] else None,
                b["target_seconds"] if b["target_timed"] == b["rounds"] else None,
                row["width"] * b["rounds"],
                b["system_bytes"], b["seconds"],
            )
    result["sampled_bandwidth_during_decode"] = sampled_bandwidth(samples, overlap_seconds, peak_gb_s, states)
    # Device utilization is a gauge with its own sample time and an unspecified averaging period.
    # Keep readings taken inside decode rounds, without filling gaps or interpolating percentages.
    starts = [w["startUptime"] for w in windows]
    readings = []
    for row in samples:
        if "system_gpu_device_utilization_percent" not in row:
            continue
        stamp = row["gpu_utilization_uptime"]
        value = row["system_gpu_device_utilization_percent"]
        if not math.isfinite(stamp) or not 0 <= value <= 100:
            raise ValueError("Invalid GPU utilization reading")
        i = bisect_right(starts, stamp) - 1
        if i >= 0 and stamp < windows[i]["endUptime"]:
            readings.append(value)
    if readings:
        result["system_gpu_device_utilization_percent"] = {
            "samples": len(readings), "mean": mean(readings), "median": median(readings),
            "min": min(readings), "max": max(readings),
        }
    return result


def target_stage_profile(samples, windows, **options):
    profiled = [w for w in windows if w.get("targetBatchProfiles") is not None]
    if not profiled:
        return None
    counts = Counter()
    nanoseconds = defaultdict(Counter)
    for window in profiled:
        batches = window["targetBatchProfiles"]
        if not batches or [batch["width"] for batch in batches] != window["targetBatchWidths"]:
            raise ValueError("Stage timestamps do not match the evaluated target batches")
        for batch in batches:
            width = batch["width"]
            timings = batch["stageNanoseconds"]
            if type(width) is not int or width < 1 or not timings or any(
                type(ns) is not int or ns < 0 for ns in timings.values()
            ):
                raise ValueError("Invalid target stage timing")
            counts[width] += 1
            nanoseconds[width].update(timings)
    plain = [w for w in windows if w.get("targetBatchProfiles") is None]
    return {
        "profiled_rounds": len(profiled),
        "profiled_confirmed_tokens": sum(w["confirmedTokens"] for w in profiled),
        "profiled_evaluated_positions": sum(width * count for width, count in counts.items()),
        "by_batch_width": [
            {"width": width, "batches": count, "ms_per_evaluated_position": {
                name: ns / (1e6 * width * count) for name, ns in nanoseconds[width].most_common()
            }}
            for width, count in sorted(counts.items())
        ],
        "profiled_windows": summarize(samples, profiled, **options),
        "unprofiled_windows": summarize(samples, plain, **options) if plain else None,
    }


def write_thermal_csv(path, samples, windows, bin_seconds=10):
    """Write a compact elapsed-time series, keeping missing measurements blank."""
    if not windows or not any("thermal" in s for s in samples):
        return
    if bin_seconds <= 0:
        raise ValueError("Expected a positive thermal interval")
    times = [s["uptime"] for s in samples]
    start = windows[0]["startUptime"]
    groups = defaultdict(list)
    for w in windows:
        groups[int((w["startUptime"] - start) // bin_seconds)].append(w)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["elapsed_s", "jobs", "confirmed_tokens", "decode_s", "tokens_per_second",
                         "gpu_GB_per_s", "gpu_GB_per_token", "gpu_p15_fraction", "gpu_mean_c",
                         "gpu_peak_neighboring_sample_c", "gpu_sensor_coverage", "cpu_mean_c",
                         "cpu_sensor_coverage", "gpu_cltm_p_fraction", "gpu_cltm_coverage",
                         "gpu_power_zone_fraction", "macos_thermal_states", "low_power_modes"])
        for index in range(max(groups) + 1):
            selected = groups[index]
            if not selected:
                writer.writerow([index * bin_seconds, "", 0, 0] + [None] * 14)
                continue
            left = max(0, bisect_right(times, selected[0]["startUptime"] - 2) - 1)
            right = bisect_right(times, selected[-1]["endUptime"] + 2) + 1
            stats = summarize(samples[left:right], selected)
            thermal = stats.get("thermal", {})
            gpu, cpu = (thermal.get(k + "_sensors", {}) for k in ("gpu", "cpu"))
            cltm = thermal.get("gpu_cltm", {})
            power = thermal.get("gpu_power", {}).get("fractions", {})
            jobs = " ".join(dict.fromkeys(w["job"] for w in selected if "job" in w))
            writer.writerow([index * bin_seconds, jobs, stats["confirmed_tokens"], stats["decode_seconds"],
                             stats["confirmed_tokens_per_second"], stats["gpu_dram_GB_per_second"],
                             stats["gpu_dram_GB_per_confirmed_token"],
                             stats.get("gpu_reported_state_fraction", {}).get("P15"),
                             gpu.get("mean_c"), gpu.get("peak_neighboring_sample_c"), gpu.get("coverage"),
                             cpu.get("mean_c"), cpu.get("coverage"), cltm.get("p_state_fraction"),
                             cltm.get("coverage"), power.get("PWR_ZONE", 0) if power else None,
                             " ".join(sorted(thermal.get("macos_thermal_state", {}).get("fractions", {}))),
                             " ".join(sorted(thermal.get("low_power_mode", {}).get("fractions", {})))])


def resident_timeline(samples, windows, start, end, **options):
    """Measure sustained decode in five-minute wall-clock bins on the monitor's uptime clock."""
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError("Expected increasing resident start and end uptimes")
    if not samples or start < samples[0]["uptime"] or end > samples[-1]["uptime"]:
        raise ValueError("Counters do not cover the resident interval")
    resident = [w for w in windows if start <= w["startUptime"] and w["endUptime"] <= end]
    times = [s["uptime"] for s in samples]

    def summarize_slice(a, b):
        selected = [w for w in resident if a <= w["startUptime"] < b]
        row = {"start_wall_seconds": a - start, "end_wall_seconds": b - start,
               "rounds": len(selected), "confirmed_tokens": 0, "decode_seconds": 0}
        if not selected:
            return row
        # Include neighboring thermal readings even when AMC samples are much denser.
        left = max(0, bisect_right(times, selected[0]["startUptime"] - 2) - 1)
        right = bisect_right(times, selected[-1]["endUptime"] + 2) + 1
        report = summarize(samples[left:right], selected, **options)
        for key in ("confirmed_tokens", "decode_seconds", "confirmed_tokens_per_second",
                    "dram_GB_per_second", "gpu_dram_GB_per_second", "system_dram_GB_per_second",
                    "system_dram_GB_per_confirmed_token", "rated_shared_memory_GB_per_second",
                    "system_dram_fraction_of_rated_bandwidth",
                    "gpu_dram_GB_per_confirmed_token", "gpu_command_time_fraction",
                    "cpu_cluster_dram_GB_per_second", "system_gpu_device_utilization_percent",
                    "gpu_reported_state_fraction", "target_budget", "thermal"):
            if key in report:
                row[key] = report[key]
        return row

    return {
        "resident_seconds": end - start,
        "boundary": "Complete resident rounds are assigned to bins by start uptime. Build and tool time count toward wall time.",
        "after_half_wall_time": summarize_slice(start + (end - start) / 2, end),
        "last_five_wall_minutes": summarize_slice(max(start, end - 300), end),
        "five_minute_bins": [summarize_slice(start + offset, min(start + offset + 300, end))
                             for offset in range(0, math.ceil(end - start), 300)],
    }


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
    parser.add_argument("--thermal-csv", type=Path, help="Also save ten-second bins when thermal readings are present")
    parser.add_argument("--resident-uptime", nargs=2, type=float, metavar=("START", "END"),
                        help="Also report five-minute wall-clock bins and the latter half of the model-resident interval")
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
        stages = target_stage_profile(rows, selected, **options)
        if stages is not None:
            report["target_stage_profile"] = stages
        if args.resident_uptime:
            report["resident_timeline"] = resident_timeline(rows, selected, *args.resident_uptime, **options)
        if args.thermal_csv:
            write_thermal_csv(args.thermal_csv, rows, selected)
        print(json.dumps(report, indent=2))
    except (KeyError, ValueError) as e:
        parser.exit(1, f"Cannot summarize bandwidth: {e}\n")
