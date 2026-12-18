"""Sustained single-reply decode. Use the same binary as the verified baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import check
from check import require, write
from series import read, summarize

REPLIES = 16
SWAP_LIMIT_MIB = 256


def used_mib():
    value = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used\s*=\s*([0-9.]+)M", value)
    require(match, "Missing swap telemetry")
    return float(match.group(1))


def validate_one(row, expected):
    check.validate(row, 1024)
    check.check_worker_mode(row, "reclaimedPartitions" in expected)
    for k in ("tokens", "kept", "proposed", "text", "confidence", "inputCount", "plan", "stopped", "timedWait"):
        require(row[k] == expected[k], "Output or schedule changed in " + k)
    require(row["worstThermalState"] < 2 and row["peakSwapGrowthBytes"] <= SWAP_LIMIT_MIB * 2**20,
            "Thermal or memory limit")
    require("systemGBps" in row, "Missing memory traffic")


def baseline(path, mode):
    opts = read(path / "config.json")
    require(opts["full"] and opts["timing"] and mode in opts["profiles"], "Incomplete baseline")
    prior = check.Trials(path, True, True)
    prior.target = opts["target"]
    prior.work_stealing = opts.get("work_stealing", False)
    expected = prior.run(mode + "-live", mode, 1024)
    serial = prior.run(mode + "-serial", mode, 1024, serial=True)
    reference = prior.run("reference", "reference", 1024)
    probe = prior.run(mode + "-audit", mode, 128, audit=True, debug=opts["metal_validation"])
    control = prior.run(mode + "-control", mode, 128, serial=True, audit=True)
    check.compare(probe, control)
    require(expected["stopped"] and expected["tokens"] == serial["tokens"] == reference["tokens"]
            and expected["tokens"][:128] == probe["tokens"], "Baseline answers disagree")
    records = ["reference", mode + "-live", mode + "-serial", mode + "-audit", mode + "-control"]
    digests = {read(path / record / "settings.json")["sha256"] for record in records}
    require(len(digests) == 1, "Baseline binary mismatch")
    args = ["--target", prior.target, "--profile", mode, "--repeat", str(REPLIES), "--max-tokens", "1024", "--json"]
    if prior.work_stealing:
        args.append("--work-stealing")
    return expected, dict(args=args, debug=False, prompt=check.prompt.decode(), sha256=digests.pop())


def read_block(path, expected):
    rows = [json.loads(line) for line in (path / "runs.jsonl").read_bytes().splitlines()]
    for row in rows:
        validate_one(row, expected)
    return rows


def swap_peak(process, rows):
    # The child reports increases from its own launch, not from block one.
    growth = max((row["peakSwapGrowthBytes"] for row in rows), default=0)
    return max(process["after"], process["before"] + growth / 2**20)


def record(path, blocks, expected, settings):
    trials = check.Trials(path, True, False)
    require(trials.digest == settings["sha256"], "Use the binary that generated the baseline")
    write(path / "settings.json", settings)
    write(path / "cool.json", check.cool(trials.monitor))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QWEN_", "AIRIN_", "MTL_"))}
    base = used_mib()
    status = []
    for i in range(blocks):
        before = used_mib()
        if before > base + SWAP_LIMIT_MIB:
            break
        child = path / str(i + 1)
        child.mkdir()
        require(hashlib.sha256(check.executable.read_bytes()).hexdigest() == trials.digest, "Binary changed")
        with trials.recorder(trials.monitor, child / "counters.jsonl", 480):
            with (child / "runs.jsonl").open("xb") as out:
                proc = subprocess.run([check.executable, *settings["args"]], input=check.prompt,
                                      cwd=check.root, stdout=out, env=env, timeout=480)
        after = used_mib()
        rows = read_block(child, expected)
        entry = dict(before=before, after=after, code=proc.returncode, count=len(rows))
        status.append(entry)
        write(child / "memory.json", dict(before=base, start=before, after=after, code=proc.returncode))
        if len(rows) > 1:
            m = summarize(rows)
            print(f'Block {i+1} · {m["count"]} replies · {m["tps"]:.2f} tok/s · {m["total"]:.2f} GB/s',
                  flush=True)
        if proc.returncode or len(rows) != REPLIES or swap_peak(entry, rows) > base + SWAP_LIMIT_MIB:
            break
    write(path / "status.json", dict(base=base, processes=status))
    require(hashlib.sha256(check.executable.read_bytes()).hexdigest() == trials.digest, "Binary changed")


def aggregate(path, blocks, expected):
    samples = read(path / "cool.json")["last"]
    require(len(samples) == 3 and all(not t["low_power"] and t["state"] == 0 and
            max(t[k] for k in ("Tp", "Te", "Tg")) <= 55 for t in samples), "Invalid admission")
    status = read(path / "status.json")
    processes = status["processes"]
    base = peak = status["base"]
    require(1 <= len(processes) <= blocks, "Unexpected process count")
    all_rows, parts = [], []
    completed = True
    for i, rec in enumerate(processes, 1):
        require(completed and rec["before"] <= base + SWAP_LIMIT_MIB, "Restart after stop")
        child = path / str(i)
        rows = read_block(child, expected)
        require(len(rows) == rec["count"] <= REPLIES and (len(rows) == REPLIES or rec["code"] != 0),
                "Incomplete process")
        memory = dict(before=base, start=rec["before"], after=rec["after"], code=rec["code"])
        require(read(child / "memory.json") == memory, "Memory record changed")
        peak = max(peak, swap_peak(rec, rows))
        completed = rec["code"] == 0 and peak <= base + SWAP_LIMIT_MIB
        if len(rows) > 1:
            parts.append(summarize(rows))
        all_rows.extend(rows)
    result = summarize(all_rows)
    lo = all_rows[0]["systemGBps"]
    hi = all_rows[-1]["systemGBps"]
    wall = result["firstToLastSeconds"]
    full_bytes = sum(hi["countersAfter"][:2]) - sum(lo["countersBefore"][:2])
    return dict(blocks=parts, decoding=result, firstToLastTps=result["confirmed"] / wall,
                firstToLastGBps=full_bytes * 1e-9 / wall, peakSwapGrowthMiB=peak - base,
                complete=completed and len(all_rows) == REPLIES * blocks)


def run(path, recheck):
    config = read(path / "config.json")
    key, mode, blocks = config["baseline"], config["profile"], config["blocks"]
    require(key and Path(key).name == key and key not in (".", ".."), "Baseline must be a sibling")
    require(type(blocks) is int and 1 <= blocks <= 4 and mode in check.profiles, "Unexpected parameters")
    expected, settings = baseline(path.parent / key, mode)
    if not recheck:
        record(path, blocks, expected, settings)
    require(read(path / "settings.json") == settings, "Changed command, prompt or executable")
    summary = aggregate(path, blocks, expected)
    if not recheck:
        write(path / "summary.json", summary)
    require(summary == read(path / "summary.json"), "Sustained statistics changed")
    result = summary["decoding"]
    print(f'{result["count"]} replies · {result["confirmed"]} confirmed · {result["tps"]:.2f} tok/s · '
          f'{result["total"]:.2f} GB/s ({result["percent"]:.2f}%) · {result["gbPerToken"]:.3f} GB/token')
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", type=Path)
    group.add_argument("--recheck", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--profile", choices=check.profiles, default="eight")
    parser.add_argument("--blocks", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.record:
        if not args.baseline or args.baseline.resolve().parent != args.record.resolve().parent:
            parser.error("Provide a --baseline directory next to --record")
        args.record.mkdir()
        write(args.record / "config.json",
              dict(baseline=args.baseline.resolve().name, profile=args.profile, blocks=args.blocks))
    if not run(args.recheck or args.record, bool(args.recheck))["complete"]:
        sys.exit("Stopped before the requested number of replies")
