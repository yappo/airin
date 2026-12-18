"""Run successive full replies with the same verified binary, one request at a time."""
import argparse
import json
from pathlib import Path
import sys

from check import Trials, compare, require, validate, write


def read(path):
    return json.loads(path.read_bytes())


def summarize(answers):
    require(len(answers) >= 2, "Expected at least two replies")
    ds = [a["systemGBps"] for a in answers]
    for i, m in enumerate(ds):
        require(m["end"] > m["begin"] > 0 and m["intervalSeconds"] > 0, "Clock did not advance")
        if i:
            require(ds[i-1]["end"] <= m["begin"], "Concurrent replies")
            require(all(a <= b for a, b in zip(ds[i-1]["countersAfter"], m["countersBefore"])),
                    "Counter discontinuity between replies")
    # Use raw bytes and exact durations. Keep the gaps for teardown, loading,
    # prefill, setup and launching the next request outside the decode totals.
    dt = sum(m["intervalSeconds"] for m in ds)
    seconds = sum(a["decodeSeconds"] for a in answers)
    count = sum(a["confirmed"] for a in answers)
    def delta(m, i):
        return m["countersAfter"][i] - m["countersBefore"][i]
    amounts = [sum(delta(m, i) for m in ds) for i in range(8)]
    require(min(amounts) >= 0 and seconds > 0 and count > 0, "Invalid aggregate")
    size = sum(amounts[:2])
    gpu = sum(amounts[2:4]) * 1e-9 / dt
    cpu = sum(amounts[4:]) * 1e-9 / dt
    total = size * 1e-9 / dt
    wall = ds[-1]["end"] - ds[0]["begin"]
    return dict(count=len(answers), confirmed=count, decodeSeconds=seconds, intervalSeconds=dt,
                firstToLastSeconds=wall, betweenSeconds=wall-seconds, totalBytes=size,
                cpu=cpu, gpu=gpu, other=total-cpu-gpu, total=total, percent=total/1.2,
                cpuPlusGPU=cpu+gpu, cpuPlusGPUPercent=(cpu+gpu)/1.2,
                tps=count/seconds, gbPerToken=size*1e-9/count,
                worstThermalState=max(a["worstThermalState"] for a in answers),
                peakSwapGrowthBytes=max(a["peakSwapGrowthBytes"] for a in answers))


def series(directory, config, recheck):
    profile = config["profile"]
    base = config["baseline"]
    use_serial = config.get("serial", False)
    require(type(use_serial) is bool, "Invalid serial flag")
    count = config["count"]
    require(type(count) is int and count >= 2, "Expected two or more requests")
    require(base and Path(base).name == base and base not in (".", ".."), "Use a sibling baseline")
    source = directory.parent / base
    meta = read(source / "config.json")
    require(meta["full"] and meta["timing"] and profile in meta["profiles"], "Need a full validated baseline")
    require(Path(profile).name == profile and profile not in ("", ".", ".."), "Unexpected profile")
    prior = Trials(source, True, True)
    prior.target = meta["target"]
    prior.work_stealing = meta.get("work_stealing", False)
    ref = prior.run("reference", "reference", 1024)
    expected = prior.run(profile+"-live", profile, 1024)
    serial = prior.run(profile+"-serial", profile, 1024, serial=True)
    audit = prior.run(profile+"-audit", profile, 128, audit=True, debug=meta["metal_validation"])
    control = prior.run(profile+"-control", profile, 128, serial=True, audit=True)
    compare(audit, control)
    require(ref["stopped"] and audit["tokens"] == ref["tokens"][:128], "Incomplete reference")
    require(expected["tokens"] == serial["tokens"] == ref["tokens"] and
            expected["text"] == serial["text"] == ref["text"], "Baseline reply changed")
    if prior.target == "relay":
        single = prior.run("individual-audit", "reference", 128, audit=True)
        require(single["trace"]["scores"] == audit["trace"]["scores"] and
                all(single[k] == audit[k] for k in ("tokens", "text", "proposed", "kept")),
                "Baseline does not match individual decisions")
    if use_serial:
        expected = serial
    def digest(name):
        return read(source / name / "settings.json")["sha256"]
    sha = digest("reference")
    require(all(digest(profile+"-"+suffix) == sha for suffix in ("live", "serial", "audit", "control")),
            "Different baseline executables")
    if prior.target == "relay":
        require(digest("individual-audit") == sha, "Different reference executable")
    trials = Trials(directory, True, recheck)
    trials.target = prior.target
    trials.work_stealing = prior.work_stealing
    if not recheck:
        require(sha == trials.digest, "Rebuild and validate the baseline with this binary")
    replies = []
    for i in range(count):
        label = "reply-%02d" % (i+1)
        a = trials.run(label, profile, 1024, serial=use_serial, cooldown=i == 0)
        require(read(directory / label / "settings.json")["sha256"] == sha, "Executable changed")
        require((directory / label / "cool.json").is_file() == (i == 0), "Unexpected cooling")
        require(a["stopped"] and a["plan"] == expected["plan"], "Different mode")
        if prior.target == "relay":
            require(a["confidence"] == expected["confidence"], "Scheduling probabilities changed")
        for key in ("tokens", "text", "kept", "proposed", "phases"):
            require(a[key] == expected[key], f"{label} mismatch in {key}")
        replies.append(a)
    result = summarize(replies)
    if recheck:
        require(result == read(directory / "summary.json"), "Summary mismatch")
    else:
        write(directory / "summary.json", result)
    return result


def continuous(stream, count):
    """Validate the fixed benchmark from a single --repeat invocation."""
    require(2 <= count <= 16, "Use --count 2 to 16 and the same --repeat count")
    replies = []
    fields = ("revision", "inputCount", "plan", "tokens", "text", "proposed", "kept",
              "phases", "confidence", "stopped")
    for line in stream:
        require(len(replies) < count, "Too many replies")
        reply = json.loads(line)
        plan = reply["plan"]
        require(not plan["verify"] and plan["length"] == 1024 and reply["stopped"],
                "Expected a complete timed response with --max-tokens 1024")
        require("systemGBps" in reply, "Missing bandwidth counters")
        validate(reply, 1024)
        if replies:
            require(all(replies[0][k] == reply[k] for k in fields) and
                    replies[0].get("timedWait", False) == reply.get("timedWait", False),
                    "Changed schedule or response")
        replies.append(reply)
    require(len(replies) == count, "Truncated stream")
    result = summarize(replies)
    for channel, name in enumerate(("read", "write")):
        amount = sum(r["systemGBps"]["countersAfter"][channel] -
                     r["systemGBps"]["countersBefore"][channel] for r in replies)
        result[name] = amount * 1e-9 / result["intervalSeconds"]
    return dict(plan=replies[0]["plan"], timedWait=replies[0].get("timedWait", False),
                summary=result, replies=[dict(tps=r["tokensPerSecond"], total=r["systemGBps"]["total"],
                                               cpu=r["systemGBps"]["cpu"], gpu=r["systemGBps"]["gpu"])
                                         for r in replies])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Full check.py results from the current binary")
    parser.add_argument("--profile", default="speed")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--serial", action="store_true", help="Repeat the serial control instead")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", type=Path, help="New directory next to the baseline")
    group.add_argument("--recheck", type=Path, help="Check saved records offline")
    group.add_argument("--summarize", action="store_true",
                       help="Read the fixed benchmark's --repeat NDJSON from stdin. Set --count to match.")
    args = parser.parse_args()
    if args.summarize:
        result = continuous(sys.stdin, args.count)
    elif args.recheck:
        result = series(args.recheck, read(args.recheck / "config.json"), True)
    else:
        if args.count < 2 or not args.baseline or args.baseline.resolve().parent != args.record.resolve().parent:
            parser.error("Use --count >= 2 and a --baseline in the same parent directory as --record")
        config = dict(profile=args.profile, baseline=args.baseline.resolve().name,
                      count=args.count, serial=args.serial)
        args.record.mkdir()
        write(args.record / "config.json", config)
        result = series(args.record, config, False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
