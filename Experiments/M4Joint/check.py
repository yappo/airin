"""Check a single generation with one fixed input. Never run generated code."""
import argparse
import collections
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

root = Path(__file__).resolve().parents[2]
executable = root / ".build/M4Joint/airin-joint"
prompt = (b"Write a Python function that returns the first n primes. "
          b"Explain why it works, then write three tests.\n")
profiles = ("bandwidth", "speed", "adaptive", "broad", "boundary", "overlap", "eight")
revision = "b2ba2a33a33b9885ec2795ad418bcf54735499d1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cooling_sample(reading):
    temperatures = reading["sensors_c"]
    averages = {
        name: statistics.mean(v for k, v in temperatures.items() if k.startswith(name) and 0 < v < 140)
        for name in ("Tp", "Te", "Tg")
    }
    return dict(time=reading["uptime"], state=reading["state"], low_power=reading["low_power_mode"],
                **averages)


def cool(monitor):
    """Wait for nominal conditions. Never alter power settings or cooling."""
    samples = collections.deque(maxlen=3)
    readings = collections.deque(maxlen=3)
    keys = [group + "DCS " + op for group in ("", "GFX ", "PCPU ", "ECPU ") for op in ("RD", "WR")]
    start = time.monotonic()
    with subprocess.Popen([monitor, "902", "1000", "--gpu-states"], stdout=subprocess.PIPE) as p:
        try:
            for line in p.stdout:
                row = json.loads(line)
                if "thermal" in row:
                    s = cooling_sample(row["thermal"])
                    if s["state"] == 0 and not s["low_power"] and max(s[k] for k in ("Tp", "Te", "Tg")) <= 55:
                        samples.append(s)
                        readings.append([row["uptime"], *[row[key] for key in keys]])
                    else:
                        samples.clear()
                        readings.clear()
                    if len(samples) == 3:
                        # Keep the pre-launch baseline separate. Never subtract
                        # it from a busy interval or filter runs by bandwidth.
                        dt = readings[-1][0] - readings[0][0]
                        values = [(v - u) * 1e-9 / dt for u, v in zip(readings[0][1:], readings[-1][1:])]
                        background = dict(seconds=dt, counters=list(readings), total=sum(values[:2]),
                                          gpu=sum(values[2:4]), cpu=sum(values[4:]))
                        return dict(seconds=time.monotonic() - start, last=list(samples), background=background)
                if time.monotonic() - start >= 900:
                    break
        finally:
            if p.poll() is None:
                p.terminate()
    raise RuntimeError("Did not reach the nominal M4 starting conditions in 15 minutes")


def position_span(response):
    return {"positions-2": 2, "positions-4": 4, "cpu": 4, "relay": 4}.get(response["plan"].get("target"), 0)


def verify_relay(answer, span):
    """Reconstruct the two ranges and verify every interrupted CPU computation."""
    trace = answer.get("trace", answer.get("work"))
    single = answer["plan"]["profile"] == "reference"
    serial = answer["plan"]["serial"]
    phases, cutoffs = answer["phases"], answer["cutoffs"]
    if single:
        # A reference redrafts the same group, but computes each used input alone.
        layout = [((span + j) % (2 * span), 1, 1) for k in answer["kept"] for j in range(k)]
    else:
        layout = [(span, n, k) for n, k in zip(answer["proposed"], answer["kept"])]
    require(len(phases) == len(cutoffs) == len(layout) and max(answer["proposed"]) <= 2 * span,
            "Invalid relay schedule")
    cpu_jobs = gpu_jobs = commands = deferred = 0
    adaptive = answer["plan"]["profile"] == "adaptive" and not serial
    require(len(answer["confidence"]) == len(layout), "Missing scheduling probability")
    for (phase, cpu, gpu, used, lo, hi), (start, size, k), cutoff, chance in zip(
            phases, layout, cutoffs, answer["confidence"]):
        require(phase == start and cpu + gpu == size and k == used, "Incorrect relay phase")
        require(0 <= cpu <= span and gpu == (min(size, span) if phase >= span else 0),
                "Incorrect relay placement")
        require(lo == commands and hi - lo == (20 if gpu else 0), "Missing relay stage")
        commands = hi
        if cutoff:
            require(-1 <= cutoff <= 41 and cpu > 0 and 0 < k <= gpu, "Cancelled a usable CPU token")
        if cpu and gpu:
            require(0 <= chance <= 1, "Invalid scheduling probability")
            if adaptive and chance < 0.8:
                deferred += 1
            if k <= gpu and (serial or adaptive and chance < 0.8):
                require(cutoff == -1, "CPU ran after a known rejection")
        else:
            require(chance == -1, "Unexpected scheduling probability")
        if gpu:
            if trace:
                first, last = trace["device"][lo], trace["device"][hi - 1]
                require(trace["fronts"][gpu_jobs] == [first[0], last[1], 0, gpu, 0],
                        "Incorrect GPU leader")
            gpu_jobs += 1
        if cpu and cutoff != -1:
            if trace:
                h = trace["host"][cpu_jobs]
                require(h[2:] == [gpu, cpu, max(0, k - gpu)], "Incorrect CPU suffix")
                if cutoff:
                    require(trace["device"][hi - 1][1] <= h[1] + 1e-4, "CPU stopped before GPU decision")
                if gpu and (serial or (adaptive and chance < 0.8)):
                    require(trace["device"][hi - 1][1] <= h[0] + 1e-4, "CPU started before release")
            cpu_jobs += 1
    require(gpu_jobs == answer["submittedGroups"] and answer["discardedGroups"] == 0, "Wrong relay count")
    require(0 <= answer["deferredSeconds"] <= answer["decodeSeconds"] and
            (deferred or answer["deferredSeconds"] == 0), "Incorrect relay deferral")
    if trace:
        decisions = sum(answer["kept"]) if "trace" in answer else 0
        require(len(trace["scores"]) == decisions and
                all(len(bytes.fromhex(h)) == 32 for h in trace["scores"]), "Missing relay scores")
        require(len(trace["host"]) == cpu_jobs and len(trace["fronts"]) == gpu_jobs and
                len(trace["device"]) == commands, "Incomplete relay trace")
        waits = answer["waits"]
        require(all(a[1] <= b[0] for a, b in zip(waits, waits[1:])), "Overlapping CPU waits")
        for begin, end, depth in waits:
            require(0 <= depth < 40 and depth % 2 == 0 and
                    any(offset > 0 and x <= begin <= end <= y for x, y, offset, *_ in trace["host"]),
                    "Unaccounted relay wait")


def verify_positions(answer, span):
    """Check position ownership even after a rejected prediction or a bank switch."""
    if answer.get("plan", {}).get("target") == "relay":
        return verify_relay(answer, span)
    pos = cpu_jobs = gpu_jobs = commands = discarded = 0
    phases = answer["phases"]
    cpu_target = answer.get("plan", {}).get("target") == "cpu"
    require(len(phases) == len(answer["kept"]), "Missing position phases")
    trace = answer.get("trace")
    for (phase, cpu, gpu, used, lo, hi), predicted, count in zip(phases, answer["proposed"], answer["kept"]):
        if cpu_target:
            require(gpu == 0 and 0 < cpu <= span, "CPU placement changed")
        require(phase == (0 if cpu_target else pos % (2 * span)) and predicted == cpu + gpu and count == used,
                "Incorrect phase or proposal length")
        cpu_offset, gpu_offset = (0, cpu) if phase < span else (gpu, 0)
        require(0 <= cpu <= span and 0 <= gpu <= span and
                all((phase + cpu_offset + i) % (2 * span) < span for i in range(cpu)) and
                all((phase + gpu_offset + i) % (2 * span) >= span for i in range(gpu)),
                "Changed target for an absolute position")
        require(lo == commands and hi - lo == (20 if gpu else 0), "Missing two-layer Metal stage")
        if cpu:
            if trace:
                host = trace["host"][cpu_jobs]
                require(host[2:] == [cpu_offset, cpu, max(0, min(cpu, count - cpu_offset))], "CPU commits")
            cpu_jobs += 1
        if gpu:
            dropped = int(count <= gpu_offset)
            if trace:
                first, last = trace["device"][lo], trace["device"][hi - 1]
                require(trace["fronts"][gpu_jobs] == [first[0], last[1], gpu_offset, gpu, dropped],
                        "GPU position range")
            gpu_jobs += 1
            discarded += dropped
        pos += count
        commands = hi
    require(gpu_jobs == answer["submittedGroups"] and discarded == answer["discardedGroups"],
            "GPU position groups")
    if trace:
        require(len(trace["host"]) == cpu_jobs and len(trace["fronts"]) == gpu_jobs and
                len(trace["device"]) == commands, "Wrong number of stages")
        require(len(trace["scores"]) == cpu_jobs + gpu_jobs, "Missing vocabulary hashes")
        waits = answer["waits"]
        require(all(a[1] <= b[0] for a, b in zip(waits, waits[1:])), "Overlapping CPU waits")
        for begin, end, depth in waits:
            require(0 <= depth < 40 and depth % 2 == 0 and
                    any(offset > 0 and x <= begin <= end <= y for x, y, offset, *_ in trace["host"]),
                    "Unaccounted CPU wait")


def device_coverage(lane):
    """Merge Metal timestamps for duration only. Preserve the trace for ownership checks."""
    result = []
    for x, y in sorted(lane):
        require(0 < x <= y and math.isfinite(y), "Invalid device timestamp")
        if result and x <= result[-1][1]:
            result[-1][1] = max(y, result[-1][1])
        else:
            result.append([x, y])
    return result


def verify_eight(steps, fronts):
    """A group reaches the GPU only when its first input can be used."""
    expected = []
    for proposed, kept in steps:
        require(1 <= kept <= proposed <= 16, "Invalid pair of GPU groups")
        expected.append([0, min(8,proposed), 0, min(8,kept)])
        if kept > 8:
            expected.append([8, proposed-8, 0, kept-8])
    require([item[2:] for item in fronts] == expected, "Unexpected GPU group or rejected suffix")


def validate_anchors(answer, trace):
    # Other schedules may have different experimental timing fields.
    if answer["plan"]["profile"] != "overlap":
        return []
    jobs = answer["anchorWork"]
    require(not (answer["plan"]["serial"] and jobs), "Serial control started a GPU prefix")
    require(len(jobs) < len(answer["kept"]) or not jobs, "Unexpected number of GPU prefixes")
    last = 0
    for start, end, slot in jobs:
        i = int(slot)
        require(slot == i and last < i < len(trace["device"]) and 0 < start < end,
                "Invalid GPU prefix")
        require(trace["fronts"][i][2] == 0 and start <= trace["device"][i][0],
                "GPU prefix must precede the rest of its group")
        last = i
    return [[a,b] for a,b,i in jobs]


def check_worker_mode(answer, enabled):
    require(type(enabled) is bool and ("reclaimedPartitions" in answer) == enabled,
            "CPU worker policy changed")
    if enabled:
        count = answer["reclaimedPartitions"]
        require(type(count) is int and count >= 0, "Invalid reclaimed CPU partition count")


def validate(answer, limit, *, split_width=2):
    # Experimental decoders can evaluate two adjacent pairs together.
    # Keep the standard split path limited to a single pair.
    require(split_width in (2, 4), "Unsupported split width")
    ids = answer["tokens"]
    count = len(ids) - 1 - int(answer["stopped"])
    require(answer["revision"] == revision, "Unexpected checkpoint")
    require(answer["inputCount"] == 45, "Unexpected input template")
    require(len(ids) == limit or answer["stopped"], "Truncated output")
    require(len(ids) <= limit and count == answer["confirmed"] > 0, "Token accounting")
    require(all(0 <= i < 248320 and i not in (248044, 248046) for i in ids[:-1]), "Unexpected ID")
    require(answer["stopped"] == (ids[-1] in (248044, 248046)), "End marker")
    if answer["plan"]["profile"] == "overlap":
        require(answer["timedWait"] is True, "Untimed waits in overlap profile")
    steps = list(zip(answer["proposed"], answer["kept"]))
    require(len(steps) == len(answer["kept"]) == len(answer["proposed"])
            and all(0 < k <= n for n, k in steps)
            and sum(k for n, k in steps) == len(ids)-1, "Incorrect verification history")
    remaining = limit - 1
    for proposed, kept in steps:
        require(proposed <= remaining, "Proposed a token beyond the output budget")
        remaining -= kept
    relay = answer["plan"].get("target") == "relay"
    if answer["plan"]["profile"] == "reference" and not relay:
        require(all(n == 1 for n, _ in steps), "The reference must confirm one token at a time")
    seconds = answer["decodeSeconds"]
    require(math.isclose(seconds * answer["tokensPerSecond"], count), "Incorrect rate")
    require(0 <= answer["concurrentSeconds"] <= seconds, "Incorrect overlap")
    span = position_span(answer)
    if span:
        verify_positions(answer, span)
    if answer["plan"]["serial"]:
        # Relay may skip a suffix that the leading GPU group has already rejected.
        require(answer["concurrentSeconds"] == 0 and (span or answer["discardedGroups"] == 0),
                "Serial run overlapped")
    else:
        require(answer["concurrentSeconds"] > 0, "No concurrent target work")
    if answer["plan"]["profile"] in ("boundary", "overlap"):
        require(answer["plan"]["target"] == "split", "Boundary requires split target")
        require(0 <= answer["selectedAlternatives"] <= answer["alternatives"] <=
                answer["completeSearches"] <= len(steps), "Alternate selection accounting")
    if span or answer["plan"]["profile"] in ("boundary", "overlap"):
        jobs = answer["sharedRows"]
        require(not (jobs and answer["plan"]["serial"]), "Serial target delegated output rows")
        for job in jobs:
            require(1 <= job["batch"] <= (span or split_width) and job["firstRow"] == 248320 - 128 * (248320 // 128 * 39 // 100),
                    "Vocabulary row partition")
            require(job["gpuEnd"] > job["gpuStart"] > 0 and
                    job["completed"] >= job["cpuEnd"] >= job["cpuStart"] > 0,
                    "Invalid vocabulary interval")
    if answer["plan"].get("target") == "cpu":
        require(len(jobs) == (0 if answer["plan"]["serial"] else len(steps)), "Missing CPU projection")
        require(all(job["batch"] == n for job, (n, _) in zip(jobs, steps)), "Wrong vocabulary batch")
        require(answer["submittedGroups"] == 0 and not answer["waits"], "Unexpected GPU target work")
    has_work = relay or answer["plan"]["profile"] in ("overlap", "eight")
    if "trace" in answer or (has_work and "work" in answer):
        trace = answer.get("trace", answer.get("work"))
        if not span:
            gpu = answer["plan"].get("target", "split") == "gpu"
            scored = trace["device"] if gpu else trace["host"]
            if answer["plan"]["verify"]:
                require(len(trace["scores"]) == len(scored) > 0, "Missing score hashes")
            else:
                require(not trace["scores"], "Unexpected score hashes in speed trial")
            require(len(trace["fronts"]) == len(trace["device"]) == answer["submittedGroups"], "GPU submissions")
            if answer["plan"]["profile"] == "eight":
                require(gpu, "Grouped GPU verification needs a GPU target")
                verify_eight(steps, trace["fronts"])
            if "decisionScores" in answer:
                hashes = answer["decisionScores"]
                require(gpu and answer["plan"]["verify"] and len(hashes) == len(ids)-1
                        and all(len(bytes.fromhex(v)) == 32 for v in hashes), "GPU decision hashes")
            commits = trace["fronts"] if gpu else trace["host"]
            require(sum(int(t[-1]) for t in commits) == len(ids)-1, "Commit count")
        require(all(len(bytes.fromhex(v)) == 32 for v in trace["scores"]), "Invalid SHA-256")
        require(sum(int(t[4]) for t in trace["fronts"]) == answer["discardedGroups"], "Speculation accounting")
        lane = trace["host"]
        require(all(t[0] < t[1] for t in lane) and
                all(a[1] <= b[0] for a, b in zip(lane, lane[1:])), "Invalid host timestamps")
        anchors = validate_anchors(answer, trace)
        coverage = device_coverage(trace["device"] + anchors)
        overlap = sum(max(0, min(a[1], b[1]) - max(a[0], b[0]))
                      for a in trace["host"] for b in coverage)
        if span:
            overlap -= sum(max(0, min(a[1], b[1]) - max(a[0], b[0]))
                           for a in answer["waits"] for b in coverage)
        if answer["plan"].get("target") == "cpu":
            for job, (start, end, *_) in zip(jobs, lane):
                require(start <= job["cpuStart"] <= job["completed"] <= end, "Vocabulary timing")
                overlap += max(0, min(job["gpuEnd"], job["cpuEnd"]) - max(job["gpuStart"], job["cpuStart"]))
        require(math.isclose(overlap, answer["concurrentSeconds"], abs_tol=1e-8), "Incorrect simultaneous time")
    if "systemGBps" in answer:
        m = answer["systemGBps"]
        before, after = m["countersBefore"], m["countersAfter"]
        require(len(before) == len(after) == 8 and
                all(type(a) is int and type(b) is int and 0 <= a <= b for a, b in zip(before, after)),
                "Counters missing or reset")
        require(0 < m["begin"] < m["end"] and m["uncertaintySeconds"] >= 0, "Invalid counter bracket")
        diff = [b-a for a, b in zip(before, after)]
        dt = seconds + m["uncertaintySeconds"]/2
        require(math.isclose(dt, m["intervalSeconds"]) and math.isclose(m["end"]-m["begin"], seconds),
                "Counter interval")
        for key, value in (("read", diff[0]), ("write", diff[1]), ("total", sum(diff[:2])),
                           ("cpu", sum(diff[4:])), ("gpu", sum(diff[2:4])),
                           ("other", sum(diff[:2])-sum(diff[2:]))):
            require(math.isclose(m[key], value * 1e-9 / dt, abs_tol=1e-7), key)
        require(math.isclose(m["gbPerToken"], sum(diff[:2]) * 1e-9/count)
                and math.isclose(m["percent"], m["total"]/1.2), "Traffic accounting")


def compare(a, b):
    for field in ("tokens", "text", "kept", "proposed", "stopped"):
        require(a[field] == b[field], "Serial mismatch in " + field)
    require(a["trace"]["scores"] == b["trace"]["scores"], "Target scores changed")
    if position_span(a):
        require(a["phases"] == b["phases"], "Placement changed")
        if a["plan"]["target"] == "relay":
            require(a["confidence"] == b["confidence"], "Draft probabilities changed")
        return 248320 * sum(a["kept"] if a["plan"]["target"] == "relay" else a["proposed"])
    layer = "fronts" if a["plan"].get("target", "split") == "gpu" else "host"
    return 248320 * sum(int(interval[3]) for interval in a["trace"][layer])


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


class Trials:
    def __init__(self, directory, record, recheck):
        self.directory = directory
        self.work_stealing = False
        self.record = record
        self.recheck = recheck
        if recheck:
            return
        sys.path.insert(0, str(root / "Scripts"))
        from evaluate import default_m4_monitor, record_m4_counters
        self.recorder = record_m4_counters
        self.monitor = default_m4_monitor(directory)
        require(self.monitor, "Requires Apple's M4, macOS and system counters")
        self.digest = hashlib.sha256(executable.read_bytes()).hexdigest()

    def run(self, label, profile, length, *, serial=False, audit=False, debug=False, cooldown=True):
        out = self.directory / label
        if self.recheck:
            response = json.loads((out / "answer.json").read_bytes())
            settings = json.loads((out / "settings.json").read_bytes())
            require(settings["prompt"].encode() == prompt and settings["debug"] == debug, label)
            require(("--work-stealing" in settings["args"]) == self.work_stealing, label + " worker policy")
        else:
            out.mkdir()
            args = ["--profile", profile, "--max-tokens", str(length), "--json"]
            if self.target != "split":
                args.extend(["--target", self.target])
            if self.work_stealing:
                args.append("--work-stealing")
            if serial:
                args.append("--serial")
            if audit:
                args.append("--audit")
            env = {k: v for k, v in os.environ.items() if not k.startswith(("QWEN_", "AIRIN_", "MTL_"))}
            if debug:
                env["MTL_DEBUG_LAYER"] = "1"
            write(out / "settings.json", dict(args=args, debug=debug, prompt=prompt.decode(), sha256=self.digest))
            if cooldown:
                write(out / "cool.json", cool(self.monitor))
            with self.recorder(self.monitor, out / "counters.jsonl", 240):
                data = subprocess.check_output([executable, *args], input=prompt, cwd=root, env=env, timeout=240)
            require(hashlib.sha256(executable.read_bytes()).hexdigest() == self.digest, "Binary changed")
            response = json.loads(data)
            write(out / "answer.json", response)
        check_worker_mode(response, self.work_stealing)
        validate(response, length)
        expected = dict(profile=profile, length=length, verify=audit, serial=serial or profile == "reference")
        # The initial split-only build predates target selection.
        if self.target != "split" or not self.recheck or "target" in response["plan"]:
            expected["target"] = self.target
        require(response["plan"] == expected, "Unexpected generation plan")
        if self.record:
            require("systemGBps" in response, "Missing direct DRAM counters")
        if not audit:
            text = f'{label}: {response["confirmed"]} tokens, {response["tokensPerSecond"]:.2f} tok/s'
            if m := response.get("systemGBps"):
                text += (f', {m["total"]:.2f} GB/s ({m["percent"]:.2f}%), CPU {m["cpu"]:.2f}, '
                         f'GPU {m["gpu"]:.2f}, other {m["other"]:.2f}, '
                         f'CPU+GPU {m["cpu"]+m["gpu"]:.2f} ({(m["cpu"]+m["gpu"])/1.2:.2f}%), '
                         f'{m["gbPerToken"]:.3f} GB/token')
            print(text, flush=True)
        return response


def run(trials, config):
    trials.target = config.get("target", "split")
    trials.work_stealing = config.get("work_stealing", False)
    limit = 1024 if config["full"] else 128
    reference = trials.run("reference", "reference", limit)
    ids = reference["tokens"]
    if config["full"]:
        require(reference["stopped"], "The reference did not finish")
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    print(len(ids), "reference IDs", digest, flush=True)
    if trials.target == "relay":
        alone = trials.run("individual-audit", "reference", 128, audit=True)
    for profile in config["profiles"]:
        require(profile in profiles, "Unexpected profile")
        candidate = trials.run(profile + "-audit", profile, 128, audit=True, debug=config["metal_validation"])
        serial = trials.run(profile + "-control", profile, 128, serial=True, audit=True)
        checked = compare(candidate, serial)
        if trials.target == "relay":
            for field in ("tokens", "text", "kept", "proposed"):
                require(candidate[field] == alone[field], "Single-step group mismatch in " + field)
            require(alone["trace"]["scores"] == candidate["trace"]["scores"], "Single-step scores changed")
        require(candidate["tokens"] == ids[:128], "Speculative output differs from single step")
        print(profile, checked, "identical scores", flush=True)
        if config["timing"] or config["full"]:
            current = trials.run(profile + "-live", profile, limit)
            for key in ("tokens", "text"):
                require(current[key] == reference[key], "Reply changed in " + key)
            if trials.target == "relay":
                for field in ("proposed", "kept"):
                    require(current[field] == reference[field], "Single-step groups changed in " + field)
            if config["timing"]:
                control = trials.run(profile + "-serial", profile, limit, serial=True)
                extra = ("phases", "confidence") if trials.target == "relay" else ()
                for key in ("tokens", "text", "proposed", "kept") + extra:
                    require(current[key] == control[key], "Timing serial mismatch in " + key)
        print(profile, len(ids), "matching IDs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("split","gpu","cpu","positions-2","positions-4","relay"), default="split")
    parser.add_argument("--work-stealing", action="store_true", help="Allow the CPU coordinator to take unstarted partitions")
    parser.add_argument("--full", action="store_true", help="Also check until end of reply")
    parser.add_argument("--profile", choices=profiles, action="append")
    parser.add_argument("--metal-validation", action="store_true", help="Enable validation for parallel audits")
    parser.add_argument("--timing", action="store_true", help="Compare concurrent and serial without hashing")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--record", type=Path, help="Create a new output directory")
    group.add_argument("--recheck", type=Path, help="Validate existing answers off-line, ignoring other options")
    args = parser.parse_args()
    if args.recheck:
        config = json.loads((args.recheck / "config.json").read_bytes())
        run(Trials(args.recheck, True, True), config)
        return
    if args.target == "gpu" and args.profile and set(args.profile) & {"boundary", "overlap"}:
        parser.error("The boundary and overlap profiles require --target split")
    if args.target != "gpu" and args.profile and "eight" in args.profile:
        parser.error("The eight profile requires --target gpu")
    chosen = args.profile or [p for p in profiles if
                             (p not in ("boundary", "overlap") or args.target == "split") and
                             (p != "eight" or args.target == "gpu")]
    if args.target == "relay":
        if args.profile and not set(args.profile) <= {"speed", "adaptive"}:
            parser.error("Relay supports the speed and adaptive profiles")
        chosen = args.profile or ["speed", "adaptive"]
    if args.target.startswith("positions-") or args.target == "cpu":
        if args.profile and set(args.profile) != {"speed"}:
            parser.error("Position scheduling checks the speed profile against reference")
        chosen = ["speed"]
    config = dict(target=args.target, profiles=list(dict.fromkeys(chosen)), full=args.full,
                  timing=args.timing, metal_validation=args.metal_validation, work_stealing=args.work_stealing)
    if args.record:
        args.record.mkdir(parents=True)
    with nullcontext(args.record) if args.record else tempfile.TemporaryDirectory() as directory:
        write(Path(directory) / "config.json", config)
        run(Trials(Path(directory), bool(args.record), False), config)


if __name__ == "__main__":
    main()
