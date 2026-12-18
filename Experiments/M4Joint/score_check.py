"""Check every GPU or relay decision or each early layer-split batch against its control."""
import argparse
import json
from pathlib import Path

from check import Trials, compare, require, write


def read(path):
    return json.loads(path.read_bytes())


def decisions(folder, baseline, recheck):
    require(baseline and Path(baseline).name == baseline and baseline not in (".", ".."),
            "Expected a sibling baseline")
    source = folder.parent / baseline
    cfg = read(source/"config.json")
    split = cfg.get("target") == "split"
    gpu = cfg.get("target") == "gpu"
    profiles = {"overlap"} if split else {"eight"} if gpu else {"speed", "adaptive"}
    require((split or gpu or cfg.get("target") == "relay") and cfg["full"] and cfg["timing"]
            and profiles <= set(cfg["profiles"]), "Need a full relay, GPU eight or split overlap baseline")
    expected = read(source/"reference/answer.json")
    digest = read(source/"reference/settings.json")["sha256"]
    trials = Trials(folder, True, recheck)
    trials.target = cfg["target"]
    trials.work_stealing = cfg.get("work_stealing", False)
    if not recheck:
        require(trials.digest == digest, "Executable changed since timing")
    def check(name, profile, serial):
        a = trials.run(name, profile, 1024, serial=serial, audit=True, debug=not serial,
                       cooldown=(name == ("serial" if split else "single")))
        require(read(folder/name/"settings.json")["sha256"] == digest, "Changed executable")
        fields = ("tokens","text") if split or gpu else ("tokens","text","proposed","kept")
        require(a["stopped"] and all(a[k] == expected[k] for k in fields),
                "Different full reply in " + name)
        return a

    if split:
        # Each hash covers all rows for a whole group, including any rejected
        # suffix. A single-position run has different grouping. Use a serial
        # run with the same grouping and compare the full output separately.
        serial = check("serial", "overlap", True)
        live = check("overlap", "overlap", False)
        for trial, label in ((serial, "overlap-serial"), (live, "overlap-live")):
            control = read(source / label / "answer.json")
            require(read(source / label / "settings.json")["sha256"] == digest,
                    "Different timed executable")
            require(all(trial[k] == control[k] for k in
                        ("tokens","text","proposed","kept","alternatives","selectedAlternatives")) and
                    len(trial["anchorWork"]) == len(control["anchorWork"]),
                    "The instrumented schedule changed")
        count = compare(live, serial)
        print("overlap", len(live["tokens"]), "matching IDs and", count, "identical scores", flush=True)
        return count

    single = check("single", "reference", True)
    if gpu:
        require(single["decisionScores"] == single["trace"]["scores"],
                "Single-position scores are inconsistent")
        for profile in ("eight","speed"):
            if profile not in cfg["profiles"]:
                continue
            serial = check(profile+"-serial", profile, True)
            live = check(profile+"-live", profile, False)
            require(live["decisionScores"] == serial["decisionScores"] == single["decisionScores"],
                    "GPU scores changed between individual and grouped verification")
            for answer,label in ((live,profile+"-live"),(serial,profile+"-serial")):
                timed = read(source/label/"answer.json")
                require(read(source/label/"settings.json")["sha256"] == digest and
                        all(answer[k] == timed[k] for k in ("tokens","text","kept","proposed")),
                        "Timed GPU verification used another schedule")
            total = compare(live, serial)
            print(profile, len(live["tokens"]), "matching IDs and", total, "identical grouped scores", flush=True)
        return len(single["decisionScores"]) * 248320

    serial = check("serial", "speed", True)
    require(single["trace"]["scores"] == serial["trace"]["scores"], "Serial scores changed")
    for profile in ("speed", "adaptive"):
        live = check(profile, profile, False)
        timed = read(source/(profile+"-live")/"answer.json")
        require(read(source/(profile+"-live")/"settings.json")["sha256"] == digest,
                "Different live executable")
        require(all(live[k] == timed[k] for k in
                    ("tokens", "text", "phases", "confidence", "proposed", "kept")),
                "The instrumented schedule changed")
        total = compare(live, serial)
        print(profile, len(live["tokens"]), "matching IDs and", total, "identical scores", flush=True)
    return len(single["trace"]["scores"]) * 248320


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Directory with timed relay, GPU eight or split overlap checks")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--recheck", type=Path)
    args = parser.parse_args()
    if args.recheck:
        decisions(args.recheck, read(args.recheck/"config.json")["baseline"], True)
    else:
        if not args.baseline or args.baseline.resolve().parent != args.record.resolve().parent:
            parser.error("Choose a --record next to the --baseline directory")
        args.record.mkdir()
        base = args.baseline.resolve().name
        write(args.record/"config.json", dict(baseline=base))
        decisions(args.record, base, False)


if __name__ == "__main__":
    main()
