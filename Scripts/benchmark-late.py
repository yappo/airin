"""Generate a recorded coding session's held-out final continuation on an M4."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluate import default_m4_monitor, record_m4_counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("transcript", type=Path, help="JSONL turns containing input, output and terminal token IDs")
    parser.add_argument("--seed", type=int, required=True, help="Original verified sampler seed")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--profile-every", type=int, default=0, metavar="N",
                        help="Sample GPU stage timestamps every N decode rounds (0 disables profiling)")
    parser.add_argument("--output", type=Path, default=Path(".runs/late-replay"))
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64 or args.count <= 0:
        parser.error("Expected a UInt64 seed and a positive output count")
    if args.profile_every < 0:
        parser.error("The profiling interval cannot be negative")
    if not args.transcript.is_file() or not (args.model / "config.json").is_file():
        parser.error("Cannot find the transcript or local model")
    out = (args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")).resolve()
    out.mkdir(parents=True)
    monitor = default_m4_monitor(out)
    if monitor is None:
        parser.error("This bandwidth benchmark requires an Apple M4")
    metrics = out / "metrics.json"
    counters = out / "gpu-counters.jsonl"
    env = dict(os.environ, QWEN_MEASURE_GPU="1", QWEN_REPLAY_TRANSCRIPT=str(args.transcript.resolve()),
               QWEN_PREFILL_PARITY_MODEL=str(args.model.resolve()), QWEN_REPLAY_SEED=str(args.seed),
               QWEN_REPLAY_COUNT=str(args.count), QWEN_REPLAY_PROFILE_EVERY=str(args.profile_every), QWEN_REPLAY_METRICS=str(metrics))
    log_path = out / "test.log"
    with log_path.open("w") as log, record_m4_counters(monitor, counters, 1800):
        trial = subprocess.run(["swift", "test", "-c", "release", "--no-parallel", "--filter",
                                "verifiedGenerationMatchesHeldOutContinuation"], cwd=Path(__file__).resolve().parents[1],
                               env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    if trial.returncode or not metrics.is_file():
        parser.exit(1, f"Continuation replay did not produce verified metrics. See {log_path}\n")
    command = [sys.executable, Path(__file__).with_name("summarize-bandwidth.py"), "--include-late",
               "--peak-gb-s", "120", "--target-tok-s", "50", counters, metrics]
    report = json.loads(subprocess.check_output(command, text=True))
    run = json.loads(metrics.read_text())
    report.update(prefix_tokens=run["inputTokens"], verified_output_ids=run["generatedTokens"],
                  sampler_seed=str(args.seed), transcript=str(args.transcript.resolve()),
                  transcript_sha256=hashlib.sha256(args.transcript.read_bytes()).hexdigest())
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out / "report.json")


if __name__ == "__main__":
    main()
