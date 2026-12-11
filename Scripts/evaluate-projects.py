"""Measure independently implemented CLI programs with the same request and decoder settings."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import signal
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
from evaluate import OFFLINE, default_m4_monitor, record_m4_counters
BANDWIDTH = runpy.run_path(str(ROOT / "Scripts/summarize-bandwidth.py"))["summarize"]
CLI_PROJECTS = {
    "python": ("Python 3", "main.py"),
    "javascript": ("JavaScript (Node.js)", "main.js"),
    "c": ("C", "main.c"),
    "swift": ("Swift", "main.swift"),
}
TASK = ("空のディレクトリから{language}でコマンドラインプログラムを{source}に新規実装してください。"
        "標準入力には空白で区切られた整数が0個以上あります。値の範囲は−100万から100万です。"
        "重複を無視するとき、1ずつ連続する値の最長の列の長さを整数一つで出力してください。"
        "入力順は任意で、空なら0です。依存パッケージは不要です。"
        "実際にビルドまたは構文チェックし、実行して結果を確かめ、最後に手順と結果を日本語で説明してください。")
POLICY = """
(version 1)
(deny default)
(import "system.sb")
(deny network* file-write*)
(allow sysctl-read mach-lookup file-read-metadata)
(allow process-exec (literal (param "EXE")) (subpath "/Applications/Xcode.app/Contents/Developer/Library/Frameworks/Python3.framework"))
(allow file-read* file-map-executable (subpath "/System") (subpath "/usr/lib")
 (subpath "/Applications/Xcode.app/Contents") (subpath "/opt/homebrew/Cellar")
 (subpath "/opt/homebrew/opt") (subpath "/opt/homebrew/lib") (literal (param "EXE"))
 (subpath (param "DIR")) (literal "/dev/urandom") (literal "/dev/null"))
(allow file-read* (literal "/opt/homebrew/etc/openssl@3/openssl.cnf") (literal "/usr/local/etc/openssl@3/openssl.cnf") (literal "/private/etc/ssl/openssl.cnf"))
(allow file-write* (subpath (param "DIR")) (literal "/dev/null"))
"""

LIBRARY_TASK = (
    "空のフォルダにPythonのライブラリintervals.pyと、その単体テストtest_intervals.pyを新規実装してください。"
    "公開関数merge_ranges(pairs)は、順不同の整数の閉区間の列から、重なる区間と整数として隣り合う区間を"
    "まとめたタプルのリストを昇順に返します。入力を変更せず、空入力には空リストを返し、"
    "開始が終了より大きい区間にはValueErrorを送出してください。依存は標準ライブラリだけです。"
    "テストはunittestで実装し、自分で実行して結果を確認し、日本語で完了を報告してください。"
)
PROJECTS = {**CLI_PROJECTS, "python-library": ("Python library", "intervals.py")}


def request_for(project):
    language, source = PROJECTS[project]
    return LIBRARY_TASK if project == "python-library" else TASK.format(language=language, source=source)


def xcrun(*options):
    return subprocess.check_output(["xcrun", *options], text=True).strip()


def cli_cases():
    rng = random.Random(17637)
    cases = [[], [7], [-2, -1, 0, 1, 2], [-1000000, 1000000], [2, 1, 2, 4, 4, 8, 7, 6]]
    for _ in range(20):
        first = rng.randint(-80, 80)
        values = list(range(first, first + rng.randrange(15)))
        values += [rng.randrange(-45, 46) for _ in range(rng.randrange(60))]
        rng.shuffle(values)
        cases.append(values)
    for values in cases:
        unique = set(values)
        longest = 0
        for first in unique:
            if first - 1 not in unique:
                end = first + 1
                while end in unique:
                    end += 1
                longest = max(longest, end - first)
        yield " \t".join(map(str, values)) + "\n", str(longest)


def library_cases():
    # Use a set of individual integers as an oracle independent of sorting and merging intervals.
    rng = random.Random(63483)
    cases = [[], [(1, 1)], [(-5, -3), (-2, 0)], [(0, 5), (2, 3), (0, 5)]]
    for _ in range(20):
        starts = [rng.randint(-15, 15) for _ in range(rng.randrange(1, 12))]
        cases.append([(x, x + rng.randrange(6)) for x in starts])
    for pairs in cases:
        points = sorted({n for first, last in pairs for n in range(first, last + 1)})
        starts = [x for x in points if x - 1 not in points]
        ends = [x for x in points if x + 1 not in points]
        yield json.dumps(pairs), json.dumps(list(zip(starts, ends)))
    yield "[[5, 4]]", "ValueError"


LIBRARY_PROBE = """
import json, sys
from intervals import merge_ranges
pairs = [tuple(x) for x in json.load(sys.stdin)]
original = pairs.copy()
try:
    result = merge_ranges(pairs)
except ValueError:
    print("ValueError")
else:
    assert isinstance(result, list) and all(isinstance(pair, tuple) for pair in result)
    print(json.dumps(result))
assert original == pairs
"""


def grade(folder, project):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp).resolve()
        src = work / PROJECTS[project][1]
        shutil.copyfile(folder / src.name, src)
        cases = cli_cases()
        if project in ("c", "swift"):
            exe = work / "program"
            compiler = xcrun("--find", "clang" if project == "c" else "swiftc")
            sdk_flag = "-isysroot" if project == "c" else "-sdk"
            policy = ('(version 1)(allow default)(deny network* file-write*)'
                      '(allow file-write* (subpath (param "DIR")) (literal "/dev/null"))')
            subprocess.run(["/usr/bin/sandbox-exec", "-D", "DIR=" + str(work), "-p", policy, compiler,
                            sdk_flag, xcrun("--show-sdk-path"), str(src), "-o", str(exe)],
                           env=dict(os.environ, HOME=temp, TMPDIR=temp, CLANG_MODULE_CACHE_PATH=str(work / "modules")),
                           check=True, capture_output=True, timeout=80)
            argv = [exe]
        elif project == "javascript":
            argv = [Path(shutil.which("node")).resolve(), src]
        else:
            argv = [Path(xcrun("--find", "python3")).resolve(), src]
            if project == "python-library":
                if not (folder / "test_intervals.py").is_file():
                    raise ValueError("The requested test module is missing")
                argv = [argv[0], "-c", LIBRARY_PROBE]
                cases = library_cases()
        command = ["/usr/bin/sandbox-exec", "-D", "EXE=" + str(argv[0]), "-D", "DIR=" + str(work), "-p", POLICY, *argv]
        passed = 0
        for stdin, expected in cases:
            proc = subprocess.run(command, input=stdin, text=True, capture_output=True, cwd=work,
                                  env={"HOME": temp, "TMPDIR": temp, "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
                                  timeout=8)
            if proc.returncode or proc.stdout.strip() != expected:
                raise ValueError((stdin, expected, proc.returncode, proc.stdout[:120], proc.stderr[:350]))
            passed += 1
        return passed


def json_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def measure(windows):
    seconds = sum(window["endUptime"] - window["startUptime"] for window in windows)
    tokens = sum(window["confirmedTokens"] for window in windows)
    return dict(tokens=tokens, seconds=seconds, tps=tokens / seconds if seconds else None)


def collect(folder, language, elapsed, exit_code, host_logs, tag):
    state = folder / ".qwen-agent"
    metrics = list(state.glob("metrics-*.json"))
    events_file = state / "events.jsonl"
    events = json_lines(events_file) if events_file.exists() else []
    source = folder / PROJECTS[language][1]
    record = dict(language=language, seconds_including_load_and_tools=elapsed, exit_code=exit_code,
                  request=request_for(language),
                  completed=any(e["operation"] == "complete" and e["success"] for e in events),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None,
                  tool_results=[{k: e[k] for k in ("operation", "success")} for e in events if e["operation"] != "tool_call"])
    if metrics:
        if len(metrics) != 1:
            raise ValueError(f"Expected exactly one model session in {folder}")
        m = json.loads(metrics[0].read_bytes())
        windows = m.get("decodeMeasurements", [])
        bins = defaultdict(list)
        for row in windows:
            bins[row.get("outputKind", "unclassified")].append(row)
        bins["all"] = windows
        if windows:
            midpoint = (windows[-1]["endUptime"] + windows[0]["startUptime"]) / 2
            bins["later_wall_half"] = [row for row in windows if row["startUptime"] >= midpoint]
        record["decode"] = {kind: measure(rows) for kind, rows in bins.items()}
        record["metal_GiB"] = m["metalAllocatedBytes"] / 2**30
        if host_logs and windows:
            stats = BANDWIDTH(json_lines(host_logs / (tag + ".counters")), windows)
            record["GPU_GB_per_second"] = stats["gpu_dram_GB_per_second"]
            record["GPU_GB_per_confirmed_token"] = stats["gpu_dram_GB_per_confirmed_token"]
    if host_logs:
        host = json_lines(host_logs / (tag + ".system"))
        if host:
            record["host"] = dict(min_headroom_percent=min(s["system_memory_free_percent"] for s in host),
                                  xcode_min=min(s["xcode_instances"] for s in host),
                                  pressure=sorted({s["system_memory_pressure_level"] for s in host}),
                                  swapout_pages=host[-1]["system_swapout_pages_total"] - host[0]["system_swapout_pages_total"])
    try:
        record["hidden_passes"] = grade(folder, language)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        record["grade_error"] = str(exc)
    return record


def monitored_run(command, env, log, monitors, logs, tag):
    # Match engine windows to hardware counters on the same machine uptime clock.
    system, bandwidth = monitors
    child = None
    with (logs / (tag + ".system")).open("xb") as samples, record_m4_counters(bandwidth, logs / (tag + ".counters"), 1800):
        with subprocess.Popen([system, "1800", "1"], stdout=subprocess.PIPE) as monitor:
            try:
                initial_swap = None
                for line in monitor.stdout:
                    samples.write(line)
                    samples.flush()
                    state = json.loads(line)
                    if child is not None and child.poll() is not None:
                        return child.returncode
                    if initial_swap is None:
                        initial_swap = state["system_swap_bytes"]
                    if (state["system_memory_pressure_level"] != 1 or state["thermal_state"] >= 2
                        or state["system_swap_bytes"] > initial_swap + 256 * 2**20 or not state["xcode_instances"]):
                        raise RuntimeError("The monitored Xcode, thermal, or memory condition changed")
                    if child is None and state["elapsed_seconds"] >= 3:
                        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                raise RuntimeError("System monitor ended before the job")
            finally:
                if child is not None and child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait()
                if monitor.poll() is None:
                    monitor.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", type=Path, default=ROOT / ".build/release/qwen-agent")
    parser.add_argument("--desktop", type=Path, help="Launch the signed app with its bundled model")
    parser.add_argument("--monitor-m4", action="store_true", help="Sample system memory and GPU bandwidth with Xcode open")
    parser.add_argument("--languages", nargs="+", choices=PROJECTS, default=list(CLI_PROJECTS))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    host_logs = monitors = None
    if args.monitor_m4:
        host_logs = output / "hardware"
        host_logs.mkdir()
        bandwidth = default_m4_monitor(host_logs)
        if bandwidth is None:
            parser.error("This hardware monitor requires an Apple M4")
        system = host_logs / "monitor-mac"
        subprocess.run(["xcrun", "swiftc", "-O", ROOT / "Scripts/monitor-mac.swift", "-o", system], check=True)
        monitors = (system, bandwidth)
    env = dict(os.environ, QWEN_AGENT_SEED="207196387", QWEN_EXPERT_WEIGHTS="mapped", QWEN_CONTEXT_TOKENS="32768",
               QWEN_AGENT_DECODING="verified", QWEN_MEASURE_GPU="1")
    failed = False
    for language in args.languages:
        folder = output / language
        folder.mkdir()
        tag = output.name + "-" + language
        if args.desktop:
            executable = args.desktop.resolve() / "Contents/MacOS/LocalCodingAgent"
            launch = [executable, "--workspace", folder, "--request", request_for(language), "--quit-after-run"]
        else:
            launch = [args.engine.resolve(), "implement", args.model.resolve(), folder, request_for(language), "high"]
        command = ["/usr/bin/sandbox-exec", "-p", OFFLINE, *launch]
        before = time.monotonic()
        with (output / (language + ".log")).open("w") as log:
            if monitors:
                exit_code = monitored_run(command, env, log, monitors, host_logs, tag)
            else:
                exit_code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        result = collect(folder, language, time.monotonic() - before, exit_code, host_logs, tag)
        (output / (language + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        success = exit_code == 0 and result["completed"] and result.get("hidden_passes") == 25
        failed |= not success
        print(language, "passed" if success else "failed", result.get("decode", {}).get("all"), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
