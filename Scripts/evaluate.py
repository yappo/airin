"""Run fresh agent trials and grade their actual binaries on inputs outside the prompt."""
import argparse
import csv
from contextlib import contextmanager
import hashlib
from datetime import datetime, timezone
import io
import json
import math
import os
import random
import re
import shutil
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

TASKS = {
    "extensions": "SwiftのCLIを作ってください。第1引数のフォルダ以下の通常ファイルを再帰的に数え、拡張子を小文字にしたキーと件数のJSONオブジェクトを標準出力に書いてください。拡張子なしは空文字のキーにし、シンボリックリンクをたどらず、空なら {} を返してください。日本語パスにも対応し、自分でビルドと実行を確認してください。",
    "csv": "SwiftのCLIを作ってください。標準入力のUTF-8 CSVは先頭行が category,amount で、amount は符号付き10進整数です。引用フィールド内のカンマと二重引用符のエスケープに対応し、カテゴリ別の合計をJSONオブジェクトで出力してください。空入力またはヘッダだけなら {}。不正な行は標準エラーに invalid CSV を含む説明を出して終了コード2。ビルドと実行を確認してください。",
    "tasks": "Swiftのタスク管理CLIを作ってください。使い方は program FILE add TITLE、program FILE list、program FILE done ID です。add は1から始まる整数IDを払い出し、list は id(Int), title(String), done(Bool) を持つ配列をID順のJSONで出力します。done は該当IDを完了にします。存在しないIDは標準エラーに unknown task と出して終了コード2。状態はFILEにJSON保存し、別プロセスで引き継いでください。ビルドと実行を確認してください。",
}
REPAIR_REQUEST = "このフォルダの Swift CLI は、標準入力の1行から行末の改行を除き、Swift の Character 単位の文字数を出力する仕様です。まず現状のままビルドしてコンパイラのエラーを確認してください。その診断に沿ってコードを修正し、ビルドと実行を確認してください。"
# These additional probes are opt-in so the existing 15-trial suite and its
# recorded seeds remain reproducible.
REQUESTS = {
    **TASKS,
    "repair": REPAIR_REQUEST,
    "rooms": "SwiftのCLIを新しく実装してください。標準入力は会議室の予約を表すJSON配列で、各要素は room（文字列）、start（整数）、end（startより大きい整数）を持ちます。各部屋で少なくとも一つ予約が入っている合計時間を計算し、部屋名から整数へのJSONオブジェクトを1個標準出力に書いてください。時間は半開区間で、重なる時間は一度だけ数えます。入力順は任意、空配列なら空オブジェクトです。自分でビルドし、重なる予約の例も実行して動作確認してください。",
}
BROKEN_SOURCE = """import Foundation
let input = String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
print(input.trimmingCharacters(in: .newlines).characterCount)
"""
POLICY = """
(version 1)
(deny default)
(import "system.sb")
(deny network* file-write*)
(allow process-exec file-map-executable file-read* (literal (param "EXE")))
(allow file-read-metadata sysctl-read mach-lookup)
(allow file-read* (subpath "/System") (subpath "/usr/lib") (subpath "/Library/Apple") (literal "/dev/null"))
(allow file-read* file-write* (subpath (param "FIXTURES")))
(allow file-read* file-write* (subpath (param "TEMP")))
"""
# The native tool host always supplies its own network-denying profile to
# Apple's launcher. macOS refuses to stack a different Seatbelt policy on
# that process, so give only this executable the handoff to the child policy.
OFFLINE = """
(version 1)
(allow default)
(deny network*)
(allow process-exec (with no-sandbox) (literal "/usr/bin/sandbox-exec"))
"""

@contextmanager
def darwin_scratch():
    darwin_temp = subprocess.check_output(["/usr/bin/getconf","DARWIN_USER_TEMP_DIR"],text=True).strip()
    directory = Path(tempfile.mkdtemp(prefix="qwen-grade-",dir=darwin_temp)).resolve()
    try:
        yield directory
    finally:
        # Darwin may reserve Foundation's TemporaryItems for system cleanup.
        # Only remove accessible items under this trial's private directory.
        shutil.rmtree(directory,ignore_errors=True)

def grade_rooms(run):
    cases = [
        [],
        [{"room": "小会議室", "start": start, "end": end}
         for start, end in [(-6, -4), (-4, 0), (8, 12), (9, 11)]],
    ]
    rng = random.Random(681436)
    for size in (1, 2, 10, 20, 80, 250):
        rows = []
        for _ in range(size):
            start = rng.randrange(-40, 40)
            room = rng.choice(["東京", "Hall B", "50% off", "海🌊", ""])
            rows.append({"room": room, "start": start, "end": start + rng.randrange(1, 16)})
        cases.append(rows)
    for case in cases:
        occupied = {}
        for row in case:
            occupied.setdefault(row["room"], set()).update(range(row["start"], row["end"]))
        expected = {room: len(slots) for room, slots in occupied.items()}
        actual = json.loads(run([], json.dumps(case, ensure_ascii=False)))
        if actual != expected or any(type(count) is not int for count in actual.values()):
            raise ValueError(f"expected integer durations {expected!r}, got {actual!r}")

def grade(task, binary):
    with tempfile.TemporaryDirectory() as t, darwin_scratch() as process_temp:
        fixtures = Path(t).resolve()
        def run(args, stdin="", status=0, stderr=""):
            proc = subprocess.run(["/usr/bin/sandbox-exec","-D","EXE="+str(binary.resolve()),
                "-D","FIXTURES="+str(fixtures),"-D","TEMP="+str(process_temp),"-p",POLICY,str(binary.resolve()),*map(str,args)],
                input=stdin, text=True, capture_output=True, timeout=12, cwd=fixtures,
                env={"PATH":"/usr/bin:/bin","HOME":str(process_temp),"TMPDIR":str(process_temp),
                     "DIRHELPER_USER_DIR_SUFFIX":process_temp.name})
            if proc.returncode != status or stderr not in proc.stderr:
                raise ValueError(f"exit {proc.returncode} / expected {status}, stderr {proc.stderr[:500]!r}")
            return proc.stdout
        def expect(args, value, stdin=""):
            actual = json.loads(run(args,stdin))
            if actual != value: raise ValueError(f"expected {value!r}, got {actual!r}")
        if task == "extensions":
            root = fixtures / "調査"; root.mkdir()
            expect([root],{})
            (root/"孫").mkdir()
            for name in ("a.TXT","孫/雨.txt","孫/b.Z","孫/README"): (root/name).touch()
            (root/"循環").symlink_to(root,target_is_directory=True)
            expect([root],{"txt":2,"z":1,"":1})
        elif task == "csv":
            expect([],{}, "")
            expect([],{},"category,amount\n")
            buf = io.StringIO(); writer = csv.writer(buf)
            writer.writerows([("category","amount"),('本,"古書"',-7),("食材",22),('本,"古書"',19)])
            expect([],{'本,"古書"':12,"食材":22},buf.getvalue())
            run([],"category,amount\nbroken,a\n",2,"invalid CSV")
        elif task == "rooms":
            grade_rooms(run)
        elif task == "repair":
            for stdin, expected in [("",0),("海👨‍👩‍👦e\u0301\r\n",3),("hello",5)]:
                if run([],stdin).strip() != str(expected): raise ValueError("incorrect Character count")
        else:
            db = fixtures / "記録.json"
            expect([db,"list"],[])
            run([db,"add","実装"]); run([db,"add","test"]); run([db,"done","1"])
            expect([db,"list"],[{"id":1,"title":"実装","done":True},{"id":2,"title":"test","done":False}])
            run([db,"done","99"],status=2,stderr="unknown task")

def check_journal(workspace, require_repair=False):
    state = workspace.resolve() / ".qwen-agent"
    journal = state / "events.jsonl"
    if state.is_symlink() or journal.is_symlink() or not journal.is_file():
        raise ValueError("expected a local agent journal")
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    if not events or events[-1]["operation"] != "complete":
        raise ValueError("incomplete agent journal")
    last_edit = last_build = last_run = -1
    for index, event in enumerate(events):
        if not event["success"]:
            continue
        op = event["operation"]
        if op in ("write_file","edit_file") and event["message"].split("\n", 1)[0].endswith(".swift"):
            last_edit = index
        elif op == "build":
            last_build = index
        elif op == "run_program":
            last_run = index
    if not 0 <= last_edit < last_build < last_run:
        raise ValueError("missing a successful source edit, build, and run in that order")
    if require_repair:
        first_edit = next(i for i,e in enumerate(events) if e["operation"] in ("write_file","edit_file") and e["success"])
        if not any(e["operation"]=="build" and not e["success"] and "error:" in e["message"] for e in events[:first_edit]):
            raise ValueError("no real compiler diagnostic before the first repair")
    # The default Swift compiler publishes "program". For a project build
    # grade only a local executable actually run from the final build image.
    image = events[last_build].get("artifact")
    if image is None:
        directory, command = state, "program"
        if (directory / command).is_symlink():
            raise ValueError("expected a regular Swift executable")
    else:
        if not re.fullmatch(r"build-[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}", image):
            raise ValueError("invalid build image name")
        directory = state / image
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("no local build image")
        command = None
        calls = {}
        for event in events[last_build+1:]:
            call_id = event.get("callID")
            if not call_id or not event["success"]:
                continue
            if event["operation"] == "start":
                calls[call_id] = event.get("arguments", {}).get("command", "")
            if event["operation"] == "run_program":
                name = calls.pop(call_id, "")
                if "/" in name:
                    if Path(name).is_absolute() or ".." in Path(name).parts:
                        raise ValueError("invalid executable path")
                    command = name
        if command is None:
            raise ValueError("no project executable was directly tested")
    binary = (directory / command).resolve(strict=True)
    if (not binary.is_relative_to(directory) or not binary.is_file() or
            binary.stat().st_nlink != 1 or not os.access(binary, os.X_OK)):
        raise ValueError("expected an executable inside the selected build")
    return binary

def tool_metrics(workspace, started_at):
    path = workspace/".qwen-agent/events.jsonl"
    if not path.exists(): return {}
    starts = {}
    durations = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try: event = json.loads(line)
        except json.JSONDecodeError: continue
        if not isinstance(event,dict): continue
        id_ = event.get("callID")
        stamp = event.get("timestamp")
        if not isinstance(id_,str) or not isinstance(stamp,(int,float)): continue
        if event.get("operation") == "start":
            starts[id_] = stamp
        elif id_ in starts and "operation" in event and "success" in event:
            durations.append({"operation":event["operation"], "success":event["success"],
                              "seconds":round(stamp-starts[id_], 3)})
    if not starts: return {"tool_calls":0}
    return {"tool_calls":len(starts), "first_tool_seconds":round(min(starts.values())-started_at, 3),
            "tool_durations":durations}

# Decimal GB/s on the base M4 accepted by default_m4_monitor.
M4_PEAK_GB_S = 120


def decode_memory(stats):
    """Keep system totals distinct from the CPU and GPU subsets in small reports."""
    return {key: stats[key] for key in (
        "dram_GB_per_second", "system_dram_GB_per_second", "system_dram_GB_per_confirmed_token",
        "rated_shared_memory_GB_per_second", "system_dram_fraction_of_rated_bandwidth",
        "cpu_cluster_dram_GB_per_second",
    ) if key in stats}


def format_decode_memory(stats):
    rates = stats["dram_GB_per_second"]
    total = stats["system_dram_GB_per_second"]
    fraction = stats.get("system_dram_fraction_of_rated_bandwidth")
    rated = (f' ({fraction:.1%} of {stats["rated_shared_memory_GB_per_second"]:g} GB/s)'
             if fraction is not None else "")
    cpu = stats.get("cpu_cluster_dram_GB_per_second")
    details = (f', PCPU {cpu["PCPU"]:.2f} GB/s, ECPU {cpu["ECPU"]:.2f} GB/s, '
               f'GPU {rates["GFX DCS RD"] + rates["GFX DCS WR"]:.2f} GB/s' if cpu else "")
    return (f'system DRAM {total:.2f} GB/s{rated}, '
            f'{rates["DCS RD"]:.2f} GB/s read, {rates["DCS WR"]:.2f} GB/s written, '
            f'{stats["system_dram_GB_per_confirmed_token"]:.3f} GB/confirmed token{details}')


def pooled_decode(trials, interval):
    measurements = [r["m4_gpu"][interval] for r in trials if r.get("m4_gpu", {}).get(interval)]
    if not measurements:
        return None
    seconds = sum(m["decode_seconds"] for m in measurements)
    tokens = sum(m["confirmed_tokens"] for m in measurements)
    if seconds <= 0 or tokens <= 0:
        return None
    gpu_gb = sum(m["gpu_dram_GB_per_second"] * m["decode_seconds"] for m in measurements)
    system_gb = sum(m["system_dram_GB_per_second"] * m["decode_seconds"] for m in measurements)
    result = {
        "measured_trials": len(measurements), "confirmed_tokens": tokens, "decode_seconds": seconds,
        "confirmed_tokens_per_second": tokens / seconds, "gpu_dram_GB_per_confirmed_token": gpu_gb / tokens,
        "gpu_dram_GB_per_second": gpu_gb / seconds, "system_dram_GB_per_second": system_gb / seconds,
        "system_dram_GB_per_confirmed_token": system_gb / tokens,
    }
    peaks = {m.get("rated_shared_memory_GB_per_second") for m in measurements}
    if all("cpu_cluster_dram_GB_per_second" in m for m in measurements):
        result["cpu_cluster_dram_GB_per_second"] = {
            k: sum(m["cpu_cluster_dram_GB_per_second"][k] * m["decode_seconds"] for m in measurements) / seconds
            for k in ("PCPU", "ECPU")
        }
    peak = next(iter(peaks)) if len(peaks) == 1 else None
    if peak and peak > 0:
        result["rated_shared_memory_GB_per_second"] = peak
        result["gpu_dram_fraction_of_rated_bandwidth"] = gpu_gb / (seconds * peak)
        result["system_dram_fraction_of_rated_bandwidth"] = system_gb / (seconds * peak)
    if all(m.get("gpu_command_time_fraction") is not None for m in measurements):
        result["gpu_command_time_fraction"] = sum(
            m["gpu_command_time_fraction"] * m["decode_seconds"] for m in measurements
        ) / seconds
    device = [m["system_gpu_device_utilization_percent"] for m in measurements if m.get("system_gpu_device_utilization_percent")]
    if device:
        count = sum(d["samples"] for d in device)
        result["system_gpu_device_utilization_percent"] = {
            "samples": count, "measured_trials": len(device),
            "mean": sum(d["mean"] * d["samples"] for d in device) / count,
        }
    return result


def summarize(results, root):
    summary = {}
    for task in dict.fromkeys(r["task"] for r in results):
        trials = [r for r in results if r["task"] == task]
        passed = [r["elapsed_seconds"] for r in trials if r["passed"]]
        required = math.ceil(0.8 * len(trials))
        summary[task] = {
            "attempts":len(trials), "passed":len(passed), "required":required,
            "accepted":len(passed) >= required,
            "median_success_seconds":median(passed) if passed else None,
            "slowest_trial_seconds":max(r["elapsed_seconds"] for r in trials),
            "total_seconds":round(sum(r["elapsed_seconds"] for r in trials), 2),
        }
        if any("m4_gpu" in r or "m4_gpu_error" in r for r in trials):
            summary[task]["m4_gpu"] = {interval: pooled_decode(trials, interval)
                                       for interval in ("full_decode", "after_half_decode_time")}
    (root/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return all(row["accepted"] for row in summary.values())

@contextmanager
def record_m4_counters(monitor, counters, timeout):
    if monitor is None:
        yield
        return
    with counters.open("xb") as log:
        # The monitor is external to both the app and the generated program.
        # Leave a sampling interval on either end for timestamp interpolation.
        with subprocess.Popen([monitor, str(math.ceil(timeout * 20) + 100), "50", "--gpu-states"],
                              stdout=log) as process:
            try:
                time.sleep(0.12)
                if process.poll() is not None:
                    raise RuntimeError(f"GPU counter monitor exited during startup ({process.returncode})")
                yield
                time.sleep(0.12)
                if process.poll() is not None:
                    raise RuntimeError(f"GPU counter monitor exited during the trial ({process.returncode})")
            finally:
                if process.poll() is None:
                    process.terminate()


def default_m4_monitor(output):
    if sys.platform != "darwin":
        return None
    chip = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    if chip.returncode or chip.stdout.strip() != "Apple M4":
        return None
    # Build once per series, outside all timed intervals. Keeping the executable
    # with its recordings also identifies exactly which counter reader was used.
    monitor = (output / "monitor-bandwidth").resolve()
    subprocess.run(["xcrun", "clang", "-O2", "-fobjc-arc", "-framework", "Foundation", "-framework", "IOKit", "-lIOReport",
                    Path(__file__).with_name("monitor-bandwidth.m"), "-o", monitor], check=True)
    return monitor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("--task",choices=[*REQUESTS,"all"],nargs="+",default=["all"])
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--first-trial",type=int,default=1,help="One-based first trial number, including when replaying seeds.")
    parser.add_argument("--effort",choices=["off","low","high","xhigh"],default="high")
    parser.add_argument("--timeout",type=int,default=3600)
    parser.add_argument("--output",type=Path,default=Path(".runs/evaluation"))
    parser.add_argument("--cli",type=Path,default=Path(".build/release/qwen-agent"))
    parser.add_argument("--desktop",type=Path,help="Launch Airin with the selected model for every trial.")
    monitor = parser.add_mutually_exclusive_group()
    monitor.add_argument("--m4-gpu-monitor", type=Path, metavar="BINARY",
                         help="Use this counter reader. On Apple M4 the evaluator builds one by default.")
    monitor.add_argument("--no-m4-gpu-monitor", action="store_true", help="Run quality trials without GPU profiling.")
    parser.add_argument("--seeds-from",type=Path,help="Replay the recorded sampler seeds from a previous evaluation directory.")
    parser.add_argument("--context-tokens",type=int,choices=[8192,16384,32768,65536],help="Select the agent's total context window.")
    args = parser.parse_args()
    if args.m4_gpu_monitor:
        args.m4_gpu_monitor = args.m4_gpu_monitor.resolve()
        if not args.m4_gpu_monitor.is_file() or not os.access(args.m4_gpu_monitor, os.X_OK):
            parser.error("--m4-gpu-monitor requires an executable monitor-bandwidth binary")
    if args.trials < 1: parser.error("trials must be positive")
    if args.first_trial < 1: parser.error("first trial number must be positive")
    if ("all" in args.task and len(args.task) != 1) or len(args.task) != len(set(args.task)):
        parser.error("choose all, or each requested task once")
    if args.desktop and args.effort != "high": parser.error("the desktop app uses high effort")
    if args.desktop:
        app = args.desktop.resolve()
        desktop_binary = app / "Contents/MacOS/Airin"
        if not desktop_binary.is_file() or not (args.model / "config.json").is_file():
            parser.error("provide Airin.app and a local Qwen4 model directory")
    root = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    if args.m4_gpu_monitor is None and not args.no_m4_gpu_monitor:
        args.m4_gpu_monitor = default_m4_monitor(root)
    results = []
    tasks = list(TASKS) if args.task == ["all"] else args.task
    first = args.first_trial - 1
    schedule = [(task, index) for index in range(first,first + args.trials) for task in tasks]
    seeds = {}
    generation_modes = {}
    if args.seeds_from:
        for task, index in schedule:
            state = args.seeds_from/f"{task}-{index+1}"/".qwen-agent"
            configs = list(state.glob("configuration-*.json"))
            if len(configs) != 1: parser.error(f"expected exactly one original configuration in {state}")
            config = json.loads(configs[0].read_text())
            prompt = REQUESTS[task]
            if config["effort"] != args.effort or (state/"request.txt").read_text() != prompt:
                parser.error(f"the previous effort or task differs in {state}")
            seeds[task,index] = config["sampler_seed"]
            generation_modes[task,index] = config.get("generation_mode", "standard")
    binary = desktop_binary if args.desktop else args.cli.resolve()
    executable_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    for name, index in schedule:
        ws = root / f"{name}-{index+1}"; ws.mkdir()
        if name == "repair":
            (ws/"main.swift").write_text(BROKEN_SOURCE)
        request = REQUESTS[name]
        start = time.monotonic()
        started_at = time.time()
        result = {"task":name,"trial":index+1,"workspace":ws.name,"effort":args.effort,"network":"denied","entry":"desktop" if args.desktop else "cli","passed":False}
        result["agent_executable_sha256"] = executable_sha
        environment = os.environ.copy()
        counters = root / (ws.name + ".gpu-counters.jsonl")
        if args.m4_gpu_monitor:
            environment["QWEN_MEASURE_GPU"] = "1"
        if args.context_tokens:
            environment["QWEN_CONTEXT_TOKENS"] = str(args.context_tokens)
            result["context_tokens"] = args.context_tokens
        if (name,index) in seeds:
            result["replayed_seed"] = seeds[name,index]
            environment["QWEN_AGENT_SEED"] = seeds[name,index]
            environment["QWEN_AGENT_DECODING"] = generation_modes[name,index]
        try:
            if hashlib.sha256(binary.read_bytes()).hexdigest() != executable_sha:
                raise ValueError("agent executable changed during the trial series")
            if args.desktop:
                command = [desktop_binary,"--model",args.model.resolve(),"--workspace",ws.resolve(),"--request",request,"--quit-after-run"]
            else:
                command = [args.cli.resolve(),"implement",args.model.resolve(),ws.resolve(),request,args.effort]
            # This fixture is created by the evaluator and explicitly permits repairing it.
            if name == "repair":
                command.extend(["--permissions", "workspace"])
            with (root/(ws.name+".log")).open("wb") as log, record_m4_counters(args.m4_gpu_monitor, counters, args.timeout):
                proc = subprocess.run(["/usr/bin/sandbox-exec","-p",OFFLINE,*command],
                    stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout,env=environment)
            if proc.returncode:
                log_tail = (root/(ws.name+".log")).read_bytes()[-600:].decode("utf-8",errors="replace").strip()
                raise ValueError(f"agent exit {proc.returncode}: {log_tail}")
            actual = json.loads(next((ws/".qwen-agent").glob("configuration-*.json")).read_text())
            if (name,index) in seeds and actual["sampler_seed"] != seeds[name,index]:
                raise ValueError("the application did not use the requested seed")
            if args.context_tokens and actual["context_tokens"] != args.context_tokens:
                raise ValueError("the application did not use the requested context window")
            if "QWEN_EXPERT_WEIGHTS" in environment and actual.get("expert_weight_mode") != environment["QWEN_EXPERT_WEIGHTS"]:
                raise ValueError("the application did not use the requested expert weight mode")
            if "QWEN_AGENT_DECODING" in environment and actual.get("generation_mode", "standard") != environment["QWEN_AGENT_DECODING"]:
                raise ValueError("the agent did not use the requested generation mode")
            result["generation_mode"] = actual.get("generation_mode", "standard")
            if "expert_weight_mode" in actual:
                result["expert_weight_mode"] = actual["expert_weight_mode"]
            program = check_journal(ws, require_repair=name=="repair")
            result["graded_program"] = str(program.relative_to(ws.resolve()))
            grade(name, program)
            result["passed"] = True
        except Exception as exc:
            result["error"] = str(exc)
        result["elapsed_seconds"] = round(time.monotonic()-start,2)
        result.update(tool_metrics(ws, started_at))
        for metrics in (ws/".qwen-agent").glob("metrics-*.json"):
            result["inference"] = json.loads(metrics.read_text())
        if args.m4_gpu_monitor:
            metrics_files = sorted((ws/".qwen-agent").glob("metrics-*.json"))
            if metrics_files and counters.is_file():
                reader = Path(__file__).with_name("summarize-bandwidth.py")
                profile = subprocess.run([sys.executable, reader, "--include-late", "--peak-gb-s", str(M4_PEAK_GB_S),
                                          "--target-tok-s", "50", counters, *metrics_files],
                                         capture_output=True, text=True)
                if profile.returncode == 0:
                    result["m4_gpu"] = json.loads(profile.stdout)
                else:
                    result["m4_gpu_error"] = profile.stderr.strip()
            else:
                result["m4_gpu_error"] = "Missing GPU counters or decode intervals"
        results.append(result)
        with (root/"trials.jsonl").open("a") as log: print(json.dumps(result,ensure_ascii=False),file=log)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    if not summarize(results, root) or any("m4_gpu_error" in r for r in results):
        raise SystemExit(1)

if __name__=="__main__": main()

