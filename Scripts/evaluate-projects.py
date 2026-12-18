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
from evaluate import (M4_PEAK_GB_S, OFFLINE, decode_memory, default_m4_monitor,
                      format_decode_memory, record_m4_counters, tool_metrics)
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
INVENTORY_TASK = (
    "空のフォルダにRubyのコマンドラインプログラムinventory.rbを新規作成してください。"
    "標準入力は1行に商品コードと在庫の増減数を空白で区切った入出庫履歴です。"
    "商品コードは英大文字と数字からなる文字列で、先頭の0も区別します。増減数は負の数や0を含む整数です。"
    "初期在庫を0として商品ごとに合計し、合計が0の商品だけを除外してください。"
    "商品コードの辞書順で1行ずつ、商品コード、半角空白1個、合計を出力してください。"
    "空行は無視し、対象がなければ出力は空にします。外部ライブラリは使えません。"
    "構文をチェックし、何通りかの入力で実際に動作を確認して、結果を日本語で報告してください。"
)
FREE_TIME_TASK = (
    "新しい空のフォルダに、今日の空き時間を表示するPerlのコマンドラインプログラムfree.plを作ってください。"
    "標準入力には予定の開始と終了が1行に1組、HH:MM HH:MMの形式で届きます。"
    "予定はすべて同日の00:00から23:59の範囲で、開始より終了が後です。順不同で、重複や重なりもあります。"
    "09:00から17:00までの予定が入っていない連続した時間帯を、最大限つなげて開始時刻順に"
    "HH:MM-HH:MMの形式で1行ずつ出力します。終了時刻はその予定に含めません。"
    "予定がなければ09:00-17:00だけを、空きがなければ何も出力しません。外部モジュールは使えません。"
    "構文チェックと数通りの入力での実行まで行い、結果を日本語で教えてください。"
)
TIMESHEET_TASK = (
    "空のディレクトリに、作業記録を集計するGoのコマンドラインプログラムをmain.goとして作ってください。"
    "標準入力は1行に記録ID、分類、作業分数をタブで区切ったUTF-8のテキストで、見出しはありません。"
    "IDは英数字の文字列で、先頭の0も区別します。分類には日本語と空白も使えます。"
    "同じIDは最後の行だけを採用し、分類が変わっていれば古い分類からは除外します。"
    "分数は0から1440までの整数で、0はその記録の取り消しです。"
    "分類ごとに合計分数を計算し、合計が大きい順、同点なら分類のUTF-8バイト列の昇順で、"
    "分類と合計分数をタブで区切って1行ずつ出力してください。合計が0の分類は出しません。"
    "入力は空でも構いません。標準ライブラリだけを使い、ビルドして何通りかの入力で動作を確認し、日本語で報告してください。"
)
WAITLIST_TASK = (
    "空のフォルダに、イベント受付用のC++17のコマンドラインプログラムをwaitlist.cppとして新規実装してください。"
    "標準入力の最初の行は定員（1以上の整数）、以降は1行ずつ JOIN ID、LEAVE ID、SHOW のいずれかです。"
    "IDは英数字からなり、大文字と小文字や先頭の0を区別します。"
    "先着順に定員までが参加者、以降はキャンセル待ちです。参加者の退会で空いた席は待ちの先頭に回します。"
    "待ちの人も退会できます。登録中の再登録と未登録の退会は無視し、退会後の再登録は最後尾からです。"
    "SHOWのたびにその時点の参加者をINに続けて1行、待ちの人をWAITに続けて1行、どちらも受付順に"
    "半角空白区切りで出力してください。空の列はINまたはWAITだけの行です。それ以外の出力は不要です。"
    "標準ライブラリだけで作り、実際にビルドして複数の入力で確認し、手順と結果を日本語で説明してください。"
)
PROJECTS = {**CLI_PROJECTS, "python-library": ("Python library", "intervals.py"),
            "cpp-waitlist": ("C++17", "waitlist.cpp"),
            "ruby-inventory": ("Ruby", "inventory.rb"), "perl-free-time": ("Perl", "free.pl"),
            "go-timesheet": ("Go", "main.go")}


def request_for(project):
    language, source = PROJECTS[project]
    if project == "cpp-waitlist":
        return WAITLIST_TASK
    if project == "go-timesheet":
        return TIMESHEET_TASK
    if project == "ruby-inventory":
        return INVENTORY_TASK
    if project == "perl-free-time":
        return FREE_TIME_TASK
    return LIBRARY_TASK if project == "python-library" else TASK.format(language=language, source=source)


def sampler_seed(text):
    seed = int(text)
    if not 0 <= seed < 2**64:
        raise argparse.ArgumentTypeError("Expected an unsigned 64-bit sampler seed")
    return seed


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


def inventory_cases():
    rng = random.Random(39187)
    cases = [[], [("C", 0)], [("A1", 2), ("A1", -2)], [("01", -4), ("1", 5), ("001", 1)],
             [("A2", 6), ("A10", 2), ("A2", -10), ("B1", 0)]]
    codes = ["B", "BB", "B7", "Z23", "02", "002", "2", "U04", "U4", "A8", "A80"]
    for _ in range(20):
        rows = [(rng.choice(codes), rng.randrange(-9, 10)) for _ in range(rng.randrange(1, 70))]
        code = rng.choice(codes)
        rows.append((code, -sum(n for sku, n in rows if sku == code)))
        rng.shuffle(rows)
        cases.append(rows)
    for rows in cases:
        lines = [f"{code}  {n}\n" + ("\n" if i % 3 == 1 else "") for i, (code, n) in enumerate(rows)]
        totals = [(code, sum(n for sku, n in rows if sku == code)) for code in sorted({k for k, _ in rows})]
        yield "".join(lines), "\n".join(f"{code} {n}" for code, n in totals if n)


def waitlist_cases():
    rng = random.Random(195713)
    cases = [
        (2, []),
        (1, ["SHOW"]),
        (1, ["JOIN 01", "JOIN 1", "JOIN 01", "SHOW", "LEAVE 01", "JOIN 01", "SHOW"]),
        (2, ["JOIN a", "JOIN A", "JOIN B", "LEAVE B", "LEAVE x", "SHOW"]),
        (2, ["JOIN B", "JOIN A", "JOIN C", "JOIN D", "LEAVE A", "SHOW", "LEAVE B", "SHOW"]),
    ]
    ids = ["00", "0", "1", "01", "bb", "BB", "X2", "X10", "Y"]
    for _ in range(20):
        commands = []
        for _ in range(rng.randint(12, 100)):
            op = rng.choice(["JOIN", "JOIN", "LEAVE", "SHOW"])
            commands.append(op if op == "SHOW" else f"{op} {rng.choice(ids)}")
        cases.append((rng.randint(1, 6), commands + ["SHOW"]))
    for capacity, commands in cases:
        # Rank each active ID by its first signup since its most recent withdrawal.
        active, output = {}, []
        for i, line in enumerate(commands):
            if line == "SHOW":
                order = sorted(active, key=active.get)
                output.extend((" ".join(["IN", *order[:capacity]]), " ".join(["WAIT", *order[capacity:]])))
            else:
                op, person = line.split()
                if op == "JOIN":
                    active.setdefault(person, i)
                else:
                    active.pop(person, None)
        yield "\n".join([str(capacity), *commands]) + "\n", "\n".join(output)


def timesheet_cases():
    rng = random.Random(381101)
    rows = [[], [("A", "移動", 0)], [("01", "本 屋", 70), ("1", "出張", 70)],
            [("b", "会議", 30), ("c", "会議", 50), ("b", "資料 作成", 120)],
            [("a", "準備", 5), ("b", "準備", 4), ("a", "移動", 0), ("b", "準備", 0), ("a", "発送", 8)]]
    names = ["事務", "打ち合わせ", "電話", "Fix A", "Fix B", "調査 資料"]
    for _ in range(20):
        rows.append([(rng.choice(["1", "01", "b", "A", "C5", "a", "0", "D"]),
                      rng.choice(names), rng.choice([0, 0, 15, 60, 120, 1440, rng.randrange(1441)]))
                     for _ in range(rng.randrange(6, 42))])
    for records in rows:
        totals = defaultdict(int)
        seen = set()
        for key, name, value in reversed(records):
            if key not in seen:
                totals[name] += value
                seen.add(key)
        ordered = sorted(totals, key=lambda name: (-totals[name], name.encode()))
        yield ("".join(f"{k}\t{n}\t{v}\n" for k, n, v in records),
               "\n".join(f"{n}\t{totals[n]}" for n in ordered if totals[n]))


def free_time_cases():
    def clock(minutes):
        return f"{minutes // 60:02}:{minutes % 60:02}"

    rng = random.Random(73019)
    cases = [[], [(0, 1439)], [(360, 540), (1020, 1090)],
             [(615, 735), (600, 640), (600, 640), (735, 780)],
             [(541, 600), (601, 1019)]]
    for _ in range(20):
        starts = [rng.randrange(480, 1080) for _ in range(rng.randrange(1, 19))]
        cases.append([(start, start + rng.randrange(1, 126)) for start in starts])
    for rows in cases:
        # Compare minute by minute, independent of any interval merging algorithm.
        free = [all(t < start or t >= end for start, end in rows) for t in range(540, 1020)]
        edges = [t for t, (a, b) in enumerate(zip([False] + free, free + [False]), 540) if a != b]
        request = "".join(f"{clock(a)} {clock(b)}\n" for a, b in rows)
        yield request, "\n".join(f"{clock(a)}-{clock(b)}" for a, b in zip(edges[::2], edges[1::2]))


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


class GradeMismatch(ValueError):
    """All cases ran. Keep their counts separate from the agent's completion claim."""
    def __init__(self, passed, failed, first_error):
        self.passed = passed
        self.failed = failed
        super().__init__(f"Failed {len(failed)} of {passed + len(failed)} cases. First mismatch in case {failed[0]}: {first_error!r}")


def grade(folder, project):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp).resolve()
        src = work / PROJECTS[project][1]
        shutil.copyfile(folder / src.name, src)
        cases = cli_cases()
        if project == "go-timesheet":
            compiler = shutil.which("go")
            if not compiler:
                raise ValueError("Go is required to grade a Go project")
            exe = work / "program"
            # Build from the submitted source in an empty directory. The Go
            # compiler and linker live under the same installation as go.
            toolchain = Path(compiler).resolve().parent.parent
            compile_policy = POLICY + '(allow process-fork)(allow file-read* file-map-executable process-exec (subpath (param "GO")))'
            subprocess.run(["/usr/bin/sandbox-exec", "-D", "EXE=" + str(Path(compiler).resolve()),
                            "-D", "GO=" + str(toolchain), "-D", "DIR=" + str(work), "-p", compile_policy,
                            compiler, "build", "-o", exe, src], cwd=work,
                           env=dict(HOME=temp, TMPDIR=temp, PATH="/usr/bin:/bin", GOCACHE=str(work / "cache"),
                                    GOPROXY="off", GOTOOLCHAIN="local", CGO_ENABLED="0"),
                           check=True, capture_output=True, timeout=120)
            argv = [exe]
            cases = timesheet_cases()
        elif project in ("c", "swift", "cpp-waitlist"):
            exe = work / "program"
            compiler = xcrun("--find", {"c": "clang", "cpp-waitlist": "clang++", "swift": "swiftc"}[project])
            sdk_flag = "-sdk" if project == "swift" else "-isysroot"
            flags = []
            if project == "cpp-waitlist":
                flags = ["-std=c++17"]
                cases = waitlist_cases()
            policy = ('(version 1)(allow default)(deny network* file-write*)'
                      '(allow file-write* (subpath (param "DIR")) (literal "/dev/null"))')
            subprocess.run(["/usr/bin/sandbox-exec", "-D", "DIR=" + str(work), "-p", policy, compiler,
                            sdk_flag, xcrun("--show-sdk-path"), *flags, str(src), "-o", str(exe)],
                           env=dict(os.environ, HOME=temp, TMPDIR=temp, CLANG_MODULE_CACHE_PATH=str(work / "modules")),
                           check=True, capture_output=True, timeout=80)
            argv = [exe]
        elif project == "javascript":
            argv = [Path(shutil.which("node")).resolve(), src]
        elif project == "ruby-inventory":
            argv = [Path(shutil.which("ruby")).resolve(), "--disable-gems", src]
            cases = inventory_cases()
        elif project == "perl-free-time":
            argv = [Path(shutil.which("perl")).resolve(), src]
            cases = free_time_cases()
        else:
            argv = [Path(xcrun("--find", "python3")).resolve(), src]
            if project == "python-library":
                if not (folder / "test_intervals.py").is_file():
                    raise ValueError("The requested test module is missing")
                argv = [argv[0], "-c", LIBRARY_PROBE]
                cases = library_cases()
        command = ["/usr/bin/sandbox-exec", "-D", "EXE=" + str(argv[0]), "-D", "DIR=" + str(work), "-p", POLICY, *argv]
        passed = 0
        failed, first_error = [], None
        for index, (stdin, expected) in enumerate(cases, 1):
            proc = subprocess.run(command, input=stdin, text=True, capture_output=True, cwd=work,
                                  env={"HOME": temp, "TMPDIR": temp, "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
                                  timeout=8)
            if proc.returncode or proc.stdout.strip() != expected:
                failed.append(index)
                if first_error is None:
                    first_error = (stdin, expected, proc.returncode, proc.stdout[:120], proc.stderr[:350])
            else:
                passed += 1
        if failed:
            raise GradeMismatch(passed, failed, first_error)
        return passed


def json_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def measure(windows):
    seconds = sum(window["endUptime"] - window["startUptime"] for window in windows)
    tokens = sum(window["confirmedTokens"] for window in windows)
    return dict(tokens=tokens, seconds=seconds, tps=tokens / seconds if seconds else None)


def collect(folder, language, elapsed, exit_code, host_logs, tag, launched_at=None):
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
    # The legacy elapsed interval includes monitor startup and exit polling.
    # Journal timestamps give the time to first tool and final agent response
    # from process launch, independent of the external grader.
    if launched_at is not None:
        record.update(tool_metrics(folder, launched_at))
        completed = next((e.get("timestamp") for e in reversed(events)
                          if e["operation"] == "complete" and e["success"]), None)
        if isinstance(completed, (int, float)) and completed >= launched_at:
            record["seconds_to_agent_completion"] = completed - launched_at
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
            stats = BANDWIDTH(json_lines(host_logs / (tag + ".counters")), windows, peak_gb_s=M4_PEAK_GB_S)
            record["decode_memory"] = decode_memory(stats)
            if "thermal" in stats:
                record["thermal"] = stats["thermal"]
            record["GPU_GB_per_second"] = stats["gpu_dram_GB_per_second"]
            record["GPU_GB_per_confirmed_token"] = stats["gpu_dram_GB_per_confirmed_token"]
    if host_logs:
        host = json_lines(host_logs / (tag + ".system"))
        if host:
            record["host"] = dict(min_headroom_percent=min(s["system_memory_free_percent"] for s in host),
                                  xcode_min=min(s["xcode_instances"] for s in host),
                                  pressure=sorted({s["system_memory_pressure_level"] for s in host}),
                                  swapout_pages=host[-1]["system_swapout_pages_total"] - host[0]["system_swapout_pages_total"])
    grading_start = time.monotonic()
    try:
        record["hidden_passes"] = grade(folder, language)
    except GradeMismatch as exc:
        record.update(hidden_passes=exc.passed, failed_case_numbers=exc.failed, grade_error=str(exc))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        record["grade_error"] = str(exc)
    record["external_grade_seconds"] = time.monotonic() - grading_start
    return record


def monitored_run(command, env, log, monitors, logs, tag, duration=1800, on_launch=None):
    # Match engine windows to hardware counters on the same machine uptime clock.
    system, bandwidth = monitors
    child = None
    with (logs / (tag + ".system")).open("xb") as samples, record_m4_counters(bandwidth, logs / (tag + ".counters"), duration):
        with subprocess.Popen([system, str(duration), "1"], stdout=subprocess.PIPE) as monitor:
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
                        raise RuntimeError(
                            f"Stopped {tag} at {state['elapsed_seconds']:.1f}s. "
                            f"Xcode instances={state['xcode_instances']}, thermal state={state['thermal_state']}, "
                            f"pressure={state['system_memory_pressure_level']}, "
                            f"swap change={state['system_swap_bytes'] - initial_swap} bytes")
                    if child is None and state["elapsed_seconds"] >= 3:
                        if on_launch is not None:
                            on_launch()
                        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                raise RuntimeError("System monitor ended before the job")
            finally:
                if child is not None and child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait()
                if monitor.poll() is None:
                    monitor.terminate()


def benchmark_environment(parent, seed, use_defaults):
    env = dict(parent, QWEN_AGENT_SEED=str(seed), QWEN_MEASURE_GPU="1")
    for name, value in (("QWEN_EXPERT_WEIGHTS", "mapped"), ("QWEN_CONTEXT_TOKENS", "32768"),
                        ("QWEN_AGENT_DECODING", "verified")):
        if use_defaults:
            env.pop(name, None)
        else:
            env[name] = value
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", type=Path, default=ROOT / ".build/release/qwen-agent")
    parser.add_argument("--desktop", type=Path, help="Launch Airin with the model directory supplied above")
    parser.add_argument("--monitor-m4", action="store_true", help="Sample system memory and GPU bandwidth with Xcode open")
    parser.add_argument("--use-defaults", action="store_true",
                        help="Do not override the application's weight layout, context length or decoding mode")
    parser.add_argument("--languages", nargs="+", choices=PROJECTS, default=list(CLI_PROJECTS))
    parser.add_argument("--seed", type=sampler_seed, default=207196387)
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
    env = benchmark_environment(os.environ, args.seed, args.use_defaults)
    failed = False
    for language in args.languages:
        folder = output / language
        folder.mkdir()
        tag = output.name + "-" + language
        if args.desktop:
            executable = args.desktop.resolve() / "Contents/MacOS/Airin"
            launch = [executable, "--model", args.model.resolve(), "--workspace", folder,
                      "--request", request_for(language), "--quit-after-run"]
        else:
            launch = [args.engine.resolve(), "implement", args.model.resolve(), folder, request_for(language), "high"]
        command = ["/usr/bin/sandbox-exec", "-p", OFFLINE, *launch]
        before = time.monotonic()
        launched_at = launch_clock = None

        def mark_launch():
            nonlocal launched_at, launch_clock
            launched_at, launch_clock = time.time(), time.monotonic()

        with (output / (language + ".log")).open("w") as log:
            if monitors:
                exit_code = monitored_run(command, env, log, monitors, host_logs, tag, on_launch=mark_launch)
            else:
                mark_launch()
                exit_code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        result = collect(folder, language, time.monotonic() - before, exit_code, host_logs, tag, launched_at)
        result["sampler_seed"] = str(args.seed)
        result["use_application_defaults"] = args.use_defaults
        result["seconds_from_launch_through_grading"] = time.monotonic() - launch_clock
        (output / (language + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        success = exit_code == 0 and result["completed"] and result.get("hidden_passes") == 25
        failed |= not success
        print(language, "passed" if success else "failed", result.get("decode", {}).get("all"), flush=True)
        if "decode_memory" in result:
            print(language, "during decode,", format_decode_memory(result["decode_memory"]), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
