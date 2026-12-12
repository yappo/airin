"""Measure a repair of a pre-existing project. Optionally compare two CLI builds in both orders."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
from evaluate import OFFLINE, default_m4_monitor, tool_metrics

projects = runpy.run_path(str(ROOT / "Scripts/evaluate-projects.py"))
SEED = 6008140722531531050
TASK = ("このフォルダは個人用のタスク一覧を表示するNode.jsのツールです。未完了のはずの項目が二重に出たり、"
        "完了したものが残ったりします。今のコードを確認してtasks.jsを修正してください。"
        "入力は古い順の更新履歴です。各行はid（正の整数）、title（文字列）、done（真偽値）、"
        "due（YYYY-MM-DDまたはnull）をもつオブジェクトです。同じidの最後の記録だけが有効です。"
        "有効なもののうち未完了だけを期限が早い順、期限なしは最後、同じ期限ならidの小さい順にしてください。"
        "selectTasksの引数や戻す要素の形は変えず、渡された配列と各要素は変更しないでください。"
        "main.jsはそのままにしてください。ライブラリを追加せず、test.jsに回帰テストを追加して、"
        "実際に構文チェックとテストとコマンドの動作確認を行い、結果を日本語で報告してください。")
STARTER = {
    "main.js": """'use strict'
const { selectTasks } = require('./tasks')
const rows = JSON.parse(require('node:fs').readFileSync(0, 'utf8'))
for (const task of selectTasks(rows)) {
  console.log(task.id + '\\t' + (task.due ?? '-') + '\\t' + task.title)
}
""",
    "tasks.js": """'use strict'
function selectTasks(rows) {
  return rows
    .filter(row => !row.done)
    .sort((a, b) => (a.due || '').localeCompare(b.due || ''))
}
module.exports = { selectTasks }
""",
}
PROBE = """'use strict'
const { selectTasks } = require('./tasks')
const input = JSON.parse(require('node:fs').readFileSync(0, 'utf8'))
const before = JSON.stringify(input)
const value = selectTasks(input)
if (!Array.isArray(value) || JSON.stringify(input) !== before) process.exit(6)
process.stdout.write(JSON.stringify(value))
"""


def cases():
    def task(idx, title="メモ", due=None, done=False):
        return dict(id=idx, title=title, due=due, done=done)

    examples = [
        [], [task(2)], [task(2), task(2, done=True)], [task(1, done=True), task(1, "再開")],
        [task(i) for i in (11, 3, 100, 2)], [task(1), task(2, due="2026-01-01")],
        [task(5, "古い", "2021-04-01"), task(1, "🌄"), task(5, "買い物")],
        [task(9, "先", "2026-10-24"), task(3, "甲", "2026-10-24"), task(8, done=True)],
        [task(i, done=True) for i in range(1, 16)],
    ]
    rng = random.Random(0x4bf005)
    for n in [4, 11, 23, 63, 107, 156, 241, 512] * 2:
        rows = []
        for i in range(n):
            due = rng.choice([None, None, "2026-04-01", "2025-12-25", "2027-01-01", f"2026-08-{rng.randint(1, 20):02}"])
            rows.append(task(rng.randint(1, 1 + n // 3),
                             rng.choice(["食材🍅", "予約", "読書", "なにもしない"]) + str(i), due, rng.random() < .36))
        examples.append(rows)
    return examples


def correct(rows):
    latest = {e["id"]: e for e in rows}
    return sorted((e for e in latest.values() if not e["done"]), key=lambda e: (e["due"] or "9999-99-99", e["id"]))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def node_execution(node, work, entry):
    policy = projects["POLICY"]
    path = "/usr/bin:/bin"
    if entry == "test.js":
        # A regression test can exercise the CLI by spawning node main.js.
        # Permit only that same Node executable, including in child processes.
        # Keep the original single-process sandbox for the external probes.
        policy += '(deny process-exec)(allow process-fork)(allow process-exec (literal (param "EXE")))'
        path = str(node.parent)
    command = ["/usr/bin/sandbox-exec", "-D", "EXE=" + str(node), "-D", "DIR=" + str(work),
               "-p", policy, node, entry]
    return command, dict(HOME=str(work), TMPDIR=str(work), PATH=path)


def check(folder):
    node = Path(shutil.which("node")).resolve()

    def valid(name):
        path = folder / name
        return not path.is_symlink() and path.is_file() and path.stat().st_size <= 1_048_576

    files = {name: digest(folder / name) if valid(name) else None for name in (*STARTER, "test.js")}
    intact = valid("main.js") and (folder / "main.js").read_bytes() == STARTER["main.js"].encode()
    added = bool(files["test.js"] and (folder / "test.js").read_bytes().strip())

    # Only the named sources are copied. One fresh directory per execution.
    def execute(entry, stdin=b"", original=False):
        names = [*STARTER, "test.js"] if entry == "test.js" else list(STARTER)
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp).resolve()
            for name in names:
                if original and name in STARTER:
                    (work / name).write_text(STARTER[name])
                elif not valid(name):
                    return None
                else:
                    shutil.copyfile(folder / name, work / name)
            if entry != "test.js":
                (work / "probe.cjs").write_text(PROBE)
            command, env = node_execution(node, work, entry)
            try:
                return subprocess.run(command, cwd=work, input=stdin, capture_output=True,
                                      env=env,
                                      timeout=10 if entry == "test.js" else 8)
            except subprocess.TimeoutExpired:
                return None

    # Use the model's tests as a separate regression check. They never determine
    # what the module or CLI should return on any of the external cases.
    def test_exit(original):
        result = execute("test.js", original=original) if added else None
        return result.returncode if result is not None else None

    repaired, starter = test_exit(False), test_exit(True)
    checked = cases()
    passed = {"module": 0, "cli": 0}
    failed = []
    for i, rows in enumerate(checked, 1):
        expected = correct(rows)
        want = "".join(f"{r['id']}\t{r['due'] or '-'}\t{r['title']}\n" for r in expected)
        for key, entry in [("cli", "main.js"), ("module", "probe.cjs")]:
            try:
                result = execute(entry, json.dumps(rows).encode())
                ok = result is not None and result.returncode == 0
                if ok:
                    ok = result.stdout == want.encode() if key == "cli" else json.loads(result.stdout) == expected
            except (subprocess.SubprocessError, ValueError, OSError):
                ok = False
            if ok:
                passed[key] += 1
            else:
                failed.append([i, key])
    return dict(original_cli=intact, added_tests=added, sha256=files, inputs=len(checked), passed=passed,
                failed=failed, test_exit_code_on_repaired=repaired, test_exit_code_on_starter=starter,
                tests_distinguish_starter=repaired == 0 and starter is not None and starter > 0)


def start(work):
    work.mkdir()
    for name, text in STARTER.items():
        (work / name).write_text(text)


def run(tag, binary, model, output, monitors):
    folder = output / tag
    start(folder)
    command = ["/usr/bin/sandbox-exec", "-p", OFFLINE, binary, "implement", model, folder, TASK, "high", "--permissions", "workspace"]
    env = projects["benchmark_environment"](os.environ, SEED, False)
    clocks = []

    def mark_launch():
        clocks.extend([time.time(), time.monotonic()])

    with (output / (tag + ".log")).open("x") as log:
        status = projects["monitored_run"](command, env, log, monitors, output / "hardware",
                                           output.name + "-" + tag, on_launch=mark_launch)
    meta = folder / ".qwen-agent"
    events = projects["json_lines"](meta / "events.jsonl") if (meta / "events.jsonl").exists() else []
    complete = next((e["timestamp"] for e in reversed(events) if e["operation"] == "complete" and e["success"]), None)
    item = dict(exit_code=status, sampler_seed=str(SEED), request=TASK, binary_sha256=digest(binary),
                completed=bool(complete), tool_results=[dict(operation=e["operation"], success=e["success"])
                                                      for e in events if e["operation"] != "tool_call"])
    if complete:
        item["seconds_to_agent_completion"] = complete - clocks[0]
        item.update(tool_metrics(folder, clocks[0]))
    measurements = list(meta.glob("metrics-*.json"))
    if measurements:
        metrics = json.loads(measurements[0].read_bytes())
        windows = metrics["decodeMeasurements"]
        if len(measurements) != 1 or sum(w["confirmedTokens"] for w in windows) != metrics["generatedTokens"]:
            raise RuntimeError(f"Inconsistent measurements for {tag}")
        bins = defaultdict(list)
        for w in windows:
            bins[w.get("outputKind", "unspecified")].append(w)
        item["decode"] = {k: projects["measure"](v) for k, v in bins.items()}
        item["decode"]["all"] = projects["measure"](windows)
    begin = time.monotonic()
    grade = item["grading"] = check(folder)
    item["source_sha256"] = grade["sha256"]["tasks.js"]
    item["hidden_passes"] = sum(grade["passed"].values())
    item["external_grade_seconds"] = time.monotonic() - begin
    item["seconds_from_launch_through_grading"] = time.monotonic() - clocks[1]
    (output / (tag + ".json")).write_text(json.dumps(item, indent=2, ensure_ascii=False) + "\n")
    print(tag, status, item.get("decode", {}).get("all"), item.get("seconds_to_agent_completion"),
          grade["passed"], grade["tests_distinguish_starter"], flush=True)
    return bool(complete and not status and measurements and not grade["failed"] and grade["original_cli"]
                and grade["tests_distinguish_starter"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--current", type=Path, default=ROOT / ".build/release/qwen-agent")
    parser.add_argument("--before", type=Path, help="Run before, current, current, before in fresh folders")
    args = parser.parse_args()
    if not shutil.which("node"):
        parser.error("Requires Node.js")
    output = args.output.resolve()
    logs = output / "hardware"
    logs.mkdir(parents=True)
    gpu = default_m4_monitor(logs)
    if gpu is None:
        parser.error("Requires the M4 monitor")
    system = logs / "monitor-mac"
    subprocess.run(["xcrun", "swiftc", "-O", ROOT / "Scripts/monitor-mac.swift", "-o", system], check=True)
    jobs = [("current", args.current)]
    if args.before:
        jobs = [("before1", args.before), ("current1", args.current),
                ("current2", args.current), ("before2", args.before)]
    checks = [run(tag, binary.resolve(), args.model.resolve(), output, (system, gpu)) for tag, binary in jobs]
    if not all(checks):
        raise SystemExit("Inspect the job logs and failed cases.")


if __name__ == "__main__":
    main()
