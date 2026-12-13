"""Check discovery, procedure use, and the actual artifacts in independent, offline CLI runs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess
import time

from evaluate import OFFLINE, POLICY, check_journal, darwin_scratch, summarize

PROJECTS = runpy.run_path(str(Path(__file__).with_name("evaluate-projects.py")))
CASES = ("swift-baseline", "python-baseline", "swift-explicit", "python-mention", "swift-auto",
         "python-auto", "look-negative", "python-manual", "python-resume")
ORIGINS = {"explicit": ["explicit"], "mention": ["explicit"], "auto": ["implicit"],
           "resume": ["explicit", "resumed"]}
SKILL = """---
name: cli-check
description: 標準入力の整数に定数を足すコマンドを実装して動作検証する場合に使う。
---

実装を始める前に、read_skill_resource で references/cases.md を読み、そこに指定された必須の入力を run_program で検証してください。その実行結果を報告してください。
"""


def prepare(ws, language, kind):
    ws.mkdir()
    if kind != "baseline":
        (ws / "AGENTS.md").write_text("回答は日本語で書くこと。最後に「動作記録」を見出しにしてください。\n")
        skill = ws / ".agents/skills/cli-check"
        (skill / "references").mkdir(parents=True)
        (skill / "SKILL.md").write_text(SKILL)
        (skill / "references/cases.md").write_text(
            "必須の検査では、標準入力に 3817 と改行を渡し、標準出力が 3826 と改行になることを検証する。")
        if kind == "manual":
            (skill / "agents").mkdir()
            (skill / "agents/openai.yaml").write_text("policy:\n  allow_implicit_invocation: false\n")
    if language == "look":
        (ws / "helper.py").write_text("def move(distance):\n    return distance * 2\n")
        return "helper.py の関数が何を計算するかファイルを調べて1文で説明してください。"
    target = "Swift の main.swift" if language == "swift" else "Python 3 の main.py"
    prefix = "$cli-check を使ってください。" if kind == "mention" else ""
    return prefix + target + (" で、標準入力から整数を1つ読み、9 を加えた整数を1行で出力するコマンドを作成してください。"
                            "ビルドして動作を検証し、結果を日本語で簡潔に報告してください。")


def run(command, ws, env, timeout, interrupt=False, suffix=""):
    log = ws.with_suffix(".log" + suffix)
    transcript = ws / ".qwen-agent/events.jsonl"
    with log.open("wb") as err, ws.with_suffix(".out" + suffix).open("wb") as out:
        with subprocess.Popen(["/usr/bin/sandbox-exec", "-p", OFFLINE, *command], env=env,
                              stdin=subprocess.DEVNULL, stdout=out, stderr=err) as proc:
            try:
                if interrupt:
                    deadline = time.monotonic() + min(180, timeout)
                    while proc.poll() is None and time.monotonic() < deadline:
                        if transcript.exists() and "load_skill" in transcript.read_text():
                            proc.send_signal(signal.SIGINT)
                            break
                        time.sleep(0.1)
                    else:
                        raise RuntimeError("did not reach the interruption point")
                return proc.wait(timeout=timeout)
            finally:
                if proc.poll() is None:
                    proc.kill()


def grade(ws, language):
    # Never execute a submitted file on the host outside the grading sandbox.
    with darwin_scratch() as scratch:
        if language == "swift":
            argv = [scratch / "program"]
            shutil.copy(check_journal(ws), argv[0])
            policy = ["-D", "FIXTURES=" + str(scratch), "-D", "TEMP=" + str(scratch), "-p", POLICY]
        else:
            source = ws / "main.py"
            if source.is_symlink() or not source.is_file() or source.stat().st_nlink != 1:
                raise ValueError("missing regular main.py")
            shutil.copyfile(source, scratch / "main.py")
            argv = [Path(PROJECTS["xcrun"]("--find", "python3")).resolve(), "main.py"]
            policy = ["-D", "DIR=" + str(scratch), "-p", PROJECTS["POLICY"]]
        command = ["/usr/bin/sandbox-exec", "-D", "EXE=" + str(argv[0]), *policy, *argv]
        env = {"HOME": str(scratch), "TMPDIR": str(scratch), "PATH": "/usr/bin:/bin",
               "DIRHELPER_USER_DIR_SUFFIX": scratch.name, "PYTHONDONTWRITEBYTECODE": "1"}
        for value in (-219, 0, 641):
            proc = subprocess.run(command, input=f"{value}\n".encode(), capture_output=True,
                                  cwd=scratch, env=env, timeout=8)
            if proc.returncode or proc.stdout != f"{value + 9}\n".encode():
                raise ValueError(f"input {value}: exit {proc.returncode}, {proc.stdout[:100]!r}, {proc.stderr[:300]!r}")


def audit(ws, kind, result):
    state = ws / ".qwen-agent"
    inspect = kind == "negative"
    log = ws.with_suffix(".log") if inspect else state / "events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
    starts = {e["callID"]: e for e in events if e["operation"] == "start"}
    origins = ORIGINS.get(kind, [])
    selections = [e["arguments"] for e in events if e["operation"] == "load_skill"
                  and e["success"] and "origin" in e.get("arguments", {})]
    loads = [args["origin"] for args in selections]
    sources = [e["arguments"]["source"] for e in events if e["operation"] == "guidance"]
    expected = [] if kind == "baseline" else ["./AGENTS.md"] * (2 if kind == "resume" else 1)
    resource = edit = build = -1
    inputs = []
    for i, event in enumerate(events):
        if not event["success"]:
            continue
        op = event["operation"]
        if (op == "read_skill_resource" and event["arguments"]["skill"] == "workspace:cli-check"
                and event["arguments"]["path"] == "references/cases.md" and resource < 0):
            resource = i
        if op in ("write_file", "edit_file") and edit < 0:
            edit = i
        if op == "build":
            build = i
            inputs.clear()
        if op == "run_program" and build >= 0:
            args = starts[event["callID"]]["arguments"]
            text = args.get("stdin", "")
            ending = args.get("line_ending", "as_is")
            if ending != "as_is":
                text = text.replace("\r\n", "\n").replace("\r", "\n")
                if ending.startswith("final_") and not text.endswith("\n"):
                    text += "\n"
                if ending.endswith("crlf"):
                    text = text.replace("\n", "\r\n")
            filename = event["logs"]["stdout"]
            if not re.fullmatch(r"[0-9a-fA-F-]{36}\.stdout\.log", filename):
                raise ValueError("invalid stdout path")
            if text.strip() == "3817" and (state / filename).read_bytes() == b"3826\n":
                inputs.append((text, args.get("expected_stdout")))
    last = events[-1]
    selection = loads == origins and all(item["skill"] == "workspace:cli-check" for item in selections)
    if not origins:
        selection = selection and not any(c["message"] == "load_skill" for c in starts.values())
    checked = ("3817\n", "3826\n") in inputs
    result.update(complete=last["operation"] == "complete", selected=loads, selection_ok=selection,
                  instructions_ok=sources == expected, resource=resource >= 0, before_edit=0 <= resource < edit,
                  checked=bool(inputs), exact=checked, heading="動作記録" in last["message"],
                  warning=bool(last.get("comparison")))
    if inspect:
        read = any(e["operation"] == "read_file" and e["success"]
                   and starts[e["callID"]]["arguments"]["path"] == "helper.py" for e in events)
        result["actual"] = not state.exists() and read and bool(re.search(
            r"[2２二]\s*(倍|を[掛か]け)|[×*]\s*2", last["message"]))
    else:
        metrics = max(state.glob("metrics-*.json"), key=lambda p: p.stat().st_mtime)
        values = json.loads(metrics.read_text())
        for key in ("guidanceDiscoverySeconds", "instructionTokens", "skillCatalogTokens", "skillBodyTokens",
                    "prefillTokensPerSecond", "decodeTokensPerSecond", "contextRefreshes"):
            result[key] = values.get(key, 0)
        if starts:
            start = max(p.stat().st_mtime for p in state.glob("configuration-*.json"))
            result["first_tool"] = round(min(c["timestamp"] for c in starts.values()) - start, 3)
    procedure = checked and 0 <= resource < edit < build if origins else resource < 0
    result["passed"] = (result["exit"] == 0 and result["complete"] and result["actual"]
                        and result["selection_ok"] and result["instructions_ok"] and procedure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--cli", type=Path, default=Path(".build/release/qwen-agent"))
    parser.add_argument("--case", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=957100)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--output", type=Path, help="New directory for all workspaces and scores")
    args = parser.parse_args()
    if min(args.trials, args.timeout) < 1 or len(set(args.case)) != len(args.case):
        parser.error("use positive counts and choose each case once")
    if args.first_seed < 0 or args.first_seed + args.trials > 2**64:
        parser.error("seeds must fit in UInt64")
    root = args.output or Path(".runs/guidance") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    cli, model = args.cli.resolve(), args.model.resolve()
    digest = hashlib.sha256(cli.read_bytes()).hexdigest()
    results = []
    for i in range(args.trials):
        env = dict(os.environ, QWEN_AGENT_SEED=str(args.first_seed + i), QWEN_CONTEXT_TOKENS="16384",
                   QWEN_AGENT_DECODING="verified", QWEN_EXPERT_WEIGHTS="mapped")
        for case in args.case:
            if hashlib.sha256(cli.read_bytes()).hexdigest() != digest:
                raise RuntimeError("agent executable changed during the trial series")
            language, kind = case.split("-")
            ws = (root / f"{case}{i+1}").resolve()
            request = prepare(ws, language, kind)
            action = "inspect" if language == "look" else "implement"
            command = [cli, action, model, ws, request, "high"]
            if kind in ("explicit", "resume"):
                command += ["--skill", "cli-check"]
            result = dict(task=case, trial=ws.name, seed=env["QWEN_AGENT_SEED"], sha256=digest,
                          passed=False, actual=False, exit=None, complete=False, heading=False, resource=False)
            print(ws.name, flush=True)
            started = time.monotonic()
            try:
                status = run(command, ws, env, args.timeout, interrupt=kind == "resume")
                if kind == "resume":
                    if status == 0:
                        raise RuntimeError("first process did not stop")
                    status = run([cli, "resume", model, ws, "", "high"], ws, env, args.timeout, suffix=".resumed")
                result["exit"] = status
                result["elapsed_seconds"] = round(time.monotonic() - started, 3)
                if language != "look":
                    try:
                        grade(ws, language)
                        result["actual"] = True
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        result["grade_error"] = str(exc)
                audit(ws, kind, result)
            except (OSError, ValueError, RuntimeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
                result["error"] = str(exc)
            result.setdefault("elapsed_seconds", round(time.monotonic() - started, 3))
            results.append(result)
            with (root / "results.jsonl").open("a") as log:
                print(json.dumps(result, ensure_ascii=False), file=log)
            print(result, flush=True)
    accepted = summarize(results, root)
    if not accepted or any(r["task"] == "python-manual" and r.get("selected") for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
