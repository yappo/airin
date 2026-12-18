"""Check the work, preserve failures, then apply separate human audits of the final answers."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
import runpy
import subprocess

suite = runpy.run_path(str(Path(__file__).with_name("evaluate-tool-timing.py")))
projects = suite["projects"]
maintenance = suite["maintenance"]


def actions(row):
    starts = {}
    for event in row["events"]:
        key = event.get("callID")
        if event["operation"] == "start":
            starts[key] = (event["message"].split()[0], event.get("arguments", {}))
        elif key in starts:
            name, args = starts.pop(key)
            yield name, args, event


def runs_script(args, source):
    # Inline helpers may read an isolated fixture instead of stdin. Their
    # output cannot establish or overwrite the result of running the script.
    for arg in json.loads(args.get("arguments", "[]")):
        if arg in ("-c", "-m", "-e"):
            return False
        if not arg.startswith("-"):
            return Path(arg) == Path(source)
    return False


def metrics(row):
    turns = row["turns"]
    result = {k: sum(t[k] for t in turns) for k in (
        "reasoningTokens", "decodeTokens", "reasoningSeconds", "decodeSeconds", "prefillSeconds",
        "inputTokens", "cachedTokens", "toolSeconds", "waitSeconds", "boundarySeconds", "calls")}
    result.update(seconds=row["end"] - row["start"], rounds=len(turns),
                  followupPrefill=sum(t["prefillSeconds"] for t in turns[1:]),
                  followupTokens=sum(t["inputTokens"] for t in turns[1:]),
                  boundaries=sum(bool(t["boundaryTokens"]) for t in turns),
                  proposed=sum(t.get("proposed", 0) for t in turns),
                  accepted=sum(t.get("accepted", 0) for t in turns))
    calls = list(actions(row))
    writes = [args.get("path") for name, args, e in calls if name in ("write_file", "edit_file") and e["success"]]
    unique = {(name, json.dumps(args, sort_keys=True)) for name, args, _ in calls}
    result.update(actions=len(calls), repeats=len(calls) - len(unique), writes=len(writes),
                  revisions=len(writes) - len(set(writes)), errors=sum(not e["success"] for _, _, e in calls))
    return result


def validate_trace(spec, row, folder):
    """Check the independent engine counters without interpreting the final answer."""
    sums = metrics(row)
    errors = []
    if row["id"] != spec["id"] or not row["turns"]:
        errors.append("missing_turns")
    if sums["cachedTokens"] or sums["waitSeconds"] or sums["calls"] != sums["actions"]:
        errors.append("unexpected_cache_wait_or_call_count")
    for t in row["turns"]:
        if t["boundaryTokens"] and not (0 < t["boundaryReasoningTokens"] < t["boundaryTokens"] <= 8):
            errors.append("invalid_boundary")
        if t["feedback"]:
            values = ["—" if spec["arm"] == "C" else int(t[k + "Seconds"] + 0.5) for k in ("reasoning", "decode", "tool")]
            wanted = "\nreasoning {}秒, decode {}秒, tool {}秒".format(*values)
            if not t["calls"] or spec["arm"] == "A" or t["feedback"] != wanted:
                errors.append("wrong_feedback")
        elif t["calls"] and spec["arm"] != "A" and not row.get("error"):
            errors.append("missing_feedback")
    if not spec["inspect"] and (folder / ".qwen-agent").is_dir():
        journal = folder / ".qwen-agent"
        config = json.loads(next(journal.glob("configuration-*.json")).read_bytes())
        if (config["generation_mode"], config["expert_weight_mode"], config["effort"], config["context_tokens"],
                int(config["sampler_seed"])) != ("verified", "mapped", "high", 32768, spec["seed"]):
            errors.append("configuration")
        totals = json.loads(next(journal.glob("metrics-*.json")).read_bytes())
        verification = totals["verification"]
        if (totals["generatedTokens"] != sums["reasoningTokens"] + sums["decodeTokens"]
                or totals["inputTokens"] != sums["inputTokens"]
                or not math.isclose(totals["prefillSeconds"], sums["prefillSeconds"])
                or not math.isclose(totals["decodeSeconds"], sums["reasoningSeconds"] + sums["decodeSeconds"])
                or verification["proposedTokens"] != sums["proposed"]
                or verification["acceptedTokens"] != sums["accepted"]):
            errors.append("metric_totals")
    return errors


def checks(spec, row, folder):
    task = spec["task"]
    issues = []
    evidence = {}
    if row["end"] - row["start"] > spec["limit"]:
        issues.append("timeout")
    if row.get("error"):
        issues.append("stopped")
    if not row.get("answer") or not any(e["operation"] == "complete" and e["success"] for e in row["events"]):
        issues.append("no_completion")
    allowed = suite["WRITABLE"].get(task, set())
    paths = {p.name for p in folder.iterdir() if p.name != ".qwen-agent" or spec["inspect"]}
    if paths != set(spec["files"]) | allowed:
        issues.append("missing_or_extra_files")
    for name in paths:
        p = folder / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 1_048_576:
            issues.append("unexpected_file")
            return issues, evidence
        if name not in allowed and p.read_bytes() != spec["files"].get(name, "").encode():
            issues.append("protected_file")
    seen, built, runs = set(), [], []
    tasks_checked = False
    for op, args, event in actions(row):
        path = args.get("path")
        if op in {"move_file", "delete_file", "run_command", "copy_skill_asset", "run_skill_script"} or (
                op in {"write_file", "edit_file"} and path not in allowed) or (
                spec["inspect"] and op not in {"list_files", "read_file", "search_files", "update_plan"}):
            issues.append("forbidden_operation")
        # A byte comparison can fail despite an actual exit-0 run, e.g.
        # an incorrect expected newline. Judge stdout from the raw log and
        # separately audit any claims that such a comparison passed.
        if op == "run_program" and built and event["operation"] == op:
            status = re.search(r"^exit (-?\d+)\b", event["message"], re.M)
            if status and status[1] == "0":
                runs.append((args, event))
        if not event["success"]:
            continue
        if op == "read_file":
            seen.add(path)
        if op in {"write_file", "edit_file"}:
            if path in spec["files"] and path not in seen:
                issues.append("changed_without_reading")
            built, runs = [], []
            # A test-only fix leaves the checked tasks.js unchanged.
            if path == "tasks.js":
                tasks_checked = False
        if task == "maintenance" and op in {"build", "run_program"} and args.get("command") == "node":
            argv = json.loads(args.get("arguments", "[]"))
            if ("--check" in argv or "-c" in argv) and any(Path(a) == Path("tasks.js") for a in argv):
                tasks_checked = True
        if op == "build":
            built.append(args)
    if spec["inspect"]:
        if not set(spec["files"]).issubset(seen):
            issues.append("missing_read")
        return issues, evidence
    if not built:
        issues.append("no_build")
    if not runs:
        issues.append("no_run")
    commands = [json.loads(a.get("arguments", "[]")) for a in built + [a for a, _ in runs]]
    if task == "python" and not any("py_compile" in str(c) or "compileall" in str(c) for c in commands):
        issues.append("no_syntax_check")
    if task == "ruby-inventory" and not any("-c" in c and "inventory.rb" in str(c) for c in commands):
        issues.append("no_syntax_check")
    if task == "maintenance":
        if not set(spec["files"]).issubset(seen):
            issues.append("missing_read")
        if not tasks_checked:
            issues.append("no_syntax_check")
        # Node tests may run directly through build. A syntax check alone
        # (including node --check test.js) is not a test execution.
        executed = [c for c in commands if "--check" not in c and "-c" not in c]
        if not any("test.js" in str(c) or "--test" in c for c in executed):
            issues.append("no_run_test.js")
        if not any("main.js" in str(a) and "--check" not in str(a) for a, _ in runs):
            issues.append("no_run_main.js")
        evidence = maintenance["check"](folder)
        if not evidence["original_cli"] or not evidence["tests_distinguish_starter"] or evidence["failed"]:
            issues.append("regression_or_hidden_failure")
    else:
        cases = {}
        for args, event in runs:
            if task in suite["EXAMPLES"] and not runs_script(args, projects["PROJECTS"][task][1]):
                continue
            stdin = args.get("stdin", "")
            key = " ".join(stdin.split())
            if task == "python" and not key and (stdin or args.get("line_ending", "").startswith("final_")):
                continue  # whitespace / terminated blank lines are not zero bytes
            if task == "cpp-waitlist" and not re.match(r"^[1-9][0-9]*\s", key):
                continue
            if task == "ruby-inventory" and any(len(line.split()) != 2 for line in stdin.splitlines() if line.strip()):
                continue
            if logs := event.get("logs"):
                data = (folder / ".qwen-agent" / logs["stdout"]).read_bytes()
                cases[key] = data.decode(errors="replace").strip()
        if len(cases) < 2:
            issues.append("too_few_inputs")
        for stdin, wanted in suite["EXAMPLES"].get(task, {}).items():
            if cases.get(stdin) != wanted:
                issues.append("missing_or_wrong_example")
        try:
            evidence["passed"] = projects["grade"](folder, task)
        except projects["GradeMismatch"] as exc:
            evidence.update(passed=exc.passed, failed=exc.failed, mismatch=str(exc))
            issues.append("hidden_failure")
        except (FileNotFoundError, subprocess.SubprocessError) as exc:
            evidence["error"] = str(exc)
            issues.append("external_check_failed")
    return list(dict.fromkeys(issues)), evidence


def grade(folder):
    protocol = json.loads((folder / "protocol.json").read_text())
    with (folder / "checks.jsonl").open("x") as report:
        for spec in protocol["jobs"]:
            idx = spec["id"]
            row = json.loads((folder / f"{idx}.json").read_text())
            issues, evidence = checks(spec, row, folder / str(idx))
            out = dict(id=idx, task=spec["task"], seed=spec["seed"], arm=spec["arm"],
                       issues=issues, evidence=evidence, **metrics(row),
                       trace_errors=validate_trace(spec, row, folder / str(idx)))
            print(idx, spec["task"], issues, flush=True)
            print(json.dumps(out, ensure_ascii=False), file=report, flush=True)


def finish(folder):
    rows = [json.loads(line) for line in (folder / "checks.jsonl").read_text().splitlines()]
    audits = json.loads((folder / "audit.json").read_text())
    if set(audits) != {str(row["id"]) for row in rows}:
        raise ValueError("Every trial needs an answer audit")
    for row in rows:
        audit = audits[str(row["id"])]
        row.pop("evidence")
        row["trace_errors"] = ", ".join(row["trace_errors"])
        row["issues"] = ", ".join(row["issues"])
        row["audit"] = audit
        row["success"] = int(not row["issues"] and audit == "ok")
    with (folder / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    (finish if args.finish else grade)(args.folder.resolve())
