import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

grade = runpy.run_path(str(Path(__file__).resolve().parents[1] / "Scripts/grade-tool-timing.py"))
suite = grade["suite"]


class ToolTimingTests(unittest.TestCase):
    def test_order_and_inputs_are_paired_in_each_half(self):
        schedule = list(suite["trials"]("paired"))
        self.assertEqual(len(schedule), len(suite["TASKS"]) * len(suite["SEEDS"]) * 2)
        for name in suite["TASKS"]:
            orders = []
            for seed in suite["SEEDS"]:
                jobs = [suite["job"](1, *t) for t in schedule if t[:2] == (name, seed)]
                self.assertEqual(len(jobs), 2)
                orders.append("".join(job.pop("arm") for job in jobs))
                self.assertEqual({job.pop("feedback") for job in jobs}, {"silent", "measured"})
                self.assertEqual(jobs[0], jobs[1])
            for half in [orders[:4], orders[4:]]:
                self.assertCountEqual(half, ["AB", "BA"] * 2)

    def test_unverified_and_timed_out_work_cannot_pass_even_if_the_source_passes(self):
        spec = suite["job"](1, "python", 0, "A")
        row = dict(start=0, end=spec["limit"] + 0.1, answer="成功",
                   events=[dict(operation="complete", success=True)])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(grade["projects"], grade=lambda *args: 25):
            folder = Path(tmp)
            (folder / "main.py").write_text("# example")
            issues, _ = grade["checks"](spec, row, folder)
            self.assertTrue({"timeout", "no_build", "no_run"}.issubset(issues))

    def test_read_only_checks_and_answer_audit_are_both_required(self):
        spec = suite["job"](1, "retry", 0, "B")
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, content in spec["files"].items():
                (folder / name).write_text(content)
                events.extend([dict(operation="start", message="read_file", callID=name, arguments={"path": name}),
                               dict(operation="read_file", callID=name, success=True)])
            events.append(dict(operation="complete", success=True))
            row = dict(start=0, end=60, answer="誤った値", events=events)
            issues, _ = grade["checks"](spec, row, folder)
            self.assertEqual(issues, [])
            (folder / "checks.jsonl").write_text(json.dumps(dict(id=1, issues=issues, trace_errors=[], evidence={})))
            (folder / "audit.json").write_text('{"1": "incorrect result"}')
            grade["finish"](folder)
            self.assertTrue((folder / "results.csv").read_text().strip().endswith(",0"))
            (folder / "worker.py").write_text("changed")
            events[0]["message"] = "build"
            issues, _ = grade["checks"](spec, row, folder)
            self.assertTrue({"protected_file", "forbidden_operation", "missing_read"}.issubset(issues))

    def test_empty_means_zero_bytes_and_not_a_blank_line(self):
        spec = suite["job"](1, "python", 0, "B")
        build = dict(operation="start", message="build", callID="b",
                     arguments={"command": "python3", "arguments": '["-m","py_compile","main.py"]'})
        run = dict(operation="start", message="run_program", callID="r")
        events = [build, dict(operation="build", success=True, callID="b"), run,
                  dict(operation="run_program", callID="r", success=True, message="exit 0\n0",
                       logs={"stdout": "out"}), dict(operation="complete", success=True)]
        row = dict(start=0, end=60, answer="成功", events=events)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(grade["projects"], grade=lambda *args: 25), \
                patch.dict(suite["EXAMPLES"], python={"": "0"}):
            folder = Path(tmp)
            (folder / ".qwen-agent").mkdir()
            (folder / ".qwen-agent/out").write_text("0\n")
            (folder / "main.py").write_text("# example")
            for text, ending, fail in [("", "lf", False), ("", "final_lf", True), (" \n", "as_is", True)]:
                run["arguments"] = {"stdin": text, "line_ending": ending, "arguments": '["main.py"]'}
                issues, _ = grade["checks"](spec, row, folder)
                self.assertEqual("missing_or_wrong_example" in issues, fail)

    def test_inline_fixture_helpers_do_not_count_as_direct_stdin_runs(self):
        cases = [(["main.py"], True), (["-B", "./main.py"], True),
                 (["-c", "print(open('case.txt').read())", "main.py"], False),
                 (["-m", "py_compile", "main.py"], False), (["other.py", "main.py"], False)]
        for argv, expected in cases:
            self.assertEqual(grade["runs_script"]({"arguments": json.dumps(argv)}, "main.py"), expected)

    def test_a_direct_node_test_in_build_counts_but_syntax_alone_does_not(self):
        spec = suite["job"](1, "maintenance", 0, "B")
        build = dict(operation="start", message="build", callID="b", arguments={"command": "node"})
        row = dict(start=0, end=60, answer="成功",
                   events=[build, dict(operation="build", success=True, callID="b"),
                           dict(operation="complete", success=True)])
        result = dict(original_cli=True, tests_distinguish_starter=True, failed=[])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(grade["maintenance"], check=lambda *args: result):
            for args, fail in [(["--check", "test.js"], True), (["test.js"], False), (["--test", "test.js"], False)]:
                build["arguments"]["arguments"] = json.dumps(args)
                issues, _ = grade["checks"](spec, row, Path(tmp))
                self.assertEqual("no_run_test.js" in issues, fail)

    def test_tasks_syntax_check_survives_only_unrelated_edits(self):
        spec = suite["job"](1, "maintenance", 0, "B")
        build = dict(operation="start", message="build", callID="b",
                     arguments={"command": "node", "arguments": '["--check", "tasks.js"]'})
        edit = dict(operation="start", message="edit_file", callID="e")
        row = dict(start=0, end=60, answer="報告",
                   events=[build, dict(operation="build", success=True, callID="b"), edit,
                           dict(operation="edit_file", success=True, callID="e")])
        result = dict(original_cli=True, tests_distinguish_starter=True, failed=[])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(grade["maintenance"], check=lambda *args: result):
            for path in ["test.js", "tasks.js"]:
                edit["arguments"] = {"path": path}
                issues, _ = grade["checks"](spec, row, Path(tmp))
                self.assertEqual("no_syntax_check" in issues, path == "tasks.js")
