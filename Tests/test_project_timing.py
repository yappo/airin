import argparse
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

scripts = Path(__file__).resolve().parents[1] / "Scripts"
sys.path.insert(0, str(scripts))
try:
    evaluation = runpy.run_path(str(scripts / "evaluate-projects.py"))
    collect = evaluation["collect"]
    resident = runpy.run_path(str(scripts / "evaluate-resident.py"))
    layout = runpy.run_path(str(scripts / "recheck-project-location.py"))
finally:
    sys.path.pop(0)


class ProjectTimingTests(unittest.TestCase):
    def test_nested_source_is_checked_separately_without_changing_original_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "001" / "example"
            nested.mkdir(parents=True)
            (nested / "free.pl").write_text("# test")
            rows = [dict(id="000", task="chat"), dict(id="001", task="perl-free-time",
                                                        hidden_passes=None, source_sha256=None),
                    dict(id="002", task="perl-free-time", hidden_passes=0)]
            original = "".join(json.dumps(row) + "\n" for row in rows)
            (root / "jobs.jsonl").write_text(original)
            grader = Mock(side_effect=layout["projects"]["GradeMismatch"](24, [17], "wrong result"))
            with patch.dict(layout["projects"], grade=grader):
                result, = layout["supplemental_results"](root)
            grader.assert_called_once_with(nested, "perl-free-time")
            self.assertEqual(result["source"], "example/free.pl")
            self.assertEqual((result["status"], result["passed"], result["failed_cases"]), ("mismatch", 24, [17]))
            self.assertEqual((root / "jobs.jsonl").read_text(), original)

    def test_layout_recheck_never_picks_a_build_copy_link_or_ambiguous_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in (".qwen-agent", "first", "second"):
                (folder / name).mkdir()
            copy = folder / ".qwen-agent" / "main.py"
            copy.write_text("# build")
            (folder / "link").symlink_to(copy.parent)
            (folder / "first" / "main.py").symlink_to(copy)
            self.assertEqual(layout["recheck"](folder, "python")["status"], "missing")
            (folder / "first" / "main.py").unlink()
            for name in ("first", "second"):
                (folder / name / "main.py").write_text("# code")
            self.assertEqual(layout["recheck"](folder, "python")["status"], "ambiguous")
            (folder / "main.py").write_text("# original")
            self.assertEqual(layout["recheck"](folder, "python")["status"], "not_applicable")

    def test_resident_warmup_follows_confirmed_tokens_across_tool_calls(self):
        windows = [
            dict(confirmedTokens=90, endUptime=12.5, outputKind="tool"),
            dict(confirmedTokens=38, endUptime=21.0, outputKind="source"),
            dict(confirmedTokens=5, endUptime=21.3, outputKind="source"),
        ]
        self.assertEqual(resident["warmup_end"](dict(decodeMeasurements=windows)), 21.0)
        for invalid in ([], windows[:1], [dict(confirmedTokens=129, endUptime=24.0)]):
            with self.assertRaises(ValueError):
                resident["warmup_end"](dict(decodeMeasurements=invalid))

    def test_resident_preserves_unmeasured_replies_and_grades_later_work(self):
        order = ("javascript", "c", "javascript")
        jobs = [(1, 5, "reply"), (10, 15, "D"), (19, 23, "reply")]
        worker = Mock(pid=123)
        worker.wait.return_value = 0
        worker.stdout.readline.side_effect = [
            json.dumps(dict(id=f"{i:03}", pid=worker.pid, start=a, end=b, projectAction=action)).encode()
            for i, (a, b, action) in enumerate(jobs)]
        scores = [dict(completed=i == 1, hidden_passes=25 if i == 1 else 0, source_sha256=None)
                  for i in range(3)]
        with tempfile.TemporaryDirectory() as name:
            output = Path(name)
            state = output / "001/.qwen-agent"
            state.mkdir(parents=True)
            windows = [dict(startUptime=11, endUptime=12, confirmedTokens=128),
                       dict(startUptime=13, endUptime=14, confirmedTokens=4)]
            metrics = dict(decodeMeasurements=windows, generatedTokens=132, decodeSeconds=2,
                           inputTokens=10, prefillSeconds=1, metalAllocatedBytes=4096)
            (state / "metrics-one.json").write_text(json.dumps(metrics))
            with patch("subprocess.Popen") as launch, patch("sys.stdout"), \
                    patch.dict(resident["projects"], collect=Mock(side_effect=scores)):
                launch.return_value.__enter__.return_value = worker
                resident["work"]("model", output, 0, 1, "worker", order)
            rows = resident["projects"]["json_lines"](output / "jobs.jsonl")
            self.assertEqual([row["ready"] for row in rows], [None, 12, 12])
            self.assertEqual([row["active"] for row in rows], [0, 3, 3])
            for row in (rows[0], rows[2]):
                self.assertEqual(row["project_action"], "reply")
                self.assertEqual(row["checks"], [False, False])
                self.assertIn("measurement_error", row)
                self.assertNotIn("output_tokens", row)
                self.assertNotIn("decode_tps", row)
            self.assertEqual(rows[1]["decode_tps"], 66)
            system = dict(system_memory_free_percent=30, system_memory_pressure_level=1, thermal_state=0,
                          xcode_instances=1, system_swapout_pages_total=0, system_swap_bytes=0)
            (output / "host.system").write_text(json.dumps(system) + "\n")
            counters = [{"uptime": t, "DCS RD": t*100*10**9, "DCS WR": t*8*10**9,
                         "GFX DCS RD": 0, "GFX DCS WR": 0} for t in range(25)]
            (output / "host.counters").write_text("".join(json.dumps(c) + "\n" for c in counters))
            summary = resident["summarize"](output, rows, order)
            self.assertEqual(summary["warmup_tokens_excluded"], 128)
            self.assertEqual(summary["all"]["confirmed_tokens"], 4)
            rates = summary["all"]["dram_GB_per_second"]
            self.assertEqual(rates["DCS RD"] + rates["DCS WR"], 108)
            self.assertEqual(summary["cycles"], [])
            (state / "metrics-two.json").write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, "Multiple metrics files"):
                resident["read_project_metrics"](state.parent)

    def test_resident_groups_confirmed_output_without_chat_or_rejected_guesses(self):
        def window(kind, accepted, seconds, task="python"):
            return dict(task=task, outputKind=kind, proposedDraftTokens=7,
                        confirmedTokens=accepted, startUptime=5, endUptime=5 + seconds)

        actual = resident["project_output"]([
            window("source", 4, 1), window("source", 2, 2, task="c"),
            window("answer", 3, 1), window("answer", 7, 2, task="chat"),
            window("boundary", 2, 1),
        ])
        self.assertEqual(actual, {
            "source": dict(tokens=6, seconds=3, tps=2),
            "answer": dict(tokens=3, seconds=1, tps=3),
            "boundary": dict(tokens=2, seconds=1, tps=2),
        })

    def test_resident_build_uses_swiftpm_and_supports_a_prebuilt_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "Release Build"
            folder.mkdir()
            worker = folder / "qwen-resident"
            with patch("subprocess.run") as build, patch("subprocess.check_output", return_value=f"{folder}\n") as path:
                with self.assertRaises(FileNotFoundError):
                    resident["resident_executable"](folder)
                worker.write_text("#!/bin/sh\nexit 0\n")
                worker.chmod(0o755)
                self.assertEqual(resident["resident_executable"](folder), worker)
                build.assert_not_called()
                path.assert_not_called()
                self.assertEqual(resident["resident_executable"](None), worker)
                base = ["swift", "build", "-c", "release"]
                build.assert_called_once_with([*base, "--product", "qwen-resident"], cwd=scripts.parent, check=True)
                path.assert_called_once_with([*base, "--show-bin-path"], cwd=scripts.parent, text=True)

    def test_application_defaults_are_independent_of_shell_overrides(self):
        configure = evaluation["benchmark_environment"]
        parent = dict(QWEN_CONTEXT_TOKENS="8192", QWEN_AGENT_DECODING="standard",
                      QWEN_EXPERT_WEIGHTS="selected", PATH="/usr/bin")
        actual = configure(parent, 89, True)
        self.assertEqual(actual, dict(PATH="/usr/bin", QWEN_AGENT_SEED="89", QWEN_MEASURE_GPU="1"))
        self.assertEqual(configure(parent, 89, False), dict(
            actual, QWEN_CONTEXT_TOKENS="32768", QWEN_AGENT_DECODING="verified", QWEN_EXPERT_WEIGHTS="mapped"))
        self.assertEqual(parent["QWEN_EXPERT_WEIGHTS"], "selected")

    def test_seed_range_matches_generation(self):
        parse = evaluation["sampler_seed"]
        for valid in (0, 207196387, 2**64 - 1):
            self.assertEqual(parse(str(valid)), valid)
        for invalid in (-1, 2**64):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse(str(invalid))

    def test_free_time_grade_observes_endpoints_clipping_and_duplicates(self):
        self.assertIn("free.pl", evaluation["request_for"]("perl-free-time"))
        self.assertNotIn("perl-free-time", evaluation["CLI_PROJECTS"])
        cases = list(evaluation["free_time_cases"]())
        self.assertEqual(cases, list(evaluation["free_time_cases"]()))
        self.assertEqual(len(cases), 25)
        self.assertEqual([out for _, out in cases[:5]], [
            "09:00-17:00", "", "09:00-17:00",
            "09:00-10:00\n13:00-17:00", "09:00-09:01\n10:00-10:01\n16:59-17:00",
        ])

    def test_waitlist_is_an_independent_task_and_rechecks_order_after_changes(self):
        self.assertNotIn("cpp-waitlist", evaluation["CLI_PROJECTS"])
        self.assertIn("waitlist.cpp", evaluation["request_for"]("cpp-waitlist"))
        cases = list(evaluation["waitlist_cases"]())
        self.assertEqual(len(cases), 25)
        self.assertEqual(cases, list(evaluation["waitlist_cases"]()))
        self.assertEqual(cases[0][1], "")
        self.assertEqual(cases[1][1], "IN\nWAIT")
        self.assertEqual(cases[2][1], "IN 01\nWAIT 1\nIN 1\nWAIT 01")
        self.assertEqual(cases[3][1], "IN a A\nWAIT")
        self.assertEqual(cases[4][1], "IN B C\nWAIT D\nIN C D\nWAIT")
        for request, response in cases:
            self.assertEqual(len(response.splitlines()), request.splitlines().count("SHOW") * 2)

    def test_timesheet_corrections_replace_previous_categories_and_preserve_text_ids(self):
        cases = list(evaluation["timesheet_cases"]())
        self.assertEqual(len(cases), 25)
        self.assertEqual(cases, list(evaluation["timesheet_cases"]()))
        self.assertIn("main.go", evaluation["request_for"]("go-timesheet"))
        for data, expected in cases:
            latest = {}
            for line in data.splitlines():
                key, category, amount = line.split("\t")
                latest[key] = (category, int(amount))
            totals = {}
            for category, amount in latest.values():
                if amount:
                    totals[category] = totals.get(category, 0) + amount
            actual = sorted(totals.items(), key=lambda row: (-row[1], row[0]))
            self.assertEqual(expected, "\n".join(f"{key}\t{n}" for key, n in actual))

    def test_inventory_grade_uses_text_codes_and_signed_changes(self):
        self.assertIn("inventory.rb", evaluation["request_for"]("ruby-inventory"))
        self.assertNotIn("ruby-inventory", evaluation["CLI_PROJECTS"])
        cases = list(evaluation["inventory_cases"]())
        self.assertEqual(cases, list(evaluation["inventory_cases"]()))
        self.assertEqual(len(cases), 25)
        self.assertEqual(cases[0], ("", ""))
        self.assertEqual(cases[3][1], "001 1\n01 -4\n1 5")
        self.assertEqual(cases[4][1], "A10 2\nA2 -4")
        for text, expected in cases:
            balances = {}
            for line in text.splitlines():
                if line:
                    code, delta = line.split()
                    balances[code] = balances.get(code, 0) + int(delta)
            self.assertEqual(expected.splitlines(), [
                f"{key} {balances[key]}" for key in sorted(balances) if balances[key]
            ])

    def test_exit_zero_and_completion_do_not_hide_output_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "inventory.rb").write_text("# test\n")
            state = folder / ".qwen-agent"
            state.mkdir()
            (state / "events.jsonl").write_text(json.dumps(dict(operation="complete", success=True)))
            runner = Mock(side_effect=[
                Mock(stdout="", stderr="", returncode=0),
                Mock(stdout="0\n", stderr="", returncode=0),
                Mock(stdout="0\n", stderr="", returncode=1),
            ])
            cases = [("a", "0"), ("b", "0"), ("c", "0")]
            with patch.dict(collect.__globals__, inventory_cases=lambda: cases), \
                    patch("subprocess.run", runner), patch("shutil.which", return_value="/usr/bin/ruby"):
                result = collect(folder, "ruby-inventory", 1, 0, None, "project")
            self.assertTrue(result["completed"])
            self.assertEqual(1, result["hidden_passes"])
            self.assertEqual([1, 3], result["failed_case_numbers"])
            self.assertIn("case 1", result["grade_error"])
            self.assertEqual(3, runner.call_count)

    def test_launch_completion_and_grading_use_separate_intervals(self):
        events = [
            dict(operation="start", success=True, timestamp=106, callID="a"),
            dict(operation="build", success=True, timestamp=107, callID="a"),
            dict(operation="complete", success=True, timestamp=114),
        ]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            state = folder / ".qwen-agent"
            state.mkdir()
            (state / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            clock = Mock()
            clock.monotonic.side_effect = [31, 33.5]
            with patch.dict(collect.__globals__, grade=lambda *args: 25, time=clock):
                result = collect(folder, "python", 18, 0, None, "python", launched_at=100)
        self.assertEqual(result["first_tool_seconds"], 6)
        self.assertEqual(result["seconds_to_agent_completion"], 14)
        self.assertEqual(result["seconds_including_load_and_tools"], 18)
        self.assertEqual(result["external_grade_seconds"], 2.5)
        self.assertEqual(result["hidden_passes"], 25)
