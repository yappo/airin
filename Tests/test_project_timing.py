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
finally:
    sys.path.pop(0)


class ProjectTimingTests(unittest.TestCase):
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
