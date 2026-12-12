"""Validate the independent grading cases without loading the model or spawning Node."""
import copy
from pathlib import Path
import runpy
import tempfile
import unittest

grader = runpy.run_path(str(Path(__file__).resolve().parents[1] / "Scripts/evaluate-maintenance.py"))


class MaintenanceCasesTests(unittest.TestCase):
    def test_start_has_only_the_two_original_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "new"
            grader["start"](workspace)
            self.assertEqual({p.name for p in workspace.iterdir()}, {"tasks.js", "main.js"})
            with self.assertRaises(FileExistsError):
                grader["start"](workspace)

    def test_last_state_before_filter_and_numerical_tie_break(self):
        def task(i, due=None, done=False):
            return dict(id=i, title=f"item {i}", done=done, due=due)

        day = "2026-04-30"
        items = [task(1, day), task(3, done=True), task(2), task(11, day), task(12), task(2, day),
                 task(1, done=True), task(3, day), task(4, "2025-12-31"), task(12)]
        initial = copy.deepcopy(items)
        self.assertEqual(grader["correct"](items),
                         [items[8], items[5], items[7], items[3], items[9]])
        self.assertEqual(items, initial)

    def test_input_cases_are_reproducible(self):
        rows = grader["cases"]()
        self.assertEqual(25, len(rows))
        self.assertEqual(grader["cases"](), rows)
        self.assertIn([], rows)
        self.assertEqual(512, max(map(len, rows)))

    def test_only_generated_tests_can_start_the_same_node_again(self):
        node, work = Path("/opt/node/bin/node"), Path("/tmp/check")
        base = grader["projects"]["POLICY"]
        for entry in ["main.js", "probe.cjs", "test.js"]:
            cmd, env = grader["node_execution"](node, work, entry)
            policy = cmd[cmd.index("-p") + 1]
            self.assertEqual(cmd[-2:], [node, entry])
            self.assertTrue(policy.startswith(base))
            if entry == "test.js":
                self.assertEqual(env["PATH"], str(node.parent))
                self.assertTrue(policy.endswith(
                    '(deny process-exec)(allow process-fork)(allow process-exec (literal (param "EXE")))'))
            else:
                self.assertEqual(policy, base)


if __name__ == "__main__":
    unittest.main()
