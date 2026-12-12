"""Pick only executables the agent actually tested, without executing a fixture."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest
import uuid

check_journal = runpy.run_path(str(Path(__file__).resolve().parents[1] / "Scripts/evaluate.py"))["check_journal"]


class BuildOutputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Path(folder.name).resolve()
        self.state = self.workspace / ".qwen-agent"
        self.state.mkdir()
        self.image = self.state / ("build-" + str(uuid.uuid4()))
        self.image.mkdir()
        self.binary = self.image / "test-cli"
        self.binary.write_bytes(b"placeholder")
        self.binary.chmod(0o700)

    def choose(self, command, artifact=True, success=True):
        build = {"operation": "build", "success": True}
        if artifact:
            build["artifact"] = self.image.name
        events = [
            {"operation": "edit_file", "message": "Wrote main.swift\nRebuild changed sources", "success": True},
            build,
            {"operation": "start", "arguments": {"command": command}, "callID": "1", "success": True},
            {"operation": "run_program", "callID": "1", "success": success},
            {"operation": "start", "arguments": {"command": "sh"}, "callID": "2", "success": True},
            {"operation": "run_program", "callID": "2", "success": True},
            {"operation": "complete", "success": True},
        ]
        (self.state / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        return check_journal(self.workspace)

    def test_uses_the_right_binary_even_if_a_later_run_used_a_shell(self):
        default = self.state / "program"
        default.write_bytes(b"default")
        default.chmod(0o700)
        self.assertEqual(self.choose("./test-cli"), self.binary)
        self.assertEqual(self.choose("", artifact=False), default)

    def test_rejects_untested_and_external_commands(self):
        for name in ("sh", "../other", "/bin/sh"):
            with self.assertRaises(ValueError):
                self.choose(name)
        with self.assertRaises(ValueError):
            self.choose("./test-cli", success=False)
        (self.image / "linked").symlink_to("/bin/sh")
        with self.assertRaises(ValueError):
            self.choose("./linked")

    def test_allows_a_build_directory_alias_within_the_same_image(self):
        (self.image / "debug").symlink_to(".", target_is_directory=True)
        self.assertEqual(self.choose("./debug/test-cli"), self.binary)


if __name__ == "__main__":
    unittest.main()
