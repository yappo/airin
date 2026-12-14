import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import unittest
import urllib.request
from unittest.mock import patch


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scripts = self.root / "Scripts"
        self.scripts.mkdir()
        for name in ("fetch-model.py", "model_files.py", "check-model.py"):
            shutil.copyfile(Path(__file__).resolve().parents[1] / "Scripts" / name, self.scripts / name)
        self.model = self.root / "local model"
        self.cache = self.model / ".range-cache"
        self.cache.mkdir(parents=True)
        self.file = self.model / "test.bin"
        self.partial = self.cache / "test.bin.partial"
        self.journal = self.cache / "test.bin.json"
        self.manifest = self.root / "Sources/QwenEngine/model-manifest.json"
        self.manifest.parent.mkdir(parents=True)
        (self.scripts / "model-manifest.json").symlink_to(self.manifest)
        self.pin(b"weights")

    def pin(self, body):
        self.body = body
        self.digest = hashlib.sha256(body).hexdigest()
        entry = dict(name=self.file.name, bytes=len(body), sha256=self.digest)
        self.manifest.write_text(json.dumps(dict(model="test/model", revision="local", files=[entry])))

    def run_script(self, name, *flags, body=None):
        def respond(request, timeout):
            start, end = map(int, request.get_header("Range").split("=")[1].split("-"))
            self.ranges.append((start, end))
            response = io.BytesIO((self.body if body is None else body)[start:end + 1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(self.body)}"}
            return response

        self.ranges = []
        script = str(self.scripts / name)
        with patch.object(sys, "argv", [script, str(self.model), *flags]), \
             patch.object(sys, "path", [str(self.scripts), *sys.path]), patch.dict(sys.modules), \
             patch.object(urllib.request, "urlopen", side_effect=respond), patch("time.sleep"), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sys.modules.pop("model_files", None)
            runpy.run_path(script, run_name="__main__")

    def test_retry_discards_bad_ranges_after_a_failed_digest(self):
        with self.assertRaises((SystemExit, ValueError)):
            self.run_script("fetch-model.py", body=b"invalid")
        self.assertFalse(self.file.exists())
        self.run_script("fetch-model.py")
        self.assertEqual(self.ranges, [(0, 6)])
        self.assertEqual(self.file.read_bytes(), self.body)

    def test_resume_only_requests_missing_bytes(self):
        size = 8 * 1024 * 1024
        self.pin(b"x" * size + b"tail")
        self.run_script("fetch-model.py", "--limit", "1")
        self.assertFalse(self.file.exists())
        self.run_script("fetch-model.py")
        self.assertEqual(self.ranges, [(size, size + 3)])
        self.assertEqual(self.file.read_bytes(), self.body)

    def test_cache_with_broken_or_obsolete_metadata_can_restart(self):
        for value in ("[", "[100]", "[0]"):
            with self.subTest(value=value):
                self.partial.write_bytes(b"x")
                self.journal.write_text(value)
                self.run_script("fetch-model.py")
                self.assertEqual(self.file.read_bytes(), self.body)
                self.file.unlink()

    def test_existing_file_with_wrong_digest_is_reported_and_preserved(self):
        self.file.write_bytes(b"invalid")
        with self.assertRaises(SystemExit):
            self.run_script("fetch-model.py")
        self.assertEqual(self.file.read_bytes(), b"invalid")
        self.assertEqual(self.ranges, [])

    def test_cache_links_are_never_written_through(self):
        destination = self.root / "unrelated"
        destination.write_bytes(b"private")
        self.partial.symlink_to(destination)
        with self.assertRaises(SystemExit):
            self.run_script("fetch-model.py")
        self.assertEqual(destination.read_bytes(), b"private")

    def test_snapshot_links_are_verified_without_copying_or_replacing_them(self):
        target = self.root / "data"
        target.write_bytes(self.body)
        self.file.symlink_to(target)
        self.run_script("check-model.py")
        self.run_script("fetch-model.py")
        self.assertEqual(self.ranges, [])
        self.assertTrue(self.file.is_symlink())
        self.assertEqual(target.read_bytes(), self.body)
        target.write_bytes(b"invalid")
        with self.assertRaises(SystemExit):
            self.run_script("check-model.py")
