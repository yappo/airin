"""Check the public guides without contacting the network or loading a model."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def translations():
    yield ROOT / "README.md", ROOT / "README.ja.md"
    for page in DOCS.glob("*.md"):
        yield page, DOCS / "ja" / page.name


class DocumentationTests(unittest.TestCase):
    def test_translations_and_local_links(self):
        self.assertEqual({p.name for p in DOCS.glob("*.md")},
                         {p.name for p in (DOCS / "ja").glob("*.md")})
        for english, japanese in translations():
            for page, translation in [(english, japanese), (japanese, english)]:
                with self.subTest(page=page):
                    targets = set()
                    for link in re.findall(r'(?:\]\(|src=")([^)"]+)', page.read_text()):
                        url = urlsplit(link)
                        if url.scheme or not url.path:
                            continue
                        target = (page.parent / unquote(url.path)).resolve()
                        self.assertIn(ROOT, target.parents, link)
                        self.assertTrue(target.exists(), link)
                        targets.add(target)
                    self.assertIn(translation, targets)

    @unittest.skipUnless(shutil.which("zsh"), "Examples use the macOS default shell")
    def test_shell_example_syntax(self):
        for pair in translations():
            for page in pair:
                for block in re.findall(r"```sh\n(.*?)```", page.read_text(), re.S):
                    with self.subTest(page=page, block=block):
                        subprocess.run(["zsh", "-fn"], input=block, text=True, check=True)

    def test_model_size_and_revision(self):
        manifest = json.loads((ROOT / "Sources/QwenEngine/model-manifest.json").read_text())
        size = sum(entry["bytes"] for entry in manifest["files"]) / 1_000_000_000
        for page in (ROOT / "README.md", ROOT / "README.ja.md", DOCS / "setup.md", DOCS / "ja/setup.md"):
            with self.subTest(page=page):
                self.assertIn(f"{size:.1f} GB", page.read_text())
                if page.name == "setup.md":
                    self.assertIn(f"{manifest['model']}/tree/{manifest['revision']}", page.read_text())

    def test_reported_benchmark_rates(self):
        results = json.loads((DOCS / "m4-results.json").read_text())
        tasks = results["app"].values()
        rates = [
            sum(t["input_tokens"] for t in tasks) / sum(t["read_seconds"] for t in tasks),
            sum(t["decode"]["tokens"] for t in tasks) / sum(t["decode"]["seconds"] for t in tasks),
        ]
        for key in ("final", "alternate"):
            run = results[key]
            for timing in [run["all"], run["last_five"]]:
                rates.append(timing["confirmed_tokens"] / timing["decode_seconds"])
            rates.append(run["all"]["confirmed_tokens"] / run["wall_seconds"])
        for row in results["long_context"]:
            rates.append(row["decode"]["confirmed_tokens_per_second"])
        for page in (DOCS / "benchmarks.md", DOCS / "ja/benchmarks.md"):
            report = page.read_text()
            for rate in rates:
                with self.subTest(page=page, rate=rate):
                    self.assertIn(f"{rate:.2f}", report)
