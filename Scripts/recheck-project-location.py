"""Diagnose ungraded projects after a resident run. Never change the original scores."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

projects = runpy.run_path(str(Path(__file__).with_name("evaluate-projects.py")))


def recheck(folder, task):
    """Only consider a single new subfolder, never the agent's build copies."""
    filename = projects["PROJECTS"][task][1]
    direct = folder / filename
    if folder.is_symlink() or direct.is_symlink() or direct.exists():
        return dict(status="not_applicable")
    candidates = []
    for child in folder.iterdir():
        if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
            continue
        source = child / filename
        if not source.is_symlink() and source.is_file() and source.stat().st_nlink == 1:
            candidates.append(source)
    if len(candidates) != 1:
        return dict(status="ambiguous" if candidates else "missing")
    source = candidates[0]
    result = dict(source=source.relative_to(folder).as_posix(),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    try:
        passed = projects["grade"](source.parent, task)
    except projects["GradeMismatch"] as exc:
        return dict(result, status="mismatch", passed=exc.passed, failed_cases=exc.failed)
    return dict(result, status="graded", passed=passed)


def supplemental_results(directory):
    for row in projects["json_lines"](directory / "jobs.jsonl"):
        if row["task"] == "chat" or row.get("hidden_passes") is not None or row.get("source_sha256"):
            continue
        job = row["id"]
        if not job.isascii() or not job.isdecimal():
            raise ValueError("Expected a numeric job directory")
        yield dict(id=job, task=row["task"], **recheck(directory / job, row["task"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output directory from evaluate-resident.py")
    args = parser.parse_args()
    print(json.dumps(list(supplemental_results(args.directory)), indent=2, ensure_ascii=False))
