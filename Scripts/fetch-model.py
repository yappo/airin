"""Download the pinned Hugging Face revision, resuming verified byte ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

from model_files import MANIFEST, verify_file

BASE = f"https://huggingface.co/{MANIFEST['model']}/resolve/{MANIFEST['revision']}/"
CHUNK = 8 * 1024 * 1024


def completed_ranges(data, journal, size, count):
    if not data.exists() or data.stat().st_size != size or not journal.is_file():
        return set()
    try:
        ranges = json.loads(journal.read_text())
    except (ValueError, UnicodeError):
        return set()
    if not isinstance(ranges, list) or not all(type(i) is int and 0 <= i < count for i in ranges):
        return set()
    return set(ranges)


def save_ranges(journal, done):
    with tempfile.NamedTemporaryFile(dir=journal.parent, mode="w", delete=False) as temp:
        json.dump(sorted(done), temp)
    os.replace(temp.name, journal)


def import_partial(root, data, entry, count):
    # Only import once. A failed hash must not bring the same bad ranges back.
    source = next((root / ".cache/huggingface/download").glob(f"*.{entry['sha256']}.*.incomplete"), None)
    if source is None or source.is_symlink() or not source.is_file():
        return set()
    # Inspect the clone, never write to Hugging Face's own partial file.
    subprocess.run(["/bin/cp", "-c", source.absolute(), data.absolute()], check=True)
    done = set()
    with data.open("rb") as partial:
        end = partial.seek(0, os.SEEK_END)
        for i in range(count):
            lo = i * CHUNK
            hi = min(entry["bytes"], lo + CHUNK)
            if hi > end:
                break
            try:
                hole = os.lseek(partial.fileno(), lo, os.SEEK_HOLE)
            except OSError:
                break
            if hole >= hi:
                done.add(i)
    return done


def fetch_range(fd, name, size, i):
    lo = i * CHUNK
    hi = min(size, lo + CHUNK) - 1
    request = Request(BASE + name + f"?bytes={lo}-{hi}", headers={"Range": f"bytes={lo}-{hi}"})
    for retry in range(5):
        try:
            with urlopen(request, timeout=150) as response:
                whole_file = response.status == 200 and lo == 0 and hi + 1 == size
                expected = f"bytes {lo}-{hi}/{size}"
                if not whole_file and (response.status != 206 or response.headers.get("Content-Range") != expected):
                    raise ValueError(f"Wrong range for {name}")
                body = response.read(hi - lo + 2)
            if len(body) != hi - lo + 1:
                raise ValueError(f"Incomplete range for {name}")
            break
        except (OSError, ValueError):
            if retry == 4:
                raise
            time.sleep(2 ** retry)
    if os.pwrite(fd, body, lo) != len(body):
        raise OSError(f"Short file write for {name}")
    return i, len(body)


def download(entry, args):
    name, size = entry["name"], entry["bytes"]
    root = args.directory
    final = root / name
    if final.exists() or final.is_symlink():
        try:
            verify_file(final, entry)
        except ValueError as error:
            raise ValueError(f"{error}\nMove the existing file aside and run the download again.") from error
        print("verified", name, flush=True)
        return

    cache = root / ".range-cache"
    data = cache / (name + ".partial")
    journal = cache / (name + ".json")
    for path in (data, journal):
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
            raise ValueError(f"Expected a regular, unlinked cache file: {path}")

    count = (size + CHUNK - 1) // CHUNK
    if "sha256" in entry and not data.exists() and not journal.exists():
        done = import_partial(root, data, entry, count)
    else:
        done = completed_ranges(data, journal, size, count)

    start = time.monotonic()
    received = 0
    fd = os.open(data, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        os.ftruncate(fd, size)
        save_ranges(journal, done)
        todo = [i for i in range(count) if i not in done][:args.limit]
        print(f"{name}: {len(done)}/{count} ranges present, fetching {len(todo)}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            jobs = [workers.submit(fetch_range, fd, name, size, i) for i in todo]
            for job in as_completed(jobs):
                i, new = job.result()
                done.add(i)
                received += new
                os.fsync(fd)
                save_ranges(journal, done)
                if len(done) % 16 == 0 or len(done) == count:
                    rate = received / max(0.01, time.monotonic() - start) / 1048576
                    print(f"{name}: {len(done)}/{count}, {rate:.2f} MiB/s", flush=True)
    finally:
        os.close(fd)

    if len(done) != count:
        return
    try:
        verify_file(data, entry)
    except ValueError as error:
        save_ranges(journal, set())
        raise ValueError(f"{error}\nRun the download again to fetch a fresh copy of {name}.") from error
    data.replace(final)
    journal.unlink()
    print("verified", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--only", help="Download one file by its exact name in the manifest")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--parallel-files", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Fetch at most this many ranges per file")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or not 1 <= args.parallel_files <= 7 or args.workers * args.parallel_files > 40:
        parser.error("Use 1 to 32 workers per file, up to 7 files and at most 40 simultaneous requests")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    entries = [e for e in MANIFEST["files"] if args.only is None or args.only == e["name"]]
    if not entries:
        parser.error("No matching files in the pinned manifest")
    try:
        cache = args.directory / ".range-cache"
        if cache.is_symlink():
            raise ValueError(f"Expected a local cache directory: {cache}")
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.parallel_files) as files:
            list(files.map(lambda entry: download(entry, args), entries))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
