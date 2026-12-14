"""Verify a full download or a Hugging Face snapshot without modifying it."""

import argparse
from pathlib import Path

from model_files import MANIFEST, check_file, verify_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    files = MANIFEST["files"]
    try:
        for entry in files:
            check_file(args.directory / entry["name"], entry)
        for entry in files:
            verify_file(args.directory / entry["name"], entry)
            print("verified", entry["name"], flush=True)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
