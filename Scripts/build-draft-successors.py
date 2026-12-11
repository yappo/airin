"""Reproduce the historical Swift-only draft frequencies from three local Git checkouts."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tarfile

import tiktoken
from tiktoken.load import load_tiktoken_bpe


def most_frequent(counts, limit):
    return sorted(counts, key=lambda token: (-counts[token], token))[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("argument_parser", type=Path, help="swiftlang/swift-argument-parser checkout")
    parser.add_argument("swiftpm", type=Path, help="swiftlang/swift-package-manager checkout")
    parser.add_argument("swift_format", type=Path, help="swiftlang/swift-format checkout")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.model / "tokenizer_config.json").read_bytes())
    encoder = tiktoken.Encoding(name="qwen4", pat_str=config["pretokenize_regex"],
                                mergeable_ranks=load_tiktoken_bpe(str(args.model / "tiktoken.model")),
                                special_tokens={})
    frequencies = Counter()
    following = defaultdict(Counter)
    projects = [(args.argument_parser, "56a2bc5f22e05cce8d3dfddda6112bd7aca01141"),
                (args.swiftpm, "cc06d241b2f8e1c415a22295b559844db53679c1"),
                (args.swift_format, "bad6948820441bebeb00349c323a6b8fa70ac298")]
    for checkout, revision in projects:
        archive = subprocess.check_output(["git", "-C", checkout, "archive", revision, "Sources"])
        with tarfile.open(fileobj=BytesIO(archive)) as source:
            for file in source:
                if (file.isfile() or file.issym()) and file.name.endswith(".swift"):
                    tokens = encoder.encode_ordinary(source.extractfile(file).read().decode("utf-8"))
                    frequencies.update(tokens)
                    for anchor, successor in zip(tokens, tokens[1:]):
                        following[anchor][successor] += 1
    rows = []
    for token in sorted(most_frequent(frequencies, 4096)):
        if sum(following[token].values()) >= 8:
            successors = most_frequent(following[token], 64)
            rows.append(f'  "{token}":' + json.dumps(successors, separators=(",", ":")))
    args.output.write_text("{\n" + ",\n".join(rows) + "\n}\n")


if __name__ == "__main__":
    main()
