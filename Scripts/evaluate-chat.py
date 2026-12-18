"""Run a Japanese conversation with actual target sampling, including one correction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import time
import unicodedata

from evaluate import M4_PEAK_GB_S, OFFLINE, decode_memory, default_m4_monitor, format_decode_memory

ROOT = Path(__file__).resolve().parents[1]
projects = runpy.run_path(str(ROOT / "Scripts/evaluate-projects.py"))
PROMPTS = [
    "明日の予定を時刻順にまとめてください。15時から16時に面談、10時から11時に打合せ、"
    "12時から13時に昼食。9時から17時までの空き時間も全部示して。時刻は必ずHH:MMで書いてください。",
    "さっきの面談は14時から15時半に変更になりました。更新した空き時間だけをHH:MM〜HH:MMの形式で列挙して。",
    "買い物メモです。豆腐、洗剤、牛乳、スポンジ、卵、洗剤、豆腐、石けん。重複を除き、"
    "食品と日用品に分けてください。各品名を一度ずつ書いてください。",
    "家計簿のメモです。食費1200円、交通費380円、食費650円、交通費220円。"
    "項目別の金額と総額を日本語で簡潔にまとめてください。",
    "田中さんへ、木曜の読書会を金曜の19時に変更できないか相談する丁寧なメールを書いてください。"
    "場所は中央図書館で変わりません。変更はまだ確定していません。件名と本文だけを日本語でお願いします。",
]


def check(answers):
    # These are necessary content checks. Retain the text for semantic review as well.
    schedule, correction, shopping, costs, mail = [
        unicodedata.normalize("NFKC", text).replace("*", "") for text in answers
    ]
    def spans(text):
        return re.findall(r"(\d{2}:\d{2})\s*[~〜−–—-]\s*(\d{2}:\d{2})", text)

    before = {("09:00", "10:00"), ("10:00", "11:00"), ("11:00", "12:00"), ("12:00", "13:00"),
              ("13:00", "15:00"), ("15:00", "16:00"), ("16:00", "17:00")}
    after = [("09:00", "10:00"), ("11:00", "12:00"), ("13:00", "14:00"), ("15:30", "17:00")]
    categories = {"食品": ("豆腐", "牛乳", "卵"), "日用品": ("洗剤", "スポンジ", "石けん")}
    sections = re.split("(食品|日用品)", shopping)
    contents = dict(zip(sections[1::2], sections[2::2]))
    costs = re.sub(r"(?<=\d),(?=\d)", "", costs)
    return [
        before.issubset(spans(schedule)) and re.search(r"打ち?合わ?せ.*昼食.*面談", schedule, re.S) is not None,
        spans(correction) == after and "16:00" not in correction,
        all(shopping.count(item) == 1 and item in contents.get(name, "")
            for name, items in categories.items() for item in items),
        all(re.search(rf"(?:{label})[^\n]*?(?<!\d){value}(?!\d)", costs)
            for label, value in [("食費", "1850"), ("交通費", "600"), ("総額|合計", "2450")]),
        all(w in mail for w in ["件名", "田中", "読書会", "金曜", "中央図書館"])
        and re.search(r"(?<!\d)19(?:時|:00)", mail) is not None
        and any(w in mail for w in ("相談", "いかが", "可能でしょうか"))
        and not any(w in mail for w in ("私用", "確定しました", "送信しました")),
    ]


def run(engine, model, folder, tag, monitors, seed):
    env = dict(os.environ, QWEN_AGENT_SEED=str(seed), QWEN_EXPERT_WEIGHTS="mapped",
               QWEN_CONTEXT_TOKENS="32768", QWEN_AGENT_DECODING="verified", QWEN_MEASURE_GPU="1")
    command = ["/usr/bin/sandbox-exec", "-p", OFFLINE, engine.resolve(), "chat", model.resolve(), "--json", *PROMPTS]
    log = folder / (tag + ".jsonl")
    start = time.monotonic()
    with log.open("xb") as output:
        status = projects["monitored_run"](command, env, output, monitors, folder, tag)
    elapsed = time.monotonic() - start
    if status:
        raise RuntimeError(f"Chat exited with status {status}, see {log}")
    rows = projects["json_lines"](log)
    answers = [r["text"] for r in rows]
    checks = check(answers)
    metrics = [r["metrics"] for r in rows]
    samples = projects["json_lines"](folder / (tag + ".counters"))
    host = projects["json_lines"](folder / (tag + ".system"))
    windows = [w for m in metrics for w in m["decodeMeasurements"]]
    stats = projects["BANDWIDTH"](samples, windows, peak_gb_s=M4_PEAK_GB_S)
    result = dict(tag=tag, sampler_seed=str(seed), elapsed_including_monitor_startup=elapsed, checks=checks, answers=answers,
                  answer_sha256=hashlib.sha256(json.dumps(answers).encode()).hexdigest(),
                  decode=projects["measure"](windows), decode_memory=decode_memory(stats),
                  input_tokens=sum(m["inputTokens"] for m in metrics),
                  prefill_seconds=sum(m["prefillSeconds"] for m in metrics),
                  by_turn=[dict(input=m["inputTokens"], **projects["measure"](m["decodeMeasurements"])) for m in metrics],
                  gpu_GB_s=stats["gpu_dram_GB_per_second"], gpu_GB_token=stats["gpu_dram_GB_per_confirmed_token"],
                  target_positions=sum(sum(w["targetBatchWidths"]) for w in windows),
                  batches=sum(len(w["targetBatchWidths"]) for w in windows),
                  metal_GiB=max(m["metalAllocatedBytes"] for m in metrics)/2**30,
                  min_headroom_percent=min(s["system_memory_free_percent"] for s in host),
                  pressure=sorted({s["system_memory_pressure_level"] for s in host}),
                  swapout_pages=host[-1]["system_swapout_pages_total"]-host[0]["system_swapout_pages_total"])
    if "thermal" in stats:
        result["thermal"] = stats["thermal"]
    print(tag, checks, result["decode"], result["gpu_GB_token"], flush=True)
    print(tag, "during decode,", format_decode_memory(stats), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", type=Path, default=ROOT / ".build/release/qwen-agent")
    parser.add_argument("--reference", type=Path, help="Also run the same chat interface with the original decoder, in ABBA order")
    parser.add_argument("--seed", type=projects["sampler_seed"], default=207196387)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True)
    bandwidth = default_m4_monitor(folder)
    if bandwidth is None:
        parser.error("This monitor requires an Apple M4")
    system = folder / "monitor-mac"
    subprocess.run(["xcrun", "swiftc", "-O", ROOT / "Scripts/monitor-mac.swift", "-o", system], check=True)
    trials = [("current", args.engine)]
    if args.reference:
        trials = [("reference", args.reference), *trials, *trials, ("reference", args.reference)]
    results = [run(engine, args.model, folder, f"{i}-{name}", (system, bandwidth), args.seed)
               for i, (name, engine) in enumerate(trials)]
    (folder / "summary.json").write_text(json.dumps(dict(prompts=PROMPTS, trials=results), ensure_ascii=False, indent=2))
    if len({r["answer_sha256"] for r in results}) > 1 or not all(all(r["checks"]) for r in results):
        raise SystemExit("Review answers in summary.json")


if __name__ == "__main__":
    main()
