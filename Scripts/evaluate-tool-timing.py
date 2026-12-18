"""Paired project trials. Keep the timing trace out of project journals and grade independently."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
from evaluate import OFFLINE

projects = runpy.run_path(str(ROOT / "Scripts/evaluate-projects.py"))
maintenance = runpy.run_path(str(ROOT / "Scripts/evaluate-maintenance.py"))
SEEDS = (9321, 14017, 67241, 31847, 50221, 85313, 46171, 71327)
LIMIT = 180
EPOCH = 1797595831
MODES = {"A": "silent", "B": "measured", "C": "masked"}
INVENTORY = """stock = Hash.new(0)
STDIN.each_line do |line|
  next if line.strip.empty?
  code, delta = line.split
  stock[code] += delta.to_i
end
stock.each do |code, count|
  puts "#{code} #{count}" if count > 0
end
"""
RETRY = {
    "worker.py": """from config import resolve
from delays import delay

def schedule(profile, override):
    opts = resolve(profile, override)
    return [delay(opts, i) for i in range(opts["retries"])]
""",
    "config.py": """BASE = dict(retries=4, interval=3, cap=24)
PROFILES = {"batch": dict(interval=7, cap=19), "live": dict(retries=2)}

def resolve(profile, override):
    options = {**BASE, **PROFILES.get(profile, {})}
    for key, value in override.items():
        if value:
            options[key] = value
    return options
""",
    "delays.py": """def delay(opts, index):
    return min(opts["cap"], opts["interval"] * 2 ** index)
""",
}
FEES = {
    "checkout.js": """const {discount} = require('./promo')
const {shipping} = require('./shipping')
exports.quote = (price, member, region) => {
  const net = price - discount(price, member)
  const delivery = shipping(net, region)
  return {net, delivery, total: net + delivery}
}
""",
    "promo.js": """exports.discount = (price, member) =>
  member ? Math.min(Math.floor(price * 0.12), 650) : 0
""",
    "shipping.js": """const rates = {north: 710, south: 590}
exports.shipping = (subtotal, region) =>
  subtotal >= 5000 ? 0 : (rates[region] ?? 830)
""",
}
READ = "関連する実装ファイルをすべて読み、コードを変更したり実行したりせず、日本語で調査結果だけを報告してください。"
SINGLE = "指定したファイル以外は作成・変更せず、外部パッケージは使わないでください。"
TASKS = {
    "python": (
        "この空のフォルダにPython 3のプログラム main.py を新しく作ってください。"
        "標準入力は空白区切りの整数が0個以上で、範囲は−100万から100万、順不同です。"
        "重複を除き、1ずつ連続する値の最長の列の長さを整数一つで出力します。空入力なら0です。"
        "作成するのはmain.pyの1ファイルです。標準ライブラリだけで実装し、構文チェックと"
        "「2 1 2 4 8 7 6」と空入力の実行を行って、各結果を日本語で報告してください。"
        "このフォルダで実際にファイルを作成し、実装と動作確認をお願いします。", {}),
    "ruby-inventory": (
        "入出庫を集計するinventory.rbの出力に不具合があります。現状を読んでこのファイルだけを修正してください。"
        "空行以外の各行には商品コードと増減数が空白区切りで入ります。商品コードは英大文字と数字からなり、先頭の0も区別します。"
        "初期在庫は0です。合計が0のものだけを除き、負の在庫も含め、コードの辞書順で「商品コード 半角空白1個 合計」を1行ずつ出してください。"
        "Rubyの構文チェックを行い、「Z 4」「01 -2」「1 3」「Z -4」をこの順に改行で区切った入力と、"
        "「B 1」「A 2」を改行で区切った入力をそれぞれ実行し、変更点と各結果を日本語で報告してください。" + SINGLE,
        {"inventory.rb": INVENTORY}),
    "retry": ("worker.py の schedule('batch', {'retries': 0, 'interval': 5}) が返すリストを調べてください。"
              "0を指定しても再試行が残る理由と、最後の待ち時間が決まる仕組みを、根拠になるファイル名を挙げて説明してください。" + READ, RETRY),
    "cpp-waitlist": (projects["request_for"]("cpp-waitlist") + SINGLE, {}),
    "maintenance": (maintenance["TASK"] + "変更してよいのはtasks.jsとtest.jsだけです。", maintenance["STARTER"]),
    "fees": ("checkout.js の quote(5500, true, 'north') と quote(5500, false, 'north') を調べてください。"
             "それぞれの割引後の金額、送料、合計額を示し、どちらがいくら安いか、なぜそうなるかを根拠となるファイル名とともに説明してください。" + READ, FEES),
}
INSPECT = {"retry", "fees"}
WRITABLE = {"python": {"main.py"}, "cpp-waitlist": {"waitlist.cpp"},
            "ruby-inventory": {"inventory.rb"}, "maintenance": {"tasks.js", "test.js"}}
EXAMPLES = {"python": {"2 1 2 4 8 7 6": "3", "": "0"},
            "ruby-inventory": {"Z 4 01 -2 1 3 Z -4": "01 -2\n1 3", "B 1 A 2": "A 2\nB 1"}}


def trials(phase):
    # Each task has equal numbers of both orders within each block of 4 seeds.
    # Alternate the starting task too. Control uses the pre-feedback engine.
    names = list(TASKS)
    for i, seed in enumerate(SEEDS[:1] if phase == "control" else SEEDS):
        for j, name in enumerate(names[i % len(names):] + names[:i % len(names)]):
            order = "A" if phase == "control" else "C" if phase == "masked" else (
                "AB" if (i + names.index(name)) % 2 == 0 else "BA")
            for arm in order:
                yield name, seed, arm


def job(idx, name, seed, arm):
    request, files = TASKS[name]
    return dict(id=idx, task=name, seed=seed, arm=arm, feedback=MODES[arm], limit=LIMIT,
                epoch=EPOCH, inspect=name in INSPECT, files=files, request=request)


def dump(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True)
    jobs = [job(i, *trial) for i, trial in enumerate(trials(args.phase), 1)]
    if args.only:
        if args.phase != "control":
            raise ValueError("Only preflight controls may be restricted to individual tasks")
        jobs = [spec for spec in jobs if spec["task"] in args.only]
    # Unscored, separate read-only warmup in each process.
    warm = dict(job(0, "retry", 42, "A"), task="warmup", files={"note.txt": "birch\n"},
                request="note.txtを読み、書かれた単語だけを答えてください。変更や実行はしないでください。")
    engine = args.engine.resolve()
    model = args.model.resolve()
    dump(out / "protocol.json", dict(phase=args.phase, jobs=jobs, warmup=warm, model=str(model),
                                    engine=str(engine), sha256=maintenance["digest"](engine),
                                    script=maintenance["digest"](Path(__file__)),
                                    settings="verified mapped 32768 high, no prefix reuse, guidance off, web off"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN_")}
    cmd = ["/usr/bin/sandbox-exec", "-p", OFFLINE, engine, model, out, "--tool-timing"]
    with (out / "engine.log").open("xb") as log, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env) as proc:
        for spec in [warm, *jobs]:
            idx = spec["id"]
            print(time.strftime("%H:%M:%S"), idx, spec["task"], spec["seed"], spec["arm"], flush=True)
            proc.stdin.write(json.dumps(spec).encode() + b"\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Resident exited during trial {idx}, see {out}/engine.log")
            row = json.loads(line)
            if row["id"] != idx:
                raise RuntimeError("Out-of-order reply")
            dump(out / f"{idx}.json", row)
            print("  %.2fs" % (row["end"] - row["start"]), len(row["turns"]), "turns",
                  row.get("error", "returned"), flush=True)
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("Resident failed on shutdown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["control", "paired", "masked"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", nargs="+", choices=list(TASKS), help="Recheck routing of a control prompt")
    parser.add_argument("--model", type=Path, default=ROOT / ".models/Qwen4-35B-A3B-oQ4e-mtp")
    parser.add_argument("--engine", type=Path, default=ROOT / ".build/release/qwen-resident")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
