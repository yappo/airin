[Airin](../README.md) · [日本語](ja/benchmarks.md)

# M4 MacBook Air benchmarks

These [recorded results](m4-results.json) are from December 13, 2026, when the app still included the model. The current build loads the same weights from an external folder. The MacBook Air had an M4 with a 10-core GPU, 32 GB of unified memory and macOS 27.2. It was plugged in with Xcode open. The tester reported using an external fan. Its effect was not measured separately.

## How long did a project take?

The desktop app launched separately for each of nine programming tasks in eight languages. Time from launch to the final report ranged from **64 seconds for C to 202 seconds for Go**. The nine runs took 16 minutes 12 seconds in total. Each program passed 25 external checks.

With a 32K context, all layers on the GPU and speculative decoding enabled, the app processed new input at 141.15 tokens/s and generated 54.22 tokens/s across those tasks. Generation counts tokens accepted by the main model, including reasoning and tool calls. It excludes time loading the model, reading input and running tools.

## Sustained use

A single process kept the model loaded and alternated coding tasks with five-question chats in Japanese. The measurements exclude the first 128 generated tokens. The elapsed rate includes input processing, tools and external grading.

| Workload | Active time | Generation (tokens/s) | Last 5 min (tokens/s) | Output per elapsed second |
| --- | ---: | ---: | ---: | ---: |
| Repeated tasks, four languages | 30m 50s | 54.79 | 54.89 | 46.83 |
| More tasks, eight languages and a different seed | 31m 37s | 50.73 | 52.46 | 44.45 |

Including the warmup, **27 of 29** programming tasks in the first run and **11 of 19** in the second reached 50 generated tokens/s. The averages hide this variation.

The first run passed 725/725 program checks and 55/55 automated chat checks. Both sets reuse test cases.

The second run passed **16/20 chat checks**. After an appointment changed, the model reported five hours free instead of four and a half on all four attempts. The grader ran 425 of 475 program checks and all 425 passed. It missed two Perl programs saved in a subfolder. Both passed their 25 checks when graded separately.

A separate C++ exercise passed **9 of 25** checks. All 16 failures used CRLF line endings. Changing only those inputs to LF made them pass. The original score stands.

## Long input

With a 64K context, reading 64,110 tokens from 20 source files and instructions took **8 minutes 49 seconds**. The model retrieved a value near the start and answered a follow-up. Generation fell to 41.76 and 39.28 tokens/s on those two answers.

## Run the benchmarks

After [setup](setup.md), open Xcode and install the toolchains for Python, JavaScript (Node.js), C, Swift, C++, Ruby, Perl and Go. Use a Mac with an M4 for these hardware counters. In [Settings](settings.md), choose a 32K context, **Map all to GPU** and speculative decoding. Set `model` to the folder you use in Airin. The first command below the setup lines launches the app once per project. The two [sustained runs](../Scripts/evaluate-resident.py) each take about half an hour.

```sh
model="$PWD/.models/Qwen4-35B-A3B-oQ4e-mtp"
run="$(mktemp -d)"
echo "$run"
python3 Scripts/evaluate-projects.py "$model" "$run/desktop" \
  --desktop .build/Airin.app --use-defaults --monitor-m4 \
  --languages python javascript c swift ruby-inventory perl-free-time go-timesheet python-library cpp-waitlist
python3 Scripts/evaluate-resident.py "$model" "$run/standard" --seconds 1800
python3 Scripts/evaluate-resident.py "$model" "$run/variety" --seconds 1800 \
  --seed 6843071693891076375 \
  --order cpp-waitlist perl-free-time chat go-timesheet ruby-inventory python-library c javascript swift python chat
```

A failed check can produce a nonzero exit code. See each task’s JSON file in `$run/desktop` and `summary.json` in the two sustained run folders. If the grader missed a program in a subfolder, `python3 Scripts/recheck-project-location.py "$run/variety"` reports supplementary checks separately.
