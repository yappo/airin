[Airin](../README.md) · [日本語](ja/benchmarks.md)

# M4 MacBook Air benchmarks

In a [single-reply CPU and GPU experiment](../Experiments/M4Joint/README.md), the GPU ran the first 24 layers and the CPU ran the last 16. With unstarted CPU partitions reassigned in the instrumented prototype, the first reply reached 110.12 GB/s (91.77% of 120 GB/s) and 39.57 tokens/s, with 108.91 GB/s attributed to CPU and GPU. Over six replies, this averaged 104.44 GB/s and 37.27 tokens/s. Build 8 with `--target split --profile overlap --work-stealing` omits the individual join timers. It reached 108.84 GB/s (107.65 GB/s for CPU and GPU) on the first reply and 102.17 GB/s at 36.49 tokens/s over six replies. All matched the same 611 IDs.

In build 7, with CPU proposals and GPU verification of up to eight inputs together through all 40 layers, all 636 IDs matched the standard GPU reference. A single reply reached 60.76 tokens/s at 81.88 GB/s. Over eight successive replies this was 59.94 tokens/s at 81.33 GB/s, compared with 53.73 tokens/s at 85.20 GB/s for groups of four. System traffic for the same 5,072 confirmed tokens fell from 8.04 to 6.88 TB.

For a longer run at up to eight, we launched successive 16-reply processes without cooling pauses. The 64 replies yielded 40,576 confirmed tokens at 57.16 tokens/s and 77.56 GB/s (64.63%) during decode. Counting 735.68 seconds from the first decode to the end of the last gives 55.15 tokens/s.

In build 6, when GPU verified the first four inputs and CPU verified up to four more, waiting on uncertain predictions yielded 57.83 tokens/s at 91.03 GB/s across eight replies. Starting immediately gave 52.96 tokens/s at 95.38 GB/s. Both produced the same 503 IDs. CPU target calculations round some activations to eight bits, changing the text from the standard GPU output. The experiment used one short prompt. The regular app measurements follow.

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

During generation the monitor measures system-wide memory reads and writes, including the GPU and other apps. The console shows their sum, the percentage of the [M4's rated 120 GB/s](https://support.apple.com/en-us/122209) and GB per confirmed token. At 90% the total is 108 GB/s. When speculation succeeds, several tokens can share a weight read, so output can get faster even as measured bandwidth falls.

When the Mac reports both CPU clusters, the monitor shows reads plus writes for the performance cores (PCPU), efficiency cores (ECPU) and GPU during the same intervals. These system-wide counters include other processes. They are already included in the total and do not cover every source of DRAM traffic.

A reply or inspection can finish without leaving a project measurement. The resident benchmark records the action (`project_action`), timestamps, grades and `measurement_error` in `jobs.jsonl` and continues with the next task. It excludes unmeasured jobs from decode rates, bandwidth and active work time, and skips their cycles in per-cycle comparisons. Wall time starts after the first 128 confirmed tokens of the first measured project and includes subsequent unmeasured tasks. Any missing measurement fails the run.

A failed check can produce a nonzero exit code. See each task’s JSON file in `$run/desktop` and `summary.json` in the two sustained run folders. If the grader missed a program in a subfolder, `python3 Scripts/recheck-project-location.py "$run/variety"` reports supplementary checks separately.
