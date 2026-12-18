[日本語](README.ja.md) · [Airin benchmark conditions](../../docs/benchmarks.md)

# Generate one response on the M4 CPU and GPU together

This experiment runs Qwen4-35B-A3B-oQ4e-mtp. The GPU processes the prompt. Both devices advance one live response.

- `--target split` is the default. The GPU runs the first 24 layers for the next candidates while the CPU finishes the previous candidates through the remaining 16 layers and full 248,320-row vocabulary. The CPU also drafts candidates.
- With `--target gpu`, the CPU proposes the next candidates while the GPU scores the current group through all 40 layers and the vocabulary. Use this mode to retain the regular GPU target decisions.
- With `--target positions-2` or `--target positions-4`, each group of two or four output positions goes alternately to the CPU and GPU, starting with the CPU. Both run all 40 layers, passing state to the following group every two layers. The owner of a position stays fixed across rejections. An idle GPU can evaluate part of the vocabulary for CPU positions.
- With `--target cpu --serial`, the CPU handles proposals, all 40 layers and vocabulary scoring after GPU prefill. Dropping `--serial` lets Metal score roughly the last 39% of the vocabulary.
- With `--target relay`, the GPU verifies up to four inputs and the CPU verifies up to four more. Both run all 40 layers. Each correction restarts on the GPU. The CPU stops as soon as a rejection makes its work unusable.

Some CPU projections round groups of activation values to 8 bits. With `split`, `cpu`, `relay` or either fixed position schedule this can change which tokens win compared with the standard all-GPU decoder. The baseline here is `reference`, which uses the same target with one position at a time. Building the experiment leaves Airin’s default device selection unchanged.

**One complete decode exceeded 90% of 120 GB/s. We did not sustain 90% across six replies or reach 120 GB/s.** All build 8 runs below enabled `--work-stealing`.

- **For bandwidth**, use `--target split --profile overlap`. The first reply used 108.84 GB/s (90.70% of rated, 107.65 GB/s attributed to CPU and GPU) at 38.87 tokens/s. Six averaged 102.17 GB/s at 36.49 tokens/s.
- **For verification by both processors through all 40 layers**, use `--target relay --profile adaptive`. Deferring uncertain CPU work averaged 91.17 GB/s and 58.12 tokens/s over eight replies. Immediate verification gave 95.68 GB/s and 53.02 tokens/s, matching all 503 IDs.
- **For speed with the standard GPU target**, use `--target gpu --profile eight`. CPU drafting with GPU verification of up to eight inputs averaged 81.17 GB/s and 59.65 tokens/s over eight replies. All 636 IDs matched the standard GPU reference each time.

In build 7, verification of up to eight inputs averaged **57.16 tokens/s at 77.56 GB/s** over 64 consecutive replies. Including intervening process restarts and prefills gives 55.15 tokens/s.

Throughput counts confirmed tokens excluding the first token from prefill and the end marker, divided by decode time. Traffic includes system-wide reads and writes from all applications. We used one short prompt and did not test quality, longer contexts or other tasks.

**Use `--work-stealing` to let the coordinator claim unstarted CPU work.** It is off by default. After completing its own partition the coordinator can take another that has not started. In the instrumented layer-split prototype, the first full decode averaged **110.12 GB/s (91.77%) at 39.57 tokens/s**. CPU plus GPU accounted for 108.91 GB/s. Over six replies, the average rose from 101.50 to 104.44 GB/s and from 36.08 to 37.27 tokens/s compared with fixed partitions.

In a separate streaming test on the same M4, six CPU tasks and the GPU each took half of a 512 MiB input without duplication. Across eight trials of 48 passes each, median system reads plus writes were 110.91 GB/s (range 109.38–111.73). The median time covered by controller samples was just 0.219 s. Counting only the specified input divided by elapsed time gave 97.40 GB/s. The probe was never run alongside inference. These readings do not establish a hardware limit.

The layer split transferred 2.783 GB per confirmed token. If that volume held constant even 120 GB/s would give 43.12 tokens/s. Reaching 87 tokens/s within 120 GB/s requires at most 1.379 GB per token. These are arithmetic estimates.

## Run

Use an Apple M4 on macOS with Xcode command-line tools and Python 3. The tested MacBook Air has 32 GB of memory. Use the same checkpoint as in [setup](../../docs/setup.md). From the repository root, run

```sh
bash Experiments/M4Joint/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  .build/M4Joint/airin-joint --target gpu --profile eight --work-stealing --max-tokens 1024
```

- Use `--model DIRECTORY` to override `.models/Qwen4-35B-A3B-oQ4e-mtp`. The experiment does not download weights.
- Pass a single quoted prompt as the final argument or send UTF-8 to standard input. The formatted input and output budget together must fit in 2,048 positions. The output limit ranges from 2 to 1,024 tokens and defaults to 128.
- The decoder uses greedy selection. It displays text without calling tools or running generated programs. These tests do not cover long context or end-to-end agent tasks.
- By default, stdout contains the answer and stderr shows throughput and bandwidth. `--json` includes the answer, token IDs, proposals, accepted lengths and measurements. `--audit` adds SHA-256 digests of the complete target scores and timing traces. Omit it for performance runs because hashing costs time.

| Profile | Behavior |
| --- | --- |
| `speed` | Default. Share weight reads across up to four positions. |
| `bandwidth` | Send two positions at a time to keep more CPU and GPU work in flight together. |
| `adaptive` | Start with two positions, then combine up to four when proposal confidence is high. |
| `broad` | Use pairs and search the sign bits of all vocabulary rows on every draft step. |
| `boundary` | Available for `split`. Search the full vocabulary on the second prediction. If drafting stops and the first runner-up is strong, check that alternative too. Share vocabulary rows with the GPU when it is available. |
| `overlap` | For `split`, use the same proposals as `boundary`. Start two layers of the next known input on the GPU early. Use timed waits for CPU workers. |
| `eight` | For `gpu`, check draft confidence every four predictions. Verify up to eight inputs together on GPU while the CPU predicts the next group. |
| `reference` | Verify one position per call. For `relay`, independently regenerate proposals to assign each position to the same device. |

`cpu`, `positions-2` and `positions-4` support `speed` and `reference`. With `relay`, the CPU drafts while the GPU verifies the first group. The `speed` profile begins CPU verification immediately. The additional `adaptive` profile waits for the GPU verdict when the first four draft probabilities multiply to less than 0.8. This estimate only controls scheduling.

```sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  .build/M4Joint/airin-joint --target relay --profile adaptive --max-tokens 1024 --json
```

All profiles evaluate the full vocabulary for the final decision. The draft uses candidates from the input and previously evaluated scores, supplemented when needed by rows with similar sign bits. The first 16,384 output rows can release another group early. A mismatch rolls back the speculative suffix to the confirmed position.

With `--timed-wait` the CPU workers use [Arm timed waits](https://support.arm.com/documentation/ddi0487/mb/-Part-A-Arm-Architecture-Introduction-and-Overview/-Chapter-A2-A-profile-Architecture-Extensions/-A2-2-Armv8-A-architecture-extensions/-A2-2-8-The-Armv8-7-architecture-extension?lang=en) while awaiting a new job or another worker. Each wait uses a deadline about two microseconds away, followed by a fresh check. Atomic operations provide synchronization. This is enabled for `overlap`, including the serial control. The program checks `hw.optional.arm.FEAT_WFxT` before use.

Use `--work-stealing` for the coordinator to claim unstarted partitions. It is off by default. See [the CPU team](CPU/Team.hpp) and [the delayed-worker test](test_workers.cpp).

## Verify

```sh
python3 -B Experiments/M4Joint/check.py --full --timing --metal-validation \
  --record .runs/joint-check
python3 -B Experiments/M4Joint/check.py --recheck .runs/joint-check
```

Choose a fresh output directory for the first command. Use `--profile bandwidth` to narrow the run. Pass `--target cpu`, `--target relay`, `--target gpu`, `--target positions-2` or `--target positions-4` to the first command to check another schedule. Use a fresh output directory each time. Each trial waits for three consecutive readings with low power mode off, nominal thermal state and each sensor group averaging at most 55 °C. The harness leaves cooling and power settings alone. The last three pre-launch samples also record background traffic. This stays separate from decode measurements. The second command checks saved answers offline.

- The audit compares all target scores used for decisions for the first 128 tokens against `--serial`. The serial run keeps the same layer assignments. In `split` mode it waits for confirmation before starting the next group of target layers. In `gpu` mode it waits for the GPU before drafting the next proposals.
- `--full` checks the entire reply, IDs and stopping point against single-step generation. `--timing` measures both schedules without hashing. Time and traffic include discarded speculation.
- For `relay`, each decision contributes a digest of all 248,320 scores. The comparable prefix ends at the correction. The CPU may quit a rejected suffix at different layers, and the serial control skips that suffix. The checks are independent of the cancellation depth.
- Count confirmed tokens after the first token supplied by prefill. Exclude the end marker from the count, retaining the time needed to find it. Prefill and CPU setup have separate timings.
- The [M4 specification](https://support.apple.com/en-us/122209) lists 120 GB/s. The 90% threshold is 108 GB/s. Sum the changes in the [memory controller’s read and write byte counters](Bytes.m), divide by the time between the two sampling midpoints and by one billion. CPU, GPU and other traffic are components of the system total, which includes other applications. The reader depends on the private macOS IOReport interface. Missing counters remain unavailable.
- Concurrent time measures the overlap of Metal commands with CPU work. CPU work covers the last layers and vocabulary in `split`, proposals in `gpu`, or verification excluding waits for Metal when assigning positions. Vocabulary assistance has separate timestamps. Only `cpu` includes that assistance in the overlap metric. Serial runs disable vocabulary sharing.

## Consecutive replies

Use an executable and baseline from the full check above. Each request finishes before the next process starts. We wait for the initial temperature once per series and account for the time between replies, including prefill, separately.

```sh
python3 -B Experiments/M4Joint/series.py --baseline .runs/joint-check \
  --profile boundary --count 4 --record .runs/joint-boundary-series
python3 -B Experiments/M4Joint/series.py --recheck .runs/joint-boundary-series
```

Choose a new output directory beside the baseline. The verifier compares all IDs, text, proposed and accepted lengths with the validated run. Rates use totals for confirmed tokens and bytes divided by the corresponding total decode or counter interval. Use `series.py --serial` to repeat the serial control.

## Using CPU work stealing in the experimental command

Build 8 lets the CPU coordinator take unstarted partitions when `--work-stealing` is supplied and omits per-join timing. Both processors verify target work in the first three rows. In the last row the CPU makes proposals and the GPU verifies every target position. All replies use a fresh prefill in a single process per row. We used one binary, with a temperature check before each series and no pauses to cool between replies.

| Settings | Replies | First GB/s | First tok/s | Series GB/s | Rated | Series tok/s | CPU | GPU | CPU+GPU | Other | GB/token | Seconds ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split overlap` | 6 | 108.84 | 38.87 | 102.17 | 85.14% | 36.49 | 50.18 | 50.78 | 100.96 | 1.21 | 2.800 | 19/96 |
| `relay speed` | 8 | 104.87 | 57.09 | 95.68 | 79.73% | 53.02 | 45.68 | 48.81 | 94.49 | 1.19 | 1.804 | 1/70 |
| `relay adaptive` | 8 | 95.23 | 60.72 | 91.17 | 75.98% | 58.12 | 36.85 | 53.15 | 90.01 | 1.17 | 1.569 | 0/65 |
| `gpu eight` | 8 | 81.87 | 60.10 | 81.17 | 67.64% | 59.65 | 12.37 | 67.66 | 80.03 | 1.14 | 1.361 | 0/80 |

Each row had a full score audit with and without the option, both checked against previous controls up to end of generation. The layer split matched 611 IDs, both four-position schedules matched 503 IDs, and GPU verification at up to eight matched 636 IDs. The four checks cover 169,850,880, 124,656,640, 124,656,640 and 222,991,360 scores per run, respectively. Each successive reply matched the corresponding reference IDs and accepted prefixes.

For the matching four-position outputs, waiting before the CPU verifies unlikely candidates changed total transfers from 7.23 TB to 6.29 TB and decode time from 75.59 s to 68.96 s.

Run from the repository root. Omit `--repeat 6` for a single reply. Supply the prompt on standard input.

```sh
bash Experiments/M4Joint/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  .build/M4Joint/airin-joint --target split --profile overlap --work-stealing --max-tokens 1024 --repeat 6
```

With `--json`, `reclaimedPartitions` counts claimed partitions including those with no assigned rows. The count can vary per run. The `check.py` driver accepts `--work-stealing`. Offline checks, repeated runs and full-score checks inherit the recorded setting.

### Process consecutive requests in one process

With `--repeat N`, the process keeps the weights and Metal pipelines open and serves the same request sequentially 1 to 16 times, writing one JSON object per line. Every request starts from a fresh decoder with a new prefill. Peak swap growth and the worst thermal state cover the process up to the end of each reply.

This example summarizes eight complete replies for the fixed 45-token benchmark. It runs immediately without the temperature gate or separate periodic sampler used by the recorded trials.

```sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  .build/M4Joint/airin-joint --target relay --profile adaptive --repeat 8 --max-tokens 1024 |
  python3 -B Experiments/M4Joint/series.py --summarize --count 8
```

For the layer split with an early start, use `--target split --profile overlap`. Set both `--repeat` and `--count` to 6 for six replies. Use fresh directories for the separate full score check.

```sh
python3 -B Experiments/M4Joint/check.py --target split --profile overlap --full --timing --metal-validation --record .runs/overlap-check
python3 -B Experiments/M4Joint/score_check.py --baseline .runs/overlap-check --record .runs/overlap-scores
python3 -B Experiments/M4Joint/score_check.py --recheck .runs/overlap-scores
```

## Repeated replies with the model kept open

One process generated one reply at a time. Each started with fresh state and a full prefill and ran to the end marker. Only the start of each series used a temperature gate. All replies matched the proposal counts, acceptance counts and full output of their corresponding controls.

Aggregates use the sum of decode intervals. CPU, GPU and other traffic break down system GB/s. Gaps between replies include the next prefill.

| Schedule | Runs | Confirmed | Decode s | Tokens/s | GB/s | Rated | CPU | GPU | CPU + GPU | Other | GB/token | ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prototype `relay adaptive` | 8 | 4008 | 69.15 | 57.96 | 91.35 | 76.12% | 37.12 | 53.05 | 90.17 | 1.18 | 1.576 | 0/64 |
| Prototype `relay speed` | 8 | 4008 | 75.19 | 53.31 | 96.09 | 80.08% | 45.84 | 49.05 | 94.89 | 1.21 | 1.803 | 1/72 |
| Prototype `split boundary` | 6 | 3654 | 102.34 | 35.70 | 99.19 | 82.66% | 49.20 | 48.77 | 97.97 | 1.23 | 2.778 | 16/99 |
| V6 `split overlap` | 6 | 3654 | 100.58 | 36.33 | 101.55 | 84.63% | 49.79 | 50.54 | 100.33 | 1.23 | 2.795 | 19/96 |
| V6 `relay speed --timed-wait` | 8 | 4008 | 74.78 | 53.60 | 96.93 | 80.77% | 46.38 | 49.33 | 95.71 | 1.21 | 1.809 | 1/71 |
| V6 `relay adaptive --timed-wait` | 8 | 4008 | 69.60 | 57.59 | 90.73 | 75.61% | 36.84 | 52.70 | 89.54 | 1.19 | 1.575 | 0/66 |
| V6 `relay speed` | 8 | 4008 | 75.68 | 52.96 | 95.38 | 79.49% | 45.47 | 48.72 | 94.19 | 1.19 | 1.801 | 1/72 |
| V6 `relay adaptive` | 8 | 4008 | 69.31 | 57.83 | 91.03 | 75.86% | 36.94 | 52.90 | 89.84 | 1.19 | 1.574 | 0/66 |
| V7 `gpu eight` | 8 | 5072 | 84.62 | 59.94 | 81.33 | 67.77% | 12.21 | 67.93 | 80.14 | 1.19 | 1.357 | 0/80 |
| V7 `gpu speed` | 8 | 5072 | 94.41 | 53.73 | 85.20 | 71.00% | 10.99 | 73.10 | 84.09 | 1.11 | 1.586 | 0/88 |

| Schedule | Read GB/s | Write GB/s | First GB/s | Last GB/s | First tokens/s | Last tokens/s | Gaps s | Tokens/s with gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prototype `relay adaptive` | 87.80 | 3.55 | 94.68 | 88.37 | 60.21 | 56.22 | 2.31 | 56.09 |
| Prototype `relay speed` | 92.54 | 3.55 | 105.44 | 88.05 | 57.61 | 49.41 | 2.38 | 51.67 |
| Prototype `split boundary` | 96.54 | 2.65 | 108.59 | 91.33 | 39.12 | 32.65 | 2.55 | 34.84 |
| V6 `split overlap` | 98.93 | 2.62 | 109.64 | 95.54 | 39.42 | 34.10 | 2.59 | 35.42 |
| V6 `relay speed --timed-wait` | 93.33 | 3.60 | 105.24 | 89.79 | 57.54 | 50.17 | 2.38 | 51.94 |
| V6 `relay adaptive --timed-wait` | 87.21 | 3.52 | 94.49 | 86.90 | 60.00 | 55.18 | 2.31 | 55.73 |
| V6 `relay speed` | 91.86 | 3.52 | 105.58 | 88.79 | 57.66 | 50.08 | 2.40 | 51.33 |
| V6 `relay adaptive` | 87.52 | 3.51 | 93.84 | 87.59 | 59.53 | 55.65 | 2.30 | 55.97 |
| V7 `gpu eight` | 78.10 | 3.23 | 81.40 | 79.45 | 59.93 | 57.92 | 2.27 | 58.38 |
| V7 `gpu speed` | 82.30 | 2.90 | 85.72 | 84.50 | 53.73 | 53.15 | 2.27 | 52.46 |

For the same 4,008 confirmed tokens on the prototype, starting CPU verification immediately transferred 7.23 TB. Deferring uncertain work used 6.32 TB. The latter was 8.7% faster with about 0.91 TB less system traffic. Per-reply performance depends on input length, output length and acceptance.

From reply 1 to 8 on the `relay speed` prototype, performance-core traffic went from 31.8 to 22.3 GB/s and GPU traffic from 53.1 to 45.5 GB/s. Efficiency cores stayed near 19 GB/s. OFF increased from 7.6% to 23.5% of GPU performance-state counts. The highest macOS thermal state seen so far went from 0 to 1. The counters alone cannot isolate the cause of the slowdown.

The prototype’s sustained `relay adaptive` run transferred 1.576 GB per confirmed token. At that cost, 108 GB/s would correspond to about 68.5 tokens/s and 120 GB/s to about 76.1 tokens/s. Even at the rated bandwidth, 87 tokens/s would require at most 1.379 GB per confirmed token. These are arithmetic scenarios holding system-wide traffic per token fixed.

For the same 4,008 confirmed tokens on build 6, `relay speed` reached 52.96 tokens/s with 7.22 TB and `relay adaptive` reached 57.83 tokens/s with 6.31 TB. With `--timed-wait`, these became 53.60 and 57.59 tokens/s respectively. Changing just the CPU wait instruction showed no consistent improvement.

On build 7, `gpu speed` and `gpu eight` both confirmed 5,072 tokens. Widening verification from four to up to eight inputs reduced total decode time from 94.41 to 84.62 seconds and system traffic from 8.04 to 6.88 TB. Throughput rose 11.6%. Each setting had one eight-reply series. The longer test below used the wider groups.

At the observed 1.357 GB per confirmed token, sustaining 108 GB/s (90% of rated) would correspond to 79.6 tokens/s, and 87 tokens/s would require 118.0 GB/s. We measured 81.33 GB/s (67.77%). The projections assume the same traffic per token and enough computation and synchronization throughput.

## Starting the confirmed input on the GPU early

With the first 24 layers assigned to the GPU, the next input becomes known as soon as the previous group is verified. The GPU starts the first two layers for this input while the CPU updates the proposal history and drafts subsequent inputs. An outstanding alternative that may require history restoration prevents an early start. The remaining inputs consume the first input’s updated state.

The prototype started 123 of 145 groups early. Of the 0.380 seconds spent on this GPU work, 0.337 seconds overlapped CPU drafting. Across verification, proposals and shared vocabulary work, the recorded CPU and GPU tasks overlapped for 12.34 of 15.46 seconds after removing measured waits.

The first six rows have identical sequences of 611 output IDs. The next four share one sequence of 503 IDs. Each row represents one run. Rated is system-wide traffic relative to 120 GB/s. The breakdown is in GB/s. The last column counts non-overlapping whole seconds from decode start with at least 108 GB/s system-wide.

| Work split | Tokens/s | GB/s | Rated | CPU | GPU | CPU + GPU | Other | GB/token | System ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prototype, full boundary search, serial | 38.33 | 93.04 | 77.53% | 52.57 | 39.30 | 91.87 | 1.16 | 2.427 | 0/15 |
| Prototype, full boundary search, start two layers early | 39.39 | 109.75 | 91.46% | 53.84 | 54.68 | 108.51 | 1.24 | 2.786 | 11/15 |
| Prototype, four per group, serial | 50.93 | 84.81 | 70.67% | 45.31 | 38.34 | 83.64 | 1.16 | 1.665 | 0/11 |
| Prototype, four per group, start two layers early | 52.95 | 94.54 | 78.78% | 47.48 | 45.86 | 93.33 | 1.20 | 1.785 | 0/11 |
| `split overlap` serial | 38.32 | 92.80 | 77.33% | 52.36 | 39.27 | 91.62 | 1.18 | 2.422 | 0/15 |
| `split overlap` start two layers early | 38.84 | 108.52 | 90.43% | 53.37 | 53.94 | 107.31 | 1.21 | 2.794 | 11/15 |
| `relay speed` serial | 55.50 | 84.62 | 70.52% | 33.83 | 49.64 | 83.46 | 1.16 | 1.525 | 0/9 |
| `relay speed` concurrent | 57.51 | 105.45 | 87.87% | 51.28 | 52.95 | 104.23 | 1.22 | 1.834 | 1/8 |
| `relay adaptive` serial | 55.47 | 84.37 | 70.31% | 33.62 | 49.58 | 83.20 | 1.17 | 1.521 | 0/9 |
| `relay adaptive` concurrent | 60.69 | 94.88 | 79.07% | 38.20 | 55.50 | 93.70 | 1.18 | 1.563 | 0/8 |

The early-start prototype recorded 106.96 GB/s in reads and 2.79 in writes, or 109.75 GB/s system-wide. CPU and GPU counters together reached 108.51 GB/s. They also include other applications. System traffic stayed above 108 GB/s for up to eight consecutive whole seconds. In the current command the system reached 108.52 GB/s, with 107.31 GB/s attributed to CPU and GPU together. Totals use unrounded values.

Starting early also reads the first two layers of weights more often. Relative to its serial control the full-search prototype increased bandwidth by 18.0% and throughput by 2.8%. It discarded 102 of 445 submitted GPU groups. At an unchanged 2.786 GB per confirmed token, even 120 GB/s would yield about 43.1 tokens/s. This estimate assumes the observed byte cost stays fixed.

The full `split overlap` audit matched SHA-256 digests for 169,850,880 vocabulary scores between the build 6 serial and concurrent schedules. This includes rejected positions in each group that reached CPU verification.

The build 6 `relay adaptive` command improved throughput by 9.4%, from 55.47 to 60.69 tokens/s, relative to its serial control. The `relay speed` command reached 105.45 GB/s at 57.51 tokens/s. All 124,656,640 decision scores (502 positions × 248,320 vocabulary rows) matched by per-position hash for single-position checking, serial groups and both concurrent schedules.

Of 92 groups with a proposed CPU suffix, 49 needed it. Starting immediately caused 43 cancellations. Waiting on uncertain groups avoided 38 starts and left five cancellations. System transfers for the reply fell from 918.71 to 783.23 GB, saving 135.48 GB.

Some concurrent work was eventually discarded in full. In the layer split, 3.09 of 12.34 concurrent seconds (25.1%) involved discarded GPU groups. With four inputs per processor, cancelled CPU groups occupied 2.66 of 6.85 concurrent seconds (38.8%) with immediate starts and 0.32 of 3.41 seconds (9.4%) when deferring uncertain groups. Recorded waits are excluded. The other processor was working at the same time, so eliminating those groups might save less wall time.

## Verify up to eight inputs together with the standard GPU target

`--target gpu --profile eight` in build 7 uses the CPU to predict tokens. After every four predictions, it continues only if the product of the four probabilities reaches 0.80. The GPU verifies up to eight inputs together through all 40 layers and the output projection. Meanwhile, the CPU can propose up to eight more. A mismatch in the current group prevents submission of the following group.

All rows produced the same 636 IDs. The prototypes widened only the first group of each chain. The early-start version ran four layers on the first four inputs before joining the next inputs for the remaining 36 layers. Both prototypes matched on the first 127 decisions and on hashes of 39,234,560 grouped scores, including discarded candidates.

| Work split | Tokens/s | GB/s | Rated | CPU | GPU | CPU + GPU | Other | GB/token | System ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prototype, first four start early | 56.88 | 81.05 | 67.54% | 11.83 | 68.07 | 79.90 | 1.15 | 1.425 | 0/11 |
| Prototype, up to eight in the first group | 58.44 | 81.72 | 68.10% | 12.09 | 68.47 | 80.55 | 1.17 | 1.398 | 0/10 |
| Four, serial | 52.78 | 83.67 | 69.72% | 10.80 | 71.74 | 82.54 | 1.13 | 1.585 | 0/12 |
| Four, concurrent | 54.05 | 85.61 | 71.34% | 10.97 | 73.50 | 84.46 | 1.15 | 1.584 | 0/11 |
| Up to eight, serial | 58.90 | 79.40 | 66.16% | 11.53 | 66.70 | 78.23 | 1.17 | 1.348 | 0/10 |
| Up to eight, concurrent | 60.76 | 81.88 | 68.23% | 11.92 | 68.82 | 80.75 | 1.13 | 1.348 | 0/10 |

Build 7 applies this to subsequent groups as well. GPU submissions fell from 211 to 160 and throughput rose 12.4% compared with four concurrent inputs. Holding the width at eight, concurrency improved throughput by 3.2% relative to serial execution. CPU proposals overlapped GPU execution for 0.39 of 10.43 decoding seconds.

The union of recorded GPU command intervals for one reply was 8.847 seconds. Even if all time outside those intervals could be hidden, holding GPU duration fixed would give 634 ÷ 8.847 ≈ 71.66 tokens/s. At the same traffic, reaching 108 GB/s requires the entire decode to fit within 7.910 seconds, including a reduction in GPU time.

Outside timing runs, SHA-256 digests of the Float32 scores for each of 635 decisions over 248,320 words (157,683,200 values) matched the one-position reference in all four schedules. Including rejected positions, group hashes also matched between serial and concurrent execution for 222,991,360 scores at up to eight and 207,843,840 at four.

```sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  .build/M4Joint/airin-joint --target gpu --profile eight --max-tokens 1024
python3 -B Experiments/M4Joint/check.py --target gpu --profile eight --profile speed --full --timing --metal-validation --record .runs/eight-check
python3 -B Experiments/M4Joint/score_check.py --baseline .runs/eight-check --record .runs/eight-scores
python3 -B Experiments/M4Joint/score_check.py --recheck .runs/eight-scores
```

## Sustained verification of up to eight inputs per group

Each request used a fresh prefill of the same short prompt and had no access to the preceding reply. We launched 4 processes in succession with 16 requests per process. Only the first had a temperature gate. All 64 replies matched the 636 reference IDs and all proposal and acceptance counts.

| Process | Replies | Confirmed | Decode s | Tokens/s | GB/s | Rated | CPU | GPU | Other | GB/token | Peak thermal state |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 1 | 16 | 10,144 | 169.56 | 59.83 | 81.03 | 67.53% | 12.08 | 67.81 | 1.15 | 1.355 | 0 |
| Run 2 | 16 | 10,144 | 177.63 | 57.11 | 77.46 | 64.55% | 11.55 | 64.74 | 1.18 | 1.356 | 1 |
| Run 3 | 16 | 10,144 | 180.61 | 56.16 | 76.23 | 63.52% | 11.37 | 63.66 | 1.19 | 1.357 | 1 |
| Run 4 | 16 | 10,144 | 182.10 | 55.71 | 75.75 | 63.12% | 11.39 | 63.17 | 1.19 | 1.360 | 1 |
| All | 64 | 40,576 | 709.90 | 57.16 | 77.56 | 64.63% | 11.59 | 64.79 | 1.18 | 1.357 | 1 |

The aggregate divides summed tokens or bytes by summed durations. During decode we measured 74.46 GB/s of reads, 3.11 GB/s of writes, and 76.38 GB/s on CPU and GPU together. Of 684 non-overlapping one-second intervals within replies, 0 reached 108 GB/s. Each reply was cross-checked against a separate counter trace requested at 50 ms intervals. The largest absolute bandwidth discrepancy was 0.188 GB/s.

The first decode began 735.68 seconds before the last one ended. Including 25.78 seconds of gaps, such as restarts and prefills, throughput was 55.15 tokens/s. Individual replies ranged from 54.78 to 61.03 tokens/s. Peak Metal allocation was 19.39 GiB. System swap usage grew by at most 0.00 MiB above its initial level.

Keep the executable used to create `eight-check`. Pass a new directory to `--record`. The `--recheck` command validates saved data offline.

```sh
python3 -B Experiments/M4Joint/sustain.py --baseline .runs/eight-check --profile eight --blocks 4 --record .runs/eight-long
python3 -B Experiments/M4Joint/sustain.py --recheck .runs/eight-long
```

## Combining pairs on the CPU when the GPU gets ahead

The GPU can get up to two groups ahead while the CPU runs the last 16 layers. Early submission requires a product of at least 0.8 for the current predictions. Otherwise the decoder still consults the partial vocabulary result. The CPU can combine two adjacent groups into one weight read across up to four inputs, waiting briefly if a GPU group appears close to completion. It never combines a separate candidate branch with the main path.

One executable ran CPU grouping, the original pairs, then grouping on both processors in that order. Each series began after a temperature check and ran six replies with no cooling pauses, confirming 3,654 tokens. In the last schedule the GPU can also combine groups after the first two inputs when the product for the next pair of predictions reaches 0.8.

| Schedule | Tokens/s | GB/s | Rated | CPU | GPU | GB/token | Seconds ≥108 | Outside GPU s | Overlap | Output wait s | CPU joins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pairs only | 36.32 | 101.67 | 84.72% | 49.89 | 50.56 | 2.799 | 16/97 | 17.36 | 72.4% | 0.210 | 0 |
| Join on the CPU | 37.36 | 104.02 | 86.68% | 47.39 | 55.42 | 2.784 | 29/96 | 11.30 | 73.2% | 3.059 | 347 |
| Join on both processors | 39.08 | 98.67 | 82.23% | 47.04 | 50.44 | 2.525 | 9/91 | 17.06 | 68.0% | 2.252 | 41 |

CPU and GPU rates are system-wide GB/s. Outside GPU time subtracts the union of this decoder’s GPU intervals from total decode time. This can include other OS or app activity. Overlap includes drafting and shared vocabulary work, excluding recorded waits.

With CPU grouping, time outside GPU intervals in the sixth reply changed from 4.04 to 2.94 seconds. Of 3.059 seconds spent waiting for vocabulary results, 2.895 overlapped GPU work on subsequent inputs.

We next checked the last submitted group before assigning vocabulary rows to the GPU. One new binary ran six replies per setting. The two CPU grouping runs started with the modified scheduling rule. The two runs with both processors grouping started with the original rule.

| Schedule | Tokens/s | GB/s | Rated | CPU | GPU | GB/token | Seconds ≥108 | Outside GPU s | Overlap | Output wait s | CPU joins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU joins, next group | 35.98 | 100.04 | 83.37% | 45.04 | 53.80 | 2.781 | 15/99 | 15.90 | 69.7% | 3.252 | 432 |
| CPU joins, last group | 36.31 | 101.99 | 84.99% | 47.33 | 53.46 | 2.809 | 22/97 | 14.45 | 73.4% | 0.136 | 283 |
| Both join, next group | 38.34 | 97.30 | 81.09% | 46.41 | 49.67 | 2.538 | 6/93 | 18.69 | 66.8% | 2.412 | 42 |
| Both join, last group | 39.17 | 99.10 | 82.59% | 47.59 | 50.30 | 2.530 | 8/90 | 16.60 | 70.5% | 0.113 | 31 |

GPU vocabulary sharing ran 699 and 466 times when joining on CPU, and 726 and 547 times when joining on both processors. The output wait coincided with GPU work on later candidates for 2.977 and 0.000 seconds when combining on CPU and 2.225 and 0.000 seconds when combining on both. Total decode time for six replies went from 101.56 to 100.64 seconds and from 95.30 to 93.29 seconds respectively.

All 611 IDs, the text and proposal and acceptance counts matched for each reply. In separate audits, hashes of the 610 decisions across 248,320 words (151,475,200 scores) matched the serial control. The number of merged pairs depends on timing. With one series per setting we cannot separate ambient conditions or other workloads.

The data archive includes the source for both prototypes. They do not change the Airin app or the CLI in `Experiments/M4Joint`. To try the second prototype from the extracted directory, supply the same weights or append `--model` with the path to an existing model.

```sh
bash .runs/m4-checklast/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  .runs/m4-checklast/build/airin-joint --target split --profile overlap --folding joint --max-tokens 1024
```

With `--folding tail` or `ready`, only the CPU joins pairs. With `both` or `joint`, the GPU can join them as well. The `ready` and `joint` modes check the last submitted group and keep the entire vocabulary on the CPU if the GPU is still busy.

## Shifting four layers to the GPU during sustained generation

With 24 layers on the GPU, 16 on the CPU and CPU grouping (`ready`), time outside the decoder’s GPU intervals rose from 1.16 seconds in reply one to 3.64 in reply six. CPU verification including the output projection covered 3.16 seconds of the latter. With 50 ms sampling requested, we grouped whole intervals by the fraction with simultaneous work after excluding waits. Intervals with at least 90% overlap in reply six averaged 109.24 GB/s. Their duration fell from 5.69 to 2.47 seconds.

We moved one block of four layers to the GPU. A single binary used 28 GPU layers and 12 CPU layers. It ran CPU grouping, the serial control, then grouping on both processors, six replies apiece. Each series began after a temperature check and ran without cooling between replies. The serial control verifies pairs. The pipeline lets the CPU combine pairs and share output rows with the GPU when free.

| Layers and schedule | Output IDs | Tokens/s | GB/s | Rated | CPU | GPU | GB/token | Overlap | First → sixth GB/s | Seconds outside GPU work | Seconds ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 + 16, CPU joins | 611 | 36.31 | 101.99 | 84.99% | 47.33 | 53.46 | 2.809 | 73.4% | 109.34 → 95.79 | 14.45 | 22/97 |
| 28 + 12, serial | 584 | 35.71 | 86.86 | 72.38% | 43.23 | 42.45 | 2.432 | 0.0% | 92.53 → 83.74 | 52.02 | 0/94 |
| 28 + 12, CPU joins | 584 | 34.60 | 101.02 | 84.18% | 40.65 | 59.14 | 2.919 | 68.7% | 107.36 → 93.24 | 10.84 | 14/98 |
| 28 + 12, both join | 584 | 37.85 | 99.70 | 83.08% | 41.21 | 57.28 | 2.634 | 67.6% | 106.08 → 93.13 | 10.84 | 1/89 |

With 28 + 12 and CPU grouping, 713 of 2,729 GPU groups were entirely discarded, taking 22.87 seconds. With both processors grouping, the corresponding figures were 642 of 2,266 groups and 22.56 seconds. These sums cover GPU front-layer intervals including time concurrent with CPU work.

The 28 + 12 single-position reference gave 584 IDs per reply. All runs with that split matched. In separate audits, the serial and concurrent runs also matched all 144,770,560 scores across 583 decisions using per-position SHA-256. Throughput relative to the serial control changed by -3.1% with CPU grouping and +6.0% with both processors grouping. Moving the layers changes where CPU rounding applies. The reply diverges at token 151. Comparing against 24 + 16 cannot isolate the effect of changing the assignment.

Build the separate prototype from the source in the archive. Use the same checkpoint and replace `--folding ready` with `--folding joint` for grouping on both processors.

```sh
bash .runs/m4-shift28/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  .runs/m4-shift28/build/airin-joint --target split --profile overlap --folding ready --max-tokens 1024
```

## Assigning frequently selected experts to the GPU

[This Qiita article](https://qiita.com/aktsmm/items/3e3ae684c67fb701a778) led to [Strata’s design](https://github.com/Niko1221/Strata/blob/v0.2.32/docs/HOW_IT_WORKS.md). The document describes a cache of frequently used experts on a discrete GPU, with CPU work on misses. We adapted this assignment idea to the M4, keeping one copy of the weights in shared memory. We have not established that Strata uses the same policy on a Mac.

The GPU runs the first eight layers. Each of the last 32 layers computes all eight experts selected at each position. The GPU takes the six most frequent in that layer’s previous 32 decode positions. The CPU takes the other two. Router rank breaks ties. History excludes prefill and rolls back to the accepted prefix after a miss. The CPU quantizes inputs to int8, so changing assignments can affect the output.

| Assignment | Output IDs | tok/s | GB/s | Rated | CPU | GPU | Other | GB/token | Overlap s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequency, serial | 609 | 23.95 | 36.59 | 30.49% | 9.81 | 25.59 | 1.19 | 1.528 | 0.00 |
| Frequency, concurrent | 609 | 52.48 | 76.31 | 63.60% | 19.28 | 55.76 | 1.27 | 1.454 | 1.94 |
| Router rank, concurrent | 554 | 50.81 | 76.03 | 63.36% | 18.65 | 56.13 | 1.25 | 1.496 | 1.81 |

We recomputed assignments at all 5,248 boundaries and 27,072 layer and position combinations, including rejections. Reassigning the very same routes by rank gives 18,563 instances of one expert used on both devices within a layer and group. Frequency assignment gives 9,918. Counting work in tiles of up to four positions gives 146,043 and 138,077 respectively. These are logical counts. Traffic in the table was measured independently. The rank and frequency runs produced different answers, so their raw rates cannot establish a speedup.

During 11.57 seconds of decode, 1.63 of the 1.92 CPU expert seconds overlapped the GPU on the same layer. Gaps between GPU passes within groups totalled 0.85 seconds. For frequency routing, per-position hashes covering 150,978,560 decision scores matched across single-step, serial and concurrent execution. Group hashes across 210,078,720 scores including rejected inputs also matched between serial and concurrent runs.

Use the separate prototype from the archive. Set `LAB_HISTORY=0` for rank order.

```sh
bash .runs/m4-frequency/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  LAB_HISTORY=32 .runs/m4-frequency/build/airin-joint --target gpu --profile eight --max-tokens 1024 --model .models/Qwen4-35B-A3B-oQ4e-mtp
```

## Letting the coordinator take unstarted CPU partitions

The CPU team uses eight threads. The coordinator finishes its own partition and can claim a partition that has not started. A generation number and an atomic compare-and-exchange give each partition a single owner. The coordinator still waits for running workers. Late workers cannot access inputs from retired generations.

The following prototype times the CPU joins. Each series starts after a temperature check and runs fresh requests sequentially without cooling pauses. We ran the layer split with reassignment first and the four-position schedule with reassignment second. There is one series per condition, so thermal history and OS scheduling can affect the differences.

| Placement | Reassign | Runs | tok/s | GB/s | Rated | CPU | GPU | GB/token | Join s | Take s | Seconds ≥108 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 and 16 layers | Off | 6 | 36.08 | 101.50 | 84.58% | 50.00 | 50.27 | 2.813 | 7.560 | 0.000 | 12/97 |
| 24 and 16 layers | On | 6 | 37.27 | 104.44 | 87.04% | 51.41 | 51.82 | 2.803 | 4.915 | 0.324 | 27/95 |
| Four each | Off | 8 | 53.03 | 95.81 | 79.85% | 45.82 | 48.81 | 1.807 | 5.399 | 0.000 | 1/73 |
| Four each | On | 8 | 53.07 | 95.80 | 79.83% | 45.73 | 48.86 | 1.805 | 4.500 | 0.269 | 1/71 |

Join measures total time checking and waiting for CPU workers. Take includes searching and executing in stages where the coordinator claimed a partition. In 1,166,131 layer-split parallel stages, the coordinator claimed 93,731 partitions, including 19,520 with no assigned row. A claim does not guarantee that useful work remained.

The first reply had 12.29 s of CPU/GPU overlap in 15.39 s of decode. Reads of 107.35 GB/s and writes of 2.77 GB/s yielded 110.12 GB/s (91.77%). The CPU and GPU accounted for 108.91 GB/s. Of 15 full seconds, 13 system-wide and 11 on CPU plus GPU reached 108 GB/s. By the sixth reply the mean was 100.53 GB/s. Intervals with at least 90% overlap still averaged 110.68 GB/s in aggregate. The full series did not sustain 108 GB/s.

With or without reassignment we matched 611 IDs and 169,850,880 scores for the layer split, and 503 IDs and 124,656,640 decision scores for four positions each. Layer-split throughput rose 3.3% over six replies. The four-position schedule showed little change in overall speed despite the lower join time.

In the archived, instrumented build, use `LAB_CLAIM=0` for the control.

```sh
bash .runs/m4-lateworkers/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  LAB_CLAIM=1 .runs/m4-lateworkers/build/airin-joint --target split --profile overlap --repeat 6 --max-tokens 1024 --model .models/Qwen4-35B-A3B-oQ4e-mtp
```

## Overlapping GPU attention with CPU experts across all 40 layers

The GPU owns attention and recurrent state. It can move to a second group while the CPU runs the experts of the first group. GPU work waits on the CPU for each group’s next layer. The experts use 8-bit input rounding. The GPU then projects all positions together. Metal timestamps bracket the individual encoders and exclude explicit waits for the CPU.

| Group placement | tok/s | GB/s | Rated | CPU | GPU | Other | GB/token | CPU stages | Overlap s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Halves, serial | 20.78 | 48.64 | 40.54% | 23.68 | 23.75 | 1.21 | 2.341 | 14,400 | 0.000 |
| Halves, concurrent | 42.56 | 96.48 | 80.40% | 46.63 | 48.57 | 1.28 | 2.267 | 14,400 | 8.393 |
| Split only above four | 39.92 | 70.19 | 58.49% | 37.99 | 30.97 | 1.23 | 1.758 | 9,040 | 2.646 |
| Up to eight together, serial | 32.34 | 51.29 | 42.74% | 29.07 | 21.00 | 1.22 | 1.586 | 7,200 | 0.000 |

With the same division, concurrent execution reached 2.05× the serial throughput. The GPU overlapped 8.39 s of the 9.47 s of CPU expert work. Running the same layer twice on two halves came with higher traffic, 2.267 GB/token versus 1.586 for one group. All schedules evaluated 893 inputs and matched 621 IDs. Separate audits matched hashes for 153,958,400 scores against the one-position control and 221,749,760 including rejected positions across grouped schedules.

In the archived prototype use `LAB_PIPE=1` for halves, adding `--serial` for the serial control. Use `LAB_PIPE=2` to keep up to four together or `LAB_PIPE=0` with `--serial` for up to eight.

```sh
bash .runs/m4-expertcpu/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  LAB_PIPE=1 .runs/m4-expertcpu/build/airin-joint --target gpu --profile eight --max-tokens 1024 --model .models/Qwen4-35B-A3B-oQ4e-mtp
```

## Combining consecutive pairs while reclaiming unstarted CPU partitions

The GPU handles 24 layers and the CPU 16. In every row the GPU starts two layers early on the known first input and the CPU can claim unstarted partitions. With `off`, both stages process pairs. With `ready`, the CPU batches up to four inputs when the second pair is ready or expected soon. With `joint`, the GPU can also combine adjacent pairs for confident predictions. Draft probabilities never determine a final decision.

All settings matched the prompt, text, 611 IDs, and proposed and accepted counts. In separate checks, per-position hashes for 610 × 248,320 = 151,475,200 decision scores matched serial execution. We checked temperatures before each series of six replies and used no cooling pauses within each series. CPU and GPU figures are in GB/s.

| Batching | First GB/s | Sixth GB/s | All GB/s | Rated | Tokens/s | CPU | GPU | GB/token | Overlap | CPU merges | Outside GPU s | Seconds ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 107.84 | 98.09 | 102.67 | 85.56% | 36.82 | 50.25 | 51.21 | 2.789 | 73.0% | 0 | 16.14 | 14/96 |
| `ready` | 108.56 | 96.42 | 102.07 | 85.06% | 36.39 | 47.19 | 53.67 | 2.805 | 73.4% | 310 | 14.33 | 22/97 |
| `joint` | 104.60 | 94.79 | 99.79 | 83.16% | 39.14 | 48.23 | 50.35 | 2.550 | 70.9% | 38 | 16.32 | 6/91 |

For the same 3,654 confirmed tokens, total traffic was 10.19 TB with pairs, 10.25 TB when merging on CPU, and 9.32 TB when merging at both stages. GPU time on entirely discarded groups was 18.87, 20.63 and 19.93 seconds respectively.

The CPU merges column counts joins of two separate GPU groups. With `joint`, some groups were already combined by the GPU and the CPU processed three or four inputs together 512 times. GPU front passes fell from 2,670 to 2,303. Compared with pairs, traffic fell by 8.6% and throughput rose by 6.3%. Time spent in entirely discarded GPU groups did not decrease. Each setting has one series.

Run using the prototype in the archive.

```sh
bash .runs/m4-pairclaims/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  .runs/m4-pairclaims/build/airin-joint --target split --profile overlap --work-stealing --max-tokens 1024 --folding joint --repeat 6 --model .models/Qwen4-35B-A3B-oQ4e-mtp
```

## Lending idle GPU time to routed experts in CPU layers

During the sixth build 8 layer-split reply the CPU was in target evaluation for 3.65 s without a corresponding GPU operation. We offered the GPU up to three times the batch size in experts, chosen from those used just once in a group. Repeated selections stayed on the CPU to share a single weight read. We retained all eight routed experts.

In the layer split, the GPU can help when it finishes the next group's first 24 layers. With CPU execution of all 40 layers, every layer is eligible. The controls include both shared vocabulary work and CPU work stealing. The first prototype submitted commands per layer. The second queued the remaining layers together and used Metal shared events for each exchange.

Each row covers one complete reply after a temperature check. All layer splits matched 611 IDs and all CPU-led runs matched 591 IDs. The last three columns show extra GPU expert work, the part overlapping CPU work and the CPU's wait for completion in seconds. The queued calls include synchronization with no eligible expert. The layer-split workload depends on when the GPU becomes free.

| Assignment | Submission | GPU help | Tokens/s | GB/s | Rated | CPU | GPU | GB/token | Calls | Expert evaluations | GPU s | Overlap s | Wait s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split | Per layer | No | 38.75 | 108.68 | 90.57% | 53.64 | 53.83 | 2.805 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Split | Per layer | Yes | 38.05 | 106.91 | 89.09% | 52.12 | 53.57 | 2.810 | 1,021 | 5,696 | 0.163 | 0.021 | 0.441 |
| Split | Queued | No | 38.91 | 108.89 | 90.75% | 53.58 | 54.07 | 2.799 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Split | Queued | Yes | 38.51 | 107.84 | 89.87% | 52.49 | 54.13 | 2.801 | 1,006 | 5,600 | 0.162 | 0.031 | 0.370 |
| CPU-led | Per layer | No | 47.64 | 76.66 | 63.89% | 72.49 | 3.02 | 1.609 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| CPU-led | Per layer | Yes | 27.67 | 47.57 | 39.64% | 37.29 | 9.05 | 1.719 | 7,919 | 82,434 | 8.153 | 0.578 | 8.962 |
| CPU-led | Queued | No | 48.40 | 77.74 | 64.78% | 73.53 | 3.06 | 1.606 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| CPU-led | Queued | Yes | 29.49 | 50.19 | 41.83% | 39.36 | 9.62 | 1.702 | 7,920 | 82,434 | 7.726 | 0.758 | 7.796 |

Both prototypes were slower with delegation than their respective controls. In the queued layer split, only 0.031 of 0.162 GPU seconds spent evaluating extra experts overlapped host work. This remains experimental. In the system-wide GPUPH residency counters, P1 accounted for 77.3% with extra GPU help per layer and 70.9% with queued commands on the CPU-led path. In the queued layer split with help, P15 accounted for 98.2%. These counters alone do not establish the cause of the slowdown.

In separate checks, the GPU used the CPU's signed 8-bit inputs and tables, reproducing the integer dot products and the CPU's order of scaling, bias and addition. The CPU also computed the delegated rows to compare intermediate activations, integer inputs to the next matrix, scales, sums and outputs byte for byte. We checked 9,000 and 9,296 expert evaluations in the two layer splits and 82,434 in each CPU-led run. Hashes covering 169,850,880 scores in the layer split and 195,179,520 in CPU-led mode matched the controls. Timed runs omitted the duplicate computations.

The archive contains per-layer submission in `m4-expertshare` and the queued variant in `m4-expertqueue`. Use `LAB_TAIL=0` for controls and `--target cpu --profile speed` for CPU-led runs.

```sh
bash .runs/m4-expertqueue/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  LAB_TAIL=3 .runs/m4-expertqueue/build/airin-joint --target split --profile overlap --work-stealing --max-tokens 1024 --model .models/Qwen4-35B-A3B-oQ4e-mtp
```

## Letting the GPU start a third group while the CPU verifies the second

The CPU makes a provisional forecast of positions 9 through 12. If the GPU finishes the first four while the CPU is still checking the next four, the GPU runs six layers on that forecast. Recurrent matrices are private. Reuse requires the handoff after eight and an input match against the next freshly drafted group. This leaves ordinary placement and verification unchanged.

| CPU follower | Preview | tok/s | GB/s | Rated | CPU | GPU | Other | GB/token | Prep s | Preview s | Reused s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate | Off | 57.70 | 105.51 | 87.92% | 51.21 | 53.13 | 1.16 | 1.829 | 0.000 | 0.000 | 0.000 |
| Immediate | On | 55.70 | 104.60 | 87.17% | 51.41 | 51.99 | 1.20 | 1.878 | 0.250 | 0.223 | 0.101 |
| Deferred if uncertain | Off | 59.98 | 94.60 | 78.84% | 38.44 | 54.98 | 1.18 | 1.577 | 0.000 | 0.000 | 0.000 |
| Deferred if uncertain | On | 59.12 | 95.36 | 79.47% | 39.35 | 54.84 | 1.17 | 1.613 | 0.251 | 0.224 | 0.102 |

With immediate CPU work, 29 forecasts were attempted and 20 started on the GPU. The first token matched 13 times and 9 groups were reused. Of 0.223 preview seconds, 0.223 overlapped CPU work. Preparation lasted longer than the work reused, and throughput fell in both settings. Preparation itself can overlap the GPU, so the difference is not an elapsed-time saving.

All settings returned the same 503 IDs with identical proposal lengths, acceptance and scheduling probabilities. Separate audits matched per-position hashes covering 124,656,640 scores against the single-input control.

In the archive, set `LAB_PREVIEW=0` to disable previews. Use `--profile adaptive` for conditional deferral.

```sh
bash .runs/m4-thirdpass/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  LAB_PREVIEW=1 .runs/m4-thirdpass/build/airin-joint --target relay --profile speed --max-tokens 1024 --model .models/Qwen4-35B-A3B-oQ4e-mtp
```

## Reusing committed text and verifying alternative paths

Following the idea of [Strata’s prompt lookup](https://github.com/Niko1221/Strata/blob/v0.2.32/docs/HOW_IT_WORKS.md), this trial uses Airin’s existing history search to draft up to five more tokens after a suffix of at least ten matches. A running estimate of accepted length is compared with the cost of reopening the weights. We used a heuristic fixed cost equivalent to five positions per pass. The scheduler sees only available context.

When CPU predictions are uncertain the draft may include a second choice and its continuation. The GPU computes their common prefix once and shares weight reads across both paths. Convolutions, positions, attention and recurrent updates follow each path’s own history. The full-vocabulary winner selects the next word and only committed state survives.

The initial version missed a stop at the fourth prediction. The corrected version also handles this boundary. It updates its copy estimate on a skipped suggestion when the confirmed prefix determines the outcome.

| Variant | tok/s | GB/s | Rated | CPU | GPU | GB/token | GPU passes | Positions | Forks | Alternatives taken |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial, baseline | 59.93 | 81.51 | 67.92% | 12.37 | 67.96 | 1.360 | 160 | 898 | 0 | 0 |
| Initial, lookup | 59.70 | 81.53 | 67.94% | 12.23 | 68.15 | 1.366 | 161 | 904 | 0 | 0 |
| Initial, both | 59.91 | 81.34 | 67.78% | 12.14 | 68.06 | 1.358 | 160 | 902 | 1 | 1 |
| Corrected, baseline | 60.44 | 81.85 | 68.21% | 12.19 | 68.49 | 1.354 | 160 | 898 | 0 | 0 |
| Corrected, both | 59.36 | 80.66 | 67.22% | 13.27 | 66.21 | 1.359 | 158 | 883 | 19 | 3 |

Of 5 opportunities the corrected policy used 1, missing at the first token. Among 19 forks, 6 followed the first choice, 3 took the alternative and 10 reached neither path. GPU work fell by 0.064 seconds, while CPU drafting rose by 0.152 seconds. This short request did not get faster. The effect on long edits is unknown.

All rows matched the same 636 IDs. Separate audits matched per-position hashes for 157,683,200 decision scores against single-step verification. The corrected serial and concurrent runs also matched group hashes covering 219,266,560 scores including rejected candidates.

Use `LAB_PATHS=0` for the baseline, `1` for lookup and `2` for lookup with branching in the corrected prototype.

```sh
bash .runs/m4-branchpanels/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  LAB_PATHS=2 .runs/m4-branchpanels/build/airin-joint --target gpu --profile eight --max-tokens 1024 --model .models/Qwen4-35B-A3B-oQ4e-mtp
```

## Splitting output rows while retaining GPU rounding

Each group splits the vocabulary once. The GPU takes the first rows and the CPU the rest. NEON reads the same packed six-bit weights and reproduces the GPU’s 32-lane accumulation order before BF16 rounding. The balancing policy uses previous times at each width to resize the next CPU share. A group already encoded keeps its original split.

| Vocabulary | tok/s | GB/s | Rated | CPU | GPU | Other | GB/token | Overlap s | CPU scores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU rows, CPU proposals | 60.46 | 81.70 | 68.08% | 12.02 | 68.48 | 1.20 | 1.351 | 0.386 | 0 |
| Fixed, serial | 56.95 | 77.48 | 64.57% | 12.09 | 64.23 | 1.16 | 1.361 | 0.000 | 10,395,648 |
| Fixed, concurrent | 59.94 | 81.13 | 67.61% | 12.37 | 67.58 | 1.19 | 1.353 | 0.651 | 10,395,648 |
| Balanced, concurrent | 59.03 | 80.65 | 67.21% | 13.35 | 66.14 | 1.17 | 1.366 | 0.992 | 27,722,624 |

All runs used one executable, the same 636 IDs and identical proposals. Both fixed schedules and balancing matched per-position hashes for 157,683,200 scores from the one-at-a-time reference. Group hashes covering 222,991,360 scores including rejected inputs matched the GPU output path. The balancing policy can assign different rows on each run, so timing and hash checks have separate partition records.

Of 0.686 CPU seconds on the output layer, 0.589 overlapped the corresponding GPU projection. The CPU finished a cumulative 0.097 seconds after the GPU, and merging cost 0.022 seconds. GPU output work took 0.759 seconds, compared with 8.090 seconds for the preceding stages. More work overlapped, but neither split outpaced the unsplit output in these runs.

In the archive prototype, `LAB_OUTPUT=0` selects all GPU rows, `1` a fixed split and `2` balancing.

```sh
bash .runs/m4-jointoutput/build.sh
printf '%s\n' 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  LAB_OUTPUT=2 .runs/m4-jointoutput/build/airin-joint --target gpu --profile eight --max-tokens 1024 --model .models/Qwen4-35B-A3B-oQ4e-mtp
```

<details>
<summary>Additional prototypes and earlier measurements</summary>

## Other ways to overlap work on the same reply

Each of the following prototypes is a separate experiment. Each pair matched every output ID between serial and concurrent execution. Vocabulary scores for the first 127 decisions also matched single-position evaluation. Some CPU activations use different rounding. We compute speedups only between runs with identical outputs.

| Work split | Tokens/s | GB/s | Rated | CPU | GPU | CPU + GPU | Other | GB/token | System ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two and six experts per layer, serial | 23.70 | 37.82 | 31.51% | 10.28 | 26.31 | 36.59 | 1.23 | 1.595 | 0/23 |
| Concurrent | 50.81 | 76.33 | 63.61% | 18.88 | 56.19 | 75.06 | 1.26 | 1.502 | 0/10 |
| GPU leads with eight, CPU follows with four, serial | 55.76 | 80.31 | 66.92% | 16.02 | 63.13 | 79.15 | 1.16 | 1.440 | 0/10 |
| Concurrent | 58.03 | 85.59 | 71.33% | 18.44 | 65.99 | 84.43 | 1.16 | 1.475 | 0/9 |
| CPU predicts the boundary, serial | 57.08 | 78.84 | 65.70% | 12.44 | 65.25 | 77.69 | 1.15 | 1.381 | 0/11 |
| Concurrent | 57.57 | 79.96 | 66.63% | 12.90 | 65.88 | 78.78 | 1.18 | 1.389 | 0/11 |
| Full search before the CPU suffix, serial | 48.33 | 84.66 | 70.55% | 35.10 | 48.42 | 83.51 | 1.15 | 1.752 | 0/14 |
| Concurrent | 50.90 | 102.82 | 85.69% | 49.42 | 52.22 | 101.64 | 1.18 | 2.020 | 1/13 |

- **Divide experts within a layer.** After the first eight layers, the CPU evaluated the two lowest routing weights among the eight selected experts per position. The GPU handled six. Both schedules returned 554 IDs. The gaps around 4,896 handoffs totaled 0.603 seconds. These gaps include GPU waits for CPU work.
- **Hand off state every eight layers.** The CPU could verify up to four positions following up to eight on the GPU. Out of 147 groups the CPU started 17 suffixes, contributing 40 decisions. Both schedules returned 571 IDs.
- **Start the next draft during full scoring.** While the GPU scored the entire vocabulary, the CPU applied a shortlist to the last layer’s output. It correctly anticipated the next group’s start and token 119 times out of 130. On a mismatch the trial rolled the draft cache back. Of 1.304 seconds of preparation, 0.766 overlapped the GPU projection. All 636 IDs and all 157,683,200 decision scores matched the standard GPU calculation. Throughput fell from 60.76 to 57.57 tokens/s.
- **Search all words for the first CPU input.** While GPU verified the first four inputs, CPU used a full vocabulary search 142 times to propose the first input in its suffix. Both schedules returned 712 IDs. Traffic reached 102.82 GB/s system-wide at a cost of 2.020 GB per confirmed token.

## Prototype with four positions on GPU followed by four on CPU

Each run generated one complete reply to the same 45-token input. The first five runs produced identical sequences of 503 IDs. The last three matched one another on all 591 output IDs. Each condition ran once. GB/s covers system reads and writes. CPU, GPU and other traffic are components. The last column counts full one-second intervals reaching 108 GB/s across the system.

| Work split | Tokens/s | GB/s | Rated | CPU | GPU | CPU + GPU | Other | GB/token | System ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `relay` individual | 24.99 | 85.71 | 71.43% | 30.77 | 53.72 | 84.49 | 1.23 | 3.431 | 0/20 |
| `relay speed` serial | 55.31 | 84.46 | 70.38% | 33.80 | 49.48 | 83.29 | 1.17 | 1.527 | 0/9 |
| `relay speed` concurrent | 57.06 | 104.85 | 87.38% | 51.11 | 52.56 | 103.66 | 1.19 | 1.838 | 1/8 |
| `relay adaptive` serial | 55.00 | 84.12 | 70.10% | 33.78 | 49.18 | 82.97 | 1.15 | 1.530 | 0/9 |
| `relay adaptive` concurrent | 59.83 | 94.03 | 78.36% | 38.12 | 54.72 | 92.84 | 1.19 | 1.572 | 0/8 |
| `cpu` one at a time on CPU | 27.82 | 91.84 | 76.53% | 90.32 | 0.37 | 90.69 | 1.15 | 3.301 | 0/21 |
| `cpu speed` up to four on CPU | 53.20 | 86.56 | 72.13% | 85.02 | 0.39 | 85.41 | 1.14 | 1.627 | 0/11 |
| `cpu speed` GPU helps with vocabulary | 47.42 | 76.75 | 63.96% | 72.60 | 3.02 | 75.62 | 1.12 | 1.618 | 0/12 |

- Of 109 groups in `relay`, 92 included CPU candidates. The CPU contributed in 49 groups. The other 43 were interrupted in `speed`. In `adaptive`, 38 were skipped and five were interrupted. The serial controls knew about all 43 rejections before CPU verification.
- Deferring uncertain groups improved bandwidth by 11.8% and throughput by 8.8% over its serial control. Immediate overlap improved them by 24.1% and 3.2% respectively. Each comparison uses its own serial run.
- The serial `cpu` path submitted no Metal commands during decode. Display and other activity can still contribute GPU traffic. Sharing only the vocabulary rows slowed this run.

The full `relay` audit covered every decision after prefill, including the end marker. SHA-256 digests of the 124,656,640 scores across 502 positions matched between single-position verification, serial verification and both concurrent schedules.

To repeat the checks, choose fresh directories. The full score run is separate from the timed runs.

```sh
python3 -B Experiments/M4Joint/check.py --target relay --full --timing --metal-validation --record .runs/relay-check
python3 -B Experiments/M4Joint/score_check.py --baseline .runs/relay-check --record .runs/relay-scores
python3 -B Experiments/M4Joint/score_check.py --recheck .runs/relay-scores
python3 -B Experiments/M4Joint/series.py --baseline .runs/relay-check --profile adaptive --count 4 --record .runs/relay-series
```

## Throughput and bandwidth across four successive replies

Each series ran the same request four times with the same binary. Only the first run waited for the starting temperature. Each process handled one request. All token IDs, proposal counts and accepted counts matched the verified run of that configuration.

Bandwidth uses total bytes and the sum of counter measurement times. Throughput uses total confirmed tokens and the sum of decode times. Gaps include process teardown, launching the next request and prefill.

| Target and profile | Confirmed | Decode s | Gaps s | Tokens/s | GB/s | Rated | CPU | GPU | CPU + GPU | Other | GB/token | Seconds ≥108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `relay speed --serial` | 2004 | 37.46 | 4.27 | 53.50 | 81.65 | 68.04% | 32.65 | 47.84 | 80.49 | 1.16 | 1.526 | 0/36 |
| `relay speed` | 2004 | 35.77 | 4.54 | 56.03 | 102.39 | 85.32% | 49.60 | 51.59 | 101.19 | 1.19 | 1.827 | 2/33 |
| `relay adaptive` | 2004 | 34.12 | 4.44 | 58.74 | 92.73 | 77.27% | 37.77 | 53.77 | 91.54 | 1.19 | 1.579 | 0/32 |
| `cpu speed --serial` | 2356 | 48.36 | 3.98 | 48.72 | 80.14 | 66.78% | 78.57 | 0.39 | 78.96 | 1.18 | 1.645 | 0/46 |
| `split boundary` | 2436 | 64.38 | 4.22 | 37.84 | 104.61 | 87.17% | 51.87 | 51.51 | 103.38 | 1.23 | 2.765 | 18/63 |
| `positions-2 speed` | 2180 | 53.12 | 4.42 | 41.04 | 102.47 | 85.39% | 53.81 | 47.41 | 101.23 | 1.24 | 2.497 | 4/51 |
| `positions-4 speed` | 3456 | 74.30 | 4.43 | 46.52 | 94.82 | 79.01% | 50.37 | 43.25 | 93.62 | 1.20 | 2.038 | 0/73 |
| `split speed` | 2436 | 48.89 | 4.04 | 49.82 | 87.08 | 72.57% | 44.58 | 41.30 | 85.88 | 1.20 | 1.748 | 0/47 |
| `gpu speed` | 2536 | 47.08 | 4.01 | 53.87 | 85.30 | 71.08% | 10.92 | 73.23 | 84.15 | 1.14 | 1.583 | 0/44 |

| Target and profile | GB/s in order | Tokens/s in order |
| --- | --- | --- |
| `relay speed serial` | 84.35 → 83.41 → 80.82 → 78.28 | 55.33 → 54.69 → 52.82 → 51.35 |
| `relay speed` | 105.44 → 102.81 → 101.73 → 99.71 | 57.61 → 55.93 → 55.82 → 54.83 |
| `relay adaptive` | 94.22 → 93.99 → 92.34 → 90.45 | 59.68 → 59.64 → 58.55 → 57.16 |
| `cpu speed serial` | 85.42 → 82.40 → 77.18 → 76.23 | 51.81 → 50.08 → 46.71 → 46.68 |
| `split boundary` | 109.03 → 106.04 → 104.49 → 99.37 | 39.50 → 38.33 → 37.94 → 35.78 |
| `positions-2 speed` | 107.18 → 103.34 → 100.72 → 99.04 | 43.17 → 41.42 → 40.16 → 39.59 |
| `positions-4 speed` | 102.40 → 96.03 → 91.82 → 89.99 | 50.46 → 47.04 → 44.89 → 44.17 |
| `split speed` | 92.76 → 87.29 → 85.45 → 83.40 | 53.09 → 50.13 → 48.79 → 47.62 |
| `gpu speed` | 84.60 → 85.69 → 85.47 → 85.43 | 53.37 → 54.21 → 54.25 → 53.65 |

For the three schedules returning the same 503 IDs, `relay speed` improved throughput by 4.7% and `relay adaptive` by 9.8% over serial across four replies. The four requests transferred 3.058 TB in serial, 3.662 TB with immediate overlap and 3.164 TB with deferral.

Neither layer split reached 108 GB/s across four replies with the same 611 output IDs. The `boundary` profile transferred 6.734 TB in total and `speed` transferred 4.258 TB. From the first to fourth `boundary` run, performance-core traffic went from 34.4 to 28.8 GB/s, efficiency-core traffic from 19.7 to 20.5 GB/s and GPU traffic from 53.7 to 48.8 GB/s. OFF accounted for 6.9% and 16.6% of GPU state counts respectively. The measurements alone do not identify the cause of the slowdown.

## Layer and position scheduling in the same build

On December 17, 2026 the M4 MacBook Air generated one complete reply to the same 45-token input per trial. We checked the initial temperature before each run. Each schedule ran once, concurrent first and serial second. The tables show the serial control first.

Transfer rates are in GB/s. The percentage is system traffic divided by 120 GB/s. The last two columns count disjoint seconds at or above 108 GB/s for the system and for CPU plus GPU. Traffic for about two seconds before launch is recorded separately without subtracting it from generation.

| Target and profile | Order | Tokens/s | Total | Rated | CPU | GPU | CPU + GPU | Other | GB/token | System ≥108 | CPU + GPU ≥108 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split boundary` | Serial | 38.08 | 92.59 | 77.16% | 52.31 | 39.09 | 91.40 | 1.19 | 2.432 | 0/15 | 0/15 |
| `split boundary` | Concurrent | 39.32 | 108.90 | 90.75% | 54.16 | 53.54 | 107.70 | 1.20 | 2.770 | 10/15 | 9/15 |
| `split broad` | Serial | 39.21 | 92.42 | 77.02% | 50.98 | 40.27 | 91.25 | 1.17 | 2.357 | 0/15 | 0/15 |
| `split broad` | Concurrent | 41.26 | 108.76 | 90.63% | 53.47 | 54.08 | 107.54 | 1.21 | 2.636 | 9/14 | 7/14 |
| `split bandwidth` | Serial | 40.81 | 91.01 | 75.84% | 47.85 | 41.96 | 89.81 | 1.20 | 2.230 | 0/14 | 0/14 |
| `split bandwidth` | Concurrent | 44.02 | 106.62 | 88.85% | 51.68 | 53.77 | 105.45 | 1.18 | 2.422 | 5/13 | 2/13 |
| `split adaptive` | Serial | 44.65 | 89.53 | 74.61% | 47.68 | 40.63 | 88.32 | 1.21 | 2.005 | 0/13 | 0/13 |
| `split adaptive` | Concurrent | 47.42 | 104.59 | 87.15% | 50.70 | 52.66 | 103.36 | 1.22 | 2.205 | 1/12 | 0/12 |
| `split speed` | Serial | 51.54 | 85.47 | 71.23% | 45.53 | 38.75 | 84.28 | 1.19 | 1.659 | 0/11 | 0/11 |
| `split speed` | Concurrent | 52.99 | 93.36 | 77.80% | 48.10 | 44.06 | 92.16 | 1.20 | 1.762 | 0/11 | 0/11 |
| `positions-2 speed` | Serial | 36.77 | 90.35 | 75.29% | 48.18 | 40.99 | 89.17 | 1.19 | 2.457 | 0/14 | 0/14 |
| `positions-2 speed` | Concurrent | 43.21 | 107.55 | 89.62% | 56.43 | 49.92 | 106.34 | 1.20 | 2.489 | 5/12 | 4/12 |
| `positions-4 speed` | Serial | 41.94 | 84.16 | 70.13% | 45.41 | 37.59 | 82.99 | 1.17 | 2.007 | 0/20 | 0/20 |
| `positions-4 speed` | Concurrent | 50.78 | 103.27 | 86.06% | 54.83 | 47.26 | 102.09 | 1.19 | 2.034 | 0/17 | 0/17 |
| `gpu speed` | Serial | 53.17 | 84.13 | 70.10% | 10.70 | 72.27 | 82.97 | 1.16 | 1.582 | 0/11 | 0/11 |
| `gpu speed` | Concurrent | 53.26 | 85.23 | 71.02% | 11.50 | 72.54 | 84.04 | 1.19 | 1.600 | 0/11 | 0/11 |

- The five layer-split profiles returned the same 611 IDs. The system averaged 108.90 GB/s in `boundary`, with 106.07 GB/s read and 2.84 GB/s written. CPU plus GPU accounted for 107.70 GB/s, which includes other processes.
- For those same 611 IDs, `speed` transferred 1.762 GB per confirmed token. It discarded 20 of 229 speculative GPU groups. The `boundary` run discarded 102 of 445. Extra traffic from rejected predictions can reduce throughput even close to peak bandwidth.
- Splitting by position matched all 547 and 866 IDs in the two- and four-position references respectively. Concurrent execution with four positions per processor improved throughput by 21.1%. The two processors overlapped on target layers for 67.5% of the decode after subtracting CPU waits. Both 128-ID checks together matched 74,496,000 scores.
- In `gpu`, the CPU proposes tokens and the GPU verifies every layer. All 636 output IDs matched the regular GPU target.

## Adding boundary search and shared vocabulary scoring

All four runs finished the same 45-token request. The complete 611 output IDs matched single-step decoding. CPU, GPU, other and total are mean reads plus writes during decode in GB/s. Rated share uses system traffic divided by 120 GB/s.

| Profile | Schedule | CPU | GPU | Other | Total | Rated | Tokens/s | GB/token | Seconds ≥108 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `boundary` | Serial | 52.89 | 39.69 | 1.18 | 93.76 | 78.13% | 38.67 | 2.425 | 0/15 |
| `boundary` | Concurrent | 53.99 | 53.59 | 1.19 | 108.77 | 90.64% | 39.35 | 2.764 | 12/15 |
| `speed` | Serial | 45.44 | 38.27 | 1.21 | 84.92 | 70.77% | 50.77 | 1.673 | 0/11 |
| `speed` | Concurrent | 48.10 | 44.97 | 1.19 | 94.26 | 78.55% | 54.29 | 1.736 | 0/11 |

Concurrent `boundary` averaged 108.77 GB/s across the system and 107.58 GB/s on the CPU and GPU combined. The system reached 108 GB/s for ten consecutive one-second intervals. The verifier discarded 102 of 445 GPU groups, accepted 5 of 21 alternative branches and shared vocabulary rows in 50 groups. The `speed` profile discarded 20 of 229 GPU groups. Concurrent `speed` produced 6.9% more confirmed tokens per second than its serial control.

Within each profile the proposal and acceptance lengths matched. Hashes over 34,019,840 scores for `boundary` and 38,489,600 for `speed` matched for the first 128 IDs. Each condition ran once. Other applications contribute to the CPU and GPU figures too.

## Full reply with the original layer split

We measured the example request on December 17, 2026. The trailing newline on stdin brings the formatted input to 45 tokens. The model revision is `b2ba2a33a33b9885ec2795ad418bcf54735499d1`. Each measurement used a fresh process. We ran each profile once concurrently and then once serially.

CPU, GPU, other and total columns are in GB/s. The last column counts complete, disjoint one-second intervals reaching 108 GB/s from the start of generation. It uses a separate trace sampled about every 50 ms. The total and percentage cover the entire interval, including any fractional last second.

| Profile | Schedule | CPU | GPU | Other | Total | Rated % | Confirmed/s | GB/token | Seconds ≥108 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference` | — | 42.77 | 42.04 | 1.25 | 86.07 | 71.72% | 25.75 | 3.343 | 0/23 |
| `bandwidth` | Serial | 47.81 | 41.07 | 1.23 | 90.12 | 75.10% | 39.14 | 2.302 | 0/15 |
| `bandwidth` | Concurrent | 51.59 | 51.85 | 1.30 | 104.74 | 87.28% | 41.64 | 2.515 | 5/14 |
| `broad` | Serial | 49.53 | 36.69 | 1.35 | 87.58 | 72.98% | 34.49 | 2.539 | 0/17 |
| `broad` | Concurrent | 53.16 | 52.70 | 1.28 | 107.13 | 89.28% | 39.36 | 2.722 | 6/15 |
| `adaptive` | Serial | 47.71 | 40.19 | 1.24 | 89.14 | 74.29% | 43.31 | 2.058 | 0/14 |
| `adaptive` | Concurrent | 50.77 | 51.39 | 1.28 | 103.44 | 86.20% | 45.44 | 2.276 | 1/13 |
| `speed` | Serial | 45.69 | 38.33 | 1.24 | 85.26 | 71.05% | 49.91 | 1.708 | 0/12 |
| `speed` | Concurrent | 48.26 | 44.40 | 1.24 | 93.90 | 78.25% | 52.38 | 1.793 | 0/11 |

- All 611 token IDs, including the end marker, matched `reference` in every run. The speed calculation counts 609 tokens. The two schedules for each profile also matched proposal and acceptance lengths at every step. The first-128 audits compared hashes covering 141,542,400 scores.
- `bandwidth` stayed above 108 GB/s for four consecutive seconds. CPU and GPU target layers overlapped for 52.0% of generation. Concurrency raised bandwidth by 16.2% and throughput by 6.4% over the serial control.
- `broad` had the highest full-response bandwidth. Its average fell short of 108 GB/s. `speed` shared reads across four positions and limited work on unlikely continuations. It moved fewer bytes per confirmed token and finished fastest among the four profiles. The counters include other applications.
- The prompt comes from [Citron’s short-prompt benchmarks](https://github.com/kazuho/citron/blob/5775b524cf2a30d41cf0c53a37e89e1ef54b5772/benchmark-macbook.md#short-prompts). Those measurements used an [M4 Pro](https://support.apple.com/en-us/121553), different quantization and a 128-token limit. The paired measurements here isolate the scheduling change on one M4.

## Measurements after adding target selection

Both targets used the same input. For `--target gpu` we tested the `speed` profile. The starting limit was 55°C. Units and accounting match the table above. These are single observations per configuration and are subject to run-to-run variation.

| Target | Profile | Schedule | CPU | GPU | Other | Total | Rated | Tokens/s | GB/token | Seconds ≥ 108 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split` | `reference` | — | 42.66 | 41.91 | 1.24 | 85.81 | 71.51% | 25.63 | 3.348 | 0/23 |
| `split` | `bandwidth` | Serial | 46.34 | 39.62 | 1.23 | 87.20 | 72.66% | 37.83 | 2.305 | 0/16 |
| `split` | `bandwidth` | Concurrent | 51.84 | 52.77 | 1.26 | 105.88 | 88.23% | 42.51 | 2.491 | 4/14 |
| `split` | `broad` | Serial | 50.84 | 40.51 | 1.18 | 92.53 | 77.11% | 39.44 | 2.346 | 0/15 |
| `split` | `broad` | Concurrent | 52.91 | 53.31 | 1.26 | 107.48 | 89.57% | 40.58 | 2.649 | 9/15 |
| `split` | `adaptive` | Serial | 47.51 | 41.00 | 1.20 | 89.71 | 74.76% | 45.07 | 1.991 | 0/13 |
| `split` | `adaptive` | Concurrent | 50.44 | 52.06 | 1.22 | 103.72 | 86.43% | 46.79 | 2.217 | 0/13 |
| `split` | `speed` | Serial | 45.85 | 38.14 | 1.22 | 85.22 | 71.01% | 49.61 | 1.718 | 0/12 |
| `split` | `speed` | Concurrent | 48.45 | 43.98 | 1.26 | 93.69 | 78.07% | 52.09 | 1.799 | 0/11 |
| `gpu` | `reference` | — | 3.16 | 74.80 | 1.21 | 79.16 | 65.97% | 24.08 | 3.287 | 0/26 |
| `gpu` | `speed` | Serial | 11.65 | 68.56 | 1.19 | 81.39 | 67.83% | 49.80 | 1.634 | 0/12 |
| `gpu` | `speed` | Concurrent | 11.97 | 72.49 | 1.20 | 85.66 | 71.38% | 52.62 | 1.628 | 0/12 |

- The `split` target matched all 611 IDs from the first version. Overlap increased throughput by 12.4% with `bandwidth` and 5.0% with `speed` relative to the respective serial runs.
- The `gpu` target reproduced all 636 IDs of a single-step run on the regular GPU path. The first 128 IDs had matching hashes over 38,241,280 target scores in concurrent and serial runs. Counting 634 tokens, concurrent execution was 5.7% faster. Compare schedules within each target because changing the target can change the reply.

</details>
