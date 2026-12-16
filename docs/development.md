[Airin](../README.md) · [日本語](ja/development.md)

# Command line and development

Run the examples from the folder containing `Package.swift`. The [desktop app](../Sources/AgentDesktop) and [command line](../Sources/AgentCLI) use the same Swift and Metal [engine](../Sources/QwenEngine). The executable is still named `qwen-agent`.

## Build and run the CLI

Follow [setup](setup.md) for the toolchain. Set `model` to the folder you chose in Airin. The example uses a folder under `.models`.

```sh
swift build -c release --product qwen-agent
agent=.build/release/qwen-agent
model="$PWD/.models/Qwen4-35B-A3B-oQ4e-mtp"
```

To download the model from Terminal, run `python3 Scripts/fetch-model.py "$model"`. Skip this step if you already have the files. Airin’s [Swift tokenizer](../Sources/QwenEngine/Tokenizer.swift) reads the vocabulary directly. Loading the model does not run the Python scripts from Hugging Face.

```sh
"$agent" --help
"$agent" chat "$model" --web off "What time is 45 minutes after 9:15 a.m.?"
"$agent" inspect "$model" Sources/AgentDesktop "Where does ModelWorker.swift load the model?" --web off
```

`inspect` is read-only. `verify` builds or tests a copy. To change files, use `implement` with a project folder. This example asks for confirmation before writing or running anything.

```sh
project="$(mktemp -d)"
"$agent" implement "$model" "$project" "Write and test a Python CLI that counts lines." --permissions confirm --web off
```

To resume interrupted work, run `"$agent" resume "$model" "$project" "" --web off`. Replace the empty string with additional instructions if needed. The CLI and app share the project’s `.qwen-agent/` history. The original session keeps its existing location. In the app, Control-click an additional session and choose **Copy Session ID** to get its identifier. All sessions in the same folder share a write lock. Close any running job before resuming from another process.

Airin interprets each new message, including questions passed to `implement` or `resume`. Text-only answers, temporary reviews and verification jobs do not append to the project journal. The CLI does not read the desktop app’s local supplement for follow-up conversations.

| Option | Values |
| --- | --- |
| `--session UUID` | Select an additional session with `implement` and use the same ID with `resume`. Omit this option to select the original session. |
| `--permissions` | `standard` (default), `confirm` (Always Ask), `workspace` (Auto Edit), `read-only` or `verify`. The last two are temporary and can’t resume a project. See [permissions](settings.md). |
| `--web` | `ask` in an interactive terminal, `off` otherwise. Use `--web-query` or `--web-url` alone to authorize one lookup. |
| `--guidance` | `workspace` (default), `codex` or `off`. Use `--skill NAME` once per selected skill. |

Approvals require an interactive terminal. Use `"$agent" connectors list` to see saved connections. For a previously configured [sample calendar](connections.md), try `"$agent" connected-chat "$model" Calendar "What’s my first appointment tomorrow?"`. Enter credentials only at a secure prompt.

## Project instructions and skills

Put project rules in `AGENTS.md`. To add a skill, create `.agents/skills/review-tests/SKILL.md` in the project with a YAML header and the instructions below it.

```markdown
---
name: review-tests
description: Review the test suite for missing boundary cases.
---

Read the tests and the code they cover. List untested boundary cases with file paths.
```

Check discovery without loading the model. Replace `.` with the project folder if needed.

```sh
"$agent" instructions .
"$agent" skills .
```

## Generation settings

The CLI reads the following environment variables. The desktop executable accepts them at launch and also accepts `--model DIRECTORY` to override the saved folder for that launch.

| Variable | Default | Other values |
| --- | --- | --- |
| `QWEN_CONTEXT_TOKENS` | `32768` | `8192`, `16384` or `65536`. Hybrid supports up to `32768`. |
| `QWEN_EXPERT_WEIGHTS` | `mapped` | `selected` or `hybrid` |
| `QWEN_AGENT_DECODING` | `verified` with mapped weights, `standard` otherwise | `standard` disables speculative decoding. Only `mapped` supports `verified`. |

## Test and package

```sh
swift test
python3 -m unittest discover -s Tests -p 'test_*.py'
zsh Scripts/package-app.sh
```

The standard test run skips cases that require additional fixtures, a live service or model inference. To test reading an existing snapshot, run `AIRIN_TEST_MODEL="$model" swift test --filter existingHuggingFaceSnapshot`. `AIRIN_TEST_DOWNLOAD=1 swift test --filter modelDownloadFromHuggingFace` checks the real download path using about 5 MB. See [benchmarks](benchmarks.md) for longer runs.

Use the local model and temporary projects to test how Airin handles new requests, interruptions, time, language, the desktop editor and session switching.

```sh
AIRIN_INTENT_MODEL="$model" AIRIN_TURN_MODEL="$model" AIRIN_DESKTOP_MODEL="$model" \
  AGENT_LAYOUT_PREVIEWS="$PWD/.build/airin-previews" \
  swift test --no-parallel --filter 'ProjectIntentTests|ProjectWindowTests|AgentDesktopTests.LayoutTests'
```

The [packaging script](../Scripts/package-app.sh) uses [Package.resolved](../Package.resolved), compiles the Metal shaders and creates `.build/Airin.app` and `.build/Airin.zip`. It checks the local signature again after unzipping. A public binary release still needs distribution signing and notarization. Keep local models, run logs and signing credentials out of the repository.

The [MIT license](../LICENSE) covers Airin’s source. The app includes third-party licenses under `Contents/Resources/Licenses/`, including [libyaml](https://github.com/yaml/libyaml/blob/acd6f6f/License) via Yams. The [model card](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/blob/b2ba2a33a33b9885ec2795ad418bcf54735499d1/README.md) lists Apache 2.0 for the separately downloaded model.
