[Airin](../README.md) · [User guide](guide.md) · [日本語](ja/troubleshooting.md)

# Troubleshooting

## Airin can’t find my model

Open **Airin → Settings…** (⌘,) and click **Choose Folder…**. In the folder picker, press ⇧⌘G to paste a path, or ⇧⌘. to show hidden folders such as `.models`. For a Hugging Face cache, select the folder under `snapshots/` that contains `config.json`. Keep the cache’s `blobs/` folder in place.

Check that you have the [supported revision](setup.md), including all seven weight files. Other quantizations won’t work. Click **Done** when verification finishes. If you keep the model on an external drive, connect it before opening Airin.

## The download stopped or a file failed verification

Choose **Resume Download**. If you’ve restarted Airin, use **Download…** and choose the same location. Airin checks completed files and resumes the partial download. Keep the hidden `.airin-…partial` files there.

If an existing file is incomplete or has a different digest, Airin leaves it untouched. Check the name and revision. For a regular download, move the affected file aside and retry. For a Hugging Face cache, use the tool that manages the cache to restore the snapshot.

## The answer stops partway through

- **Context limit** means the input, history and answer no longer fit. Start a new chat or narrow the request to a few files. A longer [context length](settings.md) can help if you have enough memory.
- At **64K**, memory pressure, rising swap usage, limited GPU memory or high temperature can interrupt a request. Return to 32K, close other memory-intensive apps and let the Mac cool down before retrying.

When another session is active, you can write a draft and send it after that session finishes. Use the button above the composer to return to it. Check for a question or a permission request below the conversation. Switching sessions leaves the original task and pending request in place.

If **Send** is dimmed in a connected chat, check whether the connector needs a bearer token. For search or connection errors, see [Web access and connectors](connections.md).

## A project build or test fails

Open **Changes & Runs → Builds & Runs** and check the command and its error output. Check that the tool is installed and dependencies are available offline. Airin uses a fixed [search path](../Sources/QwenEngine/ProjectCommand.swift) and runs project code on a copy. It won’t pick up shell aliases or download missing packages during a build.

Use a dedicated project folder. Airin won’t open the home directory as a project. Keep credentials out of the selected folder. Airin [excludes some private files](../Sources/QwenEngine/WorkspaceFiles.swift), such as `.env`, but examples like `.env.example` remain readable.

## Building Airin fails

Run `xcodebuild -version`, `xcrun --find metal` and `python3 --version` in Terminal. If `xcode-select -p` points to `CommandLineTools`, select the full Xcode 27 installation. To download the Metal compiler, run `xcodebuild -downloadComponent metaltoolchain`. Repeat the [build steps](setup.md).

When reporting a problem, include your Mac model, memory, macOS and Xcode versions, settings, steps and exact error. Remove personal paths, private code and credentials. Avoid sharing the entire `.qwen-agent/` folder.
