[Airin](../README.md) · [日本語](ja/setup.md)

# Install Airin and set up the model

Airin runs on **Apple silicon with macOS 27**. We tested it on an M4 MacBook Air with 32 GB of unified memory and macOS 27.2. Macs with less memory haven’t been tested.

The model takes **35.2 GB on disk** and is separate from the app. If you already have the [supported Hugging Face snapshot](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/b2ba2a33a33b9885ec2795ad418bcf54735499d1), use it in place without copying or downloading it again.

The [model card](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/blob/b2ba2a33a33b9885ec2795ad418bcf54735499d1/README.md) lists **22.4 GB** for weights in memory when oMLX keeps the 12.8 GB N-gram table on SSD. The download includes that table. Airin’s total memory use varies with the task.

## Open the app

If you already have **Airin.app**, drag it into Applications and open it. For a local build, follow the steps below. Building the app does not download the model.

1. Install Xcode 27 with the Metal Toolchain and open it once to finish setup. The build also uses Python 3. We used Xcode 27.2 and Python 3.9.6.
2. Unpack the source if you downloaded an archive. In Terminal, type `cd` followed by a space, drag the folder containing `Package.swift` into the window and press Return.
3. Run these commands. The first build downloads Swift packages.

```sh
zsh Scripts/package-app.sh
open .build/Airin.app
```

To find the app in Finder, run `open .build`. The build also produces `Airin.zip`. Both copies are signed locally for testing. They have not been notarized by Apple.

## First launch

**Model Settings** opens automatically. If you closed it, click **Set Up Model…**.

![Airin offers Choose Folder and Download in Model Settings](images/settings.png)

- **Have the model?** Click **Choose Folder…** and select the folder containing `config.json`, `tiktoken.model` and the seven `.safetensors` files. For a Hugging Face cache, choose the revision folder inside `snapshots/`. Press ⇧⌘G to enter a hidden folder’s path. Airin verifies the selected files.
- **Need the model?** Click **Download…**, select a destination with enough free space, then click **Download**. Airin downloads the [pinned files](../Sources/QwenEngine/model-manifest.json) from Hugging Face to a `Qwen4-35B-A3B-oQ4e-mtp` subfolder. Use **Pause Download** and **Resume Download** if needed. After quitting, choose the same location to resume.

When verification finishes, click **Done**. Airin remembers the folder. You can now use it offline. Choose **New Chat**, type “What time is 45 minutes after 9:15 a.m.?” and press ⌘Return. The first request loads the model. The answer should be 10 a.m.

## Update or move Airin

Quit Airin before replacing the application. Keep the model folder where it is. If you move the model, select its new location in **Settings…** (⌘,). Removing the app leaves the model and your projects on disk.

[Try a project or chat](guide.md) · [Settings](settings.md) · [Troubleshooting](troubleshooting.md)
