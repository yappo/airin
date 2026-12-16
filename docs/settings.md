[Airin](../README.md) · [User guide](guide.md) · [日本語](ja/settings.md)

# Settings

To explore an unfamiliar project, choose **Read Only** before sending your first request. To keep a chat offline, select **Web → Off**, leave **No Connector** selected and skip manual lookups.

## Model and generation

Choose **Airin → Settings…** (⌘,) or click the gear at the bottom of the sidebar. Wait for any running task to finish. **Done** applies your changes to the next request. **Cancel** discards them.

**Local Model** shows the current folder. **Show in Finder** opens it. To switch copies, click **Choose Folder…**, select the folder for [the supported model](setup.md) and wait for verification. Airin saves the location when you click **Done**. The files stay where they are.

Airin remembers the following three settings when you quit.

| Control | Default | When to change it |
| --- | --- | --- |
| Context length | 32K tokens | The limit covers instructions, history, files and tool output sent to the model, and its answer. Try 8K or 16K if memory is tight. Use 64K for long input. Reading it takes longer and Airin may stop if the Mac is under strain. |
| Expert weights | Map all to GPU | The GPU can access all the model’s experts. **Transfer 8 selected experts** copies just the eight chosen for each layer as needed. The transfers can slow generation. |
| Speculative decoding | On | The model checks several proposed tokens together. Turn this off to generate one token at a time. The switch appears only with **Map all to GPU**. Airin remembers its setting when you switch back. |

If you see **Hybrid**, Airin is transferring selected experts on every fourth layer. This experimental mode is available through the [environment settings](development.md). It limits context to 32K.

## Project permissions

Open a folder and click the mode below the request box. New sessions start in **Standard**. Each session keeps its mode when you switch away. The mode sets an upper limit. Even with **Auto Edit**, a request classified as review only has no edit or execution tools.

| Mode | What Airin can do |
| --- | --- |
| Standard | Create files and run code automatically. Ask before editing files that existed when the task started. |
| Always Ask | Ask before each file change, build or command. |
| Auto Edit | Edit existing files automatically for one request, then return to Standard. |
| Read Only | Inspect the project without running its code. |
| Verify Only | Build and test a copy without editing the original files. |

Airin asks before moving or deleting a file, changing protected settings or reading Git data, when the mode allows the operation. Builds and tests run in an isolated copy without network access. **Read Only** and **Verify Only** results are temporary. Copy any findings before switching modes.

## Instructions & Skills

Project instructions give Airin rules to follow. A skill is a set of directions for a particular job, such as reviewing a change. Open **Instructions & Skills** above the request box to check which files Airin found. Each session has its own settings and selected skills. Opening another session in the same folder starts with an empty selection.

- **Project Folder** (default) reads `AGENTS.override.md` in preference to `AGENTS.md` and looks for skills in `.agents/skills/`.
- **Share with Codex** also looks for local instructions and skills in parent folders, your account and locations managed by your administrator. This uses files on your Mac and leaves project permissions unchanged.
- **Off** skips automatic loading of instructions and skills.

Select a skill in the panel or type `$` or `/skills` in the request box. **Use Example** inserts a sample request if one is available. A selection applies to the next send. After editing a skill, click **Reload** and select it again. See [how to write a skill](development.md).

[Web access and connectors](connections.md) explains which settings send data outside your Mac and how to change them.
