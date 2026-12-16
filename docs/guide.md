[Airin](../README.md) · [日本語](ja/guide.md)

# Using Airin

[Set up Airin](setup.md) first. Menus are in English. A Japanese request gets a Japanese reply, progress updates and tool prompts. You can specify a reply language. Airin provides approval controls in Japanese and English.

## Try a chat

Choose **New Chat** (⇧⌘N) for a question that doesn’t need project files. Type a message or choose a starting point like **Summarize notes**, then paste your notes. Click **Send** or press ⌘Return. Return alone inserts a line break.

When you enter Japanese text, the placeholder disappears as soon as composition begins. Return confirms a conversion without sending it. Airin uses your Mac’s clock and time zone for each request. You can ask for the time offline. Opening hours and departures still need a source.

![Airin answering a question about time in a chat](images/chat.png)

Select a chat in the sidebar to continue it. Control-click it and choose **Delete Chat…** to discard it. Chats and drafts last until you quit Airin. Copy anything you want to keep. See [Web access and connectors](connections.md) to look up a public page or ask about a calendar.

## Create a small program

![Airin’s New Project screen with Choose Folder below the request box](images/project.png)

1. Choose **New Project** (⌘N). Click **Choose Folder…** or drop an empty folder into the window. Use a separate folder for each project.
2. Type “Write a Python program that counts lines from standard input. Test it with two lines and with empty input.” Airin uses the tools installed on your Mac.
3. Click **Start**. In the default **Standard** mode Airin can create files and run code automatically. You can add a requirement with **Send Instructions** while it works.
4. Open **Changes & Runs** (⌥⌘I). Use the command output to check that the program prints `2` for two lines and `0` for empty input. If a test failed, send the expected result as a follow-up.

For existing code, first save your own work in a backup or a Git commit. Open the folder with **Open Folder…** (⌘O).

## Use several conversations in a project

In **Project Folders**, click **+** next to a folder to create another session. Press ⌥⌘N for the selected project. Sessions share the current files. Each has its own conversation, draft, skill selection, approvals, diffs and run history. An earlier diff may be out of date after another session edits the same files.

Airin processes one request at a time. While it works, open another conversation to read or draft a message. Use the button above the composer or select the active session in the sidebar to return. Drafts in other conversations stay unsent.

## Ask for a review, a test or a change

Airin determines what to do with each new message. You can send all of these requests from the same box.

| Request | What Airin does |
| --- | --- |
| “Evaluate the code” or “Just suggest improvements” | Reads relevant files and reports findings with evidence. It skips edits, builds and tests. |
| “Run the tests and leave the code alone” | Checks an isolated copy and reports the results, including failures. |
| “Fix only the second issue” | Uses the previous review and follows the selected permissions when editing and verifying. |
| “Why did you try to edit the file?” | Pauses work and answers from the conversation and recorded actions. |
| “Just tell me how far you got” | Pauses work and reports what Airin has confirmed. |
| “Keep working and tell me where things stand” | Reports the active request and latest result first, then continues within the current scope. |

To request a single check, try “Run `python3 check.py` once and report the result. Leave the code unchanged.” When Airin identifies a single, self-contained command in your message, it checks the proposed program and arguments against that command before execution. This additional check covers simple invocations. It does not parse sequences of commands, shell quoting or redirection.

The model can misunderstand a request. Use **Read Only** or **Verify Only** to set an explicit limit. See [Settings](settings.md).

Review and verification requests alone create no new project journal, even in **Standard**. You can ask follow-up questions in the same session. Copy any findings you’ll need after restarting Airin.

## Respond to a prompt or stop a task

- When a tool needs permission, a panel appears below the conversation. Scroll back through the chat while reviewing the reason, proposed changes, command or destination. Approval covers that action once. **Deny and Stop** stops the task before the action runs.
- When Airin asks for information, choose **Send Answer** or **Skip**. An answer grants no tool permission.
- **Stop** (⌘.) interrupts the current task. Changes already written stay on disk. Check the request box for instructions that Airin hadn’t processed.

Select the session in the same folder to continue. When **Resume** is available, leave the request box empty to resume. After stopping or denying an action, say what you want to continue and choose **Send Follow-Up**.

## Review the work

Open **Changes & Runs** in a project that saves its history.

- **Changed Files** shows the latest diff for each file. Expand **Earlier Changes** to see previous edits. **Show Source** reveals the file in Finder.
- To recover a deleted file, select its deletion and click **Show Backup**. Copy the backup from Finder to its original location. Check for a newer file there before copying.
- **Builds & Runs** lists commands and their results. Select a run to see **Result**, **Standard output** and **Standard error** when available. **Show Executable** or **Show Build Folder** locates the latest build product.

The **Verification Log** below the answer summarizes command runs and output checks. For example, zero matches across three runs with expected output tells you how many commands matched their expectations. The test runner may have executed many individual tests. Airin compares standard output and standard error separately, including trailing line breaks. A rerun without an expected value leaves earlier mismatches unresolved.

**Open Run Log** opens the selected session’s records. The first session uses the existing `.qwen-agent/` folder. Additional sessions use `.qwen-agent/sessions/<UUID>/`. These folders can contain requests, code, logs, backups and build products. Exclude `.qwen-agent/` when sharing your project. **Remove from List** only hides the recent folder entry.

For saved sessions, Airin keeps supplementary text-only questions and answers on this Mac under `~/Library/Application Support/Airin Project Conversations/`. It drops older entries to stay within about 512 KiB per session. This supplement excludes regular chats, drafts, temporary reviews and tests, and web lookups.

## Check progress

**Window → Inference Monitor** (⇧⌘M) shows how much input Airin has read, how quickly it generates tokens, which tools it has called and how much memory it uses. Closing the monitor leaves the task running. If progress stops, check the main window for a question or approval request. [Troubleshooting](troubleshooting.md) covers other common problems.
