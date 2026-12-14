[Airin](../README.md) · [日本語](ja/guide.md)

# Using Airin

[Set up Airin](setup.md) first. The interface is in English. You can write requests in Japanese, too.

## Try a chat

Choose **New Chat** (⇧⌘N) for a question that doesn’t need project files. Type a message or choose a starting point like **Summarize notes**, then paste your notes. Click **Send** or press ⌘Return. Return alone inserts a line break.

![Airin answering a question about time in a chat](images/chat.png)

Select a chat in the sidebar to continue it. Control-click it and choose **Delete Chat…** to discard it. Chats and drafts last until you quit Airin. Copy anything you want to keep. See [Web access and connectors](connections.md) to look up a public page or ask about a calendar.

## Create a small program

![Airin’s New Project screen with Choose Folder below the request box](images/project.png)

1. Choose **New Project** (⌘N). Click **Choose Folder…** or drop an empty folder into the window. Use a separate folder for each project.
2. Type “Write a Python program that counts lines from standard input. Test it with two lines and with empty input.” Airin uses the tools installed on your Mac.
3. Click **Start**. In the default **Standard** mode Airin can create files and run code automatically. You can add a requirement with **Send Instructions** while it works.
4. Open **Changes & Runs** (⌥⌘I). Use the command output to check that the program prints `2` for two lines and `0` for empty input. If a test failed, send the expected result as a follow-up.

For existing code, first save your own work in a backup or a Git commit. Open the folder with **Open Folder…** (⌘O). To explore it without edits, click **Standard**, select **Read Only**, then try **Find tests** and click **Inspect**. To run the tests, select **Verify Only**, choose **Run tests** and click **Verify**. [Settings](settings.md) covers the other modes and project instructions.

## Respond to a prompt or stop a task

- **Confirm Action** shows the proposed change or command. Check the path and contents. **Allow Once** approves that action. **Deny and Stop** stops the task before it happens.
- **Question** asks for more information. Use **Send Answer** or **Skip**.
- **Stop** (⌘.) interrupts the current task. Changes already written stay on disk. Check the request box for instructions that Airin hadn’t processed.

Reopen the same folder to continue. If the task is unfinished, leave the request box empty and choose **Resume**. To add a request, type it and choose **Send Follow-Up**.

## Review the work

Open **Changes & Runs** in a project that saves its history.

- **Changed Files** shows the latest diff for each file. Expand **Earlier Changes** to see previous edits. **Show Source** reveals the file in Finder.
- To recover a deleted file, select its deletion and click **Show Backup**. Copy the backup from Finder to its original location. Check for a newer file there before copying.
- **Builds & Runs** lists commands and their results. Select a run to see **Result**, **Standard output** and **Standard error** when available. **Show Executable** or **Show Build Folder** locates the latest build product.

Check the **Verification Log** below the answer. Airin compares output exactly, including trailing line breaks. A rerun without an expected value leaves any earlier mismatch unresolved.

**Open Run Log** opens the hidden `.qwen-agent/` folder inside your project. It can contain requests, code, logs, backups and build products. Airin adds a `.gitignore` there. Exclude the folder when sharing a copy of your project. **Remove from List** in the sidebar only hides the recent folder entry.

## Check progress

**Window → Inference Monitor** (⇧⌘M) shows how much input Airin has read, how quickly it generates tokens, which tools it has called and how much memory it uses. Closing the monitor leaves the task running. If progress stops, check the main window for a question or approval request. [Troubleshooting](troubleshooting.md) covers other common problems.
