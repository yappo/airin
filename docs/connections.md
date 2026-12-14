[Airin](../README.md) · [User guide](guide.md) · [日本語](ja/connections.md)

# Web access and connectors

Airin generates answers on your Mac. A search sends a query to a search provider. Reading a page contacts that site. A connector sends a request to the server you choose. Keep private data out of queries, URLs and server arguments.

## Search or read a public page

Open **Web** below the request box. In a project, type your request first. In chat, leave **No Connector** selected. The default, **Ask Before Using**, lets you review a lookup proposed by Airin. Edit the query before clicking **Search**, or review a page address before clicking **Allow Once**.

**Off** prevents Airin from proposing web requests. Airin remembers this setting across projects, chats and restarts. You can still start a lookup yourself.

![Search dialog with the optional Parallel fallback turned off](images/search.png)

- **Enter Search Query… → Search and Send** sends your query to Exa and lets Airin read up to four public results. **Always Ask** requires approval for each page. If you enable Parallel as a fallback, it can receive the query and the displayed objective when Exa is rate-limited or temporarily unavailable.
- **Read URL… → Read and Send** reads a public HTTPS page, including same-site redirects and Markdown versions. Check the **Sources** links in the answer to see what Airin read.
- **Search in Browser…** opens Google, Bing or Yahoo! JAPAN in your browser. Airin doesn’t import the results. To use one, paste its public URL into **Read URL…**.

Built-in search requires no account or API key. If you hit a rate limit, wait before retrying. Private addresses, sign-in pages and pages that require JavaScript may be inaccessible.

## Try a sample calendar

Connectors use the Model Context Protocol (MCP). This [local calendar](../Tests/Fixtures/mcp_calendar.py) uses sample data and requires Python 3 and the Airin source. Only start programs you trust. They run with your permissions, including file and network access.

1. Choose **New Chat → No Connector → Manage Connectors… → Add…**.
2. Enter `Calendar` for **Name**. Choose **Standard I/O** and set **Executable** to `/usr/bin/python3`.
3. Enter `-B` on the first line of **Arguments** and the absolute path to `Tests/Fixtures/mcp_calendar.py` on the next. Omit quotes. From the source folder, `pwd` shows the full path to that folder.
4. Click **Review Launch…** and check the command. Click **Start and List Tools**, select only `list_events` and click **Save and Use in Chat**.
5. Ask “What’s my first appointment tomorrow?” Review the program, tool, destination and date before approving each step. The first sample appointment starts at 9:25 a.m.

## Connect a remote service

Choose **HTTP** in the same setup window. Enter the server’s HTTPS endpoint without credentials or a query string. Add an **Account label** if you have multiple accounts. If necessary, enable **Use bearer token** and enter the token in **Token**. Click **Connect and List Tools**.

Select only tools you have verified are read-only. The server supplies the descriptions. If a tool changes, return to **Manage Connectors…**, open the menu beside the connector and choose **Review Settings…**.

## Disconnect and manage saved data

Selecting a connector disables web tools for that chat. Choose **No Connector** to disconnect. Changing the connector or its token keeps earlier messages visible but excludes them from future requests.

Airin and the CLI share `~/Library/Application Support/Airin/connectors.json`. It contains connection details, program arguments and approved tools. Earlier installations may still use their original settings folder. Bearer tokens stay in memory. You may need to reenter one after switching chats.

To delete a saved connection, open **Manage Connectors…** and choose **Remove…** from the menu beside the connector. To revoke access, change permissions at the service as well.
