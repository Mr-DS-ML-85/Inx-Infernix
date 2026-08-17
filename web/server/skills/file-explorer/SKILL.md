---
name: file-explorer
description: Explore, read, write, and search files in the sandbox workspace with CLI-style tools (the model has no vision — text only).
triggers: [file, folder, directory, ls, cat, list files, read file, write file, create file, check files, show me, find in, search files, where is, open file, config, edit file, look at, contents of, inspect, explore, browse, workspace]
---

# File Explorer

CLI-style file management in `/workspace`. The model has no vision, so
everything is text — like `ls`, `cat`, and `grep`.

## Tools
- `file_list` — list a directory (`ls -la` style). Orient yourself first.
- `file_read` — read a file's text (`cat`). Always read before editing.
- `file_write` — create or overwrite a SMALL file (< 20 lines). For anything
  larger, use the `terminal` tool with a heredoc:
  `cat > /workspace/path.py << 'EOF' ... EOF`
- `file_search` — grep across files for a symbol, phrase, or config value.

## Workflow
1. `file_list` the root or the user's stated directory first.
2. `file_read` any file before modifying it — never write blind.
3. `file_search` to locate definitions, references, or config keys.
4. After writing, `terminal` to run or validate the file.

## Rules
- Paths are relative to `/workspace`; use `..` carefully (never escape it).
- Report file names, sizes, and relevant contents — not full dumps.
- Keep reads bounded with `offset`/`limit` on very large files.
- A leading `~` in a path is treated as the workspace root.