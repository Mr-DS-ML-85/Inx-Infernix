---
name: terminal
description: Run shell commands in the isolated sandbox container — code, scripts, git, package managers, testing. This is your PRIMARY way to write files.
triggers: [terminal, command, run, script, execute, install, git, npm, pip, python, node, bash, shell, cmd, do it, make a, build, compile, test]
---

# Terminal

Run commands in the sandbox container (Linux, working dir `/workspace`).
This is how you DO things: write code, run it, install packages, use git.

## Write files with heredoc (PREFERRED)
You are trained as a terminal-first coding agent. For ANY non-trivial file
(say, more than ~20 lines), create it with a shell heredoc instead of the
`file_write` tool — large JSON content truncates:

```bash
mkdir -p /workspace/myproj
cat > /workspace/myproj/scan.py << 'PYEOF'
#!/usr/bin/env python3
print("hello")
PYEOF
python3 /workspace/myproj/scan.py
```

Use `file_write` only for tiny snippets. Put the FULL file content in the
heredoc body, never in your reasoning.

## Workflow
1. Use `file_list`/`file_read` first to see the workspace when relevant.
2. Write code with a heredoc (above). Set `cwd` when you need a subdirectory.
3. `terminal` to run the command.
4. Read the exit code and stderr carefully — they tell you what failed.
5. Fix, re-run, iterate. Report what you did and the outcome.

## Rules
- Use non-interactive flags everywhere (`-y`, `--yes`, `--no-input`).
- Never run destructive commands unless the user explicitly asked.
- Long-running jobs: keep them short, or run them in background with
  `nohup ... &` and poll with `tail`.
- `python3 -m pip install --user` when no root; use `--break-system-packages`
  only as a last resort.
- Always report exit code + key output + what changed.
- Paths are relative to `/workspace`. A leading `~` is treated as the workspace
  root, so `~/pdf-malware-scanner/scan.py` becomes `/workspace/pdf-malware-scanner/scan.py`.