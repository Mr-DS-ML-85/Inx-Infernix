---
name: Skills and agents removed - keep engine-only
description: User removed all skills and agents from codebase, wants clean engine-only CLI. Only serve/pull/run/list/remove/inspect/bench/config remain.
type: feedback
---

Remove all skills and agents from the Infernix codebase. Keep only the core engine, backends, and CLI.

**Why:** User said "remove skills,agents or dissect it cause it wont work as expected". The skills system and agents were all removed. MCP was rewritten as a client (not server). A2A/ACP were removed from CLI entirely.

**Final CLI commands (2026-05-17):** serve, pull, run, run-any, list, remove, inspect, bench, config (set/get/list)

**Removed CLI commands:** gui, skills (install/list/remove), mcp (add/list/remove/tools), a2a, acp, agent, cron (add/list)

**How to apply:**
- Do NOT recreate skills or agents unless user explicitly asks
- Do NOT add skills/agents imports to server.py or engine.py
- The OOM guard remains as a standalone utility (in skills/oom_guard.py), not a full skill system
- Focus on: backend correctness, model loading, API endpoints, CLI commands
- If user wants tools (web search, terminal, etc.), they'll be added as simple functions, not a skill framework
