---
name: Infernix project status - clean engine with 6 backends
description: 6 backends, 118 tests (2 skipped), no GUI/skills/agents, CLI-only, CUDA torch installed, Qwen3.5 loads
type: project
---

Infernix is a modular AI inference engine. As of 2026-05-17, the codebase was stripped down to a clean engine:

**What exists:**
- 6 backends: Lite (CPU), Turbo (GPU), Hybrid, OpenVINO, Distributed, MLX
- TurboQuant + MoE Stackable compression (fixed bugs in both)
- DFlash speculative decoding (fixed acceptance threshold, added fallback)
- model_utils.py: shared model type detection + loading for all backends
- OpenAI/Ollama/Anthropic compatible API endpoints
- CLI: serve, pull, run, run-any, list, remove, inspect, bench, config
- SDK: InfernixClient, EngineBuilder
- OOM Guard (standalone utility in skills/oom_guard.py)
- 118 tests passing, 2 skipped (removed agent tests)

**What was removed:**
- GUI (PySide6) — deleted entirely
- Skills system (skills/ directory, skills CLI commands)
- Agents (autonomous, a2a, acp, mcp — agents/ directory deleted)
- MCP server → rewritten as MCP client (mcp/client.py)
- CLI commands: gui, skills, mcp, a2a, acp, agent, cron
- /v1/models/pull and DELETE /v1/models/{id} API endpoints (CLI-only for security)

**Environment:**
- Windows 11 Pro, RTX 4060 8GB, NVMe SSD
- CUDA torch 2.6.0+cu124 installed (was CPU-only torch before)
- transformers 5.8.1, sentence-transformers installed
- fla (flash-linear-attention) blocked on Windows (needs triton)
- causal-conv1d can't build on Python 3.13

**Why:** User wanted a clean engine without broken skills/agents. Said "remove skills,agents or dissect it cause it wont work as expected".

**How to apply:** Focus on backend correctness, model loading, API endpoints. Do NOT recreate skills or agents unless explicitly asked.
