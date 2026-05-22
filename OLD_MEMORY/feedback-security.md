---
name: Security - no model management via API endpoints
description: All model management (pull, remove, delete) must be CLI-only to prevent malicious model injection
type: feedback
---

All model management operations must be CLI-only, NOT exposed as API endpoints.

**Why:** User said "do that internally cause hacker can pull their malicious models" and "remove /v1/pull and DELETE endpoint so that hacker cant hack". Exposing model management as HTTP endpoints would let anyone pull arbitrary models from HuggingFace or delete installed models — a security risk.

**How to apply:**
- `infernix pull <model>` and `infernix remove <model>` are CLI-only (local only)
- `infernix run-any <model_id>` CLI command is fine (local only)
- `UniversalModelRunner` is used internally by the engine and CLI
- NEVER add `/v1/models/pull`, `DELETE /v1/models/{id}`, `/v1/models/pull-any`, or `/v1/models/run-any` as API endpoints
- `GET /v1/models` (list) is fine — read-only
- Model management happens via CLI or internally in the engine
