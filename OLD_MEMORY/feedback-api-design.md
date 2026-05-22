---
name: API must be OpenAI-compatible only - no internal tool endpoints
description: Standard OpenAI endpoints only. Skills/agents were removed. Model management is CLI-only.
type: feedback
---

The API must expose ONLY standard OpenAI-compatible endpoints. All internal functionality (OOM guard) runs inside the engine, not as separate endpoints. Model management is CLI-only.

**Why:** User repeatedly corrected: endpoints must be OpenAI-compatible, internal tools should not leak as API. User explicitly said "dont leak this these are should not be as endpoints otherwise hacker can hack it". Skills and agents were later removed entirely.

**How to apply:**
- Standard OpenAI endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/videos/generations`, `/v1/music/generations`
- Read-only model listing: `GET /v1/models`
- Ollama-compatible: `/api/generate`, `/api/chat`, `/api/tags`
- Anthropic-compatible: `/v1/messages`
- System admin: `/health`, `/metrics`, `/v1/system/memory`, `/v1/admin/reload`, `/v1/admin/shutdown`, `/v1/admin/switch-backend`
- NO `/v1/models/pull`, NO `DELETE /v1/models/{id}` — CLI-only for security
- NO `/v1/agent/*`, `/v1/multimodal/*`, `/v1/web/*`, `/v1/memory/*`, `/v1/skills/*` endpoints
- All model management (pull, remove) is CLI-only for security
