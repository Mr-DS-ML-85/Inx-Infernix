---
name: Video generation needs OpenAI-compatible endpoint
description: User wants /v1/videos/generations endpoint for video gen, plus /v1/music/generations
type: feedback
---

Video generation, music generation, and other multimodal features need their own OpenAI-compatible endpoints — they can't go through chat completions because they have different I/O shapes (text in, binary file out).

**Why:** User asked "where is openai videogen model api endpoint /v1/videos". The research confirmed: features with fundamentally different I/O shapes (binary files, vectors, streaming binary) get their own endpoints per OpenAI convention.

**How to apply:**
- `POST /v1/videos/generations` — video generation (model, prompt, size, duration, fps)
- `POST /v1/music/generations` — music generation (model, prompt, duration)
- `POST /v1/images/generations` — image generation (already standard)
- `POST /v1/audio/transcriptions` — STT (already standard)
- `POST /v1/audio/speech` — TTS (already standard)
- `POST /v1/embeddings` — embeddings (already standard)
- Vision/images in chat use content parts in `/v1/chat/completions` (not a separate endpoint)
