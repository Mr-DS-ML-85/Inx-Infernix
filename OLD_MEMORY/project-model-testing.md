---
name: Model testing plan - 8GB VRAM sequential
description: User has 8GB VRAM, needs models tested one by one with unload between each. Embedding model confirmed working.
type: project
---

User has only 8GB VRAM on RTX 4060. Cannot load multiple models simultaneously. Testing plan: pull model → test → unload → next model.

**Why:** User said "my system has only 8GB of vram it cant handle all so pull model and run one by one then unload then test api"

**Models to test (smallest first):**
1. sentence-transformers/all-MiniLM-L6-v2 (200MB, embeddings) — TESTED, works via /v1/embeddings
2. facebook/mms-tts-eng (500MB, TTS) — not yet tested
3. openai/whisper-tiny (500MB, STT) — not yet tested
4. PaddleOCR (CPU-only, OCR) — not yet tested
5. Qwen/Qwen2.5-3B-Instruct (3GB, text gen) — not yet tested
6. stabilityai/sd-turbo (4GB, image gen) — not yet tested
7. facebook/musicgen-small (3GB, music) — not yet tested
8. Qwen/Qwen2-VL-2B-Instruct (4GB, vision LM) — not yet tested
9. Wan-AI/Wan2.1-T2V-1.3B (7GB, video) — not yet tested

**Qwen3.5-0.8B already installed:** Loads on CUDA after blocking fla imports. Not MoE, uses Gated Delta Networks + linear attention.

**How to apply:** Use `infernix pull <model>` for downloads, not pip. Test via curl to API endpoints. Engine must load model correctly before API testing.
