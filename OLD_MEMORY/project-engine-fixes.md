---
name: Engine fixes applied - backend audit 2026-05-17
description: Critical bugs fixed in all 6 backends, TurboQuant, MoE, DFlash. model_utils.py created for shared type detection.
type: project
---

Major engine audit completed on 2026-05-17. Critical bugs found and fixed:

**Backend fixes (all 6 backends):**
- `_build_prompt` in all backends: was hardcoded `<|role|>` template, now uses `tokenizer.apply_chat_template()` when available, falls back to `"role: content"` format
- `model_utils.py` created: shared `detect_model_type()` and `load_model_for_type()` — detects embedding, seq2seq, STT, TTS, vision-encoder, visual-qa, image-generation from config.json
- Hybrid backend: `total_mem` → `total_memory` (crash bug), removed invalid `offload_folder`
- Nested config merging: `_parse_model_config` now merges `text_config`/`vision_config` into top level for models like Qwen3.5
- Parameter count estimation: `_estimate_params()` calculates from hidden_size, num_layers, vocab_size, intermediate_size

**Compression fixes:**
- TurboQuant: shape mismatch on multi-dimensional KV cache — now reshapes scale/zero_point to `original_shape[:-1] + (1,)`
- MoE Stackable: was compressing identical data per expert, now compresses once and shares across active experts
- DFlash: acceptance threshold 0.0→0.1, verification now properly rejects tokens, fallback to single-token generation on failure

**Platform issues (Windows):**
- `fla` (flash-linear-attention) requires `triton` which doesn't exist on Windows — blocked at import time in model_utils.py
- `causal-conv1d` can't build on Python 3.13 — fast path unavailable on Windows
- CPU-only torch was installed; CUDA torch (2.6.0+cu124) now installed for RTX 4060

**API security:**
- `/v1/models/pull` and `DELETE /v1/models/{id}` endpoints removed (CLI-only for security)
- Test expectations updated to 404 for removed endpoints

**Test results:** 118 passed, 2 skipped (agent tests that were removed)
