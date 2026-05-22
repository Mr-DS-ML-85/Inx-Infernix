---
name: No hardcoded model lists - support any HuggingFace model
description: User wants dynamic model pulling/running for ANY model, not static lists. New models come constantly.
type: feedback
---

Do NOT hardcode model lists. Support pulling and running ANY model from HuggingFace dynamically.

**Why:** The user said: "dont add models list add an option to pull any kind of models then add an option to run models cause new model comes every week,months and year static model in python files wont help" and "no limits on which model we are pulling and running".

**How to apply:**
- Use `UniversalModelRunner` for pulling/running any model by HuggingFace ID
- Auto-detect task type from model metadata (pipeline_tag)
- Support all model types: text, image, video, audio, TTS, STT, embedding, vision, etc.
- CLI command: `infernix run-any <model_id> --prompt "..."` 
- The multimodal registry can have static entries for well-known models as shortcuts, but the universal runner must work for ANY model
- Video gen models for 8GB VRAM: LTX-Video, CogVideoX-5B, Wan2.1-T2V-1.3B (small variant)
- Photo gen for 8GB VRAM: SDXL, FLUX-schnell, stable-diffusion-3.5-small
