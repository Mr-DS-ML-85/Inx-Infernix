# Infernix

**Modular AI Inference Engine** — Combining the simplicity of llama.cpp, the ease of Ollama, and the throughput of vLLM.

## Features

- **6 Backends**: Lite (CPU), Turbo (GPU), Hybrid (CPU+GPU), OpenVINO (Intel), Distributed (multi-node), MLX (Apple Silicon)
- **TurboQuant**: KV cache compression to 3.5 bits (4.5x reduction)
- **MoE Stackable**: DeepSeek-style sparsity-aware compression for MoE models (20x+ combined with TurboQuant)
- **DFlash Speculative Decoding** ⚠️ UNSTABLE: Block diffusion acceleration (experimental — use EAGLE-3 for production)
- **OLLM SSD Offload**: Run models larger than VRAM by streaming from NVMe SSD
- **Multimodal**: OCR, image gen, video gen, TTS, music gen, STT, embeddings, vision LMs
- **Multi-GPU**: Same GPU type (NVLink/PCIe), different GPU types (disaggregated), RDMA clusters
- **OpenAI/Ollama/Anthropic Compatible APIs**: Drop-in replacement for third-party apps
- **OOM Guard**: Automatic memory monitoring and model kill before OOM
- **SDK**: Python client and rust library for programmatic access

## Quick Start

# Start server (loads model + starts autonomous agent)
infernix serve --model Qwen/Qwen2.5-3B-Instruct

# Pull a model
infernix pull qwen2-7b

# Interactive chat
infernix run qwen2-7b



## API Endpoints

### OpenAI-Compatible

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Chat completion (with tool calling) |
| `/v1/completions` | POST | Text completion |
| `/v1/embeddings` | POST | Text embeddings |
| `/v1/images/generations` | POST | Image generation |
| `/v1/audio/transcriptions` | POST | Speech-to-text |
| `/v1/audio/speech` | POST | Text-to-speech |
| `/v1/videos/generations` | POST | Video generation |
| `/v1/music/generations` | POST | Music generation |
| `/v1/models` | GET | List installed models |
| `/v1/models/pull` | POST | Pull model from HuggingFace |
| `/v1/models/{id}` | DELETE | Remove model |

### Ollama-Compatible

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/tags` | GET | List models |
| `/api/generate` | POST | Text generation |
| `/api/chat` | POST | Chat completion |

### Anthropic-Compatible

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/messages` | POST | Anthropic Messages API |

### System

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/metrics` | GET | Engine metrics |
## CLI Reference

```bash
infernix serve [OPTIONS]          # Start API server
infernix pull <model>             # Download model from HuggingFace
infernix run <model>              # Interactive chat
infernix run-any <huggingface-id> # Run ANY HuggingFace model
infernix list                     # List installed models
infernix remove <model>           # Remove model
infernix inspect <model>          # Show model details
infernix bench <model>            # Run benchmarks



## Recommended Models (8GB VRAM)

| Task | Model | VRAM |
|------|-------|------|
| Text Gen | Qwen/Qwen2.5-3B-Instruct | 3GB |
| Image Gen | stabilityai/sd-turbo | 4GB |
| Video Gen | Wan-AI/Wan2.1-T2V-1.3B | 7GB |
| TTS | facebook/mms-tts-eng | 500MB |
| STT | openai/whisper-tiny | 500MB |
| Music | facebook/musicgen-small | 3GB |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | 200MB |
| OCR | PaddleOCR | CPU |
| Vision LM | Qwen/Qwen2-VL-2B-Instruct | 4GB |

## Building Standalone CLI

Infernix is pure rust —


| Platform | x86_64 | ARM64 |
|----------|--------|-------|
| Windows  | Yes    | Yes   |
| macOS    | Yes    | Yes (Apple Silicon via MLX) |
| Linux    | Yes    | Yes (Raspberry Pi, Jetson) |



