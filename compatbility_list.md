# Infernix Compatibility List

## Hardware Targets

| GPU | Architecture | Compute | FP8 | FP6 | FP4 | Best Quant |
|-----|-------------|---------|-----|-----|-----|------------|
| RTX 4060 8GB | Ada Lovelace | 8.9 | ✅ E4M3/E5M2 | ❌ | ❌ (software) | Q4_K_M / AWQ 4-bit |
| RTX 4070 12GB | Ada Lovelace | 8.9 | ✅ | ❌ | ❌ | AWQ 4-bit |
| RTX 4090 24GB | Ada Lovelace | 8.9 | ✅ | ❌ | ❌ | GPTQ/AWQ 4-bit |
| RTX 5090 32GB | Blackwell | 10.0 | ✅ | ✅ | ✅ NVFP4/MXFP4 | NVFP4 |
| B100 80GB | Blackwell | 10.0 | ✅ | ✅ | ✅ | NVFP4 |
| B200 192GB | Blackwell | 10.0 | ✅ | ✅ | ✅ | NVFP4 |

## Quantization Formats — Ada Lovelace Compatible

### Floating Point
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| FP32 | 32 | ✅ | Baseline |
| FP16 | 16 | ✅ | Standard inference |
| BF16 | 16 | ✅ | Ampere+ |
| FP8 E4M3 | 8 | ✅ | Ada Transformer Engine |
| FP8 E5M2 | 8 | ✅ | Ada Transformer Engine |
| NF4 | 4 | ✅ | QLoRA weight-only |
| FP4 | 4 | ✅ | Software emulation |

### Integer
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| INT8 / W8A8 | 8 | ✅ | Tensor Core |
| INT4 / W4A16 | 4 | ✅ | Tensor Core |
| INT3 | 3 | ✅ | Software |
| INT2 | 2 | ✅ | Software |
| INT1 / Binary | 1 | ✅ | BitNet |

### GPTQ
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| GPTQ 4-bit | 4 | ✅ | HuggingFace standard |
| GPTQ 3-bit | 3 | ✅ | Aggressive |
| GPTQ 2-bit | 2 | ✅ | Experimental |
| GPTQ 8-bit | 8 | ✅ | |
| GPTQ Groupwise 64/128 | 4 | ✅ | |

### AWQ
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| AWQ 4-bit | 4 | ✅ | vLLM best |
| AWQ Groupwise | 4 | ✅ | |

### EXL2/EXL3
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| EXL2 2-bit | 2 | ✅ | |
| EXL2 3-bit | 3 | ✅ | |
| EXL2 4-bit | 4 | ✅ | |
| EXL2 5-bit | 5 | ✅ | |
| EXL2 6-bit | 6 | ✅ | |
| EXL2 Mixed | 2-6 | ✅ | Variable per layer |
| EXL3 | 1.6-8 | ✅ | Trellis-based |

### GGUF K-quants
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| Q2_K | ~2.6 | ✅ | |
| Q3_K_S/M/L | ~3.x | ✅ | |
| Q4_0, Q4_1 | 4.0 | ✅ | |
| Q4_K_S, Q4_K_M | 4.5 | ✅ | Best quality/size |
| Q5_0, Q5_1 | 5.0 | ✅ | |
| Q5_K_S, Q5_K_M | 5.5 | ✅ | |
| Q6_K | 6.6 | ✅ | |
| Q8_0, Q8_1 | 8.0 | ✅ | |
| IQ1_S, IQ1_M | ~1.5 | ✅ | |
| IQ2_XS | ~2.25 | ✅ | |
| IQ3_XS | ~3.25 | ✅ | |
| IQ4_XS | ~4.25 | ✅ | |
  Q5_0
  Q6_K

### Research / Advanced
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| AQLM | 2 | ✅ | Codebook |
| QuIP / QuIP# | 2 | ✅ | Rotation |
| HIGGS | 3.5 | ✅ | Hadamard + Lloyd-Max |
| SpQR | 3.5 | ✅ | Sparse + quant |
| SqueezeLLM | 3.5 | ✅ | Dense + sparse |
| SVDQuant | 4.5 | ✅ | Low-rank |
| AutoRound | 4 | ✅ | SignSGD |
| SmoothQuant | 8 | ✅ | W+A |
| BitNet 1.58 | 1.58 | ✅ | Ternary |
| BitNet 1-bit | 1 | ✅ | Binary |

### KV Cache Quantization
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| TurboQuant 3-bit | 3.5 | ✅ | KV cache |
| TurboQuant 4-bit | 4.5 | ✅ | KV cache |
| KIVI 2-bit | 2 | ✅ | KV cache |
| KV FP16 | 16 | ✅ | |
| KV INT8 | 8 | ✅ | |
| KV FP8 | 8 | ✅ | |
| KV INT4 | 4 | ✅ | |

## Blackwell-Only Formats (RTX 5090+, B100, B200)
| Format | Bits | Status | Notes |
|--------|------|--------|-------|
| NVFP4 | 4 | ✅ | Best 4-bit accuracy |
| MXFP4 | 4 | ✅ | OCP standard |
| MXFP8 | 8 | ✅ | Microscaling |
| FP6 E3M2 | 6 | ✅ | MX block format |
| FP6 E2M3 | 6 | ✅ | MX block format |

---

## Technique Stackability — MoE Models

**DFlash, MLA, and MoE Stackable are DIFFERENT techniques:**

| Technique | Purpose | What it does |
|-----------|---------|--------------|
| **MLA** | KV cache architecture | Low-rank joint KV compression into latent vector — 92% KV reduction (ACL 2025). DeepSeek-V2/V3 native. MHA2MLA retrofit for Llama/Qwen. |
| **MoE Stackable** | VRAM compression | Tracks active experts, caches only active expert KV, stacks with TurboQuant |
| **TurboQuant** | KV cache compression | Compresses KV cache to 3-4 bits (PolarQuant + QJL, ICLR 2026) |
| **Flash Attention** | Attention speed | Online softmax, never materializes full attention matrix |
| **DFlash** ⚠️ UNSTABLE | Inference speed | Block diffusion speculative decoding, 6x acceleration (arXiv:2602.06036). EXPERIMENTAL — known instability issues. Use EAGLE-3 instead for production. |

### Stacking on MoE Models (DeepSeek-V3, Mixtral, etc.)

**MLA + MoE Stackable + TurboQuant + FlashAttention = 200x+ VRAM reduction:**

```
MLA:            Low-rank KV compression = 92% reduction (12.5x smaller KV cache)
MoE Stackable:  Only cache KV for 8/256 active experts = 32x sparsity
TurboQuant:     Compress remaining KV to 3-4 bits = 4.6x compression
Flash Attention: Never materialize attention matrix = O(n) memory
Combined:       12.5x * 32x * 4.6x = ~1,840x compression on MoE KV cache
```

**DFlash adds SPEED (not VRAM reduction):**
```
DFlash:         6x faster generation via speculative decoding (arXiv:2602.06036)
Stacks with:    MLA + MoE Stackable + TurboQuant + Flash Attention
```

### Full Stack for MoE Models
```
Model: DeepSeek-V3 (671B total, 37B active, 256 experts, 8 active)
Hardware: RTX 4060 8GB (Ada) or RTX 5090 32GB (Blackwell)

Architecture:   MLA native (12.5x KV compression via low-rank latent)
Weight quant:   AWQ 4-bit (8x reduction)
KV cache:       MoE Stackable (32x sparsity) + TurboQuant 4-bit (4.6x)
Attention:      Flash Attention (O(n) memory)
Speculative:    DFlash (6x speed)

Total VRAM:     ~1-3GB for 671B model (with OLLM SSD offload)
```

### Technique × Model Type Matrix

| Technique | LLM | VLM | OCR | Image Gen | Video Gen | TTS | Music | STT | Embeddings | CNN |
|-----------|-----|-----|-----|-----------|-----------|-----|-------|-----|------------|-----|
| Flash Attention | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| MLA | ✅ | ✅ | ⚠️ | ❌ | ❌ | ⚠️ | ⚠️ | ⚠️ | ❌ | ❌ |
| TurboQuant (KV) | ✅ | ✅ | ❌ | ❌ | ❌ | ⚠️ | ❌ | ❌ | ❌ | ❌ |
| MoE Stackable | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| DFlash | ✅ | ✅ | ❌ | ❌ | ❌ | ⚠️ | ❌ | ❌ | ❌ | ❌ |

**Key insight:** MLA/TurboQuant/DFlash/MoE Stackable all need autoregressive KV-cache generation loop. MLA is architecture-level (low-rank decomposition), TurboQuant is runtime-level (quantization). Flash Attention only needs attention matrix → works on almost everything with transformers.

---

## Model Format Support

| Container | Status | Notes |
|-----------|--------|-------|
| GGUF | ✅ | Universal, CPU+GPU, single file |
| SafeTensors | ✅ | HuggingFace standard |
| PyTorch .bin | ⚠️ | Legacy, security risk |
| GGML | ❌ | Deprecated, replaced by GGUF |

---

## Backend Support

| Backend | Status | Hardware |
|---------|--------|----------|
| CPU (Lite) | ✅ | x86_64, aarch64 |
| CUDA (Turbo) | ✅ | NVIDIA GPU |
| OpenVINO | ⚠️ | Intel CPU/GPU/NPU |
| MLX | ⚠️ | Apple Silicon |
| Distributed | ✅ | Multi-GPU, multi-node |
| RDMA/InfiniBand | ✅ | High-bandwidth interconnect |
| SoftRDMA | ✅ | Software RDMA over Ethernet |
| OLLM SSD | ✅ | NVMe offload |



Full practical list of common quantization formats
1) Floating-point formats
FP32: Standard 32-bit float, baseline precision.

FP16: 16-bit float, very common for inference.

BF16: 16-bit brain float, same storage as FP16 but different exponent/mantissa tradeoff.

TF32: NVIDIA tensor-core format, mainly for accelerated matmul, not a storage format for model weights.

FP8 E4M3: 8-bit floating point, popular on newer accelerators.

FP8 E5M2: Another 8-bit float variant, often used for different stability/performance tradeoffs.

MXFP8: Mixed FP8 variants used in some newer hardware/software stacks.

2) Integer quantization formats
INT8 / W8A8: 8-bit weights and activations.

INT8 weight-only: Weights are 8-bit, activations stay FP16/BF16.

INT4 / W4A16: 4-bit weights, higher-precision activations.

INT4 / W4A8: 4-bit weights and 8-bit activations.

INT2: 2-bit quantization, very aggressive and usually accuracy-sensitive.

INT1 / binary quantization: Extremely aggressive, mostly research-level for LLMs.

3) GPTQ-style formats
GPTQ 4-bit: Post-training quantization optimized for weight-only compression.

GPTQ 3-bit: Less common, more aggressive.

GPTQ 2-bit: Rare, experimental, accuracy drops sharply.

GPTQ groupwise variants: Uses per-group scaling, often reported as 128-group, 64-group, etc.

4) AWQ-style formats
AWQ 4-bit: Activation-aware weight quantization, very popular for LLM inference.

AWQ groupwise variants: Different group sizes and scale layouts.

AWQ + smooth scaling variants: Often combined with calibration tricks for better quality.

5) GGUF / llama.cpp-style formats
These are some of the most common practical local inference formats.

Q8_0

Q8_1

Q6_K

Q5_0

Q5_1

Q4_0

Q4_1

Q4_K

Q4_K_M

Q4_K_S

Q3_K

Q3_K_M

Q3_K_S

Q2_K

IQ4_XS

IQ3_XS

IQ2_XS

IQ1_S

IQ1_M

6) EXL2 / EXLlama-style formats
EXL2 2-bit

EXL2 3-bit

EXL2 4-bit

EXL2 5-bit

EXL2 6-bit

EXL2 mixed-bit: Different layers use different bit widths.

7) Research / ultra-low-bit formats
NF4: NormalFloat4, common in QLoRA and training workflows.

FP4

HQQ 2-bit / 3-bit / 4-bit

AQLM

SpQR

ZeroQuant

SmoothQuant

QuaRot

SqueezeLLM

BitNet-style 1.58-bit / 2-bit variants

8) Activation and KV-cache quantization
These are not always weight formats, but they matter a lot for VRAM.

INT8 activations

INT4 activations

FP8 activations

KV cache FP16

KV cache INT8

KV cache FP8

KV cache INT4 in some experimental systems

What matters most for your engine
For a Rust inference engine, the most practical formats are usually:

FP16 / BF16

INT8

GGUF Q4/Q5/Q6/Q8 family

AWQ 4-bit

GPTQ 4-bit

EXL2

FP8 if your target hardware supports it well

Best choice for 32x VRAM reduction
If you want something close to 32× smaller than FP32, the realistic options are:

4-bit quantization for the model weights, plus

KV-cache quantization, plus

possibly offloading or paged attention

That means formats like:

Q4_K_M

AWQ 4-bit

GPTQ 4-bit

EXL2 4-bit or mixed 4/5-bit

NF4 / FP4 in some workflows

Rust angle
If you’re writing this in Rust, the most implementable path is usually:

support GGUF parsing + Q4/Q5/Q8 family

optionally add GPTQ/AWQ loaders

expose FP16/BF16/FP8/INT8 compute paths

add KV-cache quantization later for extra VRAM savings

Practical recommendation
If you want the shortest sane shortlist, use this:

FP32

FP16

BF16

FP8 E4M3

FP8 E5M2

INT8

GPTQ 4-bit

AWQ 4-bit

GGUF Q8_0

GGUF Q6_K

GGUF Q5_1

GGUF Q4_K_M

GGUF Q3_K_M

GGUF Q2_K

EXL2 mixed-bit

NF4

FP4

That covers the formats you’re most likely to actually meet in the wild.


Here’s a practical breakdown of the major AI model categories, the architectures they usually use, and the model formats commonly used for training, inference, quantization, and deployment.

---

# AI Model Formats (Used Across Almost Everything)

These formats are shared across OCR, VLMs, TTS, diffusion models, etc.

| Format                  | Purpose                    | Best For                | Notes                    |
| ----------------------- | -------------------------- | ----------------------- | ------------------------ |
| `safetensors`           | Safe tensor storage        | Training + HF ecosystem | Most common today        |
| `PyTorch .bin/.pt/.pth` | Native PyTorch checkpoints | Research/training       | Can execute Python code  |
| `GGUF`                  | Quantized local inference  | llama.cpp/Ollama        | CPU/GPU optimized        |
| `ONNX`                  | Cross-platform deployment  | Production/mobile/edge  | Stores computation graph |
| `TensorRT Engine`       | NVIDIA optimized runtime   | Fast inference          | GPU-specific             |
| `MLX`                   | Apple Silicon optimized    | Mac inference           | Apple ecosystem          |
| `GGML`                  | Older llama.cpp format     | Legacy local inference  | Mostly replaced by GGUF  |
| `CoreML`                | Apple deployment           | iPhone/iPad/Mac         | Mobile inference         |
| `TFLite`                | TensorFlow Lite            | Android/edge            | Embedded devices         |
| `OpenVINO IR`           | Intel optimized            | Intel CPUs/NPUs         | Enterprise/edge          |

GGUF is optimized for local quantized inference, while ONNX stores the full computation graph for deployment portability. ([AI Wiki][1])

---

# 1. OCR (Optical Character Recognition)

## Common Architectures

### CNN + RNN + CTC (Classic OCR)

Old but lightweight.

Pipeline:

* CNN → extract visual features
* BiLSTM/RNN → sequence modeling
* CTC loss → text decoding

Examples:

* CRNN
* PaddleOCR classic
* Tesseract LSTM

---

### Transformer OCR

Modern OCR mostly uses Transformers + Vision Encoders.

Architecture:

* Vision Transformer (ViT)
* Encoder-decoder transformer
* Attention-based text generation

Examples:

* TrOCR
* Donut
* Nougat
* GOT-OCR
* GLM-OCR

---

### VLM-Based OCR

Newest generation.

Architecture:

* Vision encoder
* Cross-modal projector/Q-former
* LLM decoder

Examples:

* Qwen2.5-VL OCR
* Nanonets-OCR-s
* GLM-OCR

Modern OCR models increasingly use VLM architectures instead of traditional OCR pipelines. ([Reddit][2])

## OCR Formats

Common:

* safetensors
* ONNX
* TensorRT
* GGUF (experimental/smaller OCR/VLMs)
* OpenVINO

---

# 2. Image Generation Models

## Main Architectures

### Diffusion Models (Dominant Today)

Pipeline:
Noise → denoising steps → image

Architectures:

* U-Net
* DiT (Diffusion Transformer)
* VAE
* CLIP/T5 text encoder

Examples:

* Stable Diffusion
* SDXL
* Flux
* Imagen
* Kandinsky

---

### Diffusion Transformer (DiT)

Replacing U-Net gradually.

Examples:

* Flux
* Sora-style systems
* PixArt
* SD3

---

### Autoregressive Image Models

Generate image tokens like text.

Examples:

* DALL·E
* Chameleon
* Emu

---

### GANs (Older)

Still used for:

* super-resolution
* face generation
* upscaling

Examples:

* StyleGAN
* ESRGAN

## Image Gen Formats

| Format      | Common Use                     |
| ----------- | ------------------------------ |
| safetensors | Standard HF diffusion          |
| ckpt        | Older Stable Diffusion         |
| ONNX        | Production                     |
| TensorRT    | Fast NVIDIA inference          |
| GGUF        | Experimental diffusion support |
| CoreML      | Apple deployment               |

---

# 3. Video Generation

## Architectures

### Diffusion Video Models

Current dominant approach.

Architecture:

* Spatio-temporal diffusion
* 3D U-Net
* Video DiT

Examples:

* Sora
* Wan
* LTX Video
* Stable Video Diffusion
* Kling

---

### Autoregressive Video Transformers

Treat video as tokens.

Examples:

* VideoPoet
* Genie
* Emu Video

---

### Image-to-Video Pipelines

Very common open-source workflow.

Pipeline:
Text → image → motion module

Examples:

* AnimateDiff
* SVD
* WAN I2V

Open-source video systems commonly chain T2I + I2V modules. ([Reddit][3])

## Video Formats

Mostly:

* safetensors
* ONNX
* TensorRT
* Diffusers pipelines
* ComfyUI workflows

---

# 4. TTS (Text-to-Speech)

## Architectures

### Tacotron Family

Classic neural TTS.

Pipeline:
Text → mel spectrogram → vocoder

Examples:

* Tacotron2
* FastSpeech

---

### VITS (Very Popular)

End-to-end TTS.

Combines:

* Variational inference
* GAN vocoder
* Flow-based decoding

Examples:

* VITS
* YourTTS

---

### Transformer TTS

Modern large-scale TTS.

Examples:

* Bark
* Fish Speech
* Qwen3-TTS
* CosyVoice
* Orpheus

---

### Codec-based Audio LLMs

Audio tokens like language tokens.

Architecture:

* EnCodec/SoundStream tokenizer
* Transformer decoder

Examples:

* Bark
* VALL-E
* SpeechGPT

Recent open-source TTS models increasingly use multimodal/audio-token architectures. ([Reddit][4])

## TTS Formats

| Format      | Usage                |
| ----------- | -------------------- |
| safetensors | Main HF format       |
| ONNX        | Real-time deployment |
| GGUF        | Emerging for audio   |
| TensorRT    | Fast streaming       |
| TorchScript | Production PyTorch   |

---

# 5. Music Generation

## Architectures

### Transformer Token Models

Music treated like language.

Examples:

* MusicGen
* Suno-like systems
* ACE-Step

---

### Diffusion Audio Models

Generate waveforms/spectrograms.

Examples:

* Stable Audio
* AudioLDM

---

### Codec LM Audio Models

Compressed audio tokens.

Pipeline:
Audio codec → token transformer

Examples:

* MusicLM
* AudioCraft

## Music Formats

Mostly:

* safetensors
* ONNX
* TorchScript
* TensorRT

---

# 6. STT (Speech-to-Text / ASR)

## Architectures

### Encoder-Decoder Transformers

Examples:

* Whisper
* Canary
* SeamlessM4T

---

### CTC-Based Models

Examples:

* wav2vec2
* DeepSpeech

---

### Transducer Models (RNN-T)

Used for streaming ASR.

Examples:

* Google streaming ASR
* NVIDIA Parakeet

## STT Formats

| Format      | Notes              |
| ----------- | ------------------ |
| ONNX        | Very common        |
| TensorRT    | Real-time          |
| safetensors | HF training        |
| OpenVINO    | CPU deployment     |
| GGUF        | Experimental/local |

---

# 7. Embedding Models

## Architectures

### Transformer Encoders

Most common.

Examples:

* BERT
* E5
* BGE
* GTE
* jina-embeddings

---

### Dual Encoder / Siamese Networks

Used for:

* semantic search
* retrieval
* RAG

---

### Contrastive Learning Models

Examples:

* CLIP
* SigLIP

## Embedding Formats

Mostly:

* ONNX
* safetensors
* TensorRT
* GGUF (embedding-only inference)

---

# 8. Vision Language Models (VLMs)

## Core Architectures

### Vision Encoder + LLM

Most common design.

Pipeline:
Image → vision encoder → projector/Q-former → LLM

Components:

* ViT/SigLIP/CogVLM encoder
* Q-former/projector
* LLM decoder

Examples:

* Qwen2.5-VL
* LLaVA
* InternVL
* DeepSeek-VL2
* GPT-4o-style systems

VLMs commonly combine ViT vision encoders with LLM backbones and cross-modal adapters. ([IBM][5])

---

### Cross-Attention VLMs

Examples:

* BLIP
* Flamingo
* Kosmos

---

### Unified Multimodal Transformers

Single network processes everything.

Examples:

* GPT-4o
* Gemini
* Chameleon

GPT-4o-style systems use unified multimodal architectures instead of separate pipelines. ([IBM][5])

## VLM Formats

| Format       | Notes                   |
| ------------ | ----------------------- |
| safetensors  | Main open-source format |
| GGUF         | Growing support         |
| ONNX         | Production              |
| TensorRT-LLM | NVIDIA inference        |
| MLX          | Apple Silicon           |
| OpenVINO     | Intel                   |

---

# Architecture Trends (2026)

| Domain     | Old             | Current Direction            |
| ---------- | --------------- | ---------------------------- |
| OCR        | CNN+RNN         | VLM OCR                      |
| Image Gen  | U-Net diffusion | DiT                          |
| Video Gen  | Frame GANs      | Video diffusion transformers |
| TTS        | Tacotron        | Audio token LLMs             |
| STT        | CTC/RNN         | Multimodal transformers      |
| Embeddings | BERT            | Contrastive encoders         |
| VLMs       | Cross-attention | Unified multimodal models    |

---

# If You’re Building an Inference Engine (like your Infernix)

These formats matter most:

| Task                       | Best Formats           |
| -------------------------- | ---------------------- |
| Local CPU inference        | GGUF                   |
| GPU production             | TensorRT               |
| Cross-platform serving     | ONNX                   |
| Hugging Face compatibility | safetensors            |
| Apple Silicon              | MLX                    |
| Edge/mobile                | TFLite/CoreML/OpenVINO |

For your architecture goals (TurboQuant + Stackable + vLLM + llama.cpp style engine), supporting:

* GGUF
* safetensors
* ONNX
* TensorRT
* MLX

would cover almost the entire modern open-source ecosystem.

And for multimodal support:

* Vision encoders (ViT/SigLIP)
* Audio tokenizers (EnCodec/SoundStream)
* Diffusion schedulers
* Q-formers/projectors

are becoming as important as the LLM runtime itself.

[1]: https://aiwiki.ai/wiki/safetensors?utm_source=chatgpt.com "Safetensors | AI Wiki"
[2]: https://www.reddit.com/r/LocalLLaMA/comments/1r8d4iq/model_support_glmocr_by_ngxson_pull_request_19677/?utm_source=chatgpt.com "model: support GLM-OCR by ngxson · Pull Request #19677 · ggml-org/llama.cpp"
[3]: https://www.reddit.com/r/LLMDevs/comments/1nlqz20?utm_source=chatgpt.com "Open Sourced My AI Video Generation Project"
[4]: https://www.reddit.com/r/LocalLLM/comments/1ssejd5/ultimate_list_best_open_source_models_for_coding/?utm_source=chatgpt.com "Ultimate List: Best Open Source Models for Coding, Chat, Vision, Audio & More"
[5]: https://www.ibm.com/think/topics/vision-language-models?utm_source=chatgpt.com "What Are Vision Language Models (VLMs)? | IBM"


OCR
OCR is usually split into text detection and text recognition. Detection commonly uses CNN backbones with necks like FPN and a head for boxes or masks, while recognition often uses a preprocessor, backbone, encoder, decoder, and sometimes a language model fuser.

Common OCR architectures:

Detection: DBNet, PANet, PSENet, FCENet, Mask R-CNN-style detectors.

Recognition: CRNN, SAR, MASTER, NRTR, ABINet, RobustScanner.

Common model formats:

PyTorch checkpoints: .pth, .pt.

TensorFlow/SavedModel: SavedModel directory.

ONNX for cross-runtime deployment.

OpenVINO / TensorRT / CoreML / TFLite for edge or optimized inference.

For OCR text systems specifically, some projects also store vocab/converter metadata alongside the weights.

Image generation
Modern image gen is dominated by diffusion, with older GAN and VAE/VQ-VAE families still important. Text-to-image systems often combine transformer components with diffusion or latent-space compression.

Common image generation architectures:

Diffusion: Stable Diffusion-style latent diffusion, Imagen-like cascades, GLIDE-like systems.

GANs: StyleGAN, BigGAN, Pix2Pix, CycleGAN, SPADE.

Transformer + VQ-VAE/VQGAN hybrids: DALL-E-like approaches.

Common model formats:

.safetensors for diffusion/transformer weights.

.ckpt / .pth for older checkpoint-based releases.

ONNX for deployment conversion.

Sometimes paired with separate tokenizer, text encoder, and scheduler/config files in diffusion pipelines.

Video generation
Video gen often extends diffusion into time, or uses tokenized video representations with transformers. A common pattern is compressed latent/video tokens plus a generative backbone predicting future frames or latent tokens.

Common video generation architectures:

Diffusion-based video models for high-quality frame synthesis and temporal consistency.

Transformer/GPT-like token predictors over compressed video latents.

VQ-VAE + transformer stacks for discrete video token generation.

Large multimodal/video foundation models often combine diffusion, transformers, and temporal attention.

Common model formats:

.safetensors, .pt, .pth for weights.

Sharded checkpoint folders for large models.

ONNX is less common for full video generators but appears in some components.

Config files usually matter a lot because video models are often multi-part pipelines.

TTS
Text-to-speech usually has a text analysis stage, an acoustic model, and a vocoder. Architectures range from autoregressive models to non-autoregressive, flow-based, GAN-based, VAE-based, and diffusion-based systems.

Common TTS architectures:

Autoregressive: Tacotron 1/2, TransformerTTS, DeepVoice 3.

Non-autoregressive: FastSpeech 1/2.

Flow-based: Glow-TTS.

GAN vocoders: HiFi-GAN, MelGAN, WaveGAN.

Diffusion-based: Grad-TTS, DiffWave, WaveGrad.

End-to-end hybrids: VITS, NaturalSpeech.

Common model formats:

Checkpoints: .pth, .pt, .ckpt.

ONNX for inference export.

Some TTS toolkits use separate files for acoustic model, vocoder, speaker embeddings, and config YAML/JSON.

Music generation
Music gen is usually transformer-based, diffusion-based, or token-sequence based over audio/music codecs. The field often mirrors language modeling, except the tokens represent audio units or symbolic music events.

Common music generation architectures:

Autoregressive transformers over music tokens.

Diffusion models for audio/music waveform or latent generation.

Audio token models using codec tokenizers plus sequence models.

Symbolic music models using transformer/RNN/encoder-decoder backbones.

Common model formats:

.safetensors, .pt, .pth.

Codec/tokenizer files separate from the generator.

ONNX for deployment is possible, but less common for large music models.

STT
Speech-to-text is usually encoder-decoder or CTC-based, with newer systems using transformer or conformer-style encoders. The modern trend is toward large multilingual ASR models with stronger sequence modeling.

Common STT architectures:

CTC models with CNN/RNN/Transformer encoders.

Encoder-decoder seq2seq ASR.

Conformer-based ASR.

Whisper-like transformer encoder-decoder systems.

Common model formats:

.pt, .pth, .ckpt.

ONNX, especially for deployment and streaming inference.

TensorRT / OpenVINO / TFLite for optimized runtime.

Embeddings
Embedding models map text, images, audio, or multimodal inputs into dense vectors. Architectures depend on modality, but transformers and dual-encoder setups dominate for text and multimodal embeddings.

Common embedding architectures:

Text: BERT-style encoders, transformer sentence encoders, dual-encoder retrieval models.

Image: CNNs, ViTs, CLIP image towers.

Audio: Wav2Vec 2.0, VGGish, OpenL3-style encoders.

Multimodal: CLIP-style contrastive dual encoders.

Common model formats:

.safetensors, .pt, .pth.

ONNX for serving embeddings.

Sometimes quantized GGUF/GGML-like formats appear for text encoders, but that is less standard for pure embedding models.

Vision LMs
Vision-language models usually pair a vision encoder with a language model, often through a projector, cross-attention layers, or a multimodal adapter. The core design is either dual-tower contrastive, encoder-decoder, or LLM-with-vision-adapter.

Common vision-LM architectures:

CLIP-style dual encoders for contrastive alignment.

BLIP/Flamingo/LLaVA-style vision encoder + projector + LLM.

Encoder-decoder multimodal transformers.

Larger agentic vision LMs often use frozen vision backbones plus an instruction-tuned LLM.

Common model formats:

.safetensors is very common.

Hugging Face shard checkpoints (model-00001-of-000xx.safetensors).

.bin still appears in older repos.

Quantized inference formats may include GGUF for LLM backbones, but the vision adapter often stays in standard checkpoint form.

Practical format guide
If you want the shortest rule of thumb:

Training/checkpoint world: .pth, .pt, .ckpt.

Safer distribution format: .safetensors.

Cross-framework deployment: ONNX.

Edge/mobile: TensorRT, OpenVINO, TFLite, CoreML.

Large multimodal pipelines: several files, not one model file, because tokenizer, scheduler, vocoder, or adapter pieces are separate.

A useful pattern
For almost every family, the architecture defines the model class, while the format defines how you ship or run it. For example, a diffusion image model might be a U-Net + text encoder + VAE architecture, but the release could be a .safetensors checkpoint plus config files and a tokenizer.

Would you like me to turn this into a single comparison table with columns for task, common architectures, and best deployment formats?