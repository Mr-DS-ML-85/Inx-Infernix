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

Would you like me to turn this into
 a single comparison table with columns for task, common architectures, and best deployment formats?

---

# HuggingFace Model Support — "Run any HF LLM"  (researched 2026-06)

## How llama.cpp and vLLM actually achieve broad coverage

Neither tool "runs any model" by magic. They both dispatch on the
`architectures` field in the model's `config.json`:

- **vLLM** maps `architectures[0]` (e.g. `Qwen2ForCausalLM`) to a Python module
  that builds the graph from `config.json` hyperparameters. It supports **200+**
  HF architectures. If the class isn't registered → not supported.
- **llama.cpp** does the same in two stages: `convert_hf_to_gguf.py` reads
  `config.json` + safetensors and writes a **GGUF** file with a `general.architecture`
  key; at runtime `llama.cpp` dispatches on that key to a C++ graph builder.

**Practical conclusion for Infernix:** "100% of HF LLMs" = (a) a `config.json`
architecture-dispatch table, plus (b) a safetensors/GGUF tensor loader, plus
(c) a chat-template renderer. The realistic plan is to **copy the llama.cpp model
list + vLLM config mapping**: implement a generic decoder-only graph parameterized
by `config.json`, and special-case only the families that deviate.

## Decoder-only LLM architectures to target (from vLLM registry)

Tier 1 (must-have, covers ~90% of real usage — all are standard pre-norm
decoder + RoPE + GQA/MHA + SwiGLU, differing only in hyperparameters/bias/norm):

| Arch class | Family | Notes vs Llama baseline |
|---|---|---|
| `LlamaForCausalLM` | Llama 2/3/3.1/3.2, TinyLlama, Vicuna | baseline (no bias, RMSNorm, SwiGLU) |
| `Qwen2ForCausalLM` | Qwen2/2.5 | **QKV bias = yes**, tied embeds (small), RoPE θ=1e6 |
| `Qwen3ForCausalLM` | Qwen3 dense | **q/k RMSNorm (per-head)**, no QKV bias |
| `MistralForCausalLM` | Mistral, OpenHermes | sliding-window attn (optional) |
| `MixtralForCausalLM` | Mixtral 8x7B/8x22B | **MoE** (8 experts, top-2) |
| `Qwen2MoeForCausalLM`, `Qwen3MoeForCausalLM` | Qwen MoE | MoE + shared expert |
| `Gemma2ForCausalLM`, `Gemma3ForCausalLM` | Gemma 2/3 | **logit soft-cap**, pre+post norm, GeGLU, embed scale |
| `Phi3ForCausalLM` | Phi-3/3.5 | fused qkv + gate_up packing |
| `DeepseekV2/V3ForCausalLM` | DeepSeek V2/V3 | **MLA** + fine-grained MoE |
| `GraniteForCausalLM` | IBM Granite | residual/attn/embed multipliers |
| `StableLmForCausalLM`, `Starcoder2ForCausalLM`, `Olmo2ForCausalLM`, `CohereForCausalLM`, `MiniCPMForCausalLM`, `InternLM2ForCausalLM`, `SmolLM3ForCausalLM`, `ExaoneForCausalLM`, `NemotronForCausalLM` | various | mostly Llama-shaped with small tweaks |

Tier 2 (different compute graph — need dedicated code):
`MambaForCausalLM`, `Mamba2ForCausalLM`, `JambaForCausalLM`, `FalconH1ForCausalLM`,
`Zamba2ForCausalLM`, `RWKV*`, `Plamo2ForCausalLM`, `Qwen3NextForCausalLM`,
`KimiLinearForCausalLM`, `MiniMaxM1/M2` (linear/SSM/hybrid attention).

Full vLLM list (reference): AfmoeForCausalLM, AquilaForCausalLM, ArceeForCausalLM,
ArcticForCausalLM, BaiChuanForCausalLM, Bailing*MoE*, BambaForCausalLM, BloomForCausalLM,
ChatGLMForConditionalGeneration, Cohere/Cohere2*, DbrxForCausalLM, DeciLMForCausalLM,
Deepseek/V2/V3/V4, Dots1, Ernie4_5(+Moe), Exaone(+4/MoE), Falcon(+Mamba/H1),
Gemma/2/3/3n, Glm/Glm4(+Moe), GPT2, GPTBigCode, GPTJ, GPTNeoX, GptOss, Granite(+Moe*),
Grok1, HunYuan(Dense/MoE), InternLM/2/3, Jais(+2), Jamba, Lfm2(+Moe), Llama,
Mamba/2, MiMo(+V2), MiniCPM/3, MiniMax*, Mistral(+Large3), Mixtral, MPT, Nemotron(+H),
Olmo/2/3(+e/Hybrid), OPT, Orion, Ouro, Pangu*, Phi/3(+MoE), Persimmon, Plamo2/3,
QWenLMHeadModel, Qwen2/3(+Moe/Next), RWForCausalLM, Seed-OSS, Solar, StableLm,
Starcoder2, Step1/3p5, TeleChat2/3, TeleFLM, Xverse, Zamba2, SmolLM3.

## Chat templates (the "it doesn't have chat templates" problem)

A chat template is a **Jinja2** string that turns `[{role, content}, ...]` into the
exact token stream the model was tuned on. Where it lives:

- **HF repo:** `tokenizer_config.json -> "chat_template"` (Jinja string).
- **GGUF:** metadata key `tokenizer.chat_template` (llama.cpp copies it during conversion).

How the big engines handle it:
- **llama.cpp** ships **`minja`** (a minimal, dependency-free Jinja engine, header-only)
  to render the model's own template at runtime. If absent, it auto-detects ~30 known
  templates (chatml, llama2, llama3, gemma, mistral-v1/v3/v7, phi3, deepseek, command-r,
  zephyr, …) by string-matching, else falls back to ChatML.
- **vLLM** renders the HF `chat_template` with real Jinja2; `--chat-template` overrides.

**Plan for Infernix (copy this exactly):**
1. Read `tokenizer.chat_template` from GGUF metadata (or `tokenizer_config.json` for
   safetensors). Render with a small Jinja engine (Rust: `minijinja` crate ~= minja).
2. If no template: detect family from `general.architecture` / special tokens and use
   a built-in (ChatML default — already the safest universal fallback).
3. Expose `--template <name|path>` and `--system` overrides (already partially present
   in `infernix run`).
4. `raw`/completion mode: no template, feed text verbatim.

## Tensor/format ingestion plan

| Source | Path to support |
|---|---|
| GGUF (any quant in tables above) | already the native path — extend quant kernels |
| HF safetensors (fp16/bf16) | add a safetensors loader -> keep fp16; arch-dispatch on `config.json` |
| HF safetensors (GPTQ/AWQ) | parse `quantization_config` in `config.json`, add GPTQ/AWQ unpack |
| `.bin`/`.pt` (pickle) | discouraged (code-exec risk); recommend convert-to-GGUF first |

> NOTE (2026-06 status): the GGUF decode path exists but currently produces
> **incorrect logits** (garbage generation). Broad HF model support is only
> meaningful after the forward-pass math is verified correct against a reference
> (llama.cpp / HF) on at least one model (Qwen2.5-0.5B). Fix correctness -> then
> widen architecture coverage using the dispatch table above.

 SafeTensors
.safetensors
Container	FP32/BF16/FP16	active	All	HuggingFace default. Safe (no pickle exec). All major HF models ship this.
GGUF
.gguf
Container	1.5–8 bit	active	CPU·GPU·Metal·Vulkan·ROCm	Single-file container. Bundles weights+tokenizer+metadata. llama.cpp standard.
GGML
.bin (ggml)
Container	4–8 bit	deprecated	CPU·GPU	Deprecated Aug 2023. Replaced by GGUF. No modern tool supports it.
PyTorch Pickle
.bin / .pt / .pth
Container	FP32/FP16	legacy	CUDA·CPU	Legacy HuggingFace format. Pickle = code execution risk. Migrate to SafeTensors.
ONNX
.onnx
Container	FP32/FP16/INT8	active	CPU·CUDA·ROCm·DirectML·CoreML·QNN	Open standard. ONNX Runtime supports 10+ execution providers.
TorchScript
.pt (scripted)
Container	FP32/FP16	active	CPU·CUDA	PyTorch traced/scripted model. No Python dependency at runtime.
TF SavedModel
dir/saved_model.pb
Container	FP32/FP16	active	CPU·GPU·TPU	TensorFlow 2.x primary format. Includes compute graph + weights.
TF GraphDef
.pb (frozen)
Container	FP32	legacy	CPU·GPU	TF 1.x frozen graph. Older pipelines. Largely replaced by SavedModel.
TFLite
.tflite
Container	FP32/FP16/INT8/INT4	active	Mobile·Edge·CPU	Mobile/edge inference. Supports INT8 quantization via post-training.
OpenVINO IR
.xml + .bin
Container	FP32/FP16/INT8	active	Intel CPU·GPU·VPU·NPU	Intel's intermediate representation. 3× CPU speedup over PyTorch.
CoreML
.mlpackage / .mlmodel
Container	FP32/FP16/INT8/INT4	active	Apple Silicon·iOS·macOS	Apple Neural Engine + ANE. Required for iOS/macOS App Store deployment.
ExecuTorch
.pte
Container	FP32/FP16/INT8/INT4	active	Mobile·MCU·Edge	PyTorch edge runtime. Targets iOS, Android, embedded MCUs. QLoRA export supported.
NCNN
.bin + .param
Container	FP32/FP16/INT8	active	ARM·x86·Vulkan	Tencent's mobile-first framework. No dependencies, Vulkan GPU support.
MNN
.mnn
Container	FP32/FP16/INT8	active	ARM·x86·CUDA·Metal	Alibaba's mobile neural network. Used in Taobao, Tmall.
PaddlePaddle
.pdmodel + .pdiparams
Container	FP32/FP16/INT8	active	CPU·GPU·XPU	Baidu's framework. Required for models trained in Paddle ecosystem.
MLC LLM
mlc-chat-config.json + weight shards
Container	4–8 bit	active	CUDA·Metal·Vulkan·WebGPU	ML Compilation for LLMs. Targets WebGPU, iOS, Android, desktop.
Flax/JAX
.msgpack / orbax ckpt
Container	BF16/FP32	active	TPU·GPU·CPU	Google's JAX-based format. Used by PaLM, Gemma research checkpoints.
TF.js
model.json + shards
Container	FP32/FP16/INT8	active	Browser·Node.js	TensorFlow.js for in-browser inference. Sharded weights + manifest JSON.
FP32
float32
Precision	32	active	All	Full precision. Training standard. 4 bytes/param. Rare for LLM inference in 2026.
TF32
tf32
Precision	19 (effective)	active	NVIDIA Ampere+	Tensor Float 32. Same dynamic range as FP32, FP16 mantissa. Default on A100/H100.
BF16
bfloat16
Precision	16	active	NVIDIA·AMD·TPU·Intel·Apple	Brain Float 16. Wide dynamic range. Inference standard 2024+. Near-lossless vs FP32.
FP16
float16
Precision	16	active	All CUDA·Metal·ROCm	Half precision. 2 bytes/param. Narrower range than BF16; can overflow on very large models.
FP8 E4M3
float8_e4m3fn
Precision	8	active	NVIDIA H100·H200·Blackwell	1 byte/param. High dynamic range variant. Preferred for activations. ~BF16 quality.
FP8 E5M2
float8_e5m2
Precision	8	active	NVIDIA H100·H200·Blackwell	1 byte/param. Higher range, lower precision. Used for gradients in training.
FP4 / NVFP4
float4 / nvfp4
Precision	4	active	NVIDIA Blackwell (B100/B200)	0.5 bytes/param. NVIDIA's FP4 for Blackwell tensor cores. TensorRT-LLM + TorchAO.
NF4
nf4 (NormalFloat)
Precision	4	active	CUDA	4-bit NormalFloat. Optimally quantizes normally-distributed weights. Foundation of QLoRA.
INT8
int8
Precision	8	active	All	1 byte/param. 50% VRAM vs FP16. Used in LLM.int8(), SmoothQuant, QQQ.
INT4
int4
Precision	4	active	CUDA·CPU·Metal	0.5 bytes/param. 4× compression. Used in GPTQ, AWQ, TorchAO, BitsAndBytes.
INT2
int2
Precision	2	experimental	Specialized	Extreme compression. Used in AQLM, QuIP#. Quality degrades noticeably on small models.
INT1 / Binary
int1 / binary
Precision	1	experimental	Specialized	1-bit weights. BitNet b1.58 (1.58 bits avg). Requires purpose-built hardware kernels.
MXFP8
mx_fp8
Precision	8	active	NVIDIA SM100+·Future HW	OCP Microscaling FP8. Block-shared exponent (32 elements). Hardware in Blackwell+.
MXFP6
mx_fp6
Precision	6	experimental	Future HW	OCP Microscaling FP6. E2M3 or E3M2 element format. Software emulation today.
MXFP4
mx_fp4
Precision	4	experimental	NVIDIA SM100+	OCP Microscaling FP4. E2M1 format. Block-quantization per 32 elements.
GPTQ
quantize_config.json + .safetensors
Quant Method	2–4 bit	active	CUDA·ROCm·XPU·CPU	Layer-by-layer Hessian-guided PTQ. Most widely supported 4-bit method. Use GPTQModel v7+.
AWQ
config.json (awq) + .safetensors
Quant Method	4 bit	active	CUDA·ROCm	Activation-aware. Preserves salient weights at higher precision. Faster than GPTQ kernels.
EXL2
.safetensors (exl2 layout)
Quant Method	2–8 bit (mixed)	active	CUDA	ExLlamaV2's format. Per-layer dynamic bit allocation. Best quality/speed on NVIDIA GPUs.
EXL3
.safetensors (exl3 layout)
Quant Method	2–8 bit (mixed)	active	CUDA	ExLlamaV2 v3 format. Calibration-based. Supported in GPTQModel 6.0.3+.
HQQ
hqq_model (dir)
Quant Method	1–8 bit	active	CUDA·CPU	Half-Quadratic Quantization. No calibration data needed. 50× faster than GPTQ.
AQLM
.safetensors (aqlm)
Quant Method	2 bit	active	CUDA	Additive Quantization of LMs. Vector codebook quantization. SOTA at 2-bit range.
QuIP#
.safetensors (quip)
Quant Method	2–4 bit	active	CUDA	Hadamard rotation + vector quantization. Near-FP16 at 2-bit on large models.
QuIP
.safetensors
Quant Method	2–4 bit	legacy	CUDA	Original QuIP. Superseded by QuIP#. Use QuIP# instead.
SpQR
.safetensors (spqr)
Quant Method	3–4 bit	experimental	CUDA	Sparse-Quantized Repr. Isolates outlier weights in FP16, rest at 3-bit. Near-lossless.
SqueezeLLM
.safetensors (sqllm)
Quant Method	3–4 bit	experimental	CUDA	Dense + sparse decomposition. Stores outlier weights in lookup tables.
OWQ
.safetensors
Quant Method	3–4 bit	experimental	CUDA	Outlier-aware Weight Quantization. Mixed precision: outlier cols at FP16.
GPTVQ
.safetensors
Quant Method	2–4 bit	experimental	CUDA	Vector quantization via codebooks. High compression, slow decode for batched inference.
QTIP
.safetensors
Quant Method	1–4 bit	experimental	CUDA	Quantization with Trellises and Incoherence Processing. Extends QuIP#.
BitsAndBytes (INT8)
load_in_8bit=True
Quant Method	8 bit	active	CUDA	LLM.int8() by Dettmers. Mixed-int8: outliers in FP16, rest INT8. On-the-fly quantization.
BitsAndBytes (NF4/QLoRA)
load_in_4bit=True
Quant Method	4 bit (NF4)	active	CUDA	4-bit QLoRA base model loading. Paired with LoRA adapters in BF16. HuggingFace official.
SmoothQuant
W8A8 config + .safetensors
Quant Method	8 bit (W+A)	active	CUDA·CPU	Weight AND activation quantization (W8A8). Migrates quantization difficulty from A to W.
RTN
(runtime)
Quant Method	Any	active	All	Round-to-Nearest. Baseline PTQ. No calibration. Lowest quality; used as baseline comparison.
ParoQuant
quantize_config.json
Quant Method	4 bit	active	CUDA·ROCm·NPU·CPU	New calibration-based method in GPTQModel 6.0.3+. Huawei Ascend NPU supported.
QQQ
qqq_config.json
Quant Method	4 bit (W4A8)	active	CUDA	Quasi-round quantization. W4A8 mixed: INT4 weights + INT8 activations.
AutoRound
.safetensors
Quant Method	4 bit	active	Intel XPU·CUDA·CPU	Intel's SignSGD-based method. Recommended for Intel Arc GPU and Gaudi. Part of INC.
ZeroQuant
.safetensors
Quant Method	INT8	legacy	CUDA	Microsoft/DeepSpeed PTQ method. W8A8. Largely superseded by SmoothQuant/FP8.
SpinQuant
.safetensors
Quant Method	4 bit	experimental	CUDA	Meta rotation-based quantization. Integrated into TorchAO. Works with QLoRA.
Quarot
.safetensors
Quant Method	4 bit	experimental	CUDA	Online Hadamard rotation before quantization. Reduces outliers. Research method.
TorchAO
(PyTorch native)
Quant Method	INT4/INT8/FP8/MXFP4	active	CUDA·CPU·MPS	PyTorch-native quantization + sparsity framework. Int4, Int8, FP8, MXFP4/6/8, NF4.
GGUF F32
F32
GGUF Subtype	32	active	CPU·GPU	Full precision GGUF. Rarely used for inference. Convert step only.
GGUF F16
F16
GGUF Subtype	16	active	GPU	Half-precision GGUF. Good quality, high VRAM. Starting point for custom quants.
GGUF BF16
BF16
GGUF Subtype	16	active	GPU (BF16 support)	BF16 GGUF. Same size as F16 but better range. Requires BF16-capable hardware.
GGUF Q8_0
Q8_0
GGUF Subtype	8.5	active	CPU·GPU	8-bit. Negligible quality loss vs F16. ~7.7 GB for 7B. Max quality under 8-bit.
GGUF Q6_K
Q6_K
GGUF Subtype	6.6	active	CPU·GPU	K-quant. Very high quality. Recommended for 48+ GB VRAM systems.
GGUF Q5_K_M
Q5_K_M
GGUF Subtype	5.7	active	CPU·GPU	K-quant medium. Minimal loss. Best for 16–32 GB VRAM. Often better than Q6_K on CPU.
GGUF Q5_K_S
Q5_K_S
GGUF Subtype	5.5	active	CPU·GPU	K-quant small. Slightly smaller than Q5_K_M, marginally lower quality.
GGUF Q5_1
Q5_1
GGUF Subtype	6	legacy	CPU·GPU	Legacy 5-bit. Superseded by Q5_K. Use Q5_K_M instead.
GGUF Q5_0
Q5_0
GGUF Subtype	5	legacy	CPU·GPU	Legacy 5-bit. Superseded by Q5_K series.
GGUF Q4_K_M
Q4_K_M
GGUF Subtype	4.8	active	CPU·GPU	K-quant medium. RECOMMENDED DEFAULT. 1–3% quality loss. ~4.5 GB for 7B models.
GGUF Q4_K_S
Q4_K_S
GGUF Subtype	4.6	active	CPU·GPU	K-quant small. Slightly smaller file, marginally lower quality than Q4_K_M.
GGUF Q4_1
Q4_1
GGUF Subtype	5	legacy	CPU·GPU	Legacy 4-bit with bias. Superseded by K-quants.
GGUF Q4_0
Q4_0
GGUF Subtype	4.5	legacy	CPU·GPU	Legacy 4-bit. Superseded by Q4_K series. Still widely distributed.
GGUF Q3_K_L
Q3_K_L
GGUF Subtype	3.9	active	CPU·GPU	3-bit large. Moderate quality for memory-constrained systems.
GGUF Q3_K_M
Q3_K_M
GGUF Subtype	3.7	active	CPU·GPU	3-bit medium. ~3.5 GB for 7B. Acceptable for CPU with 8 GB RAM.
GGUF Q3_K_S
Q3_K_S
GGUF Subtype	3.5	active	CPU·GPU	3-bit small. Extreme compression. Noticeable degradation on reasoning tasks.
GGUF Q2_K
Q2_K
GGUF Subtype	3.4	active	CPU	2-bit K-quant. Heavy degradation. Use only when < 4 GB RAM. Last resort.
GGUF IQ4_XS
IQ4_XS
GGUF Subtype	4.25	active	CPU·GPU	I-quant (importance matrix). Better than Q4_K_S at same size. Requires imatrix.
GGUF IQ4_NL
IQ4_NL
GGUF Subtype	4.5	active	CPU·GPU	I-quant non-linear 4-bit. Uses non-uniform codebook. Better than Q4_0.
GGUF IQ3_M
IQ3_M
GGUF Subtype	3.7	active	CPU·GPU	I-quant 3-bit medium. Rivals Q4_K_S in quality.
GGUF IQ3_S
IQ3_S
GGUF Subtype	3.5	active	CPU·GPU	I-quant 3-bit small. Better than Q3_K_S. Requires calibration dataset.
GGUF IQ3_XS
IQ3_XS
GGUF Subtype	3.3	active	CPU	I-quant 3-bit extra-small. High compression with importance awareness.
GGUF IQ3_XXS
IQ3_XXS
GGUF Subtype	3.1	active	CPU	I-quant 3-bit extra-extra-small. Extreme compression, noticeable quality drop.
GGUF IQ2_M
IQ2_M
GGUF Subtype	2.7	active	CPU	I-quant 2-bit medium. Surprisingly capable at 2.7 bpw with importance matrix.
GGUF IQ2_S
IQ2_S
GGUF Subtype	2.5	active	CPU	I-quant 2-bit small. Heavy compression. Useful for 4 GB VRAM scenarios.
GGUF IQ2_XS
IQ2_XS
GGUF Subtype	2.3	active	CPU	I-quant 2-bit extra-small.
GGUF IQ2_XXS
IQ2_XXS
GGUF Subtype	2.1	active	CPU	I-quant 2-bit extreme. Near-unusable without large model (>70B).
GGUF IQ1_M
IQ1_M
GGUF Subtype	1.7	experimental	CPU	I-quant 1-bit medium. Experimental. Only useful at 70B+ scale.
GGUF IQ1_S
IQ1_S
GGUF Subtype	1.56	experimental	CPU	I-quant 1-bit small. Extreme compression. Requires imatrix. Near-unusable <70B.
TensorRT Engine
.engine
HW-Accel	FP32/FP16/INT8/FP8/FP4	active	NVIDIA GPU only	NVIDIA TensorRT compiled engine. Device + TRT version specific. Max GPU throughput.
TensorRT-LLM
engine/ dir + config.json
HW-Accel	FP16/BF16/FP8/INT4/INT8	active	NVIDIA Hopper·Ampere·Blackwell	NVIDIA's LLM-specific TRT framework. Powers Triton backend. KV cache quant support.
MLX
.safetensors (mlx layout) + config
HW-Accel	FP32/FP16/BF16/INT4	active	Apple Silicon (M1–M4+)	Apple's MLX framework for Apple Silicon. Unified memory = no CPU↔GPU transfer. 4-bit quant.
Intel IPEX
(in-memory / .pt)
HW-Accel	FP32/BF16/INT8/FP8	active	Intel CPU·Intel Arc GPU·Gaudi	Intel Extension for PyTorch. Optimizes for Intel hardware via MKL/oneDNN.
OpenVINO (LLM)
.xml + .bin
HW-Accel	FP16/INT8/INT4	active	Intel CPU·iGPU·dGPU·NPU·VPU	OpenVINO GenAI API for LLM inference. Auto-device selection. 3× over PyTorch CPU.
AWS Neuron
neff / neuronx compiled
HW-Accel	BF16/FP16/INT8	active	AWS Trainium·Inferentia2	Compiled model for AWS AI chips. Requires Neuron SDK. Locked to Trainium/Inferentia.
Qualcomm QNN
.bin (qnn context)
HW-Accel	FP16/INT8/INT4	active	Snapdragon NPU·HTP	Qualcomm AI Engine Direct SDK. Targets Hexagon NPU in Snapdragon devices.
MediaTek NeuroPilot
.dla
HW-Accel	FP16/INT8	active	MediaTek APU	MediaTek's AI accelerator format for Dimensity chipsets.
ROCm / HIP compiled
(runtime cache)
HW-Accel	FP32/FP16/BF16/INT8	active	AMD RDNA3·CDNA3·MI300	AMD GPU format. vLLM + PyTorch with ROCm backend. Flash Attention supported on MI300X.
Marlin
(kernel / packed int4)
HW-Accel	INT4	active	NVIDIA Ampere·Ada·Hopper	GPTQ kernel by IST-Austria. 4× speedup over naive INT4. Integrated in vLLM + GPTQModel.
FBGEMM / FBGEMM-GPU
(Meta internal)
HW-Accel	INT4/INT8/FP8	active	NVIDIA CUDA	Meta's quantized kernel library. Powers PyTorch quantization on Meta infrastructure.
Compressed-Tensors
.safetensors + compressed_tensors config
HW-Accel	FP8/INT4/INT8	active	CUDA	vLLM/nm-vllm format. Used by Neural Magic. Unified format for W8A8, W4A16, FP8.
Pickle / .bin (legacy HF)
.bin
Legacy	FP32/FP16	legacy	All	Security risk — executes arbitrary code on load. Always prefer SafeTensors. Pre-2022 HF models.
NumPy NPZ
.npz / .npy
Legacy	Any	legacy	CPU	Used for early BERT/GPT-2 checkpoints. Not efficient for large models.
HDF5 / Keras H5
.h5 / .keras
Legacy	FP32/FP16	legacy	CPU·GPU	Keras 1.x/2.x format. Keras 3.x prefers .keras/.weights.h5 but TF ecosystem still uses .h5.
MessagePack / Flax Orbax
.msgpack / orbax ckpt
Legacy	BF16/FP32	active	TPU·GPU	JAX/Flax serialization. Research checkpoints from Google (Gemma, T5X). Orbax is modern JAX.
PyTorch Lightning CKPT
.ckpt
Legacy	FP32/FP16	legacy	All	Lightning training checkpoints. Contains optimizer state. Not for pure inference. Convert first.
Zarr
.zarr (dir)
Legacy	Any	experimental	CPU	Chunked, compressed N-dimensional arrays. Used by some research codebases for huge arrays.
Megatron-LM
mp_rank_*/model_optim_rng.pt
Legacy	BF16/FP16	active	NVIDIA Multi-GPU	NVIDIA Megatron-LM parallel training checkpoint format. Tensor/pipeline parallel shards.
DeepSpeed ZeRO
global_step*/zero_pp_rank_*/
Legacy	FP32/BF16	active	NVIDIA·AMD Multi-GPU	ZeRO-2/3 sharded optimizer + weight checkpoints. Must be consolidated before inference.
Colossal-AI
colossalai ckpt dir
Legacy	BF16/FP16	legacy	Multi-GPU	Colossal-AI distributed training checkpoint. Requires conversion to HF format for inference.
GGUF (legacy Q-series variants)
Q4_0, Q4_1, Q5_0, Q5_1
Legacy	4–5	legacy	CPU	Original GGUF quant types. Superseded by K-quant (Q4_K_M etc.) and I-quant series.


Good — I've pulled the current state across the whole stack. Before the list, one framing point that will save you architecture pain: "model format" is not one axis, it's three, and HuggingFace mixes all three under one word. An engine that wants to "run everything" has to support combinations of these, not a flat list:

    Container / serialization — how the bytes are wrapped on disk
    Quantization scheme — the algorithm + bit-packing layout
    Numeric dtype — what each individual weight actually is at compute time

Plus a fourth axis that bites every engine builder: architectural format features (MTP, MoE routing, SSM layers, adapters) that aren't "formats" but determine whether you can load the file at all. MTP lives here, not in the quant list.

Here's the full inventory.
Layer 1 — Container / serialization formats
Format	Ext	Notes for your loader
safetensors	.safetensors	De-facto HF default; zero-copy mmap, no code-exec risk. It's the default serialization format for HF transformers and almost all new models ship in it.
ngxson's blog
GPTQ/AWQ/EXL2/EXL3 all store inside this.
GGUF	.gguf	llama.cpp/Ollama/LM Studio container. Self-contained: weights + metadata + tokenizer in one file, replacing the older GGML.
PromptQuorum
Supports sharding (-00001-of-0000N).
GGML (legacy)	.bin/.ggml	Predecessor to GGUF. Still found in old repos.
PyTorch pickle	.bin .pt .pth .ckpt	Original HF format; arbitrary-code-exec risk on load. TorchScript is a serialized variant.
compressed-tensors	.safetensors (extended)	vLLM/llm-compressor unified format. A safetensors extension that stores GPTQ, AWQ, SmoothQuant, INT8, FP8, SparseGPT and sparsity (2:4) in one consistent layout.
GitHub
ONNX	.onnx	Protobuf graph + weights; vendor-neutral. Unlike GGUF/safetensors it carries the computation graph, not just tensors.
ngxson's blog
TensorRT-LLM engine	.engine .plan	Hardware-compiled, non-portable across GPU arch.
MLX	.safetensors (mlx-community)	Apple-silicon framework format.
HDF5 / Keras	.h5	TF/Keras lineage.
CoreML	.mlmodel .mlpackage	Apple on-device.
TFLite / ExecuTorch	.tflite .pte	Mobile/edge.
OpenVINO IR	.xml+.bin	Intel.
JAX/Flax	msgpack / Orbax	Research checkpoints.
NeMo	.nemo	NVIDIA training.
PyTorch DCP	sharded dir	Distributed checkpoints (large MoE training).
Layer 2 — Quantization schemes (the algorithms)

These are methods; most serialize into safetensors or compressed-tensors, except GGUF which is its own thing.

GPU-serving / calibration-based:

    GPTQ — calibration-based INT4/INT3/INT8; runs on Marlin/Machete kernels in vLLM.
    AWQ — activation-aware; scales up the ~1% most important weight channels before quantizing, edging out GPTQ on quality.
    Insiderllm
    EXL2 — variable-bpw mixed precision (e.g. 4.5 bpw) for ExLlamaV2.
    EXL3 — the newer ExLlamaV3 method based on QTIP, using codebooks and trellis encoding; coherent down to ~1.6 bpw.
    Hardware Corner
    GPTQModel's expanded set — as of 2026 it also exposes ParoQuant, QQQ, RTN, FP8, EXL3, and FOEM (First-Order Error Matters).
    GitHub

On-the-fly / training-oriented:

    bitsandbytes — quantizes on load without a pre-quantized file; supports NF4 (NormalFloat4, tuned for Gaussian weights) and FP4, plus 8-bit (LLM.int8()). The QLoRA fine-tuning path.
    Jarvis Labs
    HQQ — no calibration data needed, quantizes a 70B in minutes, quality competitive with bitsandbytes NF4.
    Let's Data Science

Research / extreme-compression methods (all real, all on HF):

    AQLM (additive vector quant, ~2-bit)
    QuIP# (incoherence + lattice codebooks)
    QTIP (trellis-coded; EXL3's basis)
    SpinQuant / QuaRot (rotation-based outlier removal)
    SmoothQuant (activation-weight smoothing, W8A8)
    VPTQ (Microsoft vector PTQ)
    BitNet / b1.58 (native 1.58-bit ternary training)
    SparseGPT / 2:4 semi-structured sparsity (composable with quant in compressed-tensors)

Layer 2b — The full GGUF quant ladder

You asked specifically not to miss any. This is the complete current llama-quantize type set:

Legacy (block-32, uniform): Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1

K-quants (block-256 mixed precision): Q2_K, Q2_K_S, Q3_K_S, Q3_K_M, Q3_K_L, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q8_K

    Note: Q3_K is an alias for Q3_K_M, and Q4_K aliases Q4_K_M. There is no standard Q4_K_P — what you wrote as "Q4KP" is almost certainly Q4_K_M (the default) or Q4_K_S. The suffix is only _S/_M/_L (small/medium/large). Worth pinning down before you hardcode it.

I-quants (importance-matrix, grid-based): IQ1_S (1.56 bpw), IQ1_M (1.75), IQ2_XXS (2.06), IQ2_XS, IQ2_S, IQ2_M (2.7), IQ3_XXS (3.06), IQ3_XS (3.3), IQ3_S (3.44), IQ3_M (3.66), IQ4_XS (4.25 non-linear), IQ4_NL (4.5 non-linear). These need an imatrix calibration file.
Debian Manpages

Ternary: TQ1_0 (1.69 bpw) and TQ2_0 (2.06 bpw) ternarization — for BitNet-style models.
Debian Manpages

Float passthrough: F32, F16, BF16

New FP4 in GGUF: NVFP4 (Blackwell-native) and MXFP4 have been landing in llama.cpp via PRs through early 2026 — if you're targeting current files, budget for these.
Insiderllm

Don't forget the fork: ik_llama.cpp defines a whole extended type set that mainstream llama.cpp doesn't (IQ4_K, IQ5_K, IQ6_K, IQ2_K, plus _R4 row-interleaved repacked variants). Files quantized there won't load in stock llama.cpp. If "all of HuggingFace" is the goal, this fork's outputs are a real category you'll hit.
Layer 2c — Unsloth Dynamic (since you called it out)

    Dynamic 1.0 — MoE-only; this is the famous DeepSeek-R1 1.58-bit GGUF.
    Top AI Product
    Dynamic 2.0 — works on all architectures (dense + MoE); dynamically adjusts the quant type of every layer with per-model, per-layer combinations and a custom calibration dataset. This is now their default for all uploads.
    Unsloth
    UD naming convention you'll see on HF: UD-Q2_K_XL, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, and UD-IQ* variants. The _XL suffix is the Dynamic-2.0 marker.
    ARM/Apple additions they introduced: Q4_NL, Q5.1, Q5.0, Q4.1, Q4.0 formats for efficiency on Apple Silicon and ARM.
    Unsloth AI
    Dynamic 4-bit safetensors — a separate bitsandbytes-style track for fine-tuning, not GGUF.

The practical point for your loader: a UD GGUF is still a valid GGUF — it just contains a heterogeneous mix of the standard ggml types above on a per-tensor basis. If your loader reads per-tensor type correctly, you get UD support for free. The mistake is assuming one quant type per file.
Layer 3 — Numeric dtypes (compute-level)
dtype	Layout	Hardware
FP32 / TF32	—	universal
FP16 / BF16	—	universal
FP8	E4M3 (weights/act), E5M2 (gradients)	Hopper/Blackwell native; E4M3 is the inference-relevant variant
LTX
FP6	E2M3, E3M2; MXFP6	Blackwell
FP4	E2M1 (1 sign / 2 exp / 1 mantissa)	Blackwell/MI355X
INT8 / INT4 / INT3 / INT2	symmetric or asymmetric (zero-point)	universal
Ternary (1.58-bit)	{-1,0,1}	BitNet
Binary (1-bit)	—	research

Microscaling is its own sub-axis — the scale dtype matters as much as the element dtype:

    MXFP4 — OCP open standard, block size 32, single E8M0 (power-of-two) shared scale; backed by AMD, Arm, Intel, Microsoft, Nvidia, Qualcomm, Meta.
    Insiderllm
    NVFP4 — NVIDIA's Blackwell variant: block size 16, a per-block FP8 (E4M3) scale plus a per-tensor FP32 scale. Same E2M1 element layout as MXFP4 but two-level scaling. The per-element representation is identical between the two; the difference is block size and scale encoding.
    Edge AI and Vision Alliance
    Insiderllm
    Also MXFP6 / MXFP8 for mixed-precision schemes.

Layer 4 — Architectural features (where MTP actually lives)

These determine loadability independent of quant/dtype. An engine claiming "runs everything" lives or dies here.

    MTP (Multi-Token Prediction) — not a quant format; it's extra draft/prediction heads grafted onto the model for speculative decoding. Introduced in DeepSeek-V3, it adds auxiliary heads predicting tokens 2,3,… positions ahead, and is now used by GLM-4.5+, Qwen3.5/3.6, MiMo. MTP was merged into llama.cpp on May 16, 2026, giving ~1.4–2.2× faster generation with no accuracy change. The "Unsloth MTP" files you mentioned are UD-XL quantizations with the MTP draft heads stored separately in Q8_0 (near-lossless because the heads are small) and merged into the base GGUF. For your engine this matters a lot: the MTP heads are a distinct tensor group with their own (often higher) quant level — your loader must not assume uniform quantization, and your runtime needs a speculative-decode path to use them at all. NVFP4-MTP combined checkpoints already exist on HF too.
    nvidia + 3
    Other speculative formats: EAGLE / EAGLE-2 / EAGLE-3 heads, Medusa heads, plain draft-model speculative decoding.
    LoRA / QLoRA adapters — .safetensors adapter pairs (lora_A/lora_B) and GGUF LoRA; convert_lora_to_gguf.py exists in llama.cpp.
    MoE expert tensors — gate + per-expert FFN weights; routing metadata.
    Hybrid SSM-attention — Mamba/Mamba2, Jamba, hybrid stacks. Directly relevant to your OpusEdge work; these have state tensors, not just attention KV, so the KV-cache abstraction in your engine has to generalize.
    Multimodal projectors — vision/audio mmproj GGUFs and HF projector weights.
    Tokenizer formats you must also parse: SentencePiece, tiktoken/BPE, HF tokenizer.json.

Practical priority for infernix-rs

Given "datacenter + homelab + all of HuggingFace," you can't ship all of this at once, and you don't need to — the long tail (ONNX, CoreML, TFLite, AQLM, QuIP#) is rarely what people actually run. A realistic tiering:

Tier 0 (covers ~90% of what people download): safetensors loading + GGUF (full ggml type table incl. I-quants and per-tensor heterogeneity → this gives you Unsloth UD for free) + FP16/BF16/FP8 compute.

Tier 1 (serving credibility): GPTQ + AWQ via compressed-tensors, NVFP4/MXFP4 for Blackwell, MTP speculative decode.

Tier 2 (completeness): EXL3, bitsandbytes NF4, ternary/TQ + BitNet, ik_llama.cpp extended types, SSM/hybrid layers.

Tier 3 (rarely worth it): ONNX/TensorRT engines, CoreML/TFLite, AQLM/QuIP#/VPTQ.

The single biggest design decision: treat per-tensor quant type as the unit, never per-file. Every "smart" format from 2025 onward (UD, MTP heads, mixed K-quants, MicroMix) is heterogeneous within one file. If your tensor abstraction handles arbitrary per-tensor (type, block-size, scale-dtype) tuples, most of this list collapses into "iterate the tensor table."
