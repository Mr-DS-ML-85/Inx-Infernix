# Mobile GPUs and NPUs: research notes

Research from 30 October 2026, written after the first runs on real Samsung
phones (A13, A56, S23 Ultra). **Decision: no GPU or NPU kernels for now.** The CPU
path comes first. These notes record why, and what a later GPU or NPU backend would
need.

## 1. Why the CPU comes first

Decode on a phone is limited by memory bandwidth. The GPU and NPU share the same
LPDDR as the CPU, so they cannot read the weights any faster than a CPU that already
uses that bandwidth well.

| Measurement | Value | Source |
|---|---|---|
| Adreno 750 read bandwidth during decode | 42.9 GB/s | arXiv 2410.03613 ("LLMs in Your Pockets") |
| Mali-G720 read bandwidth during decode | 26.8 GB/s | same paper |
| Mali-G720 arithmetic utilisation during prefill | < 3 % | same paper |
| inx on S23 Ultra, Qwen3.5-0.8B Q4_K_M, tg128 10.7 tok/s × 0.72 GB | ≈ 7.7 GB/s | our bench, 2026-10-30 |

The CPU decode currently uses about a sixth of what the memory can deliver. Closing
that gap is worth more than any accelerator. A report of Qwen3.5-0.8B on MNN
(Snapdragon 7s Gen 3) reaches the same conclusion: decode is limited by bandwidth,
so the GPU does not help there. A GPU mainly speeds up prefill and frees the CPU.

Claims of "30-50 tok/s instantly with Vulkan" have no support. llama.cpp's Vulkan
backend on Android is still slow, or fails to load, on Adreno (ggml-org/llama.cpp
discussion #9464, open since 2024 and still active in 2026). On Mali it loads but
runs slowly.

## 2. Hard constraint: our Android binaries are static

`inx-android-arm64` is a static PIE: no bionic, no dynamic loader. GPU drivers
(`libvulkan.so`, the vendor `libOpenCL.so`) and the Hexagon FastRPC library
(`libcdsprpc.so`) are bionic shared libraries. A static binary cannot `dlopen`
them. Any accelerator support therefore needs:

- a second, **dynamically linked NDK build** (for example `inx-android-arm64-gpu`)
  that `dlopen`s the driver at run time and falls back to the CPU when it is
  missing;
- on Termux, `LD_LIBRARY_PATH=/vendor/lib64`. Android's linker namespaces otherwise
  block the vendor OpenCL library (BOINC issue #5931 shows the exact error).

**Phones with a 32-bit userspace on a 64-bit kernel** (Galaxy A13 SM-A137F) only
ship 32-bit vendor GPU libraries. The arm64 binary runs there, but it can never
load that GPU. Those phones are CPU only.

## 3. GPU APIs

| API | Adreno | Mali | Xclipse (Samsung, AMD RDNA) | Notes |
|---|---|---|---|---|
| OpenCL | yes (Qualcomm SDK, `cl_qcom_*` extensions) | yes (Arm) | not confirmed | Not part of the Android CDD. llama.cpp's Adreno-tuned backend is OpenCL, verified on Adreno 750 / 810 / 830 / 840 / X1-85 / X2-90. It uses `cl_qcom_dot_product8`, subgroup shuffle and `image1d_buffer_t` weight reads. |
| Vulkan | yes | yes | yes | The only API present on every vendor (Android requires it on 64-bit devices). Driver quality varies, and Adreno is the weak spot for compute. |

If a GPU backend is built later: OpenCL C kernels for Adreno and Mali, Vulkan
(SPIR-V) for Xclipse, the CPU always as fallback, and prefill first.
`research/inference-engines/llama.cpp/ggml/src/ggml-opencl/` (228 kernels) is the
reference.

## 4. NPUs

| Vendor | Open path | Supported chips | GGUF? | Verdict |
|---|---|---|---|---|
| Qualcomm Hexagon | llama.cpp `ggml-hexagon`: HVX/HMX kernels built with the Hexagon SDK, loaded over FastRPC into an *unsigned* protection domain (`DSPRPC_CONTROL_UNSIGNED_MODULE`) | HTP v73 (8 Gen 2), v75 (8 Gen 3), v79 (8 Elite), v81 | yes (Q4_0, Q8_0, MXFP4 repacked) | The only open path. Users report 6-9 tok/s on 12B Q4_0, with the NPU at 95-105 °C. |
| MediaTek APU | NeuroPilot SDK. The LLM path needs the "Premium" SDK (by request), or LiteRT-LM | Dimensity 7300, 8300, 9000, 9200, 9300, 9400, 9500 | no: AOT-compiled static-shape graphs | Not feasible for a GGUF engine. |
| Samsung NPU | LiteRT "Exynos AI LiteCore" only | Exynos 2500, 2600 | no | Not feasible. |

There is no "universal NPU kernel". Each NPU is a closed, per-vendor,
per-generation compiler target.

## 5. Our test phones

| Phone | SoC | CPU | GPU | NPU | Realistic accelerator |
|---|---|---|---|---|---|
| Galaxy A13 (SM-A137F) | Helio G80 | 2×A75 + 6×A55 (dotprod) | Mali-G52 MC2 | none usable | CPU only (32-bit userspace) |
| Galaxy A23 | Snapdragon 680 | 4×A73 + 4×A53 (no dotprod) | Adreno 610 | Hexagon 686 (signed PD only) | CPU |
| Galaxy A56 | Exynos 1580 | A720 + A520 class | Xclipse 540 | Samsung NPU (not on LiteRT list) | CPU; Vulkan later |
| Galaxy S23 Ultra | Snapdragon 8 Gen 2 for Galaxy | X3 + A715/A710 + A510 | Adreno 740 | Hexagon v73 | CPU; OpenCL + Hexagon later |

## 6. Measured so far (Qwen3.5-0.8B Q4_K_M, inx v0.2.1, CPU)

| Phone | pp | tg | Notes |
|---|---|---|---|
| A13 | 17.7 (pp128, 6 threads) | 5.2 (tg32, 8 threads) | tg 3.1 / 4.7 / 5.0 / 5.2 at 2 / 4 / 6 / 8 threads, so more threads help here |
| A56 | 63.6 (pp512) | 7.9 (tg128) | REPL 7.6-9.5 tok/s |
| S23 Ultra | 50.3 (pp512) | 10.7 (tg128) | REPL 16.1-16.3 tok/s |

v0.2.1's bench measured tg *after* the pp512 prompt, at 512-640 tokens of context.
The REPL decodes from a short context. After v0.2.1, `inx bench` measures tg from
an empty context, as llama-bench does, so the two should now agree. This is not
yet re-measured on the phones.

## 7. Next measurements (needed before any kernel work)

```bash
# decode breakdown: matmul time and effective GB/s per step
INFERNIX_DBG_Q35_PROF=1 ./inx-android-arm64 run <model.gguf> -n 32 -p "hi"

# inx, 3 reps, JSON (records threads, peak RAM, temperature, build)
./inx-android-arm64 bench <model.gguf> -p 512 -n 128 --reps 3 -o json

# same file, same phone, llama.cpp
pkg install llama-cpp
llama-bench -m <model.gguf> -p 512 -n 128 -t 8 -r 3
```

Fix whatever the profile shows is slow first. The likely suspects, all unproven:

- passes over the activations;
- per-matmul thread fork/join cost;
- the weight layout (llama.cpp repacks Q4_0 into 4×8 interleaved blocks for NEON
  and uses KleidiAI micro-kernels).

## Sources

- arXiv 2410.03613, *Understanding Large Language Models in Your Pockets*
- llama.cpp `docs/backend/OPENCL.md`, `docs/backend/snapdragon/README.md`, `ggml/src/ggml-hexagon/`
- Qualcomm developer blog, *New OpenCL GPU backend in llama.cpp for Adreno GPUs* (2024-11)
- ggml-org/llama.cpp discussion #9464 (Vulkan on Android)
- r/LocalLLaMA: Qwen3.5-0.8B on Snapdragon 7s Gen 3 with MNN; llama.cpp on the Hexagon NPU
- Google AI Edge: LiteRT MediaTek NeuroPilot and Samsung Exynos AI LiteCore pages
- MediaTek Genio community: NeuroPilot SDK Premium access threads
- BOINC issue #5931 (Android OpenCL namespace isolation)
- XDA: Galaxy A13 SM-A137F 32-bit Android
