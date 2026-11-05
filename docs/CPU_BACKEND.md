[← README](../README.md)

# CPU backend and ARM

## 💻 CPU backend (no GPU, `-ngl 0`) and ARM

The same binary runs on a machine with no CUDA device (or with `-ngl 0`); a build
without `--features cuda` is CPU-only:

```bash
cargo build --release -p infernix-api                        # CPU-only build
inx run qwen3.5-2b.gguf -ngl 0                               # chat REPL (/clear, /exit)
inx serve qwen3.5-2b.gguf -ngl 0 --port 8080                 # OpenAI API on the CPU
inx bench qwen3.5-2b.gguf -ngl 0 -p 256 -n 64                # llama-bench style pp / tg
```

- One session keeps its KV cache between turns and requests; hybrid models snapshot their
  DeltaNet state at the conversation boundary, so a follow-up turn only prefills the new
  message (serve reports it in `cached_tokens`).
- Weights stay quantized and are used straight from the memory-mapped GGUF (no second
  copy in RAM). Native SIMD kernels for Q4_K, Q6_K, Q8_0, Q2_K, Q3_K, Q5_K, Q4_0, Q4_1,
  Q5_0, Q5_1 and every IQ type (IQ1_S … IQ4_XS, exact int8 codes), all used as stored;
  only F16 / BF16 and odd widths are converted to Q8_0 at load (`INX_IQ_WIDEN=1` also
  widens IQ types: 2–4× the RAM, up to 2× faster where it fits). Attention and the DeltaNet recurrence run on all cores.
  Qwen3.5-0.8B generation (tok/s): Q4_0 53.0, Q5_0 53.0, Q3_K_M 50.0, Q5_K_M 49.5,
  Q8_0 47.2.

`inx bench -ngl 0 -p 256 -n 64`, Ryzen 7 7700 (AVX-512 VNNI, DDR5):

| Model | Quant | pp256 tok/s | tg64 tok/s |
|---|---|---:|---:|
| Qwen2.5-0.5B-Instruct | Q4_K_M | 508 | 72 |
| Qwen3.5-0.8B | Q4_K_M | 310 | 60 |
| Qwen3-1.7B | Q8_0 | 172 | 23 |
| Qwen3.5-2B | Q4_K_M | 149 | 31 |

Decode on the larger two is at the DRAM bandwidth limit. The static musl builds (Linux
static, ARM, Android) carry a small large-block cache over musl's allocator, which otherwise
maps and unmaps buffers every token (~100 mmap/munmap pairs per token); with it the static
x86 build decodes Qwen3.5-0.8B at 63–73 tok/s instead of 45–51, within ~5% of glibc. AVX2 laptops and AVX-512
laptops (Intel 11th gen) pick their kernel tier automatically (`--cpu-isa` to override).

`inx bench` on the CPU follows llama-bench: pp is a fresh prompt, tg decodes from an empty
context, `--reps N` repeats both after one warm-up and reports median ± sd, and `-t N` sets
the worker threads (shared with `run` and `serve`). The banner shows the threads actually
used, the build commit and peak RAM; `-o json` adds per-run values, CPU clocks and the
hottest thermal zone. The model argument resolves like `run` (path, short name, or
`owner/repo[:QUANT]`, downloaded on first use). The table above predates this: its tg
column was measured after the prompt.

Build instructions for Linux, Windows, macOS, ARM64 Linux and Android (static PIE for
Termux): [docs/BUILDING.md](BUILDING.md). CI (x86 tests, ARM NEON tiers under qemu, a
CUDA smoke test on a GT710) and tag-driven releases: [docs/CI.md](CI.md).

**ARM (phones, Raspberry Pi, Apple, Graviton).** AArch64 builds run NEON kernels for
Q4_K, Q6_K and Q8_0 (multi-row, like the x86 ones) in two tiers: `sdot` on cores with the
dot-product extension (Cortex-A55/A75/A76+, Apple M, Graviton 2+), and baseline NEON
(`smull` + `sadalp`) on older ARMv8.0 cores (Cortex-A53/A57/A72/A73, e.g. Snapdragon
680). The tier comes from the hardware itself, not a chip table: unless the OS reports
the dot product, one `sdot` is executed under a temporary SIGILL handler, so vendor
kernels that hide the feature (e.g. Helio G80 phones) still get it. Both tiers are
verified against the scalar reference under `qemu-aarch64` on Cortex-A53, A55, A76 and
newer models; `inx bench` prints which tier is in use. Cores with i8mm (Cortex-A510 /
A710 / X2 and later, e.g. Galaxy S23 and A56, Neoverse V1/N2, Apple M2+) also run prompt
processing through `smmla`, two weight rows by two tokens per instruction, detected the
same way; results are bit-identical to the `sdot` path (`--cpu-isa dotprod` turns it
off). Phone speed-ups are not measured yet. ARM Linux takes
a plain static binary, Android a static PIE with 64-byte TLS; both recipes and a Termux
troubleshooting table are in [docs/BUILDING.md](BUILDING.md).

First phone numbers (v0.2.1, Qwen3.5-0.8B Q4_K_M, CPU): Galaxy S23 Ultra pp512 50.3 /
tg128 10.7 tok/s (REPL 16 tok/s), Galaxy A56 63.6 / 7.9, Galaxy A13 (Helio G80, 32-bit
Android on a 64-bit kernel, arm64 binary) pp128 17.7 / tg32 5.2. Decode uses about a sixth
of the phones' memory bandwidth, so the CPU kernels are the next target; GPU and NPU
backends are deferred. Why, and what each vendor's GPU/NPU would need:
[docs/MOBILE_ACCELERATORS.md](MOBILE_ACCELERATORS.md).

**Release binaries** (v0.2.0): Linux x64 (CUDA, and a static CPU-only build), Linux
arm64 / armv7, Android arm64 / armv7 (Termux from F-Droid).

**Formats, checked.** `scripts/check_dequant.py` compares every tensor type's decoder in
a GGUF against gguf-py's reference (zero error on Q2_K…Q8_0 so far). End to end on
Qwen3.5-0.8B: Q3_K_M and up answer correctly on both backends; Q2_K degenerates into
repeating the prompt on CPU and GPU alike — the 0.8B model does not survive 2-bit.
Downloads (`inx pull`, `inx run user/repo:QUANT`) show size, %, speed and ETA, and resolve
DNS themselves where the C library cannot (static builds on Android).
