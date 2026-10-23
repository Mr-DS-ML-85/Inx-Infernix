


# GT 710 + Ubuntu 26 + CUDA 11.4 Setup Guide (Infernix)

This document records the working configuration and the exact steps required to make Infernix run on an NVIDIA GeForce GT 710 under Ubuntu 26.

---

## Environment

| Component              | Version / Details                                      |
|------------------------|--------------------------------------------------------|
| OS                     | Ubuntu 26                                              |
| GPU                    | NVIDIA GeForce GT 710 (Kepler, Compute Capability 3.5)|
| Driver                 | Community patched NVIDIA 7.0 series (for GT 710 support on Ubuntu 26) |
| CUDA Toolkit           | 11.4 (installed via Conda)                             |
| Host Compilers used    | GCC 10 / GCC 11                                        |
| Infernix target arch   | `sm_35`                                                |

### CUDA Toolkit Installation

After installing the community driver, the system CUDA toolkit was missing. It was installed with:

```bash
conda install -c "nvidia/label/cuda-11.4.0" cuda-toolkit
```

This places `nvcc` and headers under the active Conda environment (typically `~/miniconda3`).

---

## Problem Encountered

When running:

```bash
./target/release/inx run <model.gguf>
```

Infernix failed with:

```
DriverError(CUDA_ERROR_UNSUPPORTED_PTX_VERSION, "the provided PTX was compiled with an unsupported toolchain.")
```

### Root Causes

1. **Precompiled PTX version mismatch**  
   The shipped `.ptx` files were generated with a newer CUDA toolkit than the local driver (470-series / CUDA 11.4) can load.

2. **Host header incompatibility (glibc 2.41+)**  
   Ubuntu 26 ships a modern glibc that declares several math functions (`cospi`, `sinpi`, `cospif`, `sinpif`, `rsqrt`, `rsqrtf`) with `noexcept(true)`.  
   CUDA 11.4 headers declare the same functions without the exception specification, causing `nvcc` to fail.

---

## Working Solution

### 1. Patch CUDA 11.4 math headers

The active header used by `nvcc` is:

```bash
~/miniconda3/include/crt/math_functions.h
```

Apply the following patch:

```bash
MATH_H=~/miniconda3/include/crt/math_functions.h
cp "$MATH_H" "$MATH_H.bak"

sed -i \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double\s\+sinpi(double x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float\s\+sinpif(float x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double\s\+cospi(double x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float\s\+cospif(float x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double\s\+rsqrt(double x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float\s\+rsqrtf(float x)\);/\1 noexcept(true);/' \
  "$MATH_H"
```

### 2. Recompile all kernels for `sm_35`

```bash
cd ~/Infernix

for f in crates/infernix-tensor/src/cuda/kernels/*.cu; do
  out="${f%.cu}.ptx"
  echo "Compiling $f → $out"
  nvcc -ccbin /usr/bin/gcc-10 \
    -allow-unsupported-compiler \
    --ptx \
    -arch=sm_35 \
    -Wno-deprecated-gpu-targets \
    -o "$out" \
    "$f" && echo "  OK" || echo "  FAILED"
done
```

### 3. Rebuild Infernix

```bash
cargo clean
cargo build --release
```

### 4. Run

```bash
./target/release/inx run <path-to-model.gguf>
```

---

## Notes & Limitations

- GT 710 has only **2 GB** VRAM. Even small models (0.5B–0.8B Q4) will be memory-constrained, especially with longer context.
- Performance is very low by modern standards (Kepler architecture).
- The community driver + CUDA 11.4 combination is the last practical stack that still supports this GPU.
- After any Conda CUDA package update, the `math_functions.h` patch may need to be re-applied.
- Prefer keeping a backup of the patched header.

---

## Quick Recovery Script

A one-shot script that can be added to the repository:

```bash
#!/usr/bin/env bash
# scripts/fix-gt710-cuda.sh

set -e

MATH_H="${CONDA_PREFIX:-$HOME/miniconda3}/include/crt/math_functions.h"

if [[ ! -f "$MATH_H" ]]; then
  echo "CUDA math_functions.h not found at $MATH_H"
  exit 1
fi

cp "$MATH_H" "$MATH_H.bak"

sed -i \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double\s\+sinpi(double x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float\s\+sinpif(float x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double\s\+cospi(double x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float\s\+cospif(float x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double\s\+rsqrt(double x)\);/\1 noexcept(true);/' \
  -e 's/\(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float\s\+rsqrtf(float x)\);/\1 noexcept(true);/' \
  "$MATH_H"

echo "Patched $MATH_H"
echo "Now recompile kernels with:"
echo "  nvcc -ccbin gcc-10 -allow-unsupported-compiler --ptx -arch=sm_35 -Wno-deprecated-gpu-targets ..."
```

---

**Status (2026-10-23):**  
Header patch + `sm_35` recompilation confirmed working on this hardware configuration.

