#!/usr/bin/env bash
# Recompile every standalone CUDA kernel (.cu) into its .ptx for the target arch.
#
# WHY THIS EXISTS: a subset of kernel modules are loaded at runtime from
# precompiled .ptx FILES on disk (see cuda.rs load_standard_kernels_for_formats:
# rms_norm, rope, elementwise, flash_attn). If a .cu is edited but its .ptx is
# not regenerated, the engine silently runs the OLD kernel — a class of
# silent-wrong-output / NaN bugs that is extremely hard to diagnose (it cost us
# the qwen35moe "2.7e17" garbage hunt). Run this after editing any .cu that has
# a sibling .ptx, or just run it unconditionally before a release build.
#
# Usage: ./recompile_ptx.sh [--all|--stale]
#   --stale (default): only recompile .ptx older than its .cu
#   --all            : recompile every .cu that has (or should have) a .ptx
set -euo pipefail
cd "$(dirname "$0")"

ARCH="${INX_CUDA_ARCH:-sm_89}"   # RTX 4060 = Ada = sm_89
MODE="${1:---stale}"

# Modules that are LOADED from .ptx files at runtime (cuda.rs:4591-4594).
# These MUST always have a fresh .ptx. Others are include_str!+NVRTC (auto-fresh).
LOADED_FROM_PTX=(rms_norm rope elementwise flash_attn)

recompiled=0
for cu in *.cu; do
    base="${cu%.cu}"
    ptx="$base.ptx"
    # Only (re)compile a .cu that already has a .ptx sibling, OR is in the
    # must-load list (so a missing critical .ptx still gets built).
    is_loaded=0
    for m in "${LOADED_FROM_PTX[@]}"; do
        if [ "$m" = "$base" ]; then is_loaded=1; break; fi
    done
    if [ ! -f "$ptx" ] && [ "$is_loaded" -eq 0 ]; then continue; fi

    if [ "$MODE" = "--stale" ] && [ -f "$ptx" ] && [ "$cu" -ot "$ptx" ]; then
        echo "ok (fresh):   $ptx"
        continue
    fi
    echo "compiling:    $cu -> $ptx (arch=$ARCH)"
    # --pre-include cuda_fp16.h: the runtime NVRTC path injects fp16 support
    # automatically; offline nvcc does not, so kernels that use __half (e.g.
    # elementwise embed_lookup) need it force-included to match NVRTC behavior.
    tmp_ptx="${ptx}.tmp.$$"
    if nvcc -ptx -arch="$ARCH" --pre-include cuda_fp16.h "$cu" -o "$tmp_ptx"; then
        mv -f "$tmp_ptx" "$ptx"
    else
        rm -f "$tmp_ptx"
        echo "ERROR: nvcc failed for $cu" >&2
        exit 1
    fi
    recompiled=$((recompiled + 1))
done
echo "done: $recompiled kernel(s) recompiled for $ARCH"
