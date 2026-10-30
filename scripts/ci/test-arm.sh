#!/usr/bin/env bash
# AArch64 kernel tests under qemu-user, on three CPU models so every NEON
# tier runs: cortex-a53 (baseline NEON, no sdot), cortex-a76 (sdot, no
# i8mm) and max (sdot + i8mm). Each compares the SIMD kernels against the
# scalar reference, so a wrong tier fails here, not on a phone.
set -euo pipefail
cd "$(dirname "$0")/../.."

T=aarch64-unknown-linux-musl
for cpu in cortex-a53 cortex-a76 max; do
  echo "== qemu-aarch64 -cpu $cpu"
  cargo test --release -p infernix-engine --lib --target "$T" --target-dir target-arm \
    --config "target.$T.linker=\"rust-lld\"" \
    --config "target.$T.runner=\"qemu-aarch64 -cpu $cpu\""
done
