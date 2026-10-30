#!/usr/bin/env bash
# Host (x86-64) checks: engine unit tests, the inx binary's own tests, and
# that the CPU and CUDA builds compile. The CUDA build needs no CUDA SDK
# (cudarc loads the driver at run time); GPU tests need a GPU and are not run.
set -euo pipefail
cd "$(dirname "$0")/../.."

cargo test --release -p infernix-engine --lib
cargo test --release -p infernix-api --bin inx
cargo build --release -p infernix-api
cargo build --release --features cuda -p infernix-api
