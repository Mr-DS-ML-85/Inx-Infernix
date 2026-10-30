#!/usr/bin/env bash
# CUDA smoke test on a real GPU (the homelab GT710 runner): build the CUDA
# binary, run a short greedy generation and a bench on a small model.
# The model is cached under $INX_CI_MODELS (default ~/.cache/inx-ci) so it
# downloads once per runner.
set -euo pipefail
cd "$(dirname "$0")/../.."

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cargo build --release --features cuda -p infernix-api
INX=target/release/inx
export INFERNIX_MODELS_DIR="${INX_CI_MODELS:-$HOME/.cache/inx-ci}"
MODEL=bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M

out=$($INX run "$MODEL" -p "What is the capital of France? Answer in one word." -n 8 --temp 0 2>&1)
echo "$out" | tail -3
echo "$out" | grep -qi "paris" || { echo "GPU smoke: expected 'Paris' in the answer" >&2; exit 1; }

$INX bench "$MODEL" -p 128 -n 32
