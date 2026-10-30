#!/usr/bin/env bash
# CI toolchain setup: stable Rust via rustup (if missing), the cross targets
# the release builds use, and optionally qemu-user for the ARM tests.
# Usage: scripts/ci/setup-rust.sh [--qemu]
set -euo pipefail

if ! command -v cargo >/dev/null 2>&1; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
if [ -n "${GITHUB_PATH:-}" ]; then echo "$HOME/.cargo/bin" >> "$GITHUB_PATH"; fi

rustup target add \
  x86_64-unknown-linux-musl \
  aarch64-unknown-linux-musl \
  armv7-unknown-linux-musleabihf

if [ "${1:-}" = "--qemu" ] && ! command -v qemu-aarch64 >/dev/null 2>&1; then
  SUDO=""; [ "$(id -u)" != 0 ] && SUDO=sudo
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq qemu-user >/dev/null
fi

rustc --version
cargo --version
