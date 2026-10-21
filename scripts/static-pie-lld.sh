#!/usr/bin/env bash
# Linker wrapper: turn rustc's static musl link into a static-PIE (ET_DYN,
# no interpreter, self-relocating rcrt1.o). Android only executes PIE, so a
# plain static ELF (ET_EXEC) fails there with "unexpected e_type: 2".
# Usage (see docs/BUILDING.md):
#   RUSTFLAGS="-C relocation-model=pie -C linker-flavor=ld.lld" cargo build --release -p infernix-api \\
#     --target aarch64-unknown-linux-musl --config 'target.aarch64-unknown-linux-musl.linker="<abs path>/scripts/static-pie-lld.sh"'
set -e
LLD=$(ls -d "$(rustc --print sysroot)"/lib/rustlib/*/bin/rust-lld | head -1)
args=()
skip=0
for a in "$@"; do
  if [ $skip = 1 ]; then skip=0; continue; fi
  case "$a" in
    -flavor) skip=1 ;;
    */self-contained/crt1.o) args+=("${a%crt1.o}rcrt1.o") ;;
    */self-contained/crtbegin.o) args+=("${a%crtbegin.o}crtbeginS.o") ;;
    */self-contained/crtend.o) args+=("${a%crtend.o}crtendS.o") ;;
    -no-pie) ;;
    *) args+=("$a") ;;
  esac
done
exec "$LLD" -flavor gnu "${args[@]}" -pie --no-dynamic-linker -z text
