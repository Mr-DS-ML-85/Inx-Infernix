#!/usr/bin/env bash
# Build the six release binaries into dist/release with SHA256SUMS.
# Same commands as docs/BUILDING.md; used by the release workflow and by hand.
#   inx-linux-arm64     static ELF (rust-lld)
#   inx-linux-armv7     static ELF (rust-lld)
#   inx-android-arm64   static PIE, 64-byte TLS (scripts/static-pie-lld.sh)
#   inx-android-armv7   static PIE
#   inx-linux-x64-cpu   static musl
#   inx-linux-x64-cuda  glibc, CUDA loaded at run time
set -euo pipefail
cd "$(dirname "$0")/.."

P=$PWD/scripts/static-pie-lld.sh
A64=aarch64-unknown-linux-musl
A32=armv7-unknown-linux-musleabihf
PIE="-C relocation-model=pie -C linker-flavor=ld.lld"

cargo build --release -p infernix-api --target $A64 --target-dir target-arm \
  --config "target.$A64.linker=\"rust-lld\""
cargo build --release -p infernix-api --target $A32 --target-dir target-armv7 \
  --config "target.$A32.linker=\"rust-lld\""
RUSTFLAGS="$PIE" cargo build --release -p infernix-api --target $A64 --target-dir target-arm-pie \
  --config "target.$A64.linker=\"$P\""
RUSTFLAGS="$PIE" cargo build --release -p infernix-api --target $A32 --target-dir target-armv7-pie \
  --config "target.$A32.linker=\"$P\""
cargo build --release -p infernix-api --target x86_64-unknown-linux-musl --target-dir target-x64musl
cargo build --release --features cuda -p infernix-api

R=dist/release
mkdir -p $R
rm -f $R/inx-* $R/SHA256SUMS
cp target-arm/$A64/release/inx            $R/inx-linux-arm64
cp target-armv7/$A32/release/inx          $R/inx-linux-armv7
cp target-arm-pie/$A64/release/inx        $R/inx-android-arm64
cp target-armv7-pie/$A32/release/inx      $R/inx-android-armv7
cp target-x64musl/x86_64-unknown-linux-musl/release/inx $R/inx-linux-x64-cpu
cp target/release/inx                     $R/inx-linux-x64-cuda

# Android refuses a TLS segment aligned below 64 bytes on arm64.
tls=$(readelf -lW $R/inx-android-arm64 | awk '/TLS/ {print $NF}')
[ "$tls" = "0x40" ] || { echo "inx-android-arm64: TLS alignment $tls, want 0x40" >&2; exit 1; }
for f in $R/inx-android-arm64 $R/inx-android-armv7; do
  readelf -h "$f" | grep -q "DYN" || { echo "$f is not a PIE" >&2; exit 1; }
done

(cd $R && sha256sum inx-* > SHA256SUMS)
cat $R/SHA256SUMS
