# Building `inx`

One binary, `inx`, for every platform. The GPU backend is NVIDIA CUDA (opt-in,
`--features cuda`); everything else runs on the CPU backend, which picks its SIMD
kernels at runtime:

| CPU | Kernels used |
|---|---|
| x86-64 with AVX-512 VNNI (Intel 11th gen+, Ice/Sapphire Rapids, AMD Zen 4+) | AVX-512 VNNI |
| x86-64 with AVX-512 (Skylake-X) | AVX-512 BW |
| x86-64 with AVX2 (Haswell+, Zen 1+) | AVX2 |
| ARM64 with the dot-product extension (Cortex-A55/A76+, Apple M, Graviton 2+, Pi 5) | NEON + `sdot` |
| anything else | scalar |

`inx bench <model> -ngl 0` prints which set is in use. `--cpu-isa avx2|avx512|scalar`
forces a lower tier.

Prerequisite everywhere: Rust via [rustup](https://rustup.rs) (stable, 1.85+).

## Linux x86-64

```bash
# NVIDIA GPU (needs the CUDA driver; kernels are compiled at runtime by NVRTC, no nvcc)
cargo build --release --features cuda -p infernix-api
# CPU only (no CUDA anywhere)
cargo build --release -p infernix-api
```

Binary: `target/release/inx`. A CUDA build also runs on machines without a GPU (it
falls back to the CPU backend), and `-ngl 0` forces the CPU on a machine that has one.

Fully static (no glibc dependency, runs on any x86-64 Linux):

```bash
rustup target add x86_64-unknown-linux-musl
cargo build --release -p infernix-api --target x86_64-unknown-linux-musl
```

## Windows x86-64

Native (recommended): install rustup with the MSVC toolchain (it offers to install
the Visual Studio Build Tools), then in PowerShell:

```powershell
cargo build --release -p infernix-api                     # CPU
cargo build --release --features cuda -p infernix-api     # NVIDIA (CUDA driver installed)
```

Binary: `target\release\inx.exe`.

Cross-compiling from Linux needs the MinGW-w64 import libraries:

```bash
sudo apt install mingw-w64
rustup target add x86_64-pc-windows-gnu
cargo build --release -p infernix-api --target x86_64-pc-windows-gnu
```

## macOS (Apple Silicon and Intel)

Build on the Mac itself (cross-compiling needs Apple's SDK):

```bash
xcode-select --install            # command-line tools (linker)
cargo build --release -p infernix-api
```

Apple Silicon gets the NEON + `sdot` kernels, Intel Macs the AVX2 tier. There is no
CUDA on macOS; Metal is not implemented yet, so it runs on the CPU backend.

## Linux ARM64 (Raspberry Pi 4/5, Jetson CPU, Graviton, ARM servers)

On the device:

```bash
cargo build --release -p infernix-api
```

Or cross-compile a fully static binary on an x86-64 Linux box (no extra packages:
Rust's own `rust-lld` links it):

```bash
rustup target add aarch64-unknown-linux-musl
cargo build --release -p infernix-api --target aarch64-unknown-linux-musl \
    --config 'target.aarch64-unknown-linux-musl.linker="rust-lld"'
# -> target/aarch64-unknown-linux-musl/release/inx  (ELF EXEC, static)
```

This plain static executable does **not** run on Android (see below).

## 32-bit ARM (ARMv7: older phones, Pi 2/3 on 32-bit OS, 32-bit Android)

```bash
rustup target add armv7-unknown-linux-musleabihf
cargo build --release -p infernix-api --target armv7-unknown-linux-musleabihf \
    --config 'target.armv7-unknown-linux-musleabihf.linker="rust-lld"'
```

A static 32-bit binary; it runs on F-Droid Termux on 32-bit Android and on 32-bit ARM
Linux. The NEON dot-product kernels are 64-bit only, so it uses the scalar kernels, and
a 32-bit process can map roughly 3 GB: use small models (0.5B–1.7B at Q4). On a 64-bit
phone, use the arm64 build instead (`uname -m` says `aarch64`); `armv7l` / `armv8l`
means a 32-bit userland that needs this one.

## Android (Termux), ARM64

Android only executes position-independent binaries; a plain static ELF fails with
`error: ... has unexpected e_type: 2`. Build a **static PIE** instead. `rustc` does
not emit static-PIE for this target by itself, so `scripts/static-pie-lld.sh`
wraps `rust-lld`: it swaps in musl's self-relocating start file (`rcrt1.o`) and adds
`-pie --no-dynamic-linker`.

```bash
rustup target add aarch64-unknown-linux-musl
RUSTFLAGS="-C relocation-model=pie -C linker-flavor=ld.lld" \
cargo build --release -p infernix-api --target aarch64-unknown-linux-musl \
    --config "target.aarch64-unknown-linux-musl.linker=\"$PWD/scripts/static-pie-lld.sh\""
```

Check it: `readelf -h <binary> | grep Type` must say `DYN (Position-Independent
Executable file)`, `file` must say `static-pie linked`, and `readelf -lW <binary> |
grep TLS` must show an alignment of `0x40`. Termux starts programs through bionic's
`linker64`, which rejects an arm64 TLS segment aligned below 64 bytes ("executable's
TLS segment is underaligned"); `inx` carries one 64-byte-aligned thread-local on
aarch64 musl builds for exactly that.

On the phone (Termux):

```bash
termux-setup-storage
cp ~/storage/downloads/inx ~/        # shared storage is mounted noexec: run it from $HOME
chmod +x ~/inx
~/inx bench ~/model.gguf -p 256 -n 64
```

`Permission denied` from `~/storage/downloads` is the noexec mount, not the binary;
copy it to `$HOME` first. Alternatively build inside Termux: `pkg install rust` and
`cargo build --release -p infernix-api`.

### Which Termux

Use **Termux from F-Droid** (or GitHub releases). It starts programs directly, so the
static builds above run. The Google Play build of Termux starts every program through
`/system/bin/linker64` (its `termux-exec` documents that statically linked binaries do
not work there): a static binary dies with a segmentation fault or one of the loader
errors below. On that build, compile inside Termux (`pkg install rust`) or use an
NDK (bionic) build.

Name lookups: Android has no `/etc/resolv.conf`, which a static musl binary would use;
`inx` falls back to querying DNS itself (Termux's `$PREFIX/etc/resolv.conf`, then
1.1.1.1 / 8.8.8.8), so `inx pull` / `inx run user/repo:Q4_K_M` work on the phone.

### Termux troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `bash: ./inx: Permission denied` (in `~/storage/downloads`) | Shared storage is mounted `noexec`; `chmod +x` has no effect there | `cp ~/storage/downloads/inx ~/inx && chmod +x ~/inx`, run `~/inx` |
| `sh inx` → `ELF...: not found` / `Syntax error: "(" unexpected` | `sh` treats the binary as a shell script | Run it directly: `~/inx` |
| `has unexpected e_type: 2` | A plain static ELF (EXEC). Android executes only position-independent binaries | Use the static-PIE build above (`inx-android-arm64`); `readelf -h` must say `DYN` |
| `executable's TLS segment is underaligned: alignment is 8, needs to be at least 64` | Termux launches through bionic's `linker64`, which requires 64-byte TLS alignment on arm64 | Use a build that has this repo's 64-byte TLS fix; `readelf -lW ~/inx \| grep TLS` must show `0x40` |
| `CANNOT LINK EXECUTABLE ... library "libc.so" not found` or similar | A dynamically linked glibc/musl build | Use the static-PIE musl build (`readelf -d` shows no `NEEDED`) |
| `Segmentation fault` right at start | Google Play Termux runs it through `linker64` | Use F-Droid Termux, or build inside Termux |
| `failed to lookup address information: Try again` | A build without the DNS fallback (no `/etc/resolv.conf` on Android) | Use a current build, or download with `curl -L -o model.gguf <url>` |
| Killed / `Out of memory` while loading | The model plus Android exceed RAM; Android kills large processes early | Use a smaller model or quant (Qwen3.5-0.8B Q4_K_M needs ~0.8 GB); close other apps |
| Slow, and the bench says `scalar (no dotprod)` | The core lacks the dot-product extension (Cortex-A53/A73 class), or `INX_CPU_ISA=scalar` is set | Expected on those cores; newer phones (A55/A76+) print `NEON+dotprod` |

Checking a binary on the phone (`pkg install binutils file`):

```bash
file ~/inx                         # ... static-pie linked
readelf -h ~/inx | grep Type       # DYN (Position-Independent Executable file)
readelf -lW ~/inx | grep TLS       # alignment 0x40
readelf -d ~/inx | grep NEEDED     # nothing: no shared-library dependencies
```

Models: put the `.gguf` in `$HOME` (or read it from `~/storage/downloads`; only
*executing* from shared storage is blocked, reading is fine):

```bash
~/inx run ~/storage/downloads/Qwen3.5-0.8B-Q4_K_M.gguf          # chat REPL
~/inx serve ~/storage/downloads/Qwen3.5-0.8B-Q4_K_M.gguf --host 0.0.0.0 --port 8080
~/inx worker --dist-token SECRET                                 # join a distributed ring
```

Keep the phone awake for long runs (`termux-wake-lock`), and note that sustained load
throttles phone CPUs, so the first bench run is usually the fastest.

## Distributed workers on any of these

The same binary is the worker: `inx worker --dist-token SECRET` on each device, then
`--peers` / `--discover` / `--expert-peers` on the head (see the README's
"Distributed inference" section). Workers do not need CUDA.

## Verifying a build

```bash
inx --version
inx bench model.gguf -ngl 0 -p 256 -n 64     # kernel set + pp/tg tok/s
cargo test --release -p infernix-engine --lib  # unit tests (host target)
```

ARM kernels can be tested from an x86-64 Linux box under QEMU user mode:

```bash
cargo test --release -p infernix-engine --lib --target aarch64-unknown-linux-musl \
    --config 'target.aarch64-unknown-linux-musl.linker="rust-lld"' \
    --config 'target.aarch64-unknown-linux-musl.runner="qemu-aarch64 -cpu max"'
```
