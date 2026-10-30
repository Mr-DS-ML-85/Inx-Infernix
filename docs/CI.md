# CI/CD

Gitea Actions (`.gitea/workflows/`). The logic lives in `scripts/`, so every
step also runs by hand on any machine.

| Workflow | Trigger | Jobs |
|---|---|---|
| `ci.yml` | push to `master`, pull requests | `test`: x86-64 unit tests, `inx` binary tests, CPU + CUDA builds. `arm`: AArch64 kernel tests under qemu on Cortex-A53 (baseline NEON), Cortex-A76 (sdot) and `max` (sdot + i8mm). `gpu-smoke` (pushes only): CUDA run + bench on the homelab GT710. |
| `release.yml` | tag `v*` | tests (x86 + ARM), the six binaries (`scripts/build-release.sh`), Gitea release with `SHA256SUMS` (`scripts/ci/publish-release.sh`) |

| Script | Does |
|---|---|
| `scripts/ci/setup-rust.sh [--qemu]` | rustup + stable + the musl cross targets (+ qemu-user) |
| `scripts/ci/test.sh` | `cargo test` (engine lib, `inx` bin), CPU and CUDA release builds |
| `scripts/ci/test-arm.sh` | engine tests for aarch64 under `qemu-aarch64` on three CPU models |
| `scripts/ci/gpu-smoke.sh` | CUDA build, greedy "capital of France" check, `inx bench` (needs an NVIDIA GPU) |
| `scripts/build-release.sh` | the six release binaries into `dist/release` + `SHA256SUMS`; checks Android PIE and 64-byte TLS |
| `scripts/ci/publish-release.sh` | create or reuse the release for `$TAG`, replace same-named assets; `DRY_RUN=1` reads only |

## Releasing

1. Write the notes to `docs/releases/vX.Y.Z.md` and commit them.
2. Tag and push:
   ```bash
   git tag -a v0.2.4 -m "inx v0.2.4" && git push origin v0.2.4
   ```
3. The release job tests, builds and publishes. Re-running it replaces the
   assets rather than failing.

The job publishes with its own Actions token. If the instance does not let
that token write releases, create a token with repository write access, add
it as the repository secret `RELEASE_TOKEN`, and re-run the job.

Releasing by hand, without CI:

```bash
scripts/build-release.sh
TAG=v0.2.4 GITEA_URL=https://git.furylogic.com REPO=Mr-DS-ML-85/Infernix TOKEN=<token> scripts/ci/publish-release.sh
```

## Runner (homelab, 192.168.0.110)

Jobs need a registered `act_runner`. It has two labels:

- `ubuntu-latest` runs in Docker, for `test`, `arm` and `release`;
- `gt710` runs directly on the host, so the job sees the GT710 and its driver,
  for `gpu-smoke`.

1. Get a registration token: repository **Settings → Actions → Runners →
   Create new runner**, or for all your repositories, **user Settings →
   Actions → Runners**.
2. On the homelab (Docker installed, user in the `docker` group):
   ```bash
   mkdir -p ~/act_runner && cd ~/act_runner
   curl -L -o act_runner https://dl.gitea.com/act_runner/0.2.13/act_runner-0.2.13-linux-amd64
   chmod +x act_runner
   ./act_runner generate-config > config.yaml
   ./act_runner register --no-interactive \
     --instance https://git.furylogic.com \
     --token <REGISTRATION_TOKEN> \
     --name homelab \
     --labels "ubuntu-latest:docker://docker.gitea.com/runner-images:ubuntu-latest,gt710:host"
   ```
3. Run it as a service (`~/.config/systemd/user/act_runner.service`):
   ```ini
   [Unit]
   Description=Gitea Actions runner
   After=network-online.target docker.service

   [Service]
   WorkingDirectory=%h/act_runner
   ExecStart=%h/act_runner/act_runner daemon --config config.yaml
   Restart=always

   [Install]
   WantedBy=default.target
   ```
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now act_runner
   loginctl enable-linger "$USER"     # keep it running after logout
   ```
4. The runner shows as idle under **Settings → Actions → Runners**. The next
   push runs CI.
5. For the GPU job: once a runner with the `gt710` label is registered, add
   the repository variable `GPU_RUNNER` = `true` (**Settings → Actions →
   Variables**). Until then `gpu-smoke` is skipped instead of waiting for a
   runner that does not exist.

Notes:
- The `gt710` job runs on the host as the runner's user: it installs rustup
  into that user's home once, and caches the 0.5B test model in
  `~/.cache/inx-ci` (≈0.4 GB).
- The GT710 has 2 GB of VRAM and is a Kepler card. The smoke model (Qwen2.5-0.5B
  Q4_K_M) fits. Driver and CUDA setup: `docs/GT710_Ubuntu26_CUDA11.4_Setup.md`.
- The ARM job installs `qemu-user` inside its container.
- A full `test` + `arm` run builds the workspace twice (x86 and aarch64).
  The Actions cache keeps `~/.cargo` and the target dirs between runs.

## Troubleshooting

**`actions/checkout` fails: `Could not resolve host: gitea`.** The runner was
registered with Gitea's internal Docker address (`http://gitea:3000`) and
passes it to every job, but act_runner starts job containers on Docker's
default network, where `gitea` does not resolve. Put the jobs on Gitea's
network in the runner's `config.yaml`, restart the runner, and re-run the job:

```bash
docker inspect gitea --format '{{range $k, $v := .NetworkSettings.Networks}}{{$k}}{{"\n"}}{{end}}'
```

```yaml
container:
  network: gitea_default   # the name printed above
```

Alternatively, register the runner with the public URL
(`--instance https://git.furylogic.com`) if the homelab can reach its own
domain. The release job's publish step uses the same address, so it needs the
same fix.
