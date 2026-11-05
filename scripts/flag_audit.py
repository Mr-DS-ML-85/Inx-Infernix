#!/usr/bin/env python3
"""Flag audit: does each `inx run|bench|serve` flag DO something, on GPU and CPU?

For every flag in `inx <cmd> --help`:
  * static: which source files read the env var the flag sets (GPU files vs
    CPU files), from crates/infernix-api/src/main.rs's flag -> env mapping;
  * runtime: run the command with the flag on the GPU and on the CPU
    (`--gpu-layers 0`) and compare against a no-flag baseline: exit code,
    generated text, speed, and log lines (timestamps and numbers masked).

Verdicts per backend:
  FAIL      nonzero exit (or server never became healthy)
  EFFECT    text, logs or speed changed
  SAME      ran, nothing observable changed (may be fine: perf-neutral or
            debug-only flags, or a stub; read with the static column)

Usage: scripts/flag_audit.py MODEL [--cmd run,bench,serve] [--only REGEX] [--out FILE.md]
"""
import argparse, json, os, re, signal, socket, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INX = os.path.join(ROOT, "target/release/inx")

# Representative values; flags not listed get a value from their help text.
VALUES = {
    "--temp": "0.7", "--top-k": "5", "--top-p": "0.5", "--min-p": "0.2", "--typical": "0.5",
    "--repeat-penalty": "1.5", "--repeat-last-n": "16", "--presence-penalty": "1.5",
    "--frequency-penalty": "1.5", "--seed": "7", "--n-predict": "8",
    "--json-schema": '{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}',
    "--guided-json": '{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}',
    "--grammar": 'root ::= "yes" | "no"', "--guided-regex": "[0-9]{3}",
    "--chat-template": "{% for m in messages %}{{ m.content }}{% endfor %}",
    "--template": "raw", "--threads": "2", "--ubatch-size": "8", "--ctx-checkpoints": "4",
    "--checkpoint-min-step": "4", "--cache-ram": "0", "--flash-attn": "on", "--load-mode": "none",
    "--rope-scaling": "linear", "--rope-scale": "2", "--rope-freq-base": "5000", "--rope-freq-scale": "0.5",
    "--yarn-orig-ctx": "4096", "--yarn-ext-factor": "0.5", "--yarn-attn-factor": "1.2",
    "--yarn-beta-slow": "2", "--yarn-beta-fast": "16", "--ctx-size": "2048", "--kv-type": "int8",
    "--n-hot-expert": "512", "--verify-moe": "gpu", "--paged-block": "64", "--n-cpu-moe": "2",
    "--gpu-memory-utilization": "0.5", "--cache-type-k": "q8_0", "--cache-type-v": "q8_0",
    "--spec-type": "ngram-simple", "--reasoning-format": "none", "--reasoning": "off",
    "--pin-experts-mb": "64", "--validate-moe-batch": "2", "--dist-timeout-s": "5", "--dist-mem-gb": "1",
    "--mtp-expert-mb": "64", "--prefill-cpu-share": "0", "--parallel": "4",
    "--parallel-prefill-chunk": "8", "--prefill-chunk": "8", "--moe-threads": "2", "--cpu-isa": "avx2",
    "--spinpool": "0", "--mtp-depth": "2", "--spec-draft-n-max": "2", "--radix-ckpts": "2",
    "--kv-cache": "opusedge", "--opusedge-budget": "16", "--opusedge-policy": "recency",
    "--opusedge-sink": "2", "--opusedge-recent": "8", "--opusedge-cal": "off",
    "--opusedge-primitives": "eb-ar", "--opusedge-delta-ar-k": "4", "--opusedge-layers": "pyramid",
    "--opusedge-oracle": "0.5", "--opusedge-ghost": "1", "--opusedge-decay": "0.9",
    "--opusedge-snapshot": "/dev/null", "--mmvq-nwarps": "2", "--prefill-n": "2",
    "--served-model-name": "audit-model", "--api-key": "k", "--system": "Answer in French.",
    "--in-prefix": "Q: ", "--in-suffix": " A:", "--reverse-prompt": "the",
    "--concurrency": "2", "--repetitions": "2", "--n-gen": "8", "--n-prompt": "16", "--batch-size": "8",
}
# Flags this harness cannot exercise on one box (need peers, network, files,
# a different model, or would replace the model / server transport).
SKIP = {"--model", "--help", "--hf", "--hf-file", "--hf-token", "--tokenizer", "--host", "--port",
        "--peers", "--discover", "--expert-peers", "--dist-token", "--backend", "--gpu-layers",
        "--prompt", "--file", "--interactive", "--chat-template-file", "--grammar-file", "--output",
        "--verbose", "--log-disable", "--inspect-all"}
# Flags that only act together with another one.
PREREQ = [
    (re.compile(r"^--opusedge-"), ["--kv-cache", "opusedge", "--ctx-size", "256"]),
    (re.compile(r"^--(mtp-depth|mtp-verify|mtp-selftest|mtp-headtop5|mtp-reset|mtp-gpu)$"), ["--spec-type", "draft-mtp"]),
    (re.compile(r"^--spec-draft-n-max$"), ["--spec-type", "ngram-simple"]),
    (re.compile(r"^--(paged-block|paged-shuffle)$"), ["--paged-kv"]),
    (re.compile(r"^--(parallel-prefill-chunk)$"), ["--parallel", "4"]),
    (re.compile(r"^--yarn-"), ["--rope-scaling", "yarn", "--rope-scale", "2"]),
    (re.compile(r"^--cache-type-v$"), ["--cache-type-k", "q8_0"]),
]
# Sampling flags only matter when sampling, so they run against a sampled
# baseline (temperature 1, fixed seed) instead of greedy.
SAMPLING = {"--temp", "--top-k", "--top-p", "--min-p", "--typical", "--seed"}

# Flags whose observable effect only shows on MoE / MTP / hybrid models.
MODEL_GATED = re.compile(r"expert|moe|mtp|radix|prefill-cpu-share|pin-experts|defer|zero-copy|repack|q4k|validate-moe|n-hot")

GPU_FILES = {"llama_cuda.rs", "cuda.rs", "kernel_dispatch.rs", "turbo.rs", "turbo_batch.rs", "gpt2_gpu.rs"}
CPU_FILES = {"llama.rs", "cpu_session.rs", "lite.rs", "lite_batch.rs", "cpu_moe.rs", "cpu_q8.rs", "cpu_kq.rs",
             "cpu_neon.rs", "cpu_tile.rs", "cpu_oe.rs", "mtp.rs", "ops.rs"}


def help_flags(cmd):
    out = subprocess.run([INX, cmd, "--help"], capture_output=True, text=True).stdout
    flags = []
    for line in out.splitlines():
        m = re.match(r"\s+(?:-\w, )?(--[a-z0-9-]+)(\[?=?<[^>]+>\]?| <[^>]+>)?", line)
        if m:
            optional_bool = bool(m.group(2) and m.group(2).startswith("[="))
            takes = bool(m.group(2)) and not optional_bool
            flags.append((m.group(1), takes, optional_bool))
    return flags


def env_map():
    """flag -> env var, from the engine_tunables! tables and set_var calls."""
    src = open(os.path.join(ROOT, "crates/infernix-api/src/main.rs")).read()
    m = {}
    for f, e in re.findall(r'"([a-z0-9-]+)" => [a-z_0-9]+ = "([A-Z_0-9]+)"', src):
        m["--" + f] = e
    return m


def readers(env):
    out = subprocess.run(["grep", "-rlE", f'"{env}"', os.path.join(ROOT, "crates"), "--include=*.rs"],
                         capture_output=True, text=True).stdout.split()
    return {os.path.basename(p) for p in out if not p.endswith("infernix-api/src/main.rs")}


NUM = re.compile(r"\d+(\.\d+)?")
TS = re.compile(r"\x1b\[[0-9;]*m|\d{4}-\d\d-\d\dT[\d:.]+Z")


# Lines that vary between identical runs (kernel autoload set, timings).
NOISY = re.compile(r"\[kernel\] auto-detect|\[warmup\]|loaded in|tok/s|ms\b")


def norm_log(err):
    lines = set()
    for l in err.splitlines():
        if NOISY.search(l):
            continue
        l = TS.sub("", l)
        l = NUM.sub("#", l).strip()
        if l:
            lines.add(l)
    return lines


def speed(text):
    m = re.search(r"decode ([\d.]+) tok/s|([\d.]+) tok/s\]", text)
    if m:
        return float(m.group(1) or m.group(2))
    m = re.findall(r"tg\d+\s*\|\s*([\d.]+)", text) or re.findall(r"Decode[^\d]*([\d.]+) tok/s", text)
    return float(m[-1]) if m else None


def run_cli(cmd, model, extra, cpu, sampled=False, timeout=240):
    base = [INX, cmd, model]
    if cmd == "run":
        base += ["-p", "Write one sentence about the sea.", "-n", "24"]
        if "--temp" not in extra:
            base += ["--temp", "1", "--seed", "3"] if sampled and "--seed" not in extra else \
                    (["--temp", "1"] if sampled else ["--temp", "0"])
    elif cmd == "bench":
        base += ["-p", "64", "-n", "32"]
    if cpu:
        base += ["--gpu-layers", "0"]
    try:
        p = subprocess.run(base + extra, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def run_serve(model, extra, cpu, sampled=False, timeout=180):
    port = free_port()
    args = [INX, "serve", model, "--port", str(port)] + (["--gpu-layers", "0"] if cpu else []) + extra
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if p.poll() is not None:
                return p.returncode, "", p.stderr.read()
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.3)
        else:
            return 124, "", "never healthy"
        body = json.dumps({"messages": [{"role": "user", "content": "Write one sentence about the sea."}],
                           "max_tokens": 24, **({} if sampled else {"temperature": 0}),
                           **({"seed": 3} if sampled else {})}).encode()
        hdr = {"content-type": "application/json"}
        if "--api-key" in extra:
            hdr["authorization"] = "Bearer " + extra[extra.index("--api-key") + 1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, hdr)
        t1 = time.time()
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=120).read())
        except Exception as e:
            return 1, "", f"request failed: {e}"
        dt = time.time() - t1
        text = r["choices"][0]["message"].get("content") or ""
        n = r.get("usage", {}).get("completion_tokens", 0)
        return 0, f"{text}\n[{n / dt:.1f} tok/s]", ""
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(10)
        except Exception:
            os.killpg(p.pid, signal.SIGKILL)
        if p.stderr:
            try:
                p.stderr.close()
            except Exception:
                pass


def text_of(cmd, out):
    if cmd == "bench":
        return ""
    return "\n".join(l for l in out.splitlines() if not l.startswith("[") and "tok/s" not in l).strip()


def verdict(cmd, base, got, noise):
    code, out, err = got
    if code != 0:
        tail = (err.strip().splitlines() or ["?"])[-1][:120]
        return "FAIL", tail
    why = []
    if text_of(cmd, out) != text_of(cmd, base[1]):
        why.append("text")
    new = norm_log(err) - norm_log(base[2]) - noise
    if new:
        why.append("log:" + sorted(new, key=len)[0][:60])
    s0, s1 = speed(base[1] + base[2]), speed(out + err)
    if s0 and s1 and abs(s1 - s0) / s0 > 0.15:
        why.append(f"speed {s0:.0f}->{s1:.0f}")
    return ("EFFECT", "; ".join(why)) if why else ("SAME", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cmd", default="run,bench,serve")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--backends", default="gpu,cpu")
    a = ap.parse_args()
    envs = env_map()
    rows = []
    for cmd in a.cmd.split(","):
        bases = {}
        for be in a.backends.split(","):
            for sampled in (False, True):
                if cmd == "bench" and sampled:
                    continue
                fn = (lambda x, cpu=(be == "cpu"), sm=sampled: run_serve(a.model, x, cpu, sm)) if cmd == "serve" else \
                     (lambda x, cpu=(be == "cpu"), sm=sampled: run_cli(cmd, a.model, x, cpu, sm))
                b1, b2 = fn([]), fn([])
                if b1[0] != 0:
                    print(f"baseline {cmd}/{be} failed: {b1[2][-300:]}", file=sys.stderr)
                noise = norm_log(b1[2]) ^ norm_log(b2[2])
                bases[(be, sampled)] = (fn, b1, noise)
        for flag, takes, opt_bool in help_flags(cmd):
            if flag in SKIP or (a.only and not re.search(a.only, flag)):
                continue
            # The harness already passes -n / -p for these.
            if flag == "--n-predict" or (cmd == "bench" and flag in ("--n-gen", "--n-prompt")):
                continue
            extra = [flag, VALUES.get(flag, "1")] if takes else ([f"{flag}=true"] if opt_bool else [flag])
            pre = next((p for r, p in PREREQ if r.search(flag)), [])
            env = envs.get(flag)
            rd = readers(env) if env else set()
            st = ("gpu" if rd & GPU_FILES else "") + ("+cpu" if rd & CPU_FILES else "") + \
                 ("+other" if rd - GPU_FILES - CPU_FILES else "") if env else "cli"
            row = {"cmd": cmd, "flag": " ".join(extra)[:60], "env": env or "", "static": st.strip("+") or "UNREAD",
                   "gated": bool(MODEL_GATED.search(flag))}
            sampled = flag in SAMPLING and cmd != "bench"
            for be in a.backends.split(","):
                fn, base, noise = bases[(be, sampled)]
                if pre:
                    # Baseline = the prerequisite alone, so the row isolates this flag.
                    base = fn(pre)
                v, why = verdict(cmd, base, fn(pre + extra), noise)
                row[be] = v
                row[be + "_why"] = why
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            bes = a.backends.split(",")
            f.write("| cmd | flag | env | read by | " + " | ".join(bes) + " | notes |\n")
            f.write("|---|---|---|---|" + "---|" * len(bes) + "---|\n")
            for r in rows:
                notes = "; ".join(f"{b}: {r[b + '_why']}" for b in bes if r[b + "_why"])
                if r["gated"]:
                    notes = "(MoE/MTP-gated) " + notes
                f.write(f"| {r['cmd']} | `{r['flag'].replace('|', '/')}` | {r['env']} | {r['static']} | "
                        + " | ".join(r[b] for b in bes) + f" | {notes.replace('|', '/')} |\n")


if __name__ == "__main__":
    main()
