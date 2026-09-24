"""Full-model numpy reference for Mamba1 (mamba-130m GGUF).

Runs the whole 24-layer stack on a prompt + greedy continuation and prints
per-layer hidden norms so they can be diffed against the engine's
[MDBG fwd] lines (INFERNIX_DEBUG_MAMBA=1).

Reference: llama.cpp src/models/mamba-base.cpp (build_mamba_layer).

Run:  uv run --with gguf --with numpy python scripts/mamba_numpy_full.py [model] [prompt]
"""
import sys
import numpy as np
import gguf

MODEL = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/irfan/.infernix/models/QuantFactory__mamba-130m-hf-GGUF/mamba-130m-hf.Q4_K_M.gguf"
PROMPT = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"
N_GEN = int(sys.argv[3]) if len(sys.argv) > 3 else 4
EPS = 1e-5

g = gguf.GGUFReader(MODEL)
TDICT = {t.name: t for t in g.tensors}


def kv(key, default=None):
    fld = g.get_field(key)
    if fld is None:
        return default
    return np.frombuffer(fld.parts[fld.data[-1]], dtype=np.uint32)[0]


def shape(name):
    ne = tuple(int(x) for x in TDICT[name].shape)
    return (ne[1], ne[0]) if len(ne) > 1 else (ne[0],)


def f32(name):
    t = TDICT[name]
    ne = tuple(int(x) for x in t.shape)
    return (np.frombuffer(t.data, dtype=np.float32).reshape(ne[1], ne[0])
            if len(ne) > 1 else np.frombuffer(t.data, dtype=np.float32))


def w(name):
    t = TDICT[name]
    rows, cols = shape(name)
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return np.frombuffer(t.data, dtype=np.float32).reshape(rows, cols)
    a = gguf.dequantize(t.data, t.tensor_type)
    return np.asarray(a, dtype=np.float32).reshape(rows, cols)


d_inner = int(kv("mamba.ssm.inner_size"))
d_state = int(kv("mamba.ssm.state_size"))
d_conv = int(kv("mamba.ssm.conv_kernel"))
dt_rank = int(kv("mamba.ssm.time_step_rank"))
hidden = int(kv("mamba.embedding_length"))
n_layer = int(kv("mamba.block_count"))
vocab = shape("token_embd.weight")[0]
print(f"layers={n_layer} d_inner={d_inner} d_state={d_state} d_conv={d_conv} "
      f"dt_rank={dt_rank} hidden={hidden} vocab={vocab}")

emb = w("token_embd.weight")               # [vocab, hidden]
out_norm = f32("output_norm.weight")


def rms(v, wt):
    return v / np.sqrt((v * v).mean() + EPS) * wt


class Layer:
    def __init__(self, i):
        p = f"blk.{i}."
        self.attn_norm = f32(p + "attn_norm.weight")
        self.ssm_in = w(p + "ssm_in.weight")          # [2*d_inner, hidden]
        self.conv_w = f32(p + "ssm_conv1d.weight")     # [d_inner, d_conv]
        self.conv_b = f32(p + "ssm_conv1d.bias")
        self.ssm_x = w(p + "ssm_x.weight")             # [dt_rank+2*d_state, d_inner]
        self.ssm_dt = w(p + "ssm_dt.weight")           # [d_inner, dt_rank]
        self.dt_b = f32(p + "ssm_dt.bias")             # [d_inner]
        self.A = f32(p + "ssm_a")                      # [d_inner, d_state] (already -exp)
        self.D = f32(p + "ssm_d")                      # [d_inner]
        self.ssm_out = w(p + "ssm_out.weight")         # [hidden, d_inner]


layers = [Layer(i) for i in range(n_layer)]

# tokenizer: BPE decode is engine-side; for the reference we take token ids
# from the engine's own detokenization via argv-free path: encode crudely by
# matching the engine's first token id (printed by MDBG/GEN logs). Instead of
# re-implementing GPT-2 BPE, accept explicit ids.
if len(sys.argv) > 4:
    ids = [int(x) for x in sys.argv[4].split(",")]
else:
    # fall back: read tokens list and do a greedy longest-match encode
    f = g.get_field("tokenizer.ggml.tokens")
    toks = []
    for idx in f.data:
        b = bytes(f.parts[idx])
        n = int.from_bytes(b[:4], "little")
        toks.append(b[4:4 + n])
    ids = []
    i = 0
    text = PROMPT.encode("utf-8")
    while i < len(text):
        best = None
        for L in range(min(12, len(text) - i), 0, -1):
            cand = text[i:i + L]
            if cand in toks:
                best = (L, toks.index(cand))
                break
        if best is None:
            hx = f"<0x{text[i]:02X}>".encode("utf-8")
            ids.append(toks.index(hx) if hx in toks else 1)
            i += 1
        else:
            ids.append(best[1])
            i += best[0]
print("prompt ids:", ids)

conv_state = [np.zeros((d_inner, d_conv - 1), np.float32) for _ in range(n_layer)]
ssm_state = [np.zeros((d_inner, d_state), np.float32) for _ in range(n_layer)]


def forward(tok, dump=True, pos=None):
    x = emb[tok].astype(np.float32)
    for li, L in enumerate(layers):
        n = rms(x, L.attn_norm)
        zx = L.ssm_in @ n
        xc = zx[:d_inner].copy()
        z = zx[d_inner:]
        # conv: window = [state | xc], taps conv_w[:, k] over k=0..d_conv-1
        window = np.concatenate([conv_state[li], xc[:, None]], axis=1)  # [d_inner, d_conv]
        y = (window * L.conv_w).sum(1) + L.conv_b
        conv_state[li] = window[:, 1:]                 # keep last d_conv-1 inputs
        xc = y / (1 + np.exp(-y))                     # SiLU
        xdb = L.ssm_x @ xc                            # [dt_rank + 2*d_state]
        dt_in = xdb[:dt_rank]
        B = xdb[dt_rank:dt_rank + d_state]
        C = xdb[dt_rank + d_state:]
        dt_raw = L.ssm_dt @ dt_in + L.dt_b
        dt = np.log1p(np.exp(-np.abs(dt_raw))) + np.maximum(dt_raw, 0)  # softplus (stable)
        st = ssm_state[li]
        dA = np.exp(dt[:, None] * L.A)                # [d_inner, d_state]
        st = st * dA + B[None, :] * (xc * dt)[:, None]
        ssm_state[li] = st
        scan = (st * C[None, :]).sum(1)
        # silu(z) gate — llama.cpp mamba-base.cpp / HF Mamba both use silu(z),
        # NOT plain sigmoid(z).
        out = (z / (1 + np.exp(-z))) * (scan + L.D * xc)
        x = x + L.ssm_out @ out
        if dump:
            print(f"  layer={li} norm={np.sqrt((x*x).sum()):.4f} x[:4]={x[:4]}")
        if pos is not None:
            NORMS.append((pos, li, float(np.sqrt((x*x).sum()))))
    return x


NORMS = []
print("=== prefill ===")
for _ci, t in enumerate(ids):
    if _ci == 0:
        print("=== layer norms for first prompt token", t, "===")
    h = forward(t, dump=(_ci == 0), pos=_ci)
import json as _json
_json.dump(NORMS, open('/tmp/numpy_norms.json', 'w'))
print("wrote", len(NORMS), "norms to /tmp/numpy_norms.json")
print(f"final hidden norm={np.sqrt((h*h).sum()):.4f} x[:8]={h[:8]}")
h = rms(h, out_norm)
logits = emb @ h
order = np.argsort(-logits)[:5]
print("greedy next:", int(order[0]), "top5:", [int(o) for o in order])

for step in range(N_GEN):
    tok = int(order[0])
    print(f"gen[{step}] = {tok}")
    h = forward(tok, dump=False)
    h = rms(h, out_norm)
    logits = emb @ h
    order = np.argsort(-logits)[:5]
