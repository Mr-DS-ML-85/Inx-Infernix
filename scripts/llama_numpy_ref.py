"""NumPy reference forward for small llama-arch GGUFs — greedy decode.

Decodes a prompt with both RoPE pairings so the engine's greedy output can be
matched against each:
  norm : rotate adjacent pairs (2i, 2i+1)       — what llama-arch GGUFs need
  neox : rotate split halves  (i, i + n_rot/2)  — what the engine's kernels do
Honours `rope_freqs.weight` and linear `rope.scaling`. Any GGML format the
`gguf` package can dequantize works (f16, Q8_0, ...).

Env knobs:  REF_Q8_1=1   emulate the engine's int8 (Q8_1) activation rounding
            REF_MARGIN=1 print the top-2 logit margin per generated token
            REF_TOP=1    print the top-5 logits for the first generated token

Run:  uv run --with gguf --with numpy python scripts/llama_numpy_ref.py \
          <model.gguf> "<prompt>" <n_gen>
Then compare with:  inx run <model.gguf> -p "<prompt>" --temp 0 -n <n_gen>
"""
import sys
import numpy as np
from gguf import GGUFReader

path, prompt, n_gen = sys.argv[1], sys.argv[2], int(sys.argv[3])
r = GGUFReader(path)
f = {k: v for k, v in r.fields.items()}
def kv(name):
    return f[name].contents()

arch = kv("general.architecture")
n_layer = kv(f"{arch}.block_count")
n_embd = kv(f"{arch}.embedding_length")
n_head = kv(f"{arch}.attention.head_count")
n_kv = kv(f"{arch}.attention.head_count_kv")
eps = kv(f"{arch}.attention.layer_norm_rms_epsilon")
base = kv(f"{arch}.rope.freq_base")
hd = kv(f"{arch}.attention.key_length") if f"{arch}.attention.key_length" in f else n_embd // n_head
n_rot = kv(f"{arch}.rope.dimension_count") if f"{arch}.rope.dimension_count" in f else hd
tokens = kv("tokenizer.ggml.tokens")
# Looped stacks (<arch>.num_loops): logical layer i runs physical i % n_layer.
n_loops = kv(f"{arch}.num_loops") if f"{arch}.num_loops" in f else 1
skip_loop_norm = bool(kv(f"{arch}.skip_loop_final_norm")) if f"{arch}.skip_loop_final_norm" in f else False
bos = kv("tokenizer.ggml.bos_token_id")

W = {}
from gguf.quants import dequantize
for t in r.tensors:
    a = dequantize(t.data, t.tensor_type).astype(np.float32)
    # GGUF shape is [ne0, ne1] = [cols, rows]; numpy data is [rows, cols].
    W[t.name] = a.reshape([int(x) for x in reversed(t.shape)]) if a.ndim == 1 and len(t.shape) > 1 else a

import os
QACT = os.environ.get("REF_Q8_1") == "1"
def qa(h):
    """Emulate Q8_1 activation rounding (per 32-block int8, scale amax/127)."""
    if not QACT: return h
    h = np.asarray(h, dtype=np.float32).reshape(-1, 32)
    d = np.abs(h).max(axis=1, keepdims=True) / 127.0
    q = np.where(d > 0, np.round(h / np.where(d > 0, d, 1)), 0)
    return (q * d).reshape(-1).astype(np.float64)

def rms(x, w):
    return x / np.sqrt(np.mean(x * x) + eps) * w

FF = W.get("rope_freqs.weight")
if f.get(f"{arch}.rope.scaling.type") is not None and kv(f"{arch}.rope.scaling.type") == "linear":
    FF = (FF if FF is not None else np.ones(n_rot // 2)) * kv(f"{arch}.rope.scaling.factor")

def rope(x, pos, kind):
    # x: [heads, hd]
    out = x.copy()
    for i in range(n_rot // 2):
        theta = pos * base ** (-2.0 * i / n_rot)
        if FF is not None:
            theta /= FF[i]
        c, s = np.cos(theta), np.sin(theta)
        if kind == "norm":
            a, b = 2 * i, 2 * i + 1
        else:
            a, b = i, i + n_rot // 2
        x0, x1 = x[:, a], x[:, b]
        out[:, a] = x0 * c - x1 * s
        out[:, b] = x0 * s + x1 * c
    return out

# Greedy SPM-ish tokenization: longest-match over "▁"-joined words. Good
# enough for plain-ASCII prompts on a 2k vocab; printed so it can be checked.
vocab = {t: i for i, t in enumerate(tokens)}
def tokenize(text):
    # "ids:1,2,3" passes engine token ids straight through (for BPE vocabs this
    # script cannot tokenize, e.g. Llama-3).
    if text.startswith("ids:"):
        return [int(x) for x in text[4:].split(",") if x.strip()]
    s = "▁" + text.replace(" ", "▁")
    ids, i = [bos], 0
    while i < len(s):
        for j in range(len(s), i, -1):
            if s[i:j] in vocab:
                ids.append(vocab[s[i:j]]); i = j; break
        else:
            raise SystemExit(f"untokenizable at {s[i:]!r}")
    return ids

def run(kind):
    ids = tokenize(prompt)
    K = [[] for _ in range(n_layer * n_loops)]; V = [[] for _ in range(n_layer * n_loops)]
    emb = W["token_embd.weight"]
    head = W.get("output.weight", emb)
    out = []
    seq = list(ids)
    for step in range(len(ids) + n_gen - 1):
        tok = seq[step]
        pos = step
        x = emb[tok].astype(np.float64)
        for L in range(n_layer * n_loops):
            l = L % n_layer
            if L > 0 and l == 0 and not skip_loop_norm:
                x = rms(x, W["output_norm.weight"])
            p = f"blk.{l}."
            h = rms(x, W[p + "attn_norm.weight"])
            q = W[p + "attn_q.weight"] @ qa(h) + W.get(p + "attn_q.bias", 0)
            k = W[p + "attn_k.weight"] @ qa(h) + W.get(p + "attn_k.bias", 0)
            v = W[p + "attn_v.weight"] @ qa(h) + W.get(p + "attn_v.bias", 0)
            q = q.reshape(n_head, hd); k = k.reshape(n_kv, hd); v = v.reshape(n_kv, hd)
            q = rope(q, pos, kind); k = rope(k, pos, kind)
            K[L].append(k); V[L].append(v)
            Ks = np.stack(K[L]); Vs = np.stack(V[L])  # [T, n_kv, hd]
            att = np.zeros((n_head, hd))
            g = n_head // n_kv
            for hh in range(n_head):
                kh = Ks[:, hh // g, :]; vh = Vs[:, hh // g, :]
                sc = kh @ q[hh] / np.sqrt(hd)
                sc = np.exp(sc - sc.max()); sc /= sc.sum()
                att[hh] = sc @ vh
            x = x + W[p + "attn_output.weight"] @ qa(att.reshape(-1))
            h = rms(x, W[p + "ffn_norm.weight"])
            gt = W[p + "ffn_gate.weight"] @ qa(h)
            up = W[p + "ffn_up.weight"] @ qa(h)
            x = x + W[p + "ffn_down.weight"] @ qa(gt / (1 + np.exp(-gt)) * up)
        logits = head @ rms(x, W["output_norm.weight"])
        if os.environ.get("REF_STATS") and step == 0:
            print(f"  ref pos0 final_norm rms={np.sqrt(np.mean(rms(x, W['output_norm.weight'])**2)):.5f} "
                  f"logits rms={np.sqrt(np.mean(logits**2)):.5f} absmax={np.abs(logits).max():.5f}")
        if step >= len(ids) - 1:
            nxt = int(np.argmax(logits))
            if os.environ.get("REF_TOP") and len(out) == 1:
                for i in np.argsort(-logits)[:5]: print(f"  ref top: id={i} logit={logits[i]:.4f}")
            if os.environ.get("REF_MARGIN"):
                top = np.sort(logits)[-2:]
                print(f"  step {len(out)} tok={tokens[nxt]!r} margin={top[1]-top[0]:.4f}")
            out.append(nxt); seq.append(nxt)
    return ids, out

for kind in os.environ.get("REF_ROPE", "norm,neox").split(","):
    ids, out = run(kind)
    text = "".join(tokens[i] for i in out).replace("▁", " ")
    print(f"{kind}: prompt_ids={ids} gen_ids={out}")
    print(f"{kind}: text={text!r}")
