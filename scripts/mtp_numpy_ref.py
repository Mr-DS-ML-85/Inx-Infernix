#!/usr/bin/env python3
"""Generate the NumPy reference dump for test_module_forward_numpy_crosscheck.

Produces /tmp/mtp_ref.bin (weights + inputs) and /tmp/mtp_ref4.bin
(per-op intermediates + final output) for a tiny random MTP module that
exercises the full qwen35moe NextN block semantics:

  enorm → embedding RMSNorm, hnorm → hidden RMSNorm
  concat = [normed_emb ; normed_hidden]  (embedding FIRST — llama.cpp graph_mtp)
  x = eh_proj @ concat
  attention: packed q+gate attn_q (per-head [q|gate] halves), per-head
  RMSNorm on q/k, partial IM-RoPE (rope_dim of head_dim, NEOX pairing,
  single text position in all 4 mRoPE streams), GQA with
  kv_head = h / (H // KV) (llama.cpp mapping), causal softmax,
  sigmoid-gated attention output (fused_sigmoid_mul).
  FFN: shared-expert SwiGLU with scalar sigmoid gate (ffn_gate_inp_shexp).
  output: shared_head_norm → shared LM head.

Run from the repo root:  python3 scripts/mtp_numpy_ref.py
Requires numpy (and gguf only if regenerating from a real model — here it
uses seeded random weights so it runs anywhere).
"""
import struct

import numpy as np

rng = np.random.default_rng(42)

D, D_FFN, N_HEAD, N_KV, HEAD_DIM, ROPE_DIM, VOCAB = 64, 128, 8, 2, 16, 16, 100
N_KV_DIM = N_KV * HEAD_DIM
N_ATTN = N_HEAD * HEAD_DIM
EPS = 1e-6
FREQ_BASE = 1e7


def rn(*s):
    return rng.standard_normal(s if len(s) > 1 else s[0]).astype(np.float32)


def rms(x, w):
    return x / np.sqrt((x * x).mean() + EPS) * w


def rms_per_head(x, w, hd):
    x = x.reshape(-1, hd)
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w).ravel()


def imrope(x, nh, hd, nrot, pos, base=FREQ_BASE):
    half = nrot // 2
    out = x.reshape(nh, hd).copy()
    scale = base ** (-2.0 / nrot)
    for h in range(nh):
        for dd in range(half):
            th = pos * scale ** dd
            c, s = np.cos(th), np.sin(th)
            x0, x1 = out[h, dd], out[h, dd + half]
            out[h, dd] = x0 * c - x1 * s
            out[h, dd + half] = x0 * s + x1 * c
    return out.ravel()


enorm, hnorm = rn(D), rn(D)
eh = rn((D, 2 * D))
wq = rn((2 * N_ATTN, D))  # packed q+gate, rows 2*n_attn
wk = rn((N_KV_DIM, D))
wv = rn((N_KV_DIM, D))
wo = rn((D, N_ATTN))
q_norm, k_norm = rn(HEAD_DIM), rn(HEAD_DIM)
iln, pln = rn(D), rn(D)
wg, wu, wd = rn((D_FFN, D)), rn((D_FFN, D)), rn((D, D_FFN))
shg = rn(D)
shn = rn(D)
emb = rn(VOCAB, D)
lm = rn((VOCAB, D))

hidden = rn(D)
tok, pos = 7, 5

# ── module forward (numpy reference) ──
e = rms(emb[tok], enorm)
hn = rms(hidden, hnorm)
x = eh @ np.concatenate([e, hn])  # embedding FIRST
n1 = rms(x, iln)
qg = wq @ n1
q = np.zeros(N_ATTN, np.float32)
gate = np.zeros(N_ATTN, np.float32)
for h in range(N_HEAD):
    q[h * HEAD_DIM:(h + 1) * HEAD_DIM] = qg[h * 2 * HEAD_DIM:h * 2 * HEAD_DIM + HEAD_DIM]
    gate[h * HEAD_DIM:(h + 1) * HEAD_DIM] = qg[h * 2 * HEAD_DIM + HEAD_DIM:(h + 1) * 2 * HEAD_DIM]
q = rms_per_head(q, q_norm, HEAD_DIM)
k = rms_per_head(wk @ n1, k_norm, HEAD_DIM)
v = wv @ n1
q = imrope(q, N_HEAD, HEAD_DIM, ROPE_DIM, pos)
k = imrope(k, N_KV, HEAD_DIM, ROPE_DIM, pos)
# Causal attention; for the FIRST drafted token the cache holds a single
# entry → softmax weight = 1 (this test covers exactly that round).
att = np.zeros(N_ATTN, np.float32)
for h in range(N_HEAD):
    kv = h // (N_HEAD // N_KV)  # llama.cpp GQA mapping
    att[h * HEAD_DIM:(h + 1) * HEAD_DIM] = v[kv * HEAD_DIM:(kv + 1) * HEAD_DIM]
att = att * (1 / (1 + np.exp(-gate)))
x2 = x + wo @ att
n2 = rms(x2, pln)
g = wg @ n2
u = wu @ n2
f = g / (1 + np.exp(-g)) * u
gl = shg @ n2
x3 = x2 + (wd @ f) * (1 / (1 + np.exp(-gl)))
hn2 = rms(x3, shn)
logits = lm @ hn2
print("numpy argmax:", int(np.argmax(logits)))

# ── dumps ──
with open("/tmp/mtp_ref.bin", "wb") as fo:
    fo.write(struct.pack("<8i", D, D_FFN, N_HEAD, N_KV, HEAD_DIM, ROPE_DIM, VOCAB, tok))
    fo.write(struct.pack("<i", pos))
    fo.write(struct.pack("<i", int(np.argmax(logits))))
    for a in [hidden, enorm, hnorm, eh, wq, wk, wv, wo, q_norm, k_norm,
              iln, pln, wg, wu, wd, shg, shn, emb, lm]:
        fo.write(a.astype("<f4").tobytes())

with open("/tmp/mtp_ref4.bin", "wb") as fo:
    fo.write(hidden.astype("<f4").tobytes())
    fo.write(emb[tok].astype("<f4").tobytes())
    for a in [x, n1, q, k, v, gate, att, x2, n2, x3, hn2, logits]:
        fo.write(a.astype("<f4").tobytes())
print("wrote /tmp/mtp_ref.bin and /tmp/mtp_ref4.bin")
