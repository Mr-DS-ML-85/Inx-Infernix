"""NumPy reference for Mamba1 (mamba-130m GGUF) — layer0 single-token forward.

Cross-checks the engine's gpu_mamba1 chain op-by-op. Compares the layer-0
residual hidden against the engine's [MDBG fwd] pos=0 line (INFERNIX_DEBUG_MAMBA=1).

Run:  uv run --with gguf --with numpy python scripts/mamba_numpy_ref.py [model] [token]
"""
import sys
import numpy as np
import gguf

MODEL = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/irfan/.infernix/models/mamba-130m/mamba-130m-hf.Q4_K_M.gguf"
TOKEN = int(sys.argv[2]) if len(sys.argv) > 2 else 464  # "The"
EPS = 1e-5

g = gguf.GGUFReader(MODEL)
TDICT = {t.name: t for t in g.tensors}

def kv(key):
    fld = g.get_field(key)
    return np.frombuffer(fld.parts[fld.data[-1]], dtype=np.uint32)[0]

def raw(name):
    t = TDICT[name]
    return np.frombuffer(t.data, dtype=np.uint8)

def shape(name):
    """(rows=ne1, cols=ne0) — gguf-py shape is (ne0, ne1)."""
    t = TDICT[name]
    ne = tuple(int(x) for x in t.shape)
    return (ne[1], ne[0])

def f32(name):
    t = TDICT[name]
    ne = tuple(int(x) for x in t.shape)
    return np.frombuffer(t.data, dtype=np.float32).reshape(ne[1], ne[0]) if len(ne) > 1 \
        else np.frombuffer(t.data, dtype=np.float32)

def w(name):
    """Dequantized [rows=ne1 (out), cols=ne0 (in)] — engine QWeight layout."""
    t = TDICT[name]
    rows, cols = shape(name)
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return raw(name).view(np.float32).reshape(rows, cols)
    a = gguf.dequantize(t.data, t.tensor_type)
    return np.asarray(a, dtype=np.float32).reshape(rows, cols)

d_inner = int(kv("mamba.ssm.inner_size"))
d_state = int(kv("mamba.ssm.state_size"))
d_conv  = int(kv("mamba.ssm.conv_kernel"))
dt_rank = int(kv("mamba.ssm.time_step_rank"))
hidden  = int(kv("mamba.embedding_length"))
print(f"d_inner={d_inner} d_state={d_state} d_conv={d_conv} dt_rank={dt_rank} hidden={hidden}")

attn_norm = f32("blk.0.attn_norm.weight")
ssm_in    = w("blk.0.ssm_in.weight")        # [2*d_inner, hidden]
conv_w    = f32("blk.0.ssm_conv1d.weight")  # [d_inner, d_conv] channel-major
conv_b    = f32("blk.0.ssm_conv1d.bias")
ssm_x     = w("blk.0.ssm_x.weight")         # [dt_rank+2*d_state, d_inner]
ssm_dt    = w("blk.0.ssm_dt.weight")        # [d_inner, dt_rank]
dt_b      = f32("blk.0.ssm_dt.bias")
A         = f32("blk.0.ssm_a")              # [d_inner, d_state] channel-major
D         = f32("blk.0.ssm_d")
ssm_out   = w("blk.0.ssm_out.weight")       # [hidden, d_inner]

for nm, arr in [("ssm_in", ssm_in), ("ssm_x", ssm_x), ("ssm_dt", ssm_dt),
                ("conv_w", conv_w), ("A", A), ("ssm_out", ssm_out)]:
    print(f"{nm}: {arr.shape}")

emb = w("token_embd.weight")                # [vocab, hidden]
x = emb[TOKEN].astype(np.float32)

def rms(v, wt):
    return v / np.sqrt((v * v).mean() + EPS) * wt

n = rms(x, attn_norm)

zx = ssm_in @ n                             # [2*d_inner]: x | z
xc = zx[:d_inner].copy()
# pos-0 conv step: history zero-filled, window = [0,0,..,x]
y = conv_w[:, d_conv - 1] * xc + conv_b
xc = y / (1 + np.exp(-y))                   # SiLU

xdb = ssm_x @ xc                            # [dt_rank | B | C]
dt_in, B, C = xdb[:dt_rank], xdb[dt_rank:dt_rank + d_state], xdb[dt_rank + d_state:]
dt_raw = ssm_dt @ dt_in + dt_b
dt = np.log1p(np.exp(dt_raw))               # softplus

state = np.zeros((d_inner, d_state), np.float32)
state = state * np.exp(dt[:, None] * A) + B[None, :] * (xc * dt)[:, None]
scan = (state * C[None, :]).sum(1)

z = zx[d_inner:]
out1 = (1 / (1 + np.exp(-z))) * (scan + D * xc)

resid = x + ssm_out @ out1
print(f"n[:16]      = {n[:16]}")
print(f"zx[:16]     = {zx[:16]}")
print(f"xc[:16]     = {xc[:16]}")
print(f"xdb[:16]    = {xdb[:16]}")
print(f"scan[:16]   = {scan[:16]}")
print(f"out1[:16]   = {out1[:16]}")
print(f"numpy hidden[:8] = {resid[:8]}")
print(f"numpy norm       = {np.sqrt((resid * resid).sum()):.4f}")
print("compare with engine [MDBG fwd] pos=0 (layer0 residual)")
