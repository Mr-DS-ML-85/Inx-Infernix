"""Write decode reference vectors for crates/infernix-tensor/src/ggml_quant.rs.

Random blocks of every GGML weight type, decoded by gguf-py's numpy
dequantizers (an implementation independent of ours). Q1_0/Q2_0 are not in
gguf-py; their two-line decoders are written out here from ggml-quants.c.

Record: u32 ggml_type, u32 n_weights, u32 n_bytes, bytes, n_weights x f32.
Run:  python3 -P scripts/ggml_decode_ref.py crates/infernix-tensor/tests/fixtures/ggml_decode_ref.bin
"""
import struct, sys
import numpy as np
from gguf import GGMLQuantizationType as T, quants

rng = np.random.default_rng(1234)
BLOCKS = 6  # per type: two 256-weight superblocks' worth or more

def tame_f16(raw, offs, bb):
    # Keep f16 scales finite and moderate so inf/NaN never enters the comparison.
    v = raw.reshape(-1, bb)
    for o in offs:
        s = rng.uniform(-2.0, 2.0, size=v.shape[0]).astype(np.float16).view(np.uint8).reshape(-1, 2)
        v[:, o:o + 2] = s
    return v.reshape(-1)

F16_FIELDS = {  # byte offsets of f16 scale fields in each block
    "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0],
    "Q2_K": [80, 82], "Q3_K": [108], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208],
    "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0], "IQ3_S": [0], "IQ1_S": [0],
    "IQ4_NL": [0], "IQ4_XS": [0], "TQ1_0": [52], "TQ2_0": [64],
    "Q1_0": [0], "Q2_0": [0], "IQ1_M": [], "MXFP4": [], "NVFP4": [],
}
SIZES = {"Q1_0": (128, 18), "Q2_0": (64, 18)}

def ref_q1_0(raw, n):
    v = raw.reshape(-1, 18); d = v[:, :2].copy().view(np.float16).astype(np.float32)
    bits = np.unpackbits(v[:, 2:], axis=1, bitorder="little").astype(np.float32)
    return (np.where(bits > 0, 1.0, -1.0) * d).reshape(-1)

def ref_q2_0(raw, n):
    v = raw.reshape(-1, 18); d = v[:, :2].copy().view(np.float16).astype(np.float32)
    q = (v[:, 2:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    return ((q.reshape(v.shape[0], 64).astype(np.float32) - 1.0) * d).reshape(-1)

out = open(sys.argv[1], "wb")
for name, offs in F16_FIELDS.items():
    if name in SIZES:
        bw, bb = SIZES[name]; t = {"Q1_0": 41, "Q2_0": 42}[name]
    else:
        qt = getattr(T, name); t = int(qt)
        bw, bb = quants.GGML_QUANT_SIZES[qt]
    nblk = max(BLOCKS, (512 // bw))
    raw = rng.integers(0, 256, size=nblk * bb, dtype=np.uint8)
    raw = tame_f16(raw, offs, bb)
    if name == "IQ1_M":  # its f16 scale is spread over the top nibbles of 4 u16 scales
        v = raw.reshape(-1, bb); v[:, 49] = (v[:, 49] & 0x0F) | 0x30; v[:, 51] &= 0x0F; v[:, 53] = (v[:, 53] & 0x0F) | 0x30; v[:, 55] = (v[:, 55] & 0x0F) | 0x30
    if name == "NVFP4":
        v = raw.reshape(-1, bb); v[:, :4] = rng.integers(0x20, 0x50, size=(v.shape[0], 4))
    if name == "MXFP4":
        v = raw.reshape(-1, bb); v[:, 0] = rng.integers(110, 140, size=v.shape[0])
    n = nblk * bw
    if name == "Q1_0": want = ref_q1_0(raw, n)
    elif name == "Q2_0": want = ref_q2_0(raw, n)
    else: want = quants.dequantize(raw, qt).reshape(-1).astype(np.float32)
    assert want.size == n and np.isfinite(want).all(), name
    out.write(struct.pack("<III", t, n, raw.size)); out.write(raw.tobytes()); out.write(want.astype("<f4").tobytes())
    print(f"{name:8s} type={t:2d} blocks={nblk} weights={n} max|w|={np.abs(want).max():.3g}")
out.close()
