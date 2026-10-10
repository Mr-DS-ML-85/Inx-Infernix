"""Copy a GGUF, re-encoding tensors of one GGML type (or ALL quantized 2-D
weights) into another type.

Used to A/B a weight format's GPU path on a model whose output is already
verified: same graph, same weights up to the target's rounding. gguf-py
encodes Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/MXFP4/TQ*; IQ4_NL/IQ4_XS use the simple
nearest-codebook encoders below (valid blocks, not llama.cpp's search).

Run:  python3 -P scripts/gguf_requant.py <src.gguf> <dst.gguf> <FROM|ALL|EXPERTS> <TO>
      (ALL = every quantized 2-D weight; EXPERTS = the 3-D routed-expert tensors)
"""
import sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType as T, quants

KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)

def nearest(v):
    return np.abs(v[..., None] - KV).argmin(-1).astype(np.uint8)

def pack_nibbles(idx):  # [..., 32] -> [..., 16]: low nibble j, high nibble j+16
    return (idx[..., :16] | (idx[..., 16:] << 4)).astype(np.uint8)

def enc_iq4_nl(x):
    b = x.reshape(-1, 32)
    m = b[np.arange(len(b)), np.abs(b).argmax(1)]
    d = (m / -127.0).astype(np.float16)
    df = d.astype(np.float32)
    q = nearest(np.where(df[:, None] != 0, b / np.where(df == 0, 1, df)[:, None], 0))
    out = np.concatenate([d.view(np.uint8).reshape(-1, 2), pack_nibbles(q)], 1)
    return out.reshape(x.shape[:-1] + (-1,))

def enc_iq4_xs(x):
    b = x.reshape(-1, 8, 32)
    m = np.take_along_axis(b, np.abs(b).argmax(2)[..., None], 2)[..., 0]
    s = m / -127.0                                   # per-32 scale
    d = (np.abs(s).max(1) / 31.0).astype(np.float16)
    df = d.astype(np.float32)
    ls = np.clip(np.round(s / np.where(df == 0, 1, df)[:, None]), -32, 31).astype(np.int32) + 32
    dl = df[:, None] * (ls - 32)
    q = nearest(np.where(dl[..., None] != 0, b / np.where(dl == 0, 1, dl)[..., None], 0))
    sh = np.zeros(len(b), np.uint16)
    for ib in range(8):
        sh |= ((ls[:, ib] >> 4) & 3).astype(np.uint16) << (2 * ib)
    sl = (ls[:, 0::2] & 0xF) | ((ls[:, 1::2] & 0xF) << 4)
    out = np.concatenate([d.view(np.uint8).reshape(-1, 2), sh.view(np.uint8).reshape(-1, 2),
                          sl.astype(np.uint8), pack_nibbles(q).reshape(len(b), 128)], 1)
    return out.reshape(x.shape[:-1] + (-1,))

ENC = {T.IQ4_NL: enc_iq4_nl, T.IQ4_XS: enc_iq4_xs}

if __name__ == "__main__":
    src, dst, frm, to = sys.argv[1], sys.argv[2], sys.argv[3], T[sys.argv[4]]
    r = GGUFReader(src)
    w = GGUFWriter(dst, r.fields["general.architecture"].contents())
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY: w.add_array(k, f.contents())
        else: w.add_key_value(k, f.contents(), t)
    bw = quants.GGML_QUANT_SIZES[to][0]
    n = 0
    for t in r.tensors:
        shape = [int(x) for x in reversed(t.shape)]
        quant = t.tensor_type not in (T.F32, T.F16, T.BF16)
        if frm == "ALL":       pick = quant and len(shape) == 2
        elif frm == "EXPERTS": pick = quant and "_exps." in t.name
        else:                  pick = t.tensor_type == T[frm]
        if pick and shape[-1] % bw == 0:
            x = quants.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(shape)
            q = ENC[to](x) if to in ENC else quants.quantize(x, to)
            w.add_tensor(t.name, q, raw_dtype=to)
            n += 1
        else:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"re-encoded {n} tensors -> {to.name}")
