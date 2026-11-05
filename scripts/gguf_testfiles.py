#!/usr/bin/env python3
"""Make GGUF test variants of an existing model (needs llama.cpp's gguf-py on
PYTHONPATH), for loader features real downloads would otherwise be needed for:

  split  SRC OUTDIR N        -> OUTDIR/<stem>-0000k-of-0000N.gguf (llama.cpp
                                gguf-split layout: metadata in shard 1, every
                                shard carries split.no / split.count /
                                split.tensors.count)
  mtp    SRC OUTDIR          -> OUTDIR/<stem>-nomtp.gguf without the NextN
                                layer + OUTDIR/MTP/mtp-<stem>.gguf with only
                                it (Unsloth's layout for small quants)
  meta   SRC OUT key=val...  -> copy with extra metadata (floats/ints by
                                value, e.g. general.sampling.temp=0.6)
"""
import os
import sys

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType


def kv_items(r):
    """(key, value, type, sub_type) for every metadata field but GGUF.*."""
    for f in r.fields.values():
        if f.name.startswith("GGUF."):
            continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            sub = f.types[1] if len(f.types) > 1 else GGUFValueType.INT32
            if sub == GGUFValueType.STRING:
                val = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
            else:
                val = [f.parts[i].tolist()[0] for i in f.data]
            yield f.name, val, t, sub
        elif t == GGUFValueType.STRING:
            yield f.name, bytes(f.parts[f.data[0]]).decode("utf-8", "replace"), t, None
        else:
            yield f.name, f.parts[f.data[0]].tolist()[0], t, None


def writer(path, arch, r, with_meta=True, extra=()):
    w = GGUFWriter(path, arch, use_temp_file=False)
    if with_meta:
        for k, v, t, sub in kv_items(r):
            if k == "general.architecture":
                continue
            w.add_key_value(k, v, t, sub_type=sub)
    for k, v, t in extra:
        w.add_key_value(k, v, t)
    return w


def add_tensor(w, t):
    # The reader's array is already in the stored layout (bytes per row for
    # quantized types); the writer derives the element shape from it.
    w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)


def finish(w):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def arch_of(r):
    return bytes(r.fields["general.architecture"].parts[r.fields["general.architecture"].data[0]]).decode()


def cmd_split(src, outdir, n):
    r = GGUFReader(src)
    arch = arch_of(r)
    stem = os.path.basename(src)[:-5]
    os.makedirs(outdir, exist_ok=True)
    ts = list(r.tensors)
    per = -(-len(ts) // n)
    for k in range(n):
        p = os.path.join(outdir, f"{stem}-{k + 1:05d}-of-{n:05d}.gguf")
        extra = [("split.no", k, GGUFValueType.UINT16), ("split.count", n, GGUFValueType.UINT16),
                 ("split.tensors.count", len(ts), GGUFValueType.INT32)]
        w = writer(p, arch, r, with_meta=(k == 0), extra=extra)
        for t in ts[k * per:(k + 1) * per]:
            add_tensor(w, t)
        finish(w)
        print(p)


def cmd_mtp(src, outdir):
    r = GGUFReader(src)
    arch = arch_of(r)
    stem = os.path.basename(src)[:-5]
    os.makedirs(os.path.join(outdir, "MTP"), exist_ok=True)
    main = os.path.join(outdir, f"{stem}-nomtp.gguf")
    side = os.path.join(outdir, "MTP", f"mtp-{stem}.gguf")
    nl = r.fields.get(f"{arch}.block_count")
    nl = nl.parts[nl.data[0]].tolist()[0]
    nextn = r.fields.get(f"{arch}.nextn_predict_layers")
    nextn = nextn.parts[nextn.data[0]].tolist()[0] if nextn else 0
    first_mtp = nl - nextn
    is_mtp = lambda name: any(name.startswith(f"blk.{i}.") for i in range(first_mtp, nl))
    w = writer(main, arch, r)
    for t in r.tensors:
        if not is_mtp(t.name):
            add_tensor(w, t)
    finish(w)
    w = writer(side, arch, r)
    for t in r.tensors:
        if is_mtp(t.name):
            add_tensor(w, t)
    finish(w)
    print(main)
    print(side)


def cmd_meta(src, out, pairs):
    r = GGUFReader(src)
    extra = []
    for p in pairs:
        k, v = p.split("=", 1)
        if "." in v or "e" in v.lower():
            extra.append((k, float(v), GGUFValueType.FLOAT32))
        else:
            extra.append((k, int(v), GGUFValueType.INT32))
    keys = {k for k, _, _ in extra}
    w = GGUFWriter(out, arch_of(r), use_temp_file=False)
    for k, v, t, sub in kv_items(r):
        if k != "general.architecture" and k not in keys:
            w.add_key_value(k, v, t, sub_type=sub)
    for k, v, t in extra:
        w.add_key_value(k, v, t)
    for t in r.tensors:
        add_tensor(w, t)
    finish(w)
    print(out)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "split":
        cmd_split(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif c == "mtp":
        cmd_mtp(sys.argv[2], sys.argv[3])
    elif c == "meta":
        cmd_meta(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.exit(__doc__)
