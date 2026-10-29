#!/usr/bin/env python3
"""Compare inx's GGUF dequantizers against gguf-py's reference.

Usage: python3 -P scripts/check_dequant.py MODEL.gguf DUMP.json
(DUMP.json from `cargo test -p infernix-engine --lib dump_decoded_tensors -- --ignored`
with INX_TEST_MODEL=MODEL.gguf INX_DUMP=DUMP.json.)
"""
import json, sys
import numpy as np
import gguf
from gguf.quants import dequantize

model, dump = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(model)
tensors = {t.name: t for t in r.tensors}
d = json.load(open(dump))
bad = 0
for name, e in sorted(d.items(), key=lambda kv: kv[1]["dtype"]):
    t = tensors[name]
    ref = dequantize(t.data, t.tensor_type).reshape(-1)
    for path in ("load_f32", "decode"):
        got = np.array(e[path], dtype=np.float32)
        if got.size == 0:
            if e["dtype"] in ("F32",) and path == "decode":
                continue  # f32 tables are not row-decoded by inx
            print(f"{e['dtype']:>8} {path:>8} {name}: NOT DECODED"); bad += 1; continue
        want = ref[:got.size].astype(np.float32)
        err = np.abs(got - want).max()
        scale = np.abs(want).max() + 1e-12
        ok = err <= 1e-3 * scale
        bad += not ok
        print(f"{e['dtype']:>8} {path:>8} {'ok ' if ok else 'BAD'} max|err|={err:.3g} (scale {scale:.3g})  {name}")
sys.exit(1 if bad else 0)
