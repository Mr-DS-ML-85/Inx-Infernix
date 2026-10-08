"""Copy a GGUF with one structural change, to exercise the engine's load path.

Modes that the load-time guard (`dense_graph_blockers`) must REFUSE:
  layernorm   add `<arch>.attention.layer_norm_epsilon`
  yarn        add `<arch>.rope.scaling.type = yarn` (factor 4)
  alibi       add `<arch>.attention.max_alibi_bias`
  extra_bias  add an `attn_output.bias` the dense forward never reads
  shexp       add `ffn_gate_shexp` (shared-expert) tensors
  gemma       relabel the arch as `gemma` (GEGLU FFN)
  unknown     relabel the arch as one not in the RoPE pairing table
Modes the engine must ACCEPT and match `llama_numpy_ref.py` on:
  linear      add `<arch>.rope.scaling.type = linear` (factor 4)

Run:  uv run --with gguf --with numpy python scripts/gguf_variant.py <src> <dst> <mode>
"""
import sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
r = GGUFReader(src)
arch = r.fields["general.architecture"].contents()
new_arch = {"gemma": "gemma", "unknown": "totally-new-arch"}.get(mode, arch)
w = GGUFWriter(dst, new_arch)
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    nk = k.replace(arch + ".", new_arch + ".", 1) if k.startswith(arch + ".") else k
    t = f.types[0]
    if t == GGUFValueType.ARRAY: w.add_array(nk, f.contents())
    else: w.add_key_value(nk, f.contents(), t)
if mode == "layernorm":
    w.add_key_value(f"{arch}.attention.layer_norm_epsilon", 1e-5, GGUFValueType.FLOAT32)
if mode == "yarn":
    w.add_key_value(f"{arch}.rope.scaling.type", "yarn", GGUFValueType.STRING)
    w.add_key_value(f"{arch}.rope.scaling.factor", 4.0, GGUFValueType.FLOAT32)
if mode == "linear":
    w.add_key_value(f"{arch}.rope.scaling.type", "linear", GGUFValueType.STRING)
    w.add_key_value(f"{arch}.rope.scaling.factor", 4.0, GGUFValueType.FLOAT32)
if mode == "alibi":
    w.add_key_value(f"{arch}.attention.max_alibi_bias", 8.0, GGUFValueType.FLOAT32)
for t in r.tensors:
    shape = [int(x) for x in reversed(t.shape)]
    w.add_tensor(t.name, np.array(t.data).reshape(shape), raw_dtype=t.tensor_type)
if mode == "extra_bias":
    n = int(r.fields[f"{arch}.embedding_length"].contents())
    for l in range(int(r.fields[f"{arch}.block_count"].contents())):
        w.add_tensor(f"blk.{l}.attn_output.bias", np.zeros(n, dtype=np.float32))
if mode == "shexp":
    for t in r.tensors:
        if t.name.endswith("ffn_gate.weight"):
            shape = [int(x) for x in reversed(t.shape)]
            w.add_tensor(t.name.replace("ffn_gate", "ffn_gate_shexp"),
                         np.array(t.data).reshape(shape), raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
