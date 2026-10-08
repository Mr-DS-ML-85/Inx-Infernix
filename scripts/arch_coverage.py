#!/usr/bin/env python3
"""Text-generation + embedding architecture coverage report.

Joins `model_arches.json` (HF `model_type` -> number of Hub models) against
the reference engines checked out under research/inference-engines/:

  * vLLM's model registry       -> which task an HF architecture serves
  * llama.cpp's HF->GGUF converter -> which GGUF arch string it becomes
  * llama.cpp's per-arch graphs  -> static structure (norm kind, activation, ...)

and against this engine's own source (crates/infernix-engine/src/llama_cuda.rs)
for what the GPU forward accepts. The structural columns mirror the load-time
guard (`dense_graph_blockers`): an arch flagged here is one the engine refuses
at load instead of producing wrong output.

Only metadata is read from the reference trees; no code is reused.

Usage:  python3 scripts/arch_coverage.py  ->  docs/arch_coverage.{md,json}
"""
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "research" / "inference-engines"
ENGINE_SRC = ROOT / "crates" / "infernix-engine" / "src" / "llama_cuda.rs"

# HF model_types exercised end to end on this machine (RTX 4060), with how.
# Other model_types that share the GGUF arch are NOT promoted to verified.
VERIFIED = {
    "llama": "TinyStories-656K f16/Q8_0: greedy tokens match an independent numpy reference",
    "qwen2": "Qwen2.5-0.5B-Instruct Q4_K_M: coherent greedy output, 499 tok/s",
    "qwen3_5": "Qwen3.5-2B Q4_K_M: correct greedy answer, 139 tok/s",
    "qwen3_5_moe": "Ornith-1.5-35B Q4_K_M: this repo's production model (agent_handover.md)",
    "gemma2": "gemma-2-2b-it Q4_K_M: correct chat answer and completion (GEGLU + softcaps + SWA)",
    "mistral": "Mistral-7B-Instruct-v0.3 Q4_K_M: correct chat answer, 52 tok/s decode, ~1,100 tok/s prefill",
    "qwen3": "Qwen3-1.7B Q8_0: correct chat answer, 123 tok/s decode",
    "olmoe": "OLMoE-1B-7B Q4_K_M: correct chat answer, 184 tok/s decode",
}
# Projector / vision-tower arches the converter also registers for
# multimodal wrappers; the text arch is the one the engine loads.
NON_TEXT_GGUF = {"clip", "mmproj"}

# Encoder / seq2seq model_types the vLLM registry files under other tasks or
# omits, but which are text-embedding or text-generation models on the Hub.
CURATED_EMBEDDING = {
    "bert", "distilbert", "roberta", "xlm-roberta", "camembert", "mpnet", "albert",
    "electra", "deberta", "deberta-v2", "modernbert", "nomic_bert", "new", "eurobert",
    "jina_bert", "mobilebert", "longformer", "big_bird", "xlnet", "luke", "canine",
    "model2vec", "gte", "neobert", "ltgbert",
}
CURATED_SEQ2SEQ = {
    "t5", "mt5", "umt5", "longt5", "bart", "mbart", "marian", "pegasus", "m2m_100",
    "led", "plbart", "blenderbot", "encoder-decoder", "IndicTrans", "nllb_moe",
}
EMBED_SECTIONS = {"_EMBEDDING_MODELS", "_LATE_INTERACTION_MODELS"}
GEN_SECTIONS = {"_TEXT_GENERATION_MODELS"}

CLASS_SUFFIXES = (
    "ForConditionalGeneration", "ForCausalLM", "LMHeadModel", "ForMaskedLM",
    "ForSequenceClassification", "ForTokenClassification", "ForRewardModel",
    "ForProcessRewardModel", "EmbeddingModel", "TextModel", "Model",
)


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def class_key(cls: str) -> str:
    for suf in CLASS_SUFFIXES:
        if cls.endswith(suf) and len(cls) > len(suf):
            return norm(cls[: -len(suf)])
    return norm(cls)


def vllm_tasks():
    """HF class name -> set of vLLM registry sections."""
    text = (REF / "vllm/vllm/model_executor/models/registry.py").read_text()
    out = defaultdict(set)
    for m in re.finditer(r"^(_[A-Z_]+_MODELS) = \{(.*?)^\}", text, re.S | re.M):
        section, body = m.group(1), m.group(2)
        # Text-only tasks only: drop each registry's `# [Multimodal]` tail.
        body = body.split("# [Multimodal]")[0]
        for cls in re.findall(r'^\s+"([A-Za-z0-9_]+)":', body, re.M):
            out[cls].add(section)
    return out


def converter_arches():
    """HF class name -> GGUF arch string, resolving inherited `model_arch`."""
    consts = (REF / "llama.cpp/gguf-py/gguf/constants.py").read_text()
    names = dict(re.findall(r"MODEL_ARCH\.([A-Z0-9_]+):\s+\"([^\"]+)\"", consts))
    files = list((REF / "llama.cpp/conversion").glob("*.py"))
    files.append(REF / "llama.cpp/convert_hf_to_gguf.py")
    class_arch, class_parent, registered = {}, {}, {}
    for f in files:
        src = f.read_text()
        # Collect the names inside each `@ModelBase.register(...)` (other
        # decorators and comments may sit between it and the class line).
        pending, i = [], 0
        tok = "@ModelBase.register("
        while True:
            j = src.find(tok, i)
            c = src.find("\nclass ", i)
            if c == -1 and j == -1:
                break
            if j != -1 and (c == -1 or j < c):
                depth, k = 1, j + len(tok)
                while depth and k < len(src):
                    depth += {"(": 1, ")": -1}.get(src[k], 0)
                    k += 1
                pending += re.findall(r'"([A-Za-z0-9_]+)"', src[j:k])
                i = k
            else:
                m = re.match(r"\nclass (\w+)", src[c:])
                for r in pending:
                    registered.setdefault(r, set()).add(m.group(1))
                pending, i = [], c + 1
        for m in re.finditer(r"^class (\w+)\(([\w., ]*)\):(.*?)(?=^class |\Z)", src, re.S | re.M):
            cls, parents, body = m.group(1), m.group(2), m.group(3)
            class_parent[cls] = [p.strip() for p in parents.split(",") if p.strip()]
            a = re.search(r"^    model_arch = gguf\.MODEL_ARCH\.([A-Z0-9_]+)", body, re.M)
            if a:
                class_arch[cls] = names.get(a.group(1))

    def resolve(cls, depth=0):
        if depth > 10:
            return None
        if cls in class_arch:
            return class_arch[cls]
        for p in class_parent.get(cls, []):
            r = resolve(p, depth + 1)
            if r:
                return r
        return None

    out = defaultdict(set)
    for hf, pys in registered.items():
        for py in pys:
            a = resolve(py)
            if a:
                out[hf].add(a)
    return out


def reference_features(arch: str):
    """Static structure of a GGUF arch from its reference graph builder."""
    files = {norm(f.stem): f for f in (REF / "llama.cpp/src/models").glob("*.cpp")}
    f = files.get(norm(arch))
    if f is None:
        return None
    s = f.read_text()
    return {
        "layernorm": bool(re.search(r"LLM_NORM\b(?!_)", s)) and "LLM_NORM_RMS" not in s,
        "alibi": "alibi" in s.lower(),
        "gelu": "LLM_FFN_GELU" in s,
        "relu_sqr": "LLM_FFN_RELU_SQR" in s,
        "relu": re.search(r"LLM_FFN_RELU\b", s) is not None,
        "shexp": "SHEXP" in s,
        "exp_probs_b": "EXP_PROBS_B" in s,
        "pos_embd": "LLM_TENSOR_POS_EMBD" in s,
        "scales": re.search(r"f_(residual|logit|embedding)_scale", s) is not None,
    }


def engine_tables():
    """What the engine source accepts: RoPE table, refusals, dedicated paths."""
    src = ENGINE_SRC.read_text()
    rope = set()
    m = re.search(r"pub fn for_arch\(arch: &str\).*?\n    \}\n", src, re.S)
    if m:
        rope = set(re.findall(r'"([a-z0-9._\-]+)"', m.group(0)))
    refused = {}
    m = re.search(r"let unsupported: Option<\(&str, &str\)> = match arch\.as_str\(\) \{(.*?)_ => None,", src, re.S)
    if m:
        for arm in re.finditer(r"((?:\|?\s*\"[a-z0-9._\-]+\"\s*)+)=> Some\(\(\"([^\"]+)\"", m.group(1)):
            for a in re.findall(r'"([a-z0-9._\-]+)"', arm.group(1)):
                refused[a] = arm.group(2)
    dedicated = {"qwen35", "qwen35moe", "qwen3next", "kimi-linear", "delta-net-base"}
    return rope, refused, dedicated


def engine_status(gguf_arch, rope, refused, dedicated):
    if gguf_arch is None:
        return "missing", "no GGUF arch in the reference converter"
    if gguf_arch in refused:
        return "refused", f"refused by name ({refused[gguf_arch]})"
    if gguf_arch in dedicated:
        return "supported", "dedicated hybrid DeltaNet path"
    if gguf_arch not in rope:
        return "refused", "not in the RoPE pairing table (guard refuses at load)"
    feat = reference_features(gguf_arch) or {}
    why = []
    if gguf_arch in ("gpt2",):
        return "supported", "GPT-2 path (LayerNorm + GELU + learned positions)"
    if feat.get("layernorm"):
        why.append("LayerNorm")
    if feat.get("alibi"):
        why.append("ALiBi")
    if feat.get("relu_sqr"):
        why.append("squared-ReLU FFN")
    moe_arch = "moe" in gguf_arch or gguf_arch in ("deepseek", "arctic", "dbrx", "grok")
    if feat.get("shexp") and moe_arch:
        why.append("shared experts")
    if feat.get("exp_probs_b") and moe_arch:
        why.append("router score bias")
    if gguf_arch in ("smollm3", "exaone4", "llama4"):
        why.append("NoPE layers")
    if why:
        return "guarded", "load-time guard refuses: " + ", ".join(why)
    notes = []
    if feat.get("shexp") or feat.get("exp_probs_b"):
        notes.append("MoE checkpoints with shared experts / router bias are refused at load")
    if feat.get("scales"):
        notes.append("checkpoints declaring embedding/residual/logit scales are refused at load")
    note = "generic dense path; structural check at load"
    return "routed", note + ("; " + "; ".join(notes) if notes else "")


def main():
    hub = json.loads((ROOT / "model_arches.json").read_text())["architectures"]
    tasks = vllm_tasks()
    conv = converter_arches()

    by_key = defaultdict(lambda: {"sections": set(), "gguf": set(), "classes": set()})
    for cls, secs in tasks.items():
        e = by_key[class_key(cls)]
        e["sections"] |= secs
        e["classes"].add(cls)
    for cls, arches in conv.items():
        e = by_key[class_key(cls)]
        e["gguf"] |= arches
        e["classes"].add(cls)

    rope, refused, dedicated = engine_tables()
    rows = []
    for mt, n in hub.items():
        k = norm(mt)
        e = by_key.get(k) or by_key.get(re.sub(r"text$", "", k))
        secs = e["sections"] if e else set()
        if mt in CURATED_SEQ2SEQ:
            task = "text-generation (seq2seq)"
        elif secs & GEN_SECTIONS:
            task = "text-generation"
        elif secs & EMBED_SECTIONS or mt in CURATED_EMBEDDING:
            task = "embedding"
        else:
            continue
        text_arches = [a for a in (e["gguf"] if e else ()) if a not in NON_TEXT_GGUF]
        if task.startswith("text-generation"):
            # A generative type's GGUF arch is the decoder, not an embedding
            # variant registered for the same HF class family.
            dec = [a for a in text_arches if "embed" not in a and "bert" not in a]
            text_arches = dec or text_arches
        # Prefer the arch whose name is closest to the model_type itself.
        text_arches.sort(key=lambda a: (not k.startswith(norm(a)), -len(norm(a)), a))
        gguf = text_arches[0] if text_arches else None
        if mt in VERIFIED:
            rows.append({"model_type": mt, "hub_models": n, "task": task,
                         "gguf_arch": gguf, "status": "verified", "note": VERIFIED[mt]})
            continue
        if task.startswith("text-generation (seq2seq)") or task == "embedding":
            status, note = engine_status(gguf, rope, refused, dedicated)
            if status in ("routed", "missing"):
                status, note = ("refused" if gguf else "missing",
                                "encoder / seq2seq graph not implemented"
                                + ("" if gguf else "; no GGUF arch in the reference converter"))
        else:
            status, note = engine_status(gguf, rope, refused, dedicated)
        rows.append({"model_type": mt, "hub_models": n, "task": task,
                     "gguf_arch": gguf, "status": status, "note": note})
    rows.sort(key=lambda r: -r["hub_models"])

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "arch_coverage.json").write_text(json.dumps(rows, indent=1) + "\n")

    total = sum(hub.values())
    by_status = defaultdict(lambda: [0, 0])
    by_task = defaultdict(lambda: [0, 0])
    for r in rows:
        by_status[r["status"]][0] += 1
        by_status[r["status"]][1] += r["hub_models"]
        by_task[r["task"]][0] += 1
        by_task[r["task"]][1] += r["hub_models"]
    kept = sum(r["hub_models"] for r in rows)
    L = []
    L.append("# Text-generation & embedding architecture coverage\n")
    L.append("Generated by `scripts/arch_coverage.py` from `model_arches.json` "
             f"({len(hub)} HF `model_type`s, {total:,} Hub models). Only text-generation "
             "and embedding architectures are kept; vision, audio, diffusion, "
             "classification-only and unidentifiable custom types are dropped.\n")
    L.append(f"Kept: **{len(rows)} architectures covering {kept:,} Hub models "
             f"({100 * kept / total:.1f}% of all scanned models).**\n")
    L.append("## By task\n\n| task | archs | Hub models |\n|---|---:|---:|")
    for t, (a, m) in sorted(by_task.items(), key=lambda x: -x[1][1]):
        L.append(f"| {t} | {a} | {m:,} |")
    L.append("\n## By engine status\n")
    L.append("| status | meaning | archs | Hub models |\n|---|---|---:|---:|")
    meaning = {
        "verified": "run end to end on this machine and checked",
        "supported": "dedicated path in the engine",
        "routed": "accepted by the generic dense path (structural check at load)",
        "guarded": "refused at load with the missing feature named",
        "refused": "refused by name or graph family not implemented",
        "missing": "no GGUF mapping in the reference converter",
    }
    for s in ["verified", "supported", "routed", "guarded", "refused", "missing"]:
        a, m = by_status.get(s, [0, 0])
        L.append(f"| {s} | {meaning[s]} | {a} | {m:,} |")
    L.append("\n## Architectures with ≥ 100 Hub models\n")
    L.append("| model_type | Hub models | task | GGUF arch | status | note |\n|---|---:|---|---|---|---|")
    for r in rows:
        if r["hub_models"] < 100:
            break
        L.append(f"| `{r['model_type']}` | {r['hub_models']:,} | {r['task']} | "
                 f"{r['gguf_arch'] or '—'} | {r['status']} | {r['note']} |")
    L.append("\nFull list (all kept architectures): `docs/arch_coverage.json`.\n")
    (docs / "arch_coverage.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
