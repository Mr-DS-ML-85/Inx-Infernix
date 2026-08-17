"""Per-user memory store, backed by StrikeDB's engine-native agent memory.

StrikeDB has a purpose-built agent-memory engine (see backends/StrikeDB README
"Agent memory"): hybrid semantic ANN + BM25 recall, derived-lineage facts,
working memory, episodic log, and an entity graph. We drive it directly over
the RESP wire with redis-py's `execute_command`, with zero bolted-on JSON
recall. Per-user isolation is done by namespacing through the *source* field:

  MEM.REMEMBER <text> <user_id> <salience> f1 .. f32   -> :<mem_id>
  MEM.RECALL   <k>    <query>          f1 .. f32       -> id/score/source/text…

Only a tiny shadow record `mem:{uid}:{key}` -> {mem_id, text, ...} is kept in
KV so lists / edits / deletes can resolve a user's dunder mem_id to MEM.FORGET.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import uuid
from typing import Any

from . import db

TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

MAX_MEMORIES_PER_USER = 500
MAX_MEMORY_LENGTH = 2000

# HNSW dimension for the hash-bag embedding. Any fixed dim is self-consistent
# (the engine locks dim on first insert); 32 keeps the vector tiny and few
# collisions — same trick the StrikeDB agent demo uses.
EMB_DIM = 32
DEFAULT_SALIENCE = 0.5


def new_key() -> str:
    return uuid.uuid4().hex[:12]


def sanitize(text: str) -> str:
    text = (text or "").strip()
    return text[:MAX_MEMORY_LENGTH]


def _embed(text: str, dim: int = EMB_DIM) -> list[float]:
    """Deterministic hash-bag-of-features vector (no model, no network)."""
    vec = [0.0] * dim
    for tok in TOKEN_RE.findall(text.lower()):
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
        vec[h % dim] += 1.0
    mag = math.sqrt(sum(x * x for x in vec))
    if mag == 0.0:
        return [0.0] * dim
    return [round(x / mag, 5) for x in vec]


def _fmt_vec(vec: list[float]) -> list[str]:
    return [f"{v}" for v in vec]


def _norm_id(raw: Any) -> str:
    """MEM.REMEMBER returns the id as `:<n>`; normalize to the bare number."""
    s = str(raw or "")
    m = re.search(r"(\d+)", s)
    return m.group(1) if m else s


def _parse_hits(raw: Any) -> list[list[str]]:
    """Each RECALL hit is 4 flat entries: id, score, source, text."""
    chunks = [str(x) for x in (raw or [])]
    return [chunks[i : i + 4] for i in range(0, len(chunks), 4) if i + 4 <= len(chunks)]


async def _mem_remember(r, user_id: str, text: str, salience: float) -> str:
    raw = await r.execute_command("MEM.REMEMBER", text, user_id, f"{salience}", *_fmt_vec(_embed(text)))
    return _norm_id(raw)


async def list_memories(user_id: str) -> list[dict[str, Any]]:
    r = await db.conn()
    out: list[dict[str, Any]] = []
    for key in await db.keys_with_prefix(f"mem:{user_id}:"):
        entry = await db.json_get_redis(r, key)
        if entry:
            entry.setdefault("key", key[len(f"mem:{user_id}:") :])
            out.append(entry)
    out.sort(key=lambda e: e.get("updated", 0) or e.get("created", 0), reverse=True)
    return out


async def add_memory(user_id: str, text: str, *, source: str = "manual") -> dict[str, Any]:
    r = await db.conn()
    text = sanitize(text)
    if not text:
        raise ValueError("memory text is empty")
    existing = await db.keys_with_prefix(f"mem:{user_id}:")
    if len(existing) >= MAX_MEMORIES_PER_USER:
        raise ValueError(f"memory limit reached ({MAX_MEMORIES_PER_USER} entries); delete some first")
    key = new_key()
    now = time.time()
    mem_id = await _mem_remember(r, user_id, text, DEFAULT_SALIENCE)
    entry = {
        "key": key,
        "mem_id": mem_id,
        "text": text,
        "source": source,
        "created": now,
        "updated": now,
    }
    await db.json_set(r, db.mem_key(user_id, key), entry)
    return entry


async def update_memory(user_id: str, key: str, text: str) -> dict[str, Any] | None:
    r = await db.conn()
    existing = await db.json_get_redis(r, db.mem_key(user_id, key))
    if not existing:
        return None
    text = sanitize(text)
    if not text:
        raise ValueError("memory text is empty")
    mem_id = existing.get("mem_id")
    if mem_id:
        try:
            await r.execute_command("MEM.FORGET", mem_id)
        except Exception:
            pass
    existing["text"] = text
    existing["mem_id"] = await _mem_remember(r, user_id, text, DEFAULT_SALIENCE)
    existing["updated"] = time.time()
    await db.json_set(r, db.mem_key(user_id, key), existing)
    return existing


async def delete_memory(user_id: str, key: str) -> bool:
    r = await db.conn()
    k = db.mem_key(user_id, key)
    existing = await db.json_get_redis(r, k)
    if not existing:
        return False
    mem_id = existing.get("mem_id")
    if mem_id:
        try:
            await r.execute_command("MEM.FORGET", mem_id)
        except Exception:
            pass
    await r.delete(k)
    return True


async def clear_memory(user_id: str) -> int:
    r = await db.conn()
    keys = await db.keys_with_prefix(f"mem:{user_id}:")
    for key in keys:
        entry = await db.json_get_redis(r, key)
        mem_id = (entry or {}).get("mem_id")
        if mem_id:
            try:
                await r.execute_command("MEM.FORGET", mem_id)
            except Exception:
                pass
    if keys:
        await r.delete(*keys)
    return len(keys)


async def recall(user_id: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Semantic + BM25 blended recall, restricted to the user's own memories.

    RECALL has no source filter, so we over-fetch globally (8x) and keep only
    hits whose *source* matches this user. Cross-user leakage is impossible: a
    memory's source is set to its owner's user id at REMEMBER time.
    """
    query = sanitize(query)
    if not query:
        return []
    r = await db.conn()
    fetch_k = top_k * 8 + 8
    raw = await r.execute_command("MEM.RECALL", f"{fetch_k}", query, *_fmt_vec(_embed(query)))
    want = max(1, top_k)
    out: list[dict[str, Any]] = []
    for mem_id, score, source, text in _parse_hits(raw):
        if source != user_id or not text:
            continue
        out.append({"key": mem_id, "mem_id": mem_id, "text": text, "source": source, "score": float(score)})
        if len(out) >= want:
            break
    return out


async def maybe_learn(user_id: str, text: str, source: str = "chat") -> dict[str, Any] | None:
    """Record a user statement into the engine's LTM (idempotent by exact text)."""
    text = sanitize(text)
    if not text:
        return None
    for entry in await list_memories(user_id):
        if entry.get("text") == text:
            return None
    try:
        return await add_memory(user_id, text, source=source)
    except ValueError:
        return None