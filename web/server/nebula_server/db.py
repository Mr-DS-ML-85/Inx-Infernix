"""StrikeDB storage layer.

StrikeDB speaks the Redis RESP wire but only for the *KV subset*:
PING / SET / GET / MSET / MGET / DEL / INCR / INCRBY / KEYS (plus its own
vector/time-series/memory commands). There is no HSET / SADD / EXPIRE, so
every record is a namespaced JSON string written with SET and enumerated with
KEYS. Layout:

  user:{id}               JSON   {username, email, passhash, created}
  user:name:{lower}       string -> user id            (unique lookup)
  user:email:{lower}      string -> user id            (unique lookup)
  user:idseq              INCR   monotonic user ids
  chat:{uid}:{chat}       JSON   full conversation
  mem:{uid}:{key}         JSON   memory entry

`KEYS` is used for enumeration (per-user lists are only hundreds of keys at
most here); a Redis-style index scan it is not, but it is correct and durable.
"""

from __future__ import annotations

import json

import redis.asyncio as aioredis

from . import config

_pool: aioredis.Redis | None = None


async def conn() -> aioredis.Redis:
    """Lazily create (and health-check) the shared RESP connection pool."""
    global _pool
    if _pool is None:
        _pool = aioredis.from_url(
            config.STRIKEDB_URL,
            decode_responses=True,
            protocol=2,  # StrikeDB speaks RESP2; redis-py 8 defaults to RESP3 and
            # would send an unsupported HELLO handshake that fails every call.
            socket_connect_timeout=5.0,
            socket_timeout=8.0,
        )
    return _pool


async def ping() -> bool:
    try:
        r = await conn()
        return bool(await r.ping())
    except Exception:
        return False


# ── key helpers ────────────────────────────────────────────────────────────


def user_key(user_id: str) -> str:
    return f"user:{user_id}"


def username_index(username: str) -> str:
    return f"user:name:{username.strip().lower()}"


def email_index(email: str) -> str:
    return f"user:email:{email.strip().lower()}"


def chat_key(user_id: str, chat_id: str) -> str:
    return f"chat:{user_id}:{chat_id}"


def mem_key(user_id: str, key: str) -> str:
    return f"mem:{user_id}:{key}"


def user_id_from_key(key: str) -> str | None:
    """Return the user id for a raw `user:<id>` record key (None for indexes)."""
    rest = key[len("user:") :]
    return rest if rest.isdigit() else None


# ── json helpers ───────────────────────────────────────────────────────────
# StrikeDB's `SET` accepts exactly `key value` (no EX/NX/TTL options) and its
# `KEYS` is a literal *prefix* scan (`KEYS user:*` -> prefix `user:`; the
# trailing `*` is stripped). Sessions are stateless HMAC tokens, so no TTL.


async def json_set(r: aioredis.Redis, key: str, value: dict) -> None:
    blob = json.dumps(value, separators=(",", ":"))
    await r.set(key, blob)


async def json_get_redis(r: aioredis.Redis, key: str) -> dict | None:
    raw = await r.get(key)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


async def json_get(key: str) -> dict | None:
    r = await conn()
    return await json_get_redis(r, key)


async def keys_with_prefix(prefix: str) -> list[str]:
    """Enumerate keys sharing a literal prefix (KEYS <prefix>*)."""
    r = await conn()
    out = await r.keys(f"{prefix}*")
    return [str(k) for k in (out or [])]


async def delete_key(key: str) -> None:
    r = await conn()
    await r.delete(key)