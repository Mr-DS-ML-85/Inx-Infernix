"""User accounts + management (StrikeDB KV-JSON backed).

Record model — a user is a JSON document at `user:{id}`:

    {id, username, email, passhash: {algo,salt,iters,hash}, created, role}

Lookups are index keys `user:name:<lower>` / `user:email:<lower>` mapping to
the user id, and `user:idseq` is incremented for monotonic ids. All writes go
through the KV JSON helpers in `db` (SET/GET/DEL) — StrikeDB does not expose
HSET/HSCAN.
"""

from __future__ import annotations

import re
import time
from typing import Any

from . import db, security

USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

ROLE_USER = "user"
ROLE_ADMIN = "admin"


def validate_credentials(username: str, email: str, password: str) -> str | None:
    if not USERNAME_RE.match(username or ""):
        return "username must be 3-32 chars: letters, digits, '.', '_', '-'"
    if email and not EMAIL_RE.match(email):
        return "invalid email address"
    if not password or len(password) < 8:
        return "password must be at least 8 characters"
    if len(password) > 512:
        return "password too long"
    return None


def public_user(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": record.get("id"),
        "username": record.get("username", ""),
        "email": record.get("email", ""),
        "role": record.get("role", ROLE_USER),
        "created": record.get("created"),
    }


async def user_by_id(user_id: str) -> dict[str, Any] | None:
    if not str(user_id).isdigit():
        return None
    r = await db.conn()
    return await db.json_get_redis(r, db.user_key(user_id))


async def user_by_username(username: str) -> dict[str, Any] | None:
    r = await db.conn()
    user_id = await r.get(db.username_index(username))
    if not user_id:
        return None
    return await db.json_get_redis(r, db.user_key(str(user_id)))


async def user_by_email(email: str) -> dict[str, Any] | None:
    r = await db.conn()
    user_id = await r.get(db.email_index(email))
    if not user_id:
        return None
    return await db.json_get_redis(r, db.user_key(str(user_id)))


async def create_user(username: str, email: str, password: str, *, role: str = ROLE_USER) -> dict[str, Any]:
    r = await db.conn()
    user_id = str(await r.incr("user:idseq"))
    passhash = security.hash_password(password)
    record = {
        "id": user_id,
        "username": username,
        "email": email,
        "passhash": passhash,
        "role": role,
        "created": time.time(),
    }
    await db.json_set(r, db.user_key(user_id), record)
    await r.set(db.username_index(username), user_id)
    if email:
        await r.set(db.email_index(email), user_id)
    return record


async def authenticate(identifier: str, password: str) -> dict[str, Any] | None:
    """identifier == username OR email (case-insensitive)."""
    if "@" in identifier:
        user = await user_by_email(identifier)
    else:
        user = await user_by_username(identifier)
    if not user:
        return None
    if not security.verify_password(password, user.get("passhash") or {}):
        return None
    return user


async def list_users() -> list[dict[str, Any]]:
    r = await db.conn()
    ids = []
    for key in await db.keys_with_prefix("user:"):
        rest = key[len("user:") :]
        if rest.isdigit():
            ids.append(rest)
    out = []
    for user_id in sorted(set(ids), key=lambda x: int(x)):
        record = await db.json_get_redis(r, db.user_key(user_id))
        if record:
            out.append(public_user(record))
    return out


async def delete_user(user_id: str) -> None:
    r = await db.conn()
    record = await user_by_id(user_id)
    if not record:
        return
    await r.delete(db.user_key(user_id))
    await r.delete(db.username_index(record.get("username", "")))
    if record.get("email"):
        await r.delete(db.email_index(record["email"]))
    # Per-user namespaces keyed `chat:{uid}:*` / `mem:{uid}:*` — enumerated
    # via KEYS and dropped wholesale so account deletion is a complete wipe.
    for key in await db.keys_with_prefix(f"chat:{user_id}:"):
        await r.delete(key)
    for key in await db.keys_with_prefix(f"mem:{user_id}:"):
        await r.delete(key)