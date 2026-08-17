"""Per-user chat persistence (StrikeDB KV-JSON backed).

A conversation is a JSON document at `chat:{uid}:{chat_id}`:

    {id, title, created, updated, model, messages: [...]}

Messages follow the UI's in-memory shape, so the frontend can round-trip
conversations verbatim. Enumerated with `KEYS chat:{uid}:*`.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from . import config, db


def new_chat_id() -> str:
    return uuid.uuid4().hex[:16]


async def list_chats(user_id: str) -> list[dict[str, Any]]:
    r = await db.conn()
    out: list[dict[str, Any]] = []
    for key in await db.keys_with_prefix(f"chat:{user_id}:"):
        chat = await db.json_get_redis(r, key)
        if chat:
            # Sparse message list over the wire; titles only for the sidebar.
            out.append(_summary(chat))
    out.sort(key=lambda c: c.get("updated", 0) or c.get("created", 0), reverse=True)
    return out


def _summary(chat: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": chat.get("id"),
        "title": chat.get("title", "New chat"),
        "created": chat.get("created"),
        "updated": chat.get("updated"),
        "model": chat.get("model"),
        "message_count": len(chat.get("messages") or []),
    }


async def get_chat(user_id: str, chat_id: str) -> dict[str, Any] | None:
    r = await db.conn()
    chat = await db.json_get_redis(r, db.chat_key(user_id, chat_id))
    return chat


async def create_chat(
    user_id: str,
    *,
    title: str = "New chat",
    model: str = "auto",
    messages: list[dict[str, Any]] | None = None,
    server_prompt: str = "",
) -> dict[str, Any]:
    r = await db.conn()
    chat_id = new_chat_id()
    now = time.time()
    chat = {
        "id": chat_id,
        "title": title or "New chat",
        "created": now,
        "updated": now,
        "model": model,
        "server_prompt": server_prompt,
        "messages": messages or [],
    }
    await db.json_set(r, db.chat_key(user_id, chat_id), chat)
    return chat


async def update_chat(user_id: str, chat_id: str, *, title: str | None = None, model: str | None = None, messages: list[dict[str, Any]] | None = None, server_prompt: str | None = None) -> dict[str, Any] | None:
    r = await db.conn()
    chat = await db.json_get_redis(r, db.chat_key(user_id, chat_id))
    if not chat:
        return None
    if title is not None:
        chat["title"] = title[:200] or "New chat"
    if model is not None:
        chat["model"] = model
    if server_prompt is not None:
        chat["server_prompt"] = server_prompt
    if messages is not None:
        chat["messages"] = messages
    chat["updated"] = time.time()
    await db.json_set(r, db.chat_key(user_id, chat_id), chat)
    return chat


async def delete_chat(user_id: str, chat_id: str) -> bool:
    r = await db.conn()
    existed = bool(await r.get(db.chat_key(user_id, chat_id)))
    if existed:
        await r.delete(db.chat_key(user_id, chat_id))
    return existed


async def store_conversation(user_id: str, chat: dict[str, Any]) -> dict[str, Any]:
    """Upsert a whole conversation object returned from the frontend."""
    r = await db.conn()
    chat_id = str(chat.get("id") or new_chat_id())
    existing = await db.json_get_redis(r, db.chat_key(user_id, chat_id))
    merged = {**chat, "id": chat_id}
    if existing:
        merged.setdefault("created", existing.get("created", time.time()))
    else:
        merged.setdefault("created", time.time())
    merged["updated"] = time.time()
    if not merged.get("title"):
        merged["title"] = "New chat"
    await db.json_set(r, db.chat_key(user_id, chat_id), merged)
    return merged


async def trim_chat(chat: dict[str, Any], max_messages: int = config.CHAT_MAX_MESSAGES) -> dict[str, Any]:
    """Keep the newest N messages; drop the oldest beyond the cap."""
    messages = chat.get("messages") or []
    if len(messages) > max_messages:
        chat["messages"] = messages[-max_messages:]
        chat["trimmed_from"] = len(messages) - max_messages
    return chat