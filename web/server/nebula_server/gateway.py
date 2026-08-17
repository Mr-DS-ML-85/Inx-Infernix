"""Nebula gateway — users, per-user memory, chats, search/fetch relays.

Serves the static UI from `web/` AND a JSON API. Authentication is a
stateless HMAC token (Authorization: Bearer). Registered users get their own
isolated chat + memory namespaces in StrikeDB.

Memory is StrikeDB's engine-native agent-memory engine (MEM.REMEMBER /
MEM.RECALL / MEM.EPISODE / MEM.WM_SET) driven over RESP; this file only wires
it up and curates *what* gets stored. There are no hardcoded fact patterns:
the recall loop is input-driven, and everything the user states is eligible
for storage via the engine's derived-lineage dedup.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import chats, config, db, memory, search_providers, security, skills, users

app = FastAPI(title="Nebula Gateway", version="1.0.0", docs_url=None, redoc_url=None, openapi_url=None)


# ── auth helpers ────────────────────────────────────────────────────────


async def _user_from_token(authorization: str | None, x_user: str | None = None) -> dict[str, Any]:
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_user:
        # Internal header used by the frontend for /v1/chat passthrough.
        token = x_user.strip()
    if not token:
        raise HTTPException(status_code=401, detail="missing bearer token")
    payload = security.verify_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="invalid or expired token")
    user = None
    user_id = payload.get("sub")
    if user_id:
        user = await users.user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=401, detail="user not found")
    return user


def db_mod_lookup_user(user_id: str):
    return None  # replaced below to avoid import-time cycle


@app.get("/api/v1/health")
async def health():
    return {
        "ok": True,
        "service": "nebula",
        "strikedb": await db.ping(),
        "providers": await search_providers.search_providers_status(),
        "time": time.time(),
    }


# ── auth endpoints ──────────────────────────────────────────────────────


@app.post("/api/v1/auth/register")
async def register(req: Request):
    body = await req.json()
    username = str(body.get("username") or "").strip()
    email = str(body.get("email") or "").strip()
    password = str(body.get("password") or "")
    if err := users.validate_credentials(username, email, password):
        raise HTTPException(status_code=400, detail=err)
    if await users.user_by_username(username):
        raise HTTPException(status_code=409, detail="username already taken")
    if email and await users.user_by_email(email):
        raise HTTPException(status_code=409, detail="email already registered")
    if config.ADMIN_USERNAME and username.lower() == config.ADMIN_USERNAME.lower():
        record = await users.create_user(username, email, password, role=users.ROLE_ADMIN)
    else:
        record = await users.create_user(username, email, password)
    return {
        "token": security.issue_token(record["id"], record["username"]),
        "user": users.public_user(record),
    }


@app.post("/api/v1/auth/login")
async def login(req: Request):
    body = await req.json()
    identifier = str(body.get("identifier") or body.get("username") or "").strip()
    password = str(body.get("password") or "")
    if not identifier or not password:
        raise HTTPException(status_code=400, detail="identifier and password required")
    record = await users.authenticate(identifier, password)
    if not record:
        raise HTTPException(status_code=401, detail="invalid credentials")
    return {
        "token": security.issue_token(record["id"], record["username"]),
        "user": users.public_user(record),
    }


@app.post("/api/v1/auth/logout")
async def logout():
    # Stateless HMAC tokens: nothing to revoke client-side. Returning 204.
    return JSONResponse(status_code=204, content=None)


async def _me(authorization: str | None = Header(None)) -> dict[str, Any]:
    user = await _user_from_token(authorization)
    return users.public_user(user)


# ── memory endpoints ────────────────────────────────────────────────────


async def _memories_list(authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    return {"memories": await memory.list_memories(user["id"])}


async def _memory_add(req: Request, authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    body = await req.json()
    text = str(body.get("text") or "")
    source = str(body.get("source") or "manual")
    try:
        entry = await memory.add_memory(user["id"], text, source=source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"memory": entry}


async def _memory_update(entry_key: str, req: Request, authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    body = await req.json()
    text = str(body.get("text") or "")
    try:
        entry = await memory.update_memory(user["id"], entry_key, text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not entry:
        raise HTTPException(status_code=404, detail="memory not found")
    return {"memory": entry}


async def _memory_delete(entry_key: str, authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    if not await memory.delete_memory(user["id"], entry_key):
        raise HTTPException(status_code=404, detail="memory not found")
    return JSONResponse(status_code=204, content=None)


async def _memory_recall(req: Request, authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    body = await req.json()
    query = str(body.get("query") or "")
    top_k = int(body.get("top_k") or 5)
    return {"results": await memory.recall(user["id"], query, top_k)}


# ── chat persistence endpoints ──────────────────────────────────────────


async def _chats_list(authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    return {"chats": await chats.list_chats(user["id"])}


async def _chat_get(chat_id: str, authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    chat = await chats.get_chat(user["id"], chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="chat not found")
    return {"chat": chat}


async def _chat_put(chat_id: str, req: Request, authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    body = await req.json()
    chat = await chats.get_chat(user["id"], chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="chat not found")
    updated = await chats.update_chat(
        user["id"],
        chat_id,
        title=body.get("title"),
        model=body.get("model"),
        messages=body.get("messages"),
        server_prompt=body.get("server_prompt"),
    )
    return {"chat": updated}


async def _chat_delete(chat_id: str, authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    if not await chats.delete_chat(user["id"], chat_id):
        raise HTTPException(status_code=404, detail="chat not found")
    return JSONResponse(status_code=204, content=None)


async def _chat_full_put(req: Request, authorization: str | None = Header(None)):
    """Upsert a whole conversation object (frontend-driven sync)."""
    user = await _user_from_token(authorization)
    body = await req.json()
    stored = await chats.store_conversation(user["id"], body)
    return {"chat": chats._summary(stored)}


async def _chat_new(req: Request, authorization: str | None = Header(None)):
    user = await _user_from_token(authorization)
    body = await req.json()
    chat = await chats.create_chat(
        user["id"],
        title=str(body.get("title") or "New chat"),
        model=str(body.get("model") or "auto"),
        messages=body.get("messages"),
        server_prompt=str(body.get("server_prompt") or ""),
    )
    return {"chat": chats._summary(chat)}


# ── search / fetch relays ───────────────────────────────────────────────


async def _search(
    q: str = Query(..., min_length=1),
    num_results: int = Query(8, ge=1, le=50),
):
    result = await search_providers.search(q, num_results)
    return result


async def _search_multi(req: Request):
    body = await req.json()
    queries = [str(q) for q in (body.get("queries") or []) if str(q).strip()]
    if not queries:
        raise HTTPException(status_code=400, detail="queries required")
    engines = [str(e) for e in (body.get("engines") or [])]
    num_results = int(body.get("num_results") or 5)
    return await search_providers.search_multi(queries, engines, num_results)


async def _fetch(req: Request):
    body = await req.json()
    url = str(body.get("url") or "")
    if not url or not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="url must be http(s)")
    max_chars = int(body.get("max_chars") or 6000)
    try:
        return await search_providers.fetch_url(url, max_chars)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"fetch failed: {exc}")


async def _fetch_multi(req: Request):
    body = await req.json()
    urls = [str(u) for u in (body.get("urls") or []) if str(u).startswith(("http://", "https://"))]
    if not urls:
        raise HTTPException(status_code=400, detail="urls must be http(s)")
    max_chars = int(body.get("max_chars") or 6000)
    return await search_providers.fetch_multi(urls, max_chars)


async def _sandbox_proxy(req: Request):
    """Proxy to the agent sandbox container (terminal + CLI file explorer).

    Body: {tool: "exec"|"fs_list"|"fs_read"|"fs_write"|"fs_mkdir"|"fs_rm"|"fs_cp"|"fs_mv"|"fs_search", ...args}
    The gateway holds the sandbox URL secret so the browser never talks to
    the container directly.
    """
    body = await req.json()
    tool = str(body.get("tool") or "")
    if not tool:
        raise HTTPException(status_code=400, detail="tool required")
    base = config.SERXBOX_URL.rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise HTTPException(status_code=503, detail="sandbox not configured")

    map_tool = {
        "exec": ("POST", "/exec"),
        "fs_list": ("GET", "/fs/list"),
        "fs_read": ("GET", "/fs/read"),
        "fs_write": ("POST", "/fs/write"),
        "fs_mkdir": ("POST", "/fs/mkdir"),
        "fs_rm": ("POST", "/fs/rm"),
        "fs_cp": ("POST", "/fs/cp"),
        "fs_mv": ("POST", "/fs/mv"),
        "fs_search": ("GET", "/fs/search"),
    }
    if tool not in map_tool:
        raise HTTPException(status_code=400, detail=f"unknown tool: {tool}")
    method, path = map_tool[tool]
    params = {k: v for k, v in body.items() if k not in ("tool",)}
    try:
        timeout = httpx.Timeout(70.0, connect=4.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            if method == "POST":
                resp = await client.post(f"{base}{path}", json=params)
            else:
                resp = await client.get(f"{base}{path}", params=params)
            if resp.status_code >= 400:
                detail = "sandbox error"
                try:
                    detail = resp.json().get("detail") or detail
                except Exception:
                    pass
                raise HTTPException(status_code=resp.status_code, detail=detail)
            return resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"sandbox unreachable: {exc}")


# ── admin ───────────────────────────────────────────────────────────────


async def _require_admin(authorization: str | None = Header(None)) -> dict[str, Any]:
    user = await _user_from_token(authorization)
    if user.get("role") != users.ROLE_ADMIN:
        raise HTTPException(status_code=403, detail="admin role required")
    return user


async def _admin_users(authorization: str | None = Header(None)):
    await _require_admin(authorization)
    return {"users": await users.list_users()}


async def _admin_delete_user(user_id: str, authorization: str | None = Header(None)):
    admin = await _require_admin(authorization)
    target = await users.user_by_id(user_id)
    if not target:
        raise HTTPException(status_code=404, detail="user not found")
    if target.get("role") == users.ROLE_ADMIN and target["id"] != admin["id"]:
        raise HTTPException(status_code=403, detail="cannot delete another admin")
    await users.delete_user(user_id)
    return JSONResponse(status_code=204, content=None)


# ── static UI ───────────────────────────────────────────────────────────


# Register API routes
app.add_api_route("/api/v1/auth/me", _me, methods=["GET"])
app.add_api_route("/api/v1/memories", _memories_list, methods=["GET"])
app.add_api_route("/api/v1/memories", _memory_add, methods=["POST"])
app.add_api_route("/api/v1/memories/{entry_key}", _memory_update, methods=["PUT"])
app.add_api_route("/api/v1/memories/{entry_key}", _memory_delete, methods=["DELETE"])
app.add_api_route("/api/v1/memories/recall", _memory_recall, methods=["POST"])
app.add_api_route("/api/v1/chats", _chats_list, methods=["GET"])
app.add_api_route("/api/v1/chats", _chat_new, methods=["POST"])
app.add_api_route("/api/v1/chats/full", _chat_full_put, methods=["POST"])
app.add_api_route("/api/v1/chats/{chat_id}", _chat_get, methods=["GET"])
app.add_api_route("/api/v1/chats/{chat_id}", _chat_put, methods=["PUT"])
app.add_api_route("/api/v1/chats/{chat_id}", _chat_delete, methods=["DELETE"])
app.add_api_route("/api/v1/search", _search, methods=["GET"])
app.add_api_route("/api/v1/search/multi", _search_multi, methods=["POST"])
app.add_api_route("/api/v1/fetch", _fetch, methods=["POST"])
app.add_api_route("/api/v1/fetch/multi", _fetch_multi, methods=["POST"])
app.add_api_route("/api/v1/agent/sandbox", _sandbox_proxy, methods=["POST"])
app.add_api_route("/api/v1/admin/users", _admin_users, methods=["GET"])
app.add_api_route("/api/v1/admin/users/{user_id}", _admin_delete_user, methods=["DELETE"])

# ── chat-completions relay (memory-aware, streaming) ────────────────────


def _tail_or(body: Any) -> dict[str, Any]:
    return body if isinstance(body, dict) else {}


async def _relay_chat(req: Request, authorization: str | None = Header(None)):
    """Forward /v1/chat/completions to the model server.

    When a Nebula session token is present it (a) injects the user's relevant
    memories into the system prompt via engine-native semantic recall, (b)
    captures salient user statements into memory with the engine's
    derived-lineage dedup (no hardcoded fact patterns), and (c) persists the
    conversation. When no token is present this is a plain pass-through, so the
    gateway doubles as a CORS-free proxy for the anonymous UI.
    """
    body = await req.json()
    user = None
    if authorization and authorization.lower().startswith("bearer "):
        try:
            user = await _user_from_token(authorization)
        except HTTPException:
            user = None

    memory_hint = ""
    messages = list(body.get("messages") or [])
    if user and messages:
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if last_user:
            try:
                hits = await memory.recall(user["id"], (last_user.get("content") or ""), 6)
                if hits:
                    memory_hint = (
                        "Relevant personal facts about the user (from their saved memory):\n"
                        + "\n".join("• " + (m.get("text") or "") for m in hits)
                    )
            except Exception:
                memory_hint = ""

    # Agent skills: inject the skill index always, and the full SKILL.md body
    # of any skill whose triggers match the latest user message (progressive
    # disclosure).
    skill_hint = skills.build_skill_hint(_last_user_text(messages))
    system_blocks = []
    if memory_hint:
        system_blocks.append(memory_hint)
    if skill_hint:
        system_blocks.append(skill_hint)
    if system_blocks:
        messages = [{"role": "system", "content": "\n\n".join(system_blocks)}] + messages

    payload = {**body, "messages": messages}
    url = f"{config.INFERNIX_URL.rstrip('/')}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.INFERNIX_API_KEY:
        headers["Authorization"] = f"Bearer {config.INFERNIX_API_KEY}"

    async def forward() -> httpx.Response:
        timeout = httpx.Timeout(config.FETCH_TIMEOUT + 30.0, read=config.FETCH_TIMEOUT + 30.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            return await client.post(url, json=payload, headers=headers)

    if body.get("stream"):
        async def stream_gen():
            try:
                upstream = await forward()
            except Exception as exc:
                yield f"data: {json.dumps({'error': {'message': f'gateway upstream error: {exc}'}})}\n\n"
                yield "data: [DONE]\n\n"
                return
            if not upstream.is_success:
                detail = "upstream error"
                try:
                    detail = (upstream.json().get("error") or {}).get("message") or detail
                except Exception:
                    pass
                yield f"data: {json.dumps({'error': {'message': f'HTTP {upstream.status_code}: {detail}'}})}\n\n"
                yield "data: [DONE]\n\n"
                return
            collected: list[str] = []
            try:
                async for line in upstream.aiter_lines():
                    if line.startswith("data:"):
                        collected.append(line[5:].strip())
                        yield line + "\n\n"
                    elif line:
                        yield line + "\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': {'message': f'stream interrupted: {exc}'}})}\n\n"
                yield "data: [DONE]\n\n"
            # Post-stream side effects (memory + persistence) fire once per turn.
            await _post_turn(user, body, memory_hint, collected)

        return StreamingResponse(stream_gen(), media_type="text/event-stream")
    else:
        try:
            upstream = await forward()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"gateway upstream error: {exc}")
        try:
            result = upstream.json()
        except Exception:
            result = {"error": {"message": f"HTTP {upstream.status_code}"}}
        if not upstream.is_success:
            detail = (result.get("error") or {}).get("message") or f"HTTP {upstream.status_code}"
            raise HTTPException(status_code=upstream.status_code, detail=detail)
        reply = _extract_reply(result)
        if user and reply:
            await _post_turn(user, body, memory_hint, collected=None, reply=reply)
        return result


async def _relay_models():
    """Passthrough of the upstream /v1/models so the UI model picker works."""
    url = f"{config.INFERNIX_URL.rstrip('/')}/v1/models"
    headers = {}
    if config.INFERNIX_API_KEY:
        headers["Authorization"] = f"Bearer {config.INFERNIX_API_KEY}"
    async with httpx.AsyncClient(timeout=8.0) as client:
        resp = await client.get(url, headers=headers)
        if not resp.is_success:
            raise HTTPException(status_code=resp.status_code, detail=f"upstream /v1/models HTTP {resp.status_code}")
        return resp.json()


def _last_user_text(messages: list) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts = [
                    p.get("text") or ""
                    for p in c
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                return "".join(parts)
    return ""


async def _skills_endpoint() -> dict:
    return {"skills": skills.list_skills()}


def _extract_reply(result: dict[str, Any]) -> tuple[str | None, str | None]:
    choice = (result.get("choices") or [{}])[0]
    content = None
    tool_calls = None
    if choice:
        msg = choice.get("message") or {}
        content = msg.get("content")
        tc = msg.get("tool_calls")
        if tc:
            tool_calls = json.dumps(tc)
    return content, tool_calls


async def _post_turn(user, body, memory_hint, collected, reply=None) -> None:
    """Persist the chat + auto-learn a durable user fact (best-effort)."""
    if not user:
        return
    assistant_text = ""
    if collected:
        for chunk in collected:
            if chunk == "[DONE]":
                continue
            try:
                c = json.loads(chunk)
                delta = ((c.get("choices") or [{}])[0] or {}).get("delta") or {}
                assistant_text += delta.get("content") or ""
            except Exception:
                pass
    elif reply:
        assistant_text = reply[0] or ""
    if not assistant_text:
        return
    chat_id = body.get("chat_id") or body.get("conversation_id")
    if not chat_id:
        return
    title = str(body.get("title") or "New chat")
    msgs = list(body.get("messages") or [])
    user_text = next((m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user") or ""
    # Persist the conversation (upsert reflects the latest turn server-side).
    messages = msgs + [{"role": "assistant", "content": assistant_text}]
    chat = await chats.get_chat(user["id"], chat_id)
    if chat:
        chat["messages"] = messages
        chat.setdefault("title", title)
        await chats.update_chat(user["id"], chat_id, messages=messages)
    else:
        await chats.create_chat(user["id"], title=title, messages=messages)
    # Record the user's statement into engine-native LTM. No hardcoded fact
    # patterns or "remember that" keywords: the engine handles salience,
    # lineage, and dedup; recall is what it's built for.
    if user_text and len(user_text) > 3:
        try:
            await memory.maybe_learn(user["id"], user_text, source="chat")
        except Exception:
            pass


# ── OpenAI-compatible relay routes (registered after handlers are defined,
# and BEFORE the catch-all static mount so they are matched first) ─────────
app.add_api_route("/v1/chat/completions", _relay_chat, methods=["POST"])
app.add_api_route("/v1/models", _relay_models, methods=["GET"])
app.add_api_route("/api/v1/skills", _skills_endpoint, methods=["GET"])

# Static files (index.html, app.js, styles.css) served under their real
# paths. Mounted LAST so explicit API routes above always win; unknown paths
# fall through to the file server (html=True serves index.html for /).
app.mount("/", StaticFiles(directory=config.STATIC_DIR, html=True), name="web")