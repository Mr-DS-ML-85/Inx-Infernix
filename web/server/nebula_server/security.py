"""Auth & sessions — standard-library only.

Passwords: PBKDF2-HMAC-SHA256 with a per-user random salt (OWASP-recommended,
no external binary wheels needed on a bleeding-edge Python like 3.14).
Sessions: stateless HMAC-SHA512-signed tokens (payload.user_id / exp), so no
session table or TTL plumbing is required in the store.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from . import config


def hash_password(password: str, *, salt: bytes | None = None, iters: int | None = None) -> dict[str, Any]:
    iters = iters or config.PASSWORD_ITERS
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
    return {
        "algo": "pbkdf2_sha256",
        "salt": base64.b64encode(salt).decode("ascii"),
        "iters": iters,
        "hash": base64.b64encode(digest).decode("ascii"),
    }


def verify_password(password: str, record: dict[str, Any]) -> bool:
    try:
        salt = base64.b64decode(record["salt"])
        iters = int(record["iters"])
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        expected = base64.b64encode(digest).decode("ascii")
    except (KeyError, ValueError, TypeError):
        return False
    return hmac.compare_digest(expected, record["hash"])


def _sign(data: bytes) -> str:
    return base64.urlsafe_b64encode(
        hmac.new(config.SECRET_KEY.encode("utf-8"), data, hashlib.sha512).digest()
    ).decode("ascii")


def issue_token(user_id: str, username: str, *, ttl: int | None = None) -> str:
    ttl = ttl or config.TOKEN_TTL_SECONDS
    payload = {"sub": user_id, "name": username, "exp": int(time.time()) + ttl}
    body = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")
    return f"{body}.{_sign(body.encode('utf-8'))}"


def verify_token(token: str) -> dict[str, Any] | None:
    try:
        body, sig = token.split(".", 1)
        if not hmac.compare_digest(_sign(body.encode("utf-8")), sig):
            return None
        raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        payload = json.loads(raw)
        if int(payload.get("exp", 0)) < time.time():
            return None
        return payload
    except Exception:
        return None