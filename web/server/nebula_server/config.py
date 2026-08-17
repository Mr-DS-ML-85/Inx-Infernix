"""Nebula backend configuration — everything is env-driven (.env or shell)."""

from __future__ import annotations

import os
import secrets

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.dirname(BASE_DIR)  # web/ root (index.html, app.js, styles.css)


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def env_int(key: str, default: int) -> int:
    raw = os.environ.get(key, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


# ── Data backends ──────────────────────────────────────────────────────────
# StrikeDB speaks the RESP wire protocol, so any Redis client drives it.
STRIKEDB_URL = env("STRIKEDB_URL", "redis://127.0.0.1:6380/0")
INFERNIX_URL = env("INFERNIX_URL", "http://127.0.0.1:8880")
INFERNIX_API_KEY = env("INFERNIX_API_KEY", "")

# ── Search ─────────────────────────────────────────────────────────────────
SEARCHOS_URL = env("SEARCHOS_URL", "http://127.0.0.1:8000")
SEARCHOS_API_KEY = env("SEARCHOS_API_KEY", "")
PROXIFY_URL = env("PROXIFY_URL", "http://127.0.0.1:8080")  # proxify /fetch gateway
SEARXNG_URL = env("SEARXNG_URL", "http://127.0.0.1:8082")
SERXBOX_URL = env("SERXBOX_URL", "http://127.0.0.1:8015")  # agent sandbox (terminal + file explorer)
SEARCH_TIMEOUT = env_int("SEARCH_TIMEOUT", 20)
FETCH_TIMEOUT = env_int("FETCH_TIMEOUT", 35)

# ── Auth / sessions ────────────────────────────────────────────────────────
TOKEN_TTL_SECONDS = env_int("NEBULA_TOKEN_TTL", 7 * 24 * 3600)
PASSWORD_ITERS = env_int("NEBULA_PBKDF2_ITERS", 390000)
CHAT_MAX_MESSAGES = env_int("NEBULA_CHAT_MAX_MESSAGES", 200)

_SECRET_FILE = os.path.join(BASE_DIR, ".secret_key")


def _load_or_create_secret() -> str:
    try:
        with open(_SECRET_FILE, "r", encoding="utf-8") as fh:
            val = fh.read().strip()
            if val:
                return val
    except OSError:
        pass
    val = secrets.token_urlsafe(48)
    try:
        with open(_SECRET_FILE, "w", encoding="utf-8") as fh:
            fh.write(val + "\n")
        os.chmod(_SECRET_FILE, 0o600)
    except OSError as exc:  # pragma: no cover - read-only FS fallback
        print(f"warning: could not persist secret key ({exc}); sessions reset on restart")
    return val


SECRET_KEY = env("NEBULA_SECRET_KEY", "") or _load_or_create_secret()

# Bootstrap admin (created at startup if set).
ADMIN_USERNAME = env("NEBULA_ADMIN_USERNAME", "")
ADMIN_PASSWORD = env("NEBULA_ADMIN_PASSWORD", "")
ADMIN_EMAIL = env("NEBULA_ADMIN_EMAIL", "admin@localhost")

# ── Server ─────────────────────────────────────────────────────────────────
HOST = env("NEBULA_HOST", "0.0.0.0")
PORT = env_int("NEBULA_PORT", 8081)

# Comma-separated extra CORS origins (the static UI is served same-origin).
CORS_ORIGINS = [o.strip() for o in env("NEBULA_CORS_ORIGINS", "").split(",") if o.strip()]