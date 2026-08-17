"""Search + web-fetch providers.

Priority chain for live search:
  1. SearchOS  — self-hosted local index + SearXNG fallback (best quality).
  2. SearXNG   — direct JSON API fallback when SearchOS is unreachable.

For full-page markdown fetch we prefer proxify (which bypasses bot walls and
returns LLM-ready markdown), falling back to a plain HTTP read when neither
proxify nor SearchOS's /v1/extract is available.
"""

from __future__ import annotations

from typing import Any

import httpx

from . import config

SEARCHOS_HEADERS = {"Accept": "application/json"}
if config.SEARCHOS_API_KEY:
    SEARCHOS_HEADERS["Authorization"] = f"Bearer {config.SEARCHOS_API_KEY}"


def _norm_result(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": r.get("title") or "",
        "url": r.get("url") or "",
        "snippet": r.get("snippet") or r.get("content") or "",
        "score": r.get("score"),
        "source": r.get("source") or "web",
    }


async def search(query: str, num_results: int = 8) -> dict[str, Any]:
    """Return {results: [...], provider: "searchos"|"searxng", degraded: [...]}."""
    last_error: str | None = None

    if config.SEARCHOS_URL:
        try:
            return await _search_searchos(query, num_results)
        except Exception as exc:  # pragma: no cover - degraded fallback path
            last_error = f"SearchOS: {exc}"

    if config.SEARXNG_URL:
        try:
            return await _search_searxng(query, num_results)
        except Exception as exc:
            last_error = f"SearXNG: {exc}"

    if last_error:
        return {"results": [], "provider": "none", "degraded": [last_error]}
    return {
        "results": [],
        "provider": "none",
        "degraded": ["no search provider configured (set SEARCHOS_URL or SEARXNG_URL)"],
    }


async def _search_searchos(query: str, num_results: int) -> dict[str, Any]:
    url = f"{config.SEARCHOS_URL.rstrip('/')}/v1/search"
    params = {
        "q": query,
        "num_results": max(1, min(50, num_results)),
        "sources": "all",
        "cache": "true",
    }
    async with httpx.AsyncClient(timeout=config.SEARCH_TIMEOUT, follow_redirects=True) as client:
        resp = await client.get(url, params=params, headers=SEARCHOS_HEADERS)
        resp.raise_for_status()
        data = resp.json()
    results = [_norm_result(r) for r in data.get("results", []) if r.get("url")]
    return {
        "results": results,
        "provider": "searchos",
        "degraded": data.get("degraded", []),
        "total": data.get("total", len(results)),
    }


async def _search_searxng(query: str, num_results: int) -> dict[str, Any]:
    url = f"{config.SEARXNG_URL.rstrip('/')}/search"
    params = {"q": query, "format": "json", "engines": "google,bing,brave"}
    async with httpx.AsyncClient(timeout=config.SEARCH_TIMEOUT, follow_redirects=True) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
    results = [_norm_result(r) for r in data.get("results", []) if r.get("url")]
    results = results[:num_results]
    return {"results": results, "provider": "searxng", "degraded": [], "total": len(results)}


async def fetch_url(url: str, max_chars: int = 6000) -> dict[str, Any]:
    """Fetch a URL and return clean LLM-ready markdown.

    preferred: proxify /fetch (bot-wall bypass, markdown). fallback: SearchOS
    /v1/extract. last resort: plain httpx HTML + naive text conversion.
    """
    if config.PROXIFY_URL:
        try:
            return await _fetch_proxify(url, max_chars)
        except Exception as exc:  # pragma: no cover
            pass  # fall through to SearchOS extract / plain fetch

    if config.SEARCHOS_URL:
        try:
            return await _fetch_searchos(url, max_chars)
        except Exception:  # pragma: no cover
            pass

    return await _fetch_plain(url, max_chars)


async def _fetch_proxify(url: str, max_chars: int) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=config.FETCH_TIMEOUT, follow_redirects=True) as client:
        resp = await client.post(
            f"{config.PROXIFY_URL.rstrip('/')}/fetch",
            json={"url": url, "timeout": min(60.0, config.FETCH_TIMEOUT)},
        )
        resp.raise_for_status()
        data = resp.json()
    if not data.get("success"):
        raise RuntimeError(f"proxify failed: {data.get('status_code')}")
    html = data.get("html") or ""
    markdown = data.get("markdown") or _html_to_text(html)
    return {
        "url": data.get("final_url") or url,
        "markdown": markdown[:max_chars],
        "provider": "proxify",
        "strategy": data.get("strategy_used"),
        "status_code": data.get("status_code"),
    }


async def _fetch_searchos(url: str, max_chars: int) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=config.FETCH_TIMEOUT, follow_redirects=True) as client:
        resp = await client.post(
            f"{config.SEARCHOS_URL.rstrip('/')}/v1/extract",
            json={"url": url, "format": "markdown", "max_chars": max_chars},
            headers=SEARCHOS_HEADERS,
        )
        resp.raise_for_status()
        data = resp.json()
    content = data.get("markdown") or data.get("content") or data.get("text") or ""
    return {
        "url": data.get("url") or url,
        "markdown": str(content)[:max_chars],
        "provider": "searchos",
        "strategy": "extract",
        "status_code": resp.status_code,
    }


async def _fetch_plain(url: str, max_chars: int) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=config.FETCH_TIMEOUT, follow_redirects=True) as client:
        resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        html = resp.text
    return {
        "url": str(resp.url),
        "markdown": _html_to_text(html)[:max_chars],
        "provider": "plain",
        "strategy": "http",
        "status_code": resp.status_code,
    }


def _html_to_text(html: str) -> str:
    """Very small HTML → text squeeze (titles, paragraphs, code blocks)."""
    import html as _html
    import re

    html = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?is)<br\s*/?>", "\n", html)
    html = re.sub(r"(?is)</(p|div|h[1-6]|li|tr|pre)>", "\n", html)
    html = re.sub(r"(?is)<pre[^>]*>", "\n```\n", html)
    html = re.sub(r"(?is)</pre>", "\n```\n", html)
    html = re.sub(r"(?s)<[^>]+>", "", html)
    html = _html.unescape(html)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in html.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return text


async def search_providers_status() -> list[dict[str, Any]]:
    """Health probe for the search stack (used by /health/ready)."""
    from . import db as dbmod

    statuses: list[dict[str, Any]] = [{"name": "strikedb", "ok": await dbmod.ping()}]
    for name, url in (
        ("searchos", config.SEARCHOS_URL),
        ("searxng", config.SEARXNG_URL),
        ("proxify", config.PROXIFY_URL),
    ):
        if not url:
            statuses.append({"name": name, "ok": None, "note": "not configured"})
            continue
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                resp = await client.get(f"{url.rstrip('/')}/health" if name != "searxng" else url.rstrip("/") + "/", )
                statuses.append({"name": name, "ok": resp.status_code < 500})
        except Exception:
            statuses.append({"name": name, "ok": False})
    return statuses