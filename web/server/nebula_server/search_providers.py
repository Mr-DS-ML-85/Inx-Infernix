"""Search + web-fetch providers.

Priority chain for live search:
  1. SearchOS  — self-hosted local index + SearXNG fallback (best quality).
  2. Proxify   — anti-bot engine search (Google SERP / Yandex / Reddit) for
     bot-walled engines when the model asks for a specific provider.
  3. SearXNG   — direct JSON API fallback when SearchOS is unreachable.

For full-page markdown fetch we prefer proxify (which bypasses bot walls and
returns LLM-ready markdown), falling back to a plain HTTP read when neither
proxify nor SearchOS's /v1/extract is available.

The gateway exposes single-result `/api/v1/search` and `/api/v1/fetch`, plus
parallel `/api/v1/search/multi` and `/api/v1/fetch/multi` used by the agentic
tools so the model can fan out N searches and N fetches in one tool call.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from . import config

SEARCHOS_HEADERS = {"Accept": "application/json"}
if config.SEARCHOS_API_KEY:
    SEARCHOS_HEADERS["Authorization"] = f"Bearer {config.SEARCHOS_API_KEY}"

# Engine -> search URL (fetched through proxify for bot-wall bypass).
PROXIFY_ENGINE_URLS = {
    "google": "https://www.google.com/search?q={q}&num={n}",
    "yandex": "https://yandex.com/search/?text={q}&num={n}",
    "reddit": "https://www.reddit.com/search/?q={q}",
}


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


async def search_multi(
    queries: list[str], engines: list[str] | None = None, num_results: int = 5
) -> dict[str, Any]:
    """Parallel search across engines (SearchOS + optional proxify engines).

    Used by the agentic `web_search` tool so one tool call can cover a broad
    query and provider-specific queries (google/yandex/reddit) in parallel.
    """
    engines = [e for e in (engines or []) if e in PROXIFY_ENGINE_URLS]
    tasks = [search(q, num_results) for q in queries]
    for eng in engines:
        for q in queries:
            tasks.append(_search_proxify_engine(eng, q, num_results))
    results: list[dict[str, Any]] = []
    degraded: list[str] = []
    for fut in await asyncio.gather(*tasks, return_exceptions=True):
        if isinstance(fut, BaseException):
            degraded.append(str(fut))
            continue
        results.extend(fut.get("results", []))
        degraded.extend(fut.get("degraded", []) or [])
    seen: set[str] = set()
    uniq = []
    for r in results:
        u = r.get("url")
        if not u or u in seen:
            continue
        seen.add(u)
        uniq.append(r)
    return {"results": uniq[: num_results * len(queries) * 2], "provider": "multi", "degraded": degraded[:10]}


async def search_proxify(engine: str, query: str, num_results: int = 5) -> dict[str, Any]:
    """Run a single provider search through proxify's anti-bot fetch."""
    return await _search_proxify_engine(engine, query, num_results)


async def _search_proxify_engine(engine: str, query: str, num_results: int) -> dict[str, Any]:
    if engine not in PROXIFY_ENGINE_URLS:
        raise ValueError(f"unknown search engine: {engine}")
    if not config.PROXIFY_URL:
        return {"results": [], "provider": "proxify", "degraded": [f"{engine}: proxify not configured"]}
    url = PROXIFY_ENGINE_URLS[engine].format(q=query.replace(" ", "+"), n=num_results)
    data = await _proxify_fetch(url, max_chars=60_000)
    markdown = data.get("markdown") or ""
    results = _parse_serp_markdown(markdown, engine)
    if not results:
        # proxify attaches parsed google_results to metadata when its SERP
        # extractor fired.
        meta = data.get("metadata") or {}
        for r in meta.get("google_results") or []:
            results.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or r.get("link") or "",
                    "snippet": r.get("snippet") or r.get("description") or "",
                    "source": engine,
                }
            )
    return {"results": results[:num_results], "provider": f"proxify:{engine}", "degraded": []}


def _parse_serp_markdown(markdown: str, engine: str) -> list[dict[str, Any]]:
    """Naive SERP link extraction from proxify's cleaned markdown.

    Proxify renders search pages to markdown as `[title](url)` link lines; we
    peel those out as results. Good enough for grounding; the SearchOS path
    remains the primary structured source.
    """
    import re

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in markdown.splitlines():
        m = re.match(r"\s*\[([^\]]+)\]\((https?://[^)\s]+)\)\s*", line)
        if not m:
            continue
        title, url = m.group(1), m.group(2)
        if any(x in url for x in ("google.com/search", "/url?", "yandex.ru/clck", "yandex.com/search")):
            continue
        if url in seen:
            continue
        seen.add(url)
        results.append({"title": title, "url": url, "snippet": "", "source": engine})
    return results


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


async def fetch_multi(urls: list[str], max_chars: int = 6000) -> list[dict[str, Any]]:
    """Parallel fetch of many URLs — one agentic tool call, N pages."""
    results = await asyncio.gather(*[fetch_url(u, max_chars) for u in urls], return_exceptions=True)
    out: list[dict[str, Any]] = []
    for url, fut in zip(urls, results):
        if isinstance(fut, BaseException):
            out.append({"url": url, "markdown": "", "provider": "none", "error": str(fut)})
        else:
            out.append(fut)
    return out


async def _proxify_fetch(url: str, max_chars: int = 6000) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=config.FETCH_TIMEOUT, follow_redirects=True) as client:
        resp = await client.post(
            f"{config.PROXIFY_URL.rstrip('/')}/fetch",
            json={"url": url, "timeout": min(60.0, config.FETCH_TIMEOUT)},
        )
        resp.raise_for_status()
        data = resp.json()
    if not data.get("success"):
        raise RuntimeError(f"proxify failed: {data.get('status_code')} {data.get('error') or ''}")
    return {
        "url": data.get("final_url") or data.get("url") or url,
        "html": data.get("html") or "",
        "markdown": data.get("markdown") or "",
        "metadata": data.get("metadata") or {},
        "strategy_used": data.get("strategy_used"),
        "status_code": data.get("status_code"),
    }


async def _fetch_proxify(url: str, max_chars: int) -> dict[str, Any]:
    data = await _proxify_fetch(url, max_chars)
    markdown = data.get("markdown") or _html_to_text(data.get("html") or "")
    return {
        "url": data.get("url") or url,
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