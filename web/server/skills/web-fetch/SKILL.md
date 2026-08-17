---
name: web-fetch
description: Fetch full-page content from specific URLs (proxify anti-bot bypass, markdown output) when you need the real text behind a link.
triggers: [fetch, url, page, read this link, open this, website, source, full content, html, scrape]
---

# Web Fetch

Read the full content of pages — not just search snippets — using proxify's
anti-bot bypass (renders JS, returns clean markdown).

## Workflow
1. `web_fetch` — one URL. Use when the user gives you a link or a search
   result looks promising and you need its full text.
2. `web_fetch_multi` — many URLs at once. Use after a search to read several
   results, or to cross-check multiple sources.
3. Summarize what you read; attribute claims to their source URL.

## Rules
- Prefer fetching the top 2-3 relevant results, not every link.
- If a fetch fails or returns a bot wall, try the same URL again (proxify
  escalates strategies automatically) or search for an alternative source.
- Truncate long pages to the relevant section in what you present.
