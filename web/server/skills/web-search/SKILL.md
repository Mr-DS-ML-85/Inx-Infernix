---
name: web-search
description: Search the web across multiple engines (SearchOS, SearXNG, Google, Yandex, Reddit) before answering anything current or factual.
triggers: [search, web, google, yandex, reddit, news, latest, recent, current, what is new, update, 2026, compare, verify, find, lookup]
---

# Web Search

Get up-to-date, grounded information before answering anything that touches
on facts, news, products, or events that could have changed.

## Workflow
1. `web_search` — single query through SearchOS/SearXNG for default quality.
2. `web_search_multi` — parallel multi-query, multi-engine coverage when the
   answer needs breadth or cross-checking. Pass several phrasings of the same
   question. Add `engines` (`google`, `yandex`, `reddit`) when the user wants
   provider-specific or bot-walled results.
3. `web_fetch` / `web_fetch_multi` — after you have URLs, fetch the actual
   pages to read full content instead of answering from snippets.
4. Synthesize and cite the URLs you actually used.

## Rules
- Search BEFORE claiming a fact is current. Never fabricate a URL.
- Multi-fetch several top results in parallel — one call, many pages.
- When results conflict, say so and show both sources.
- Keep returned markdown within context budget.
