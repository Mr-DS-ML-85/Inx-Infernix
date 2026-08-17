# Nebula — OpenAI-Compatible Chat UI

A glossy, night-blue, ChatGPT/OpenWebUI-style web interface for **any**
OpenAI-compatible API. Standalone, zero dependencies, no build step — it works
straight out of the box and talks directly to your server.

![theme](https://img.shields.io/badge/theme-night_blue-6366f1) ![deps](https://img.shields.io/badge/dependencies-zero-34d399) ![license](https://img.shields.io/badge/license-MIT-38bdf8)

## Features

- 💬 **Chat** with any OpenAI-compatible endpoint — `/v1/chat/completions`,
  `/v1/models`, `/v1/health`
- ⚡ **Token streaming** (SSE) with a live cursor, plus non-streaming mode
- 🧠 **Realtime reasoning** — chain-of-thought (`reasoning_content`) streams
  live in an auto-expanded block, then collapses when done
- 🔍 **Web search (agentic tool loop)** — optional SearXNG-backed
  `web_search` tool; the model calls it, results stream back as cards, and the
  model answers from them
- ✂️ **Truncation detection** — if a response is cut off (max-token limit or
  an abrupt stop), a notice appears with **Continue** / **Regenerate**
- 📝 **Markdown rendering** — code blocks with syntax highlighting + copy
  button, tables, lists, quotes, links, images
- 🗂 **Conversation history** stored in your browser (localStorage) with
  search, rename, delete
- 🎛 **Full sampling controls** — temperature, top-p, top-k, repeat penalty,
  max tokens, seed, system prompt
- 🔧 Configurable base URL + optional Bearer API key (for remote/authed
  servers)
- ↩️ Regenerate, ✏️ edit-and-resend, 📋 copy, keyboard shortcuts
- 🟢 Live server status indicator

## Run it

The UI is pure static files. Serve the directory with any static server:

```bash
# from this directory
python3 -m http.server 8080
```

Then open <http://localhost:8080>.

> **Note:** opening `index.html` directly via `file://` works for the UI, but
> browsers block cross-origin `fetch` from `file://` — use a local server (one
> line above) so requests to your API are sent properly.

> **⚠ Port collision:** serve the UI on a **different port** from your API.
> The default Base URL is `http://127.0.0.1:8000`, so if you run
> `python3 -m http.server 8000` for the UI, the app's `/v1/*` calls hit the
> static file server and 404. Use e.g. `python3 -m http.server 8080` instead.
> The app shows a warning banner when it detects this.

### Point it at your server

Default base URL is `http://127.0.0.1:8000` (the infernix / llama.cpp default).
Open **Settings** to change it — e.g.:

| Server                    | Base URL                          |
| ------------------------- | --------------------------------- |
| infernix `inx serve`      | `http://127.0.0.1:8000`           |
| llama.cpp `llama-server`  | `http://127.0.0.1:8080`           |
| Ollama                    | `http://127.0.0.1:11434/v1`       |
| OpenAI                    | `https://api.openai.com/v1` (+ key) |
| vLLM / SGLang / LiteLLM   | your endpoint                     |

Both base URL spellings work: with or without a trailing `/v1` — the app
normalizes endpoints automatically. Set an API key for servers that require
one (sent as `Authorization: Bearer …`).

## Web search (SearXNG + tool calling)

Nebula can give the model a real `web_search` tool. The model emits a tool
call, the app queries your SearXNG instance, and the results are fed back so
the answer is grounded in live web content.

### 1. Run SearXNG (with JSON output + CORS)

```bash
# install & run
git clone https://github.com/searxng/searxng.git && cd searxng
SEARXNG_BASE_URL=http://127.0.0.1:8080 python3 -m searx.webapp
```

Two things must be true for the browser to be able to query it:

1. **JSON format enabled** — either start with `SEARXNG_SETTINGS` containing
   `search.formats: ["html", "json"]`, or edit `settings.yml`:
   `search: formats: [html, json]`. (Public instances already expose it.)
2. **CORS** — SearXNG doesn't send `Access-Control-Allow-Origin` by default,
   so a browser fetch from a different origin is blocked. Options:
   - Use a **public instance** that sends CORS headers, e.g.
     `https://searx.be` — set that as the instance URL in Settings;
   - Self-host behind a tiny reverse proxy that adds the header (nginx
     `add_header Access-Control-Allow-Origin *;`); or
   - Use the **Test connection** button in Settings — it calls the same
     JSON endpoint the app uses, so it tells you immediately whether CORS
     (browser) vs reachability (server) is the blocker.

### 2. Enable it in Nebula

- **Settings → Web search**: set your SearXNG instance URL and toggle "Web
  search on by default".
- Or hit the 🌐 button above the send button — it toggles web search for the
  next messages without changing settings.

When on, the app sends the `web_search` tool definition with every request;
if the model calls it, you'll see a **search card** with live status
(`searching…` → `✓ N results`), the results, and finally the grounded answer.
The loop is capped at 4 tool turns per message to avoid runaway searches.

> **Model note:** the loop works with any server that supports OpenAI-style
> `tool_calls` in chat completions (infernix, vLLM, SGLang, llama.cpp,
> Ollama). Models trained for tool calling (Qwen, Hermes, Functionary, …)
> produce the best results.

## Cut-off responses

If the server reports `finish_reason: "length"` (or the response plainly ends
mid-sentence without closing punctuation), Nebula shows a notice with two
buttons:

- **Continue** — asks the model to pick up exactly where it stopped
- **Regenerate** — re-rolls the answer, typically with a different length

Long answers are less likely to be cut off with the default `max_tokens`
(8192) — tune it in Settings → Sampling.

## Keyboard shortcuts

| Shortcut          | Action                |
| ----------------- | --------------------- |
| `Enter`           | Send                  |
| `Shift+Enter`     | New line              |
| `Ctrl+N`          | New chat              |
| `Ctrl+Shift+S`    | Settings              |
| `Esc`             | Close modal / sidebar |

## How it talks to the API

- `GET  /v1/models` — populate the model picker
- `GET  /v1/health` — server status dot
- `POST /v1/chat/completions` — chat, `stream: true` for SSE

All storage is local to your browser — conversations and settings never leave
your machine.

## Files

```
index.html   — app shell
styles.css   — glossy night-blue theme
app.js       — UI logic, markdown renderer, SSE client
```
