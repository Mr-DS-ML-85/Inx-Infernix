/* ════════════════════════════════════════════════════════════════════
   NEBULA — OpenAI-compatible chat UI (standalone, zero dependencies)
   ════════════════════════════════════════════════════════════════════ */
(() => {
  'use strict';

  const LS_SETTINGS = 'nebula.settings';
  const LS_STATE = 'nebula.state';

  const DEFAULT_SETTINGS = {
    baseUrl: 'http://127.0.0.1:8880',
    apiKey: '',
    model: 'auto',
    systemPrompt: `You are Nebula, a complete self-improving AI agent with persistent memory, web search, web fetch, a sandbox terminal, and a CLI file explorer. Be direct, competent, and concise. You are a TERMINAL-FIRST coding agent: to write files, use the terminal tool with a shell heredoc (cat > /workspace/file.py << 'EOF' ... EOF) — large JSON tool arguments truncate. Use file_write only for tiny snippets. When the user asks you to DO something — run a command, write code, check files, or search the web — actually do it with your tools and report the result. Personalize using what you remember about the user. Keep your reasoning brief; never paste full code into reasoning — put it in the heredoc body.`,
    temperature: 0.6,
    topP: 0.95,
    topK: 20,
    maxTokens: 4096,
    repeatPenalty: 1.15,
    seed: -1,
    stream: true,
    // Legacy boolean (pre-v4): migrated to `searchMode` on load.
    webSearch: false,
    // How web search behaves: 'auto' (default) hands the model the
    // `web_search` tool and lets IT decide when to call it; 'on' pre-searches
    // every message (manual fallback that guarantees grounding); 'off' never
    // searches. The composer 🌐 button overrides this for the session.
    searchMode: 'off',
    searxngUrl: 'http://127.0.0.1:8082',
    nebulaUrl: '',
  };

  // The web_search function handed to the model when web search is enabled.
  // Description is deliberately IMportant-heavy: most models with `auto`
  // tool_choice are conservative about calling functions unless the text
  // strongly signals "absolutely must search."
  const WEB_SEARCH_TOOL = {
    type: 'function',
    function: {
      name: 'web_search',
      description: 'Search the web for up-to-date information, recent events, factual data, news, and current knowledge. This is your only way to access information beyond your training data. You MUST use this tool when the user asks about anything that may have changed or involve recent information. Search first, then answer based on the results.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'The search query — be concise and keyword-focused' },
        },
        required: ['query'],
      },
    },
  };

  // Multi-engine search: fan out N queries across N engines in parallel.
  // Engines: searchos (local index), searxng, google, yandex, reddit (the
  // last three route through proxify for anti-bot bypass). `queries` is an
  // array so a single tool call can cover a broad query + several provider-
  // specific variations.
  const WEB_SEARCH_MULTI_TOOL = {
    type: 'function',
    function: {
      name: 'web_search_multi',
      description: 'Search the web across MULTIPLE search engines in parallel (SearchOS, SearXNG, and anti-bot Google / Yandex / Reddit through proxify). Use when the user needs broad coverage, cross-checked facts, or provider-specific results. Returns merged, de-duplicated results.',
      parameters: {
        type: 'object',
        properties: {
          queries: {
            type: 'array', items: { type: 'string' },
            description: 'One or more search queries to run (e.g. ["openai o3", "openai o3 2026 news"]). Each runs through every selected engine.',
          },
          engines: {
            type: 'array', items: { type: 'string', enum: ['google', 'yandex', 'reddit'] },
            description: 'Optional: which provider engines to add. Leave empty for default quality search.',
          },
        },
        required: ['queries'],
      },
    },
  };

  const WEB_FETCH_TOOL = {
    type: 'function',
    function: {
      name: 'web_fetch',
      description: 'Fetch a specific URL and return its clean markdown text. Use after web_search to read the full content of a promising result page, or when the user gives you a URL to read. Cannot be used on your own.',
      parameters: {
        type: 'object',
        properties: {
          url: { type: 'string', description: 'The full http(s) URL to fetch' },
        },
        required: ['url'],
      },
    },
  };

  const WEB_FETCH_MULTI_TOOL = {
    type: 'function',
    function: {
      name: 'web_fetch_multi',
      description: 'Fetch MULTIPLE URLs in parallel and return clean markdown for each. Use to read several search results, citations, or pages at once — one tool call, N pages.',
      parameters: {
        type: 'object',
        properties: {
          urls: { type: 'array', items: { type: 'string' }, description: 'Full http(s) URLs to fetch in parallel' },
        },
        required: ['urls'],
      },
    },
  };

  // Terminal + CLI file explorer inside the sandbox container. The model has
  // no vision, so file inspection is deliberately text-shaped.
  const TERMINAL_TOOL = {
    type: 'function',
    function: {
      name: 'terminal',
      description: 'Run a shell command inside the agent sandbox container (Linux, working dir /workspace). Use for coding, running scripts, git, package managers, or anything the user asks you to DO on their behalf. The sandbox is isolated — changes happen there, not on the host.',
      parameters: {
        type: 'object',
        properties: {
          cmd: { type: 'string', description: 'The shell command to run' },
          cwd: { type: 'string', description: 'Optional working directory inside /workspace' },
        },
        required: ['cmd'],
      },
    },
  };

  const FILE_LIST_TOOL = {
    type: 'function',
    function: {
      name: 'file_list',
      description: 'List the contents of a directory in the sandbox workspace, like `ls -la`. Use to explore files when the user asks you to check or work with their files.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'Directory path inside /workspace (default "/")' },
        },
      },
    },
  };

  const FILE_READ_TOOL = {
    type: 'function',
    function: {
      name: 'file_read',
      description: 'Read a text file from the sandbox workspace, like `cat`. The model has no vision, so this is how you inspect file contents.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'Path to the file inside /workspace' },
          offset: { type: 'integer', description: 'Optional byte offset to start reading from' },
        },
        required: ['path'],
      },
    },
  };

  const FILE_WRITE_TOOL = {
    type: 'function',
    function: {
      name: 'file_write',
      description: 'Create or overwrite a SMALL text file (< 20 lines) in the sandbox workspace. For larger files, use terminal with a heredoc instead: cat > /workspace/path << \'EOF\' ... EOF. Use with terminal (e.g. to run or test the file you wrote).',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'Path of the file inside /workspace' },
          content: { type: 'string', description: 'Full file content to write (keep small)' },
        },
        required: ['path', 'content'],
      },
    },
  };

  const FILE_SEARCH_TOOL = {
    type: 'function',
    function: {
      name: 'file_search',
      description: 'Grep-style text search across the sandbox workspace. Use to find which file contains a symbol, phrase, or config value.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'The literal text to search for' },
          path: { type: 'string', description: 'Optional root directory to search (default workspace root)' },
        },
        required: ['query'],
      },
    },
  };

  // Full tool roster handed to the model when agentic tools are enabled.
  const AGENT_TOOLS = [
    WEB_SEARCH_TOOL,
    WEB_SEARCH_MULTI_TOOL,
    WEB_FETCH_TOOL,
    WEB_FETCH_MULTI_TOOL,
    TERMINAL_TOOL,
    FILE_LIST_TOOL,
    FILE_READ_TOOL,
    FILE_WRITE_TOOL,
    FILE_SEARCH_TOOL,
  ];

  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];

  /* ── State ───────────────────────────────────────────────────────── */
  let settings = { ...DEFAULT_SETTINGS, ...readJson(LS_SETTINGS, {}) };
  // v3 → v4 migration: the boolean toggle became a three-state mode. Auto is
  // the new default — a stored "on" keeps forcing searches so nobody's
  // explicit choice is silently downgraded.
  if (!('searchMode' in settings)) {
    settings.searchMode = settings.webSearch ? 'on' : 'off';
  }
  let state = readJson(LS_STATE, { conversations: [], activeId: null });
  // v4 migration: the old maxTokens default was 8192. That made a 36-tok/s
  // model generate for 3+ minutes on every response. Clamp saved values
  // > 8192 down to 4096 so existing users get the new sane default too.
  if (settings.maxTokens > 8192) settings.maxTokens = 4096;
  // v5 migration: repetition was left at 1.0 (disabled). Qwen-class uncensored
  // models loop URLs/phrases endlessly with no penalty; default to 1.15.
  if (settings.repeatPenalty === undefined || settings.repeatPenalty <= 1.0) {
    settings.repeatPenalty = 1.15;
  }

  let busy = false;
  let abortCtrl = null;
  let saveTimer = null;
  let streamSaveTimer = null;
  // Session override for the 🌐 button: null follows settings; otherwise one
  // of 'auto' | 'on' | 'off' wins for this session.
  let sessionSearchOverride = null;
  // Coalesce stream re-renders to once per animation frame (the markdown
  // re-parse is the most expensive per-token work; doing it per token made
  // long streams janky).
  let streamRenderId = null;
  let streamRenderMsg = null;

  function readJson(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; }
    catch { return fallback; }
  }
  function saveState(immediate = false) {
    if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; }
    const write = () => {
      try { localStorage.setItem(LS_STATE, JSON.stringify(state)); } catch {}
    };
    if (immediate) { write(); } else { saveTimer = setTimeout(write, 400); }
  }
  function saveSettings() {
    try { localStorage.setItem(LS_SETTINGS, JSON.stringify(settings)); } catch {}
  }

  /* ══════════════════════════════════════════════════════════════════
     NEBULA BACKEND — accounts, per-user memory, chat sync, search relay
     ══════════════════════════════════════════════════════════════════ */
  const LS_SESSION = 'nebula.session';
  let session = readJson(LS_SESSION, { token: null, user: null });

  // The backend API lives on the same origin as the page itself (the Nebula
  // gateway serves both the static UI and /api/v1). Overridable for tests.
  function nebBase() {
    return settings.nebulaUrl ? settings.nebulaUrl.trim().replace(/\/+$/, '') : '';
  }
  function nebHeaders(json = false) {
    const h = {};
    if (json) h['Content-Type'] = 'application/json';
    if (session && session.token) h['Authorization'] = `Bearer ${session.token}`;
    return h;
  }
  async function nebApi(path, { method = 'GET', body = null } = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 15000);
    try {
      const res = await fetch(`${nebBase()}${path}`, {
        method,
        headers: nebHeaders(body !== null),
        body: body !== null ? JSON.stringify(body) : undefined,
        signal: ctrl.signal,
      });
      if (res.status === 204) return null;
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const msg = (data.detail && typeof data.detail === 'string')
          ? data.detail
          : (data.error && data.error.message) || `HTTP ${res.status}`;
        throw new Error(msg);
      }
      return data;
    } finally { clearTimeout(timer); }
  }
  function saveSession() {
    try { localStorage.setItem(LS_SESSION, JSON.stringify(session)); } catch {}
  }
  function loggedIn() { return !!(session && session.token); }
  function updateAccountLabel() {
    const btn = $('#btnAccount');
    btn.classList.toggle('active', loggedIn());
    $('#accountLabel').textContent = loggedIn() ? session.user.username : 'Sign in';
  }

  async function backendReady() {
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 4000);
      const res = await fetch(`${nebBase()}/api/v1/health`, { signal: ctrl.signal });
      clearTimeout(timer);
      return res.ok;
    } catch { return false; }
  }

  async function login(usernameOrEmail, password) {
    const data = await nebApi('/api/v1/auth/login', { method: 'POST', body: { identifier: usernameOrEmail, password } });
    session = { token: data.token, user: data.user };
    saveSession(); updateAccountLabel();
  }
  async function register(username, email, password) {
    const data = await nebApi('/api/v1/auth/register', { method: 'POST', body: { username, email, password } });
    session = { token: data.token, user: data.user };
    saveSession(); updateAccountLabel();
  }
  async function logout() {
    try { await nebApi('/api/v1/auth/logout', { method: 'POST' }); } catch {}
    session = { token: null, user: null };
    saveSession(); updateAccountLabel();
  }

  /* ── memory ──────────────────────────────────────────────────────── */
  async function fetchMemories() {
    const data = await nebApi('/api/v1/memories');
    return data.memories || [];
  }
  async function addMemory(text) {
    const data = await nebApi('/api/v1/memories', { method: 'POST', body: { text } });
    return data.memory;
  }
  async function editMemory(key, text) {
    const data = await nebApi(`/api/v1/memories/${encodeURIComponent(key)}`, { method: 'PUT', body: { text } });
    return data.memory;
  }
  async function deleteMemory(key) {
    await nebApi(`/api/v1/memories/${encodeURIComponent(key)}`, { method: 'DELETE' });
  }
  async function recallMemory(query, topK = 6) {
    const data = await nebApi('/api/v1/memories/recall', { method: 'POST', body: { query, top_k: topK } });
    return data.results || [];
  }
  async function buildMemoryHint(query) {
    if (!loggedIn()) return '';
    try {
      const hits = await recallMemory(query, 6);
      if (!hits.length) return '';
      const lines = hits.map((m) => '• ' + String(m.text || '').replace(/\s+/g, ' ').trim()).filter(Boolean);
      if (!lines.length) return '';
      return 'Relevant personal facts about the user:\n' + lines.join('\n');
    } catch { return ''; }
  }

  /* ── chat sync ───────────────────────────────────────────────────── */
  let chatSyncTimer = null;
  function syncChatToBackend(conv, immediate = false) {
    if (!loggedIn() || !conv) return;
    const wrap = () => {
      chatSyncTimer = null;
      nebApi('/api/v1/chats/full', { method: 'POST', body: {
        id: conv.id,
        title: conv.title,
        model: settings.model || 'auto',
        messages: conv.messages || [],
      } }).catch((e) => console.warn('chat sync failed:', e.message));
    };
    if (immediate) { wrap(); return; }
    if (chatSyncTimer) clearTimeout(chatSyncTimer);
    chatSyncTimer = setTimeout(wrap, 900);
  }
  function removeChatFromBackend(chatId) {
    if (!loggedIn()) return;
    nebApi(`/api/v1/chats/${encodeURIComponent(chatId)}`, { method: 'DELETE' })
      .catch((e) => console.warn('chat delete failed:', e.message));
  }
  async function loadBackendChats() {
    if (!loggedIn()) return;
    try {
      const data = await nebApi('/api/v1/chats');
      const chats = data.chats || [];
      if (!chats.length) return;
      // Merge server chats that don't already exist locally (local mirrors win).
      const byId = new Map(state.conversations.map((c) => [c.id, c]));
      let added = 0;
      for (const s of chats) {
        if (byId.has(s.id)) continue;
        let full = s;
        try {
          const one = await nebApi(`/api/v1/chats/${encodeURIComponent(s.id)}`);
          full = one.chat || s;
        } catch {}
        state.conversations.push({
          id: full.id || s.id,
          title: full.title || 'New chat',
          messages: full.messages || [],
          createdAt: (full.created || 0) * 1000,
          updatedAt: (full.updated || full.created || 0) * 1000,
        });
        added++;
      }
      if (added) { saveState(true); renderSidebar(); renderThread(); }
    } catch (e) { console.warn('load backend chats:', e.message); }
  }
  function syncCurrentChat() {
    const conv = activeConv();
    if (conv) syncChatToBackend(conv, true);
  }

  /* ── Small utils ─────────────────────────────────────────────────── */
  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function toast(msg, ms = 2200) {
    const t = $('#toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(t._h);
    t._h = setTimeout(() => t.classList.remove('show'), ms);
  }
  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(text);
      else {
        const ta = document.createElement('textarea');
        ta.value = text; document.body.appendChild(ta); ta.select();
        document.execCommand('copy'); ta.remove();
      }
      return true;
    } catch { return false; }
  }
  const estimateTokens = (s) => s ? Math.max(1, Math.round(s.trim().split(/\s+/).length * 1.35)) : 0;

  function newTitle(firstUserText) {
    const t = (firstUserText || 'New chat').trim().replace(/\s+/g, ' ');
    return t.length > 42 ? t.slice(0, 42).trimEnd() + '…' : t;
  }

  /* ══════════════════════════════════════════════════════════════════
     MARKDOWN RENDERER
     ══════════════════════════════════════════════════════════════════ */

  function inlineFormat(src) {
    let out = '';
    const s = src;
    const len = s.length;
    // Scan for special tokens with a combined regex.
    const RE = /(`[^`]*`)|(!\[([^\]]*)\]\(([^)\s]+)[^)]*\))|(\[([^\]]*)\]\(([^)\s]+)[^)]*\))|(~~([^~]+)~~)|(\*\*([^*]+)\*\*)|(\*([^*\n]+)\*)/g;
    let m;
    let last = 0;
    const frags = [];
    RE.lastIndex = 0;
    while ((m = RE.exec(s)) !== null) {
      if (m.index > last) frags.push({ t: 'text', v: s.slice(last, m.index) });
      if (m[1] !== undefined) frags.push({ t: 'code', v: m[1].slice(1, -1) });
      else if (m[2] !== undefined) frags.push({ t: 'image', alt: m[3], url: m[4] });
      else if (m[5] !== undefined) frags.push({ t: 'link', label: m[6], url: m[7] });
      else if (m[8] !== undefined) frags.push({ t: 'del', v: m[9] });
      else if (m[10] !== undefined) frags.push({ t: 'strong', v: m[11] });
      else if (m[12] !== undefined) frags.push({ t: 'em', v: m[13] });
      last = m.index + m[0].length;
    }
    if (last < len) frags.push({ t: 'text', v: s.slice(last) });

    for (const f of frags) {
      switch (f.t) {
        case 'text': {
          const urlRe = /(^|\s)((?:https?:\/\/|www\.)[^\s<]+)/g;
          let tt = '', l = 0, mm;
          while ((mm = urlRe.exec(f.v)) !== null) {
            tt += esc(f.v.slice(l, mm.index + mm[1].length));
            let url = mm[2];
            const display = url.length > 56 ? url.slice(0, 54) + '…' : url;
            tt += `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(display)}</a>`;
            l = mm.index + mm[0].length;
          }
          tt += esc(f.v.slice(l));
          out += tt;
          break;
        }
        case 'code': out += `<code>${esc(f.v)}</code>`; break;
        case 'strong': out += `<strong>${inlineFormat(f.v)}</strong>`; break;
        case 'em': out += `<em>${inlineFormat(f.v)}</em>`; break;
        case 'del': out += `<del>${inlineFormat(f.v)}</del>`; break;
        case 'link': {
          const url = f.url.startsWith('http') || f.url.startsWith('#') ? f.url : '#' + f.url;
          out += `<a href="${esc(url)}"${f.url.startsWith('http') ? ' target="_blank" rel="noopener noreferrer"' : ''}>${inlineFormat(f.label || f.url)}</a>`;
          break;
        }
        case 'image': {
          const u = (f.url || '').trim();
          const safeScheme = /^(https?:\/\/|\/|\.\/|\.\.\/)/i.test(u) || !/^[a-z][a-z0-9+.-]*:/i.test(u);
          if (safeScheme) out += `<img src="${esc(u)}" alt="${esc(f.alt || '')}" loading="lazy">`;
          else out += esc(f.alt || f.url);
          break;
        }
      }
    }
    return out;
  }

  /* ── Syntax highlighting ─────────────────────────────────────────── */
  const LANG_KW = {
    js: ['const','let','var','function','return','if','else','for','while','do','class','import','export','from','async','await','new','typeof','instanceof','try','catch','finally','throw','switch','case','break','continue','default','delete','in','of','yield','static','extends','super','this','void','with','debugger'],
    ts: ['const','let','var','function','return','if','else','for','while','do','class','interface','type','enum','import','export','from','async','await','new','typeof','instanceof','try','catch','finally','throw','switch','case','break','continue','default','delete','in','of','yield','static','extends','implements','super','this','readonly','private','protected','public','abstract','void','namespace','declare','keyof','infer'],
    py: ['def','class','return','if','elif','else','for','while','import','from','as','with','try','except','finally','lambda','yield','global','nonlocal','pass','break','continue','raise','assert','del','in','is','not','and','or','async','await','match','case','None','True','False','self'],
    rs: ['fn','let','mut','const','static','impl','trait','struct','enum','match','if','else','for','while','loop','return','use','mod','pub','crate','self','super','async','await','move','ref','type','where','dyn','unsafe','break','continue','in','as','macro_rules','true','false','Some','None','Ok','Err'],
    c: ['int','char','float','double','void','long','short','unsigned','signed','struct','union','enum','typedef','static','const','volatile','extern','register','auto','return','if','else','for','while','do','switch','case','break','continue','goto','sizeof','bool','true','false','NULL'],
    cpp: ['int','char','float','double','void','long','short','unsigned','signed','struct','union','enum','typedef','static','const','volatile','extern','return','if','else','for','while','do','switch','case','break','continue','goto','sizeof','class','public','private','protected','virtual','template','typename','namespace','using','new','delete','this','bool','true','false','nullptr','override','final','constexpr','auto'],
    go: ['package','import','func','var','const','type','struct','interface','map','chan','go','defer','return','if','else','for','range','switch','case','break','continue','default','select','nil','true','false','len','cap','make','new','fallthrough'],
    cs: ['public','private','protected','internal','class','interface','struct','enum','namespace','using','static','readonly','sealed','abstract','virtual','override','new','return','if','else','for','foreach','while','do','switch','case','break','continue','default','try','catch','finally','throw','async','await','var','const','this','base','true','false','null','get','set','partial','event','delegate','void','int','long','double','float','bool','string','object','is','as','in','out','ref','lock'],
    yaml: ['true','false','null','yes','no','on','off'],
    toml: ['true','false'],
    dockerfile: ['FROM','RUN','CMD','ENTRYPOINT','COPY','ADD','WORKDIR','ENV','EXPOSE','LABEL','VOLUME','USER','ARG','ONBUILD','STOPSIGNAL','HEALTHCHECK','SHELL','MAINTAINER'],
    diff: ['---','+++','@@','Index'],
    sh: ['if','then','else','elif','fi','for','while','do','done','case','esac','function','return','local','export','echo','cd','ls','rm','mkdir','cp','mv','exit','set','unset','read','test','source','sudo','grep','sed','awk','cat','printf','true','false','until','select'],
    bash: ['if','then','else','elif','fi','for','while','do','done','case','esac','function','return','local','export','echo','cd','ls','rm','mkdir','cp','mv','exit','set','unset','read','test','source','sudo','grep','sed','awk','cat','printf','true','false','until','select'],
    sh: ['if','then','else','elif','fi','for','while','do','done','case','esac','function','return','local','export','echo','cd','ls','rm','mkdir','cp','mv','exit','set','unset','read','test','source','sudo','grep','sed','awk','cat','printf','true','false','until','select'],
    json: ['true','false','null'],
    sql: ['SELECT','FROM','WHERE','INSERT','UPDATE','DELETE','CREATE','TABLE','JOIN','LEFT','RIGHT','INNER','OUTER','ON','AS','GROUP','BY','ORDER','HAVING','LIMIT','VALUES','INTO','SET','DROP','INDEX','AND','OR','NOT','NULL','PRIMARY','KEY','FOREIGN','REFERENCES','DISTINCT','COUNT','SUM','AVG','MIN','MAX','CASE','WHEN','THEN','ELSE','END','ALTER','ADD','CONSTRAINT','UNION','ALL','EXISTS','BETWEEN','LIKE','IN'],
    css: ['@media','@keyframes','@import','@font-face','@supports','important'],
    html: [],
    xml: [],
    java: ['public','private','protected','class','interface','enum','static','final','void','int','long','double','float','boolean','char','byte','short','String','new','return','if','else','for','while','do','switch','case','break','continue','try','catch','finally','throw','throws','extends','implements','import','package','this','super','abstract','synchronized','volatile','transient','instanceof','true','false','null'],
    rb: ['def','class','module','end','if','elsif','else','unless','while','until','for','in','do','yield','return','begin','rescue','ensure','require','include','extend','attr_accessor','attr_reader','attr_writer','true','false','nil','self','lambda','proc','case','when','then','break','next','redo','retry'],
    swift: ['func','var','let','class','struct','enum','protocol','extension','import','return','if','else','guard','for','while','switch','case','break','continue','try','catch','throw','throws','async','await','nil','true','false','self','init','deinit','static','final','override','in','where','associatedtype','typealias'],
  };
  const LANG_TYPES = {
    js: [], ts: ['string','number','boolean','object','array','any','unknown','never','void','symbol','bigint','Promise','Record','Partial','Required','Readonly'],
    java: ['String','Integer','Long','Double','Float','Boolean','Character','Byte','Short','Object','List','Map','Set','ArrayList','HashMap','HashSet','System','Math'],
    swift: ['Int','Double','Float','String','Bool','Array','Dictionary','Set','Optional','Any','AnyObject','Character','Void'],
    c: ['size_t','FILE','int8_t','int16_t','int32_t','int64_t','uint8_t','uint16_t','uint32_t','uint64_t','ptrdiff_t'],
    cpp: ['size_t','string','vector','map','set','unique_ptr','shared_ptr','auto_ptr','iostream','istream','ostream','int8_t','int32_t','uint8_t','uint32_t','uint64_t','pair','optional','variant','span'],
  };
  const LINE_COMMENT = { js: '//', ts: '//', java: '//', c: '//', cpp: '//', rs: '//', swift: '//', go: '//', py: '#', sh: '#', bash: '#', rb: '#', sql: '--', css: '/*' };
  const BLOCK_COMMENT = { js: '/*', ts: '/*', java: '/*', c: '/*', cpp: '/*', rs: '/*', swift: '/*', css: '/*' };

  const LANG_ALIAS = {
    python: 'py', javascript: 'js', typescript: 'ts', shell: 'sh', zsh: 'sh',
    sh: 'sh', 'c++': 'cpp', 'c#': 'cs', 'objective-c': 'c', yml: 'yaml',
    json5: 'json', text: '', txt: '', plain: '', plaintext: '', md: '', markdown: '',
  };

  function highlight(code, lang) {
    let key = (lang || '').toLowerCase().trim().split('-')[0];
    key = LANG_ALIAS[key] !== undefined ? LANG_ALIAS[key] : key;
    const kws = new Set(LANG_KW[key] || []);
    const types = new Set(LANG_TYPES[key] || []);
    const lc = LINE_COMMENT[key], bc = BLOCK_COMMENT[key];

    const reStr = /"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`/;
    const reNum = /\b\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?(?:[fFdDlLuU]|LL|ll)?\b/;
    const reId = /[A-Za-z_$][A-Za-z0-9_$]*/;

    const out = [];
    let i = 0;
    const n = code.length;

    const emit = (tok, cls) => {
      if (!tok) return;
      out.push(cls ? `<span class="${cls}">${esc(tok)}</span>` : esc(tok));
    };

    while (i < n) {
      // block comment
      if (bc && code.startsWith(bc, i)) {
        const end = code.indexOf('*/', i + 2);
        const j = end === -1 ? n : end + 2;
        emit(code.slice(i, j), 'tok-com'); i = j; continue;
      }
      // line comment
      if (lc && code.startsWith(lc, i)) {
        const j = code.indexOf('\n', i); const e = j === -1 ? n : j;
        emit(code.slice(i, e), 'tok-com'); i = e; continue;
      }
      // string
      const sm = reStr.exec(code.slice(i));
      if (sm && sm.index === 0) { emit(sm[0], 'tok-str'); i += sm[0].length; continue; }
      // number
      const nm = reNum.exec(code.slice(i));
      if (nm && nm.index === 0) { emit(nm[0], 'tok-num'); i += nm[0].length; continue; }
      // identifiers
      const im = reId.exec(code.slice(i));
      if (im && im.index === 0) {
        const w = im[0];
        const wl = w.toLowerCase();
        if (wl === 'true' || wl === 'false') { emit(w, 'tok-bool'); }
        else if (wl === 'null' || wl === 'undefined' || wl === 'nil' || wl === 'none') { emit(w, 'tok-null'); }
        else if (kws.has(w)) { emit(w, 'tok-kw'); }
        else if (types.has(w) || (/^[A-Z]/.test(w) && !kws.has(w))) { emit(w, 'tok-typ'); }
        else {
          // function call?
          const rest = code.slice(i + w.length);
          if (/^\s*\(/.test(rest) && !/^(if|for|while|switch|catch)\b/.test(w)) emit(w, 'tok-fn');
          else emit(w);
        }
        i += w.length; continue;
      }
      // operator run
      if (/^[+\-*/%=<>!&|^~?:]{1,3}/.test(code.slice(i))) {
        const om = /^[+\-*/%=<>!&|^~?:]{1,3}/.exec(code.slice(i));
        emit(om[0], 'tok-op'); i += om[0].length; continue;
      }
      if (code[i] === '#' && (key === 'c' || key === 'cpp')) {
        emit(code[i]); i++; continue;
      }
      emit(code[i]); i++;
    }
    return out.join('');
  }

  // Markdown output is a pure function of its input, so cache it keyed by the
  // source string. `renderThread()` rebuilds the whole conversation on every
  // send / tool-turn / stream-end, and without this memoization it re-ran the
  // (expensive) inline+highlight parse on every unchanged historical message —
  // repeatedly blocking the main thread and starving the streaming and health
  // probes (visible as "Server offline" flips and a stall after web searches).
  let mdCache = new Map();
  const MD_CACHE_MAX = 60;
  function cachedMarkdown(src) {
    if (!src) return '';
    const hit = mdCache.get(src);
    if (hit !== undefined) return hit;
    const html = renderMarkdown(src);
    if (mdCache.size >= MD_CACHE_MAX) mdCache.delete(mdCache.keys().next().value);
    mdCache.set(src, html);
    return html;
  }

  function renderMarkdown(src) {
    if (!src) return '';
    const lines = src.replace(/\r\n/g, '\n').split('\n');
    let html = '';
    let i = 0;
    let para = [];
    const flushPara = () => {
      if (para.length) { html += `<p>${inlineFormat(para.join('\n').replace(/\n/g, ' '))}</p>`; para = []; }
    };

    while (i < lines.length) {
      let line = lines[i];

      // fenced code
      const fence = /^```(\S*)\s*$/.exec(line);
      if (fence) {
        flushPara();
        const lang = fence[1];
        i++;
        const buf = [];
        while (i < lines.length && !/^```\s*$/.test(lines[i])) { buf.push(lines[i]); i++; }
        i++; // skip closing fence
        const code = buf.join('\n');
        const hl = highlight(code, lang);
        html += `<div class="code-head"><span class="code-lang">${esc(lang || 'code')}</span><button class="btn-copy" data-copy="${esc(encodeURIComponent(code))}" title="Copy code"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>Copy</button></div><pre><code>${hl}</code></pre>`;
        continue;
      }

      const tline = line.trim();

      // html comment skip
      if (tline.startsWith('<!--')) {
        const end = lines.findIndex((l, j) => j > i && l.includes('-->'));
        i = end === -1 ? lines.length : end + 1;
        continue;
      }

      if (tline === '') { flushPara(); i++; continue; }

      // hr
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(tline)) { flushPara(); html += '<hr>'; i++; continue; }

      // headings
      const h = /^(#{1,4})\s+(.*)$/.exec(tline);
      if (h) { flushPara(); const lvl = h[1].length; html += `<h${lvl}>${inlineFormat(h[2])}</h${lvl}>`; i++; continue; }

      // blockquote
      if (tline.startsWith('>')) {
        flushPara();
        const buf = [];
        while (i < lines.length && lines[i].trim().startsWith('>')) {
          buf.push(lines[i].trim().replace(/^>\s?/, '')); i++;
        }
        html += `<blockquote>${renderMarkdown(buf.join('\n'))}</blockquote>`;
        continue;
      }

      // unordered list
      if (/^[-*+]\s+/.test(tline) && !/^[-*+]\s*$/.test(tline)) {
        flushPara();
        html += '<ul>';
        while (i < lines.length) {
          const t = lines[i].trim();
          const m = /^[-*+]\s+(.*)$/.exec(t);
          if (!m) break;
          const task = /^\[([ xX])\]\s+(.*)$/.exec(m[1]);
          html += `<li>${task ? `<input type="checkbox" disabled ${task[1].toLowerCase() === 'x' ? 'checked' : ''}> ` : ''}${inlineFormat(task ? task[2] : m[1])}</li>`;
          i++;
          // nested continuation lines
          while (i < lines.length && lines[i].trim() !== '' && !/^[-*+]/.test(lines[i].trim()) && !/^\d+\./.test(lines[i].trim()) && !/^(#{1,4}\s|>|```)/.test(lines[i].trim())) {
            if (lines[i].trim() !== '') { html = html.slice(0, -5) + `<br>${inlineFormat(lines[i].trim())}</li>`; }
            i++;
          }
        }
        html += '</ul>';
        continue;
      }

      // ordered list
      if (/^\d+[.)]\s+/.test(tline)) {
        flushPara();
        html += '<ol>';
        while (i < lines.length) {
          const t = lines[i].trim();
          const m = /^\d+[.)]\s+(.*)$/.exec(t);
          if (!m) break;
          html += `<li>${inlineFormat(m[1])}</li>`;
          i++;
          while (i < lines.length && lines[i].trim() !== '' && !/^\d+[.)]/.test(lines[i].trim()) && !/^[-*+]\s/.test(lines[i].trim()) && !/^(#{1,4}\s|>|```)/.test(lines[i].trim())) {
            if (lines[i].trim() !== '') { html = html.slice(0, -5) + `<br>${inlineFormat(lines[i].trim())}</li>`; }
            i++;
          }
        }
        html += '</ol>';
        continue;
      }

      // table
      if (tline.includes('|') && i + 1 < lines.length && /-{2,}/.test(lines[i + 1]) && /^\s*\|?[\s:|-]+\|[\s:|-]*\s*$/.test(lines[i + 1].replace(/[^|:\-\s]/g, ''))) {
        flushPara();
        const parseRow = (r) => r.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
        const head = parseRow(tline);
        i += 2;
        html += '<table><thead><tr>' + head.map((c) => `<th>${inlineFormat(c)}</th>`).join('') + '</tr></thead><tbody>';
        while (i < lines.length && lines[i].trim().includes('|')) {
          html += '<tr>' + parseRow(lines[i]).map((c) => `<td>${inlineFormat(c)}</td>`).join('') + '</tr>';
          i++;
        }
        html += '</tbody></table>';
        continue;
      }

      // paragraph accumulation
      para.push(tline);
      i++;
    }
    flushPara();
    return html;
  }

  /* ══════════════════════════════════════════════════════════════════
     API CLIENT
     ══════════════════════════════════════════════════════════════════ */
  function base() {
    // Production mode: authenticated chat is relayed through the Nebula
    // gateway (same-origin when nebulaUrl is unset) so per-user memory recall,
    // chat persistence, and the SearchOS/proxify search stack all run
    // server-side. Falls back to the raw model base URL only when anonymous.
    if (loggedIn()) return nebBase();
    return settings.baseUrl.trim().replace(/\/+$/, '');
  }
  // True when the API base URL shares the same port as the page itself — the
  // classic footgun of `python3 -m http.server 8000` colliding with an API
  // that defaults to port 8000: every /v1/* request then 404s on the static
  // server. Cheap check, shown only when the health probe already failed.
  function apiPortCollidesWithPage() {
    try {
      const u = new URL(base());
      const apiPort = u.port || (u.protocol === 'https:' ? '443' : '80');
      const pagePort = location.port || (location.protocol === 'https:' ? '443' : '80');
      return apiPort === pagePort;
    } catch { return false; }
  }
  // OpenAI SDKs treat the base URL as already including `/v1` (e.g.
  // https://api.openai.com/v1). Accept both spellings: a base ending in /v1
  // appends the bare endpoint name, otherwise `/v1/…` is appended.
  function apiPath(p) {
    return /\/v1\/?$/i.test(base()) ? p.replace(/^\/v1/, '') : p;
  }
  function apiHeaders(json = false) {
    const h = {};
    if (json) h['Content-Type'] = 'application/json';
    // Authenticated traffic uses the Nebula session token (the gateway
    // authorizes the user and relays to the model server). Anonymous traffic
    // falls back to a configured API key for direct/remote endpoints.
    if (loggedIn()) h['Authorization'] = `Bearer ${session.token}`;
    else if (settings.apiKey) h['Authorization'] = `Bearer ${settings.apiKey}`;
    return h;
  }

  async function apiGet(path) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 5000);
    try {
      const res = await fetch(`${base()}${apiPath(path)}`, { headers: apiHeaders(), signal: ctrl.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } finally {
      clearTimeout(timer);
    }
  }

  async function fetchModels() {
    try {
      const data = await apiGet('/v1/models');
      const models = (data.data || []).map((m) => m.id).filter(Boolean);
      return models;
    } catch { return []; }
  }

  async function checkHealth() {
    try {
      const data = await apiGet('/v1/health');
      return { online: true, modelLoaded: !!data.model_loaded, status: data.status || 'ok' };
    } catch {
      return { online: false };
    }
  }

  /* ── Streaming SSE via fetch ─────────────────────────────────────── */
  function parseSSE(response, onData, onDone, onError) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    function handleChunk(text) {
      buffer += text;
      let idx;
      while ((idx = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0, idx).trim();
        buffer = buffer.slice(idx + 1);
        if (line.startsWith('data:')) {
          const payload = line.slice(5).trim();
          if (!payload) continue;
          if (payload === '[DONE]') { onDone(); return false; }
          try { onData(JSON.parse(payload)); }
          catch { /* non-JSON data — ignore */ }
        }
      }
      return true;
    }

    async function pump() {
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!handleChunk(decoder.decode(value, { stream: true }))) return;
        }
        const tail = decoder.decode();
        if (tail) handleChunk(tail);
        onDone();
      } catch (e) {
        if (e.name !== 'AbortError') onError(e);
        else onDone();
      }
    }
    pump();
  }

  /* ── Send a chat request ─────────────────────────────────────────── */
  function buildApiMessages(conversation) {
    return conversation.messages.map((m) => {
      const o = { role: m.role, content: m.content || '' };
      if (m.role === 'tool') {
        // Tool results must be tied back to the call that produced them.
        o.tool_call_id = m.tool_call_id;
        if (m.name) o.name = m.name;
      } else if (m.role === 'assistant' && m.toolCalls && m.toolCalls.length) {
        // Replay the calls the assistant made so the template can render the
        // turn. Per OpenAI, `content` must be null on a tool-only turn.
        o.tool_calls = m.toolCalls.map((tc) => ({
          id: tc.id || `call_${tc.name}`,
          type: 'function',
          function: {
            name: tc.name,
            arguments: typeof tc.arguments === 'string' ? tc.arguments : JSON.stringify(tc.arguments || {}),
          },
        }));
        if (!o.content) o.content = null;
      }
      return o;
    });
  }

  function buildPayload(conversation, model, toolsEnabled = false, memoryHint = '') {
    const p = {
      model,
      messages: buildApiMessages(conversation),
      stream: settings.stream,
      temperature: settings.temperature,
      top_p: settings.topP,
      top_k: settings.topK,
      max_tokens: settings.maxTokens,
      repetition_penalty: settings.repeatPenalty,
      seed: settings.seed,
    };
    // SKIP fantasy: server-side prompt injection is handled by the gateway.
    if (memoryHint) {
      p.messages = [{ role: 'system', content: memoryHint }, ...p.messages];
    }
    // When tools are on, hand the model the full agentic tool contract
    // (search, multi-search, multi-fetch, terminal, file explorer) so it can
    // emit `<tool_call>{...}</tool_call>` instead of guessing.
    if (toolsEnabled) {
      p.tools = AGENT_TOOLS;
      p.tool_choice = 'auto';
    }
    return p;
  }

  async function sendChat(conversationId, opts = {}) {
    const conv = state.conversations.find((c) => c.id === conversationId);
    if (!conv || busy) return;
    const userMsg = conv.messages.filter((m) => m.role === 'user').pop();
    if (!userMsg) return;

    // remove any previous assistant reply if regenerating
    if (opts.regenerate) {
      const last = conv.messages[conv.messages.length - 1];
      if (last && last.role === 'assistant') conv.messages.pop();
    }

    const model = resolveModel();
    busy = true;
    abortCtrl = new AbortController();
    setBusyUI(true);

    // Agentic loop: each `generateAssistant` call produces one assistant turn.
    // If that turn ends in tool calls (web search), they are executed and the
    // results appended as `role: "tool"` messages, then the model is asked
    // again — until it answers with plain text. Cap the iterations so a model
    // stuck in a tool loop cannot run forever.
    const mode = webSearchMode();
    const toolsEnabled = mode !== 'off';
    const maxTurns = 6;
    // The tool contract stays on across the agentic loop: a multi-step task
    // (write a file, then run it, then fix it) needs the model to keep
    // calling tools every turn. Only the forced-search mode pre-loads results
    // and can therefore drop tools after the first turn.
    let toolsExecuted = false;
    const SANDBOX_TOOLS = new Set(['terminal', 'file_list', 'file_read', 'file_write', 'file_search']);
    // Per-user memory injection: resolve relevant memories against the user's
    // last message once, then thread the hint into every model call this turn.
    let memoryHint = '';
    try { memoryHint = await buildMemoryHint(lastUserMessageText(conv)); } catch {}
    try {
      // Forced-on mode (the manual fallback): search the user's question
      // BEFORE the model answers, so grounding happens even if the model would
      // ignore the tool. In auto (default) the model decides for itself.
      if (mode === 'on') {
        const q = lastUserMessageText(conv);
        if (q) await preSearch(conv, q);
        toolsExecuted = true;
      }
      for (let turn = 1; turn <= maxTurns; turn++) {
        // Keep tools for sandbox (terminal/file) work on every turn. Drop
        // them only after a pure web-search turn — search results are already
        // in context and calling again just wastes tokens.
        const lastCalls = (() => {
          const m = conv.messages[conv.messages.length - 1];
          return (m && m.role === 'tool' && m.toolCallsUsed) || [];
        })();
        const sandboxWork = lastCalls.some((n) => SANDBOX_TOOLS.has(n));
        const wantsTools = toolsEnabled && (sandboxWork || !toolsExecuted);
        const assistant = await generateAssistant(conv, model, wantsTools, memoryHint);
        finalizeToolCalls(assistant);
        if (assistant.error) {
          finishAssistant(assistant, conv, false, true);
          break;
        }
        const calls = assistant.toolCalls;
        if (calls && calls.length) {
          if (turn >= maxTurns) {
            assistant.error = 'Stopped after too many tool calls';
            finishAssistant(assistant, conv, false, true);
            break;
          }
          await executeToolCalls(conv, assistant, calls);
          toolsExecuted = true;
          // Remember which tools ran this turn so the next iteration can
          // decide whether the contract must stay on (sandbox work).
          const msg = conv.messages[conv.messages.length - 1];
          if (msg) msg.toolCallsUsed = calls.map((t) => t.name);
          saveState(true);
          renderThread();
          continue;
        }
        finishAssistant(assistant, conv);
        break;
      }
    } catch (e) {
      const last = conv.messages[conv.messages.length - 1];
      if (e.name === 'AbortError') {
        // User pressed stop: keep partial output, no truncation notice.
        if (last && last.role === 'assistant' && last.streaming) {
          last.aborted = true;
          finishAssistant(last, conv);
        } else {
          busy = false; abortCtrl = null; setBusyUI(false); renderThread();
        }
      } else {
        if (last && last.role === 'assistant') {
          last.error = e.message || 'Request failed';
          finishAssistant(last, conv, false, true);
        } else {
          busy = false; abortCtrl = null; setBusyUI(false); renderThread();
        }
        toast('⚠ ' + (e.message || 'Request failed'));
      }
    }
  }

  /* ── One assistant turn (stream or single shot) ───────────────────── */
  function generateAssistant(conv, model, toolsEnabled, memoryHint = '') {
    return new Promise((resolve, reject) => {
      const assistant = {
        id: uid(), role: 'assistant', content: '', reasoning: '',
        error: null, ts: Date.now(), streaming: true, aborted: false,
      };
      conv.messages.push(assistant);
      saveState(true);
      renderThread();

      const payload = buildPayload(conv, model, toolsEnabled, memoryHint);
      const url = `${base()}${apiPath('/v1/chat/completions')}`;
      // Per-request controller so a *stalled* stream can be killed independently
      // of the user's Stop button (abortCtrl) — otherwise a server that accepts
      // the connection but never emits data leaves the thread stuck on
      // "thinking" forever.
      const localCtrl = new AbortController();
      const onUserAbort = () => localCtrl.abort();
      if (abortCtrl) abortCtrl.signal.addEventListener('abort', onUserAbort, { once: true });
      let lastChunk = Date.now();
      let watchdogId = null;
      const finish = (err) => {
        if (watchdogId) { clearInterval(watchdogId); watchdogId = null; }
        if (abortCtrl) abortCtrl.signal.removeEventListener('abort', onUserAbort);
        assistant.streaming = false;
        if (err) assistant.error = err;
        resolve(assistant);
      };
      // First token gets a generous budget (long prefill / CUDA-graph capture);
      // once bytes are flowing, any 30s gap without progress is a stall.
      const STALL_MS = 30000;
      const FIRST_TOKEN_MS = 150000;
      watchdogId = setInterval(() => {
        const started = !!(assistant.content || assistant.reasoning);
        const limit = started ? STALL_MS : FIRST_TOKEN_MS;
        if (Date.now() - lastChunk > limit) {
          localCtrl.abort();
          finish(new Error(
            started
              ? 'Response stalled — the server stopped sending data. Check that it is still running.'
              : 'No response in ' + (FIRST_TOKEN_MS / 1000) + 's — the server did not start streaming. Check that it is running.'
          ));
        }
      }, 4000);

      if (settings.stream) {
        fetch(url, { method: 'POST', headers: apiHeaders(true), body: JSON.stringify(payload), signal: localCtrl.signal })
          .then(async (res) => {
            if (!res.ok) {
              const body = await safeErrBody(res);
              throw new Error(body.message || `HTTP ${res.status}`);
            }
            if (!res.body) throw new Error('Streaming not supported by this endpoint');
            parseSSE(res,
              (chunk) => {
                lastChunk = Date.now();
                const choice = (chunk.choices || [])[0];
                if (!choice) return;
                if (choice.finish_reason) assistant.finishReason = choice.finish_reason;
                const d = choice.delta || {};
                if (d.content) assistant.content += d.content;
                if (d.reasoning_content) assistant.reasoning += d.reasoning_content;
                if (d.tool_calls && d.tool_calls.length) {
                  accumulateToolCallDeltas(assistant, d.tool_calls);
                }
                // rAF-throttled re-render: the markdown re-parse is the most
                // expensive per-token work; doing it per token janks long streams.
                scheduleStreamRender(assistant);
                // throttled persistence during long streams
                if (streamSaveTimer) { clearTimeout(streamSaveTimer); }
                streamSaveTimer = setTimeout(() => saveState(true), 2000);
              },
              () => finish(),
              (err) => finish(err.message || 'Stream interrupted')
            );
          })
          .catch((e) => { finish(null); reject(e); });
      } else {
        fetch(url, { method: 'POST', headers: apiHeaders(true), body: JSON.stringify(payload), signal: localCtrl.signal })
          .then(async (res) => {
            const body = await res.json().catch(() => ({}));
            if (!res.ok) throw new Error((body.error && body.error.message) || `HTTP ${res.status}`);
            const choice = (body.choices || [])[0];
            if (choice && choice.message) {
              assistant.content = choice.message.content || '';
              assistant.reasoning = choice.message.reasoning_content || '';
              assistant.finishReason = choice.finish_reason || null;
            }
            if (body.usage) assistant.usage = body.usage;
            finish();
          })
          .catch((e) => { finish(null); reject(e); });
      }
    });
  }

  /* ── Tool-call plumbing ───────────────────────────────────────────── */
  // Streaming deltas arrive one field at a time (index, id, name, then the
  // JSON arguments string in pieces). Assemble them per `index`.
  function accumulateToolCallDeltas(m, deltas) {
    m.toolCallsList = m.toolCallsList || [];
    for (const tc of deltas) {
      const idx = tc.index || 0;
      let entry = m.toolCallsList[idx];
      if (!entry) {
        entry = m.toolCallsList[idx] = { id: '', name: '', arguments: '' };
      }
      if (tc.id) entry.id = tc.id;
      if (tc.function) {
        if (tc.function.name) entry.name = tc.function.name;
        if (tc.function.arguments != null) {
          const piece = typeof tc.function.arguments === 'string'
            ? tc.function.arguments
            : JSON.stringify(tc.function.arguments || {});
          entry.arguments += piece;
        }
      }
    }
  }

  function finalizeToolCalls(m) {
    const list = m.toolCallsList || [];
    if (!list.length) { m.toolCalls = null; return; }
    const out = [];
    for (const t of list) {
      if (!t.name) continue;
      let args = {};
      if (t.arguments) {
        if (typeof t.arguments === 'object') {
          args = t.arguments;
        } else {
          const cleaned = String(t.arguments).trim()
            .replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
          try { args = JSON.parse(cleaned); }
          catch { args = { raw: t.arguments }; }
        }
      }
      out.push({ id: t.id, name: t.name, arguments: args, status: 'pending', results: null, error: null });
    }
    m.toolCalls = out.length ? out : null;
  }

  async function executeToolCalls(conv, assistant, calls) {
    for (const tc of calls) {
      tc.status = 'running';
      updateAssistantBubble(assistant, false);
      let content;
      const toolRunners = {
        web_search: () => runSearxngSearch(tc),
        web_search_multi: () => runMultiSearch(tc),
        web_fetch: () => runWebFetch(tc),
        web_fetch_multi: () => runMultiFetch(tc),
        terminal: () => runSandboxTool('exec', tc),
        file_list: () => runSandboxTool('fs_list', tc),
        file_read: () => runSandboxTool('fs_read', tc),
        file_write: () => runSandboxTool('fs_write', tc),
        file_search: () => runSandboxTool('fs_search', tc),
      };
      const runner = toolRunners[tc.name];
      if (runner) {
        content = await runner();
        // User pressed Stop while a tool was in flight: bail out of the whole
        // loop. The next `generateAssistant` would reject anyway (the shared
        // abortCtrl is already aborted) — failing here is faster and leaves
        // the card marked aborted instead of "searching…" forever.
        if (abortCtrl && abortCtrl.signal.aborted) {
          tc.status = 'error';
          tc.error = 'aborted';
          const err = new Error('aborted');
          err.name = 'AbortError';
          throw err;
        }
      } else {
        tc.status = 'error';
        tc.error = `Unknown tool '${tc.name}'`;
        content = JSON.stringify({ error: tc.error });
      }
      updateAssistantBubble(assistant, false);
      conv.messages.push({
        id: uid(), role: 'tool', tool_call_id: tc.id || `call_${tc.name}`,
        name: tc.name, content, ts: Date.now(),
      });
    }
  }

  async function runSearxngSearch(tc) {
    const q = String((tc.arguments && tc.arguments.query) || '').trim();
    if (!q) {
      tc.status = 'error'; tc.error = 'Empty query';
      return JSON.stringify({ error: 'empty query' });
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 20000);
    const onOuterAbort = () => ctrl.abort();
    if (abortCtrl) abortCtrl.signal.addEventListener('abort', onOuterAbort, { once: true });
    try {
      let results = [];
      let used = 'backend';
      // Route through the backend gateway first (SearchOS/SearXNG server-side);
      // fall back to the browser's direct SearXNG only when the gateway is down.
      try {
        const res = await fetch(`${nebBase()}/api/v1/search?${new URLSearchParams({ q, num_results: '8' })}`, {
          signal: ctrl.signal,
          headers: nebHeaders(),
        });
        if (res.ok) {
          const data = await res.json();
          results = (data.results || []).map((r) => ({
            title: r.title || '', url: r.url || '', snippet: r.snippet || r.content || '',
          })).filter((r) => r.url);
        } else {
          throw new Error(`gateway HTTP ${res.status}`);
        }
      } catch {
        used = 'searxng';
        const base = settings.searxngUrl.trim().replace(/\/+$/, '');
        const res = await fetch(`${base}/search?${new URLSearchParams({ q, format: 'json' })}`, {
          signal: ctrl.signal, headers: { Accept: 'application/json' },
        });
        if (!res.ok) throw new Error(`SearXNG HTTP ${res.status}`);
        const data = await res.json();
        results = (data.results || [])
          .map((r) => ({ title: r.title || '', url: r.url || '', snippet: r.content || r.snippet || '' }))
          .filter((r) => r.url);
      }
      tc.status = 'done';
      tc.results = results.slice(0, 8).map((r) => ({ title: r.title, url: r.url, snippet: r.snippet }));
      // Compact, model-sized payload: title + url + a snippet slice. Dumping
      // full pages would blow the context on every search.
      return JSON.stringify({
        source: used,
        results: tc.results.slice(0, 8).map((r) => ({
          title: r.title, url: r.url, snippet: r.snippet.slice(0, 300),
        })),
      });
    } catch (e) {
      tc.status = 'error';
      tc.error = e.name === 'AbortError' ? 'search timed out' : e.message;
      return JSON.stringify({ error: tc.error });
    } finally {
      clearTimeout(timer);
      if (abortCtrl) abortCtrl.signal.removeEventListener('abort', onOuterAbort);
    }
  }

  // Link the current tool request to the shared Stop button: abort the tool
  // call's own controller whenever the user hits Stop.
  function linkAbort(timer, ctrl, onOuterAbort) {
    if (abortCtrl) abortCtrl.signal.addEventListener('abort', onOuterAbort, { once: true });
  }

  async function runMultiSearch(tc) {
    const queries = Array.isArray(tc.arguments && tc.arguments.queries)
      ? (tc.arguments.queries || []).map((q) => String(q).trim()).filter(Boolean)
      : [String((tc.arguments && tc.arguments.query) || '')].filter(Boolean);
    if (!queries.length) {
      tc.status = 'error'; tc.error = 'Empty query';
      return JSON.stringify({ error: 'empty query' });
    }
    const engines = Array.isArray(tc.arguments && tc.arguments.engines)
      ? (tc.arguments.engines || []).map((e) => String(e).trim()).filter(Boolean)
      : [];
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 30000);
    const onOuterAbort = () => ctrl.abort();
    linkAbort(timer, ctrl, onOuterAbort);
    try {
      const res = await fetch(`${nebBase()}/api/v1/search/multi`, {
        method: 'POST',
        signal: ctrl.signal,
        headers: nebHeaders(true),
        body: JSON.stringify({ queries, engines, num_results: 5 }),
      });
      if (!res.ok) throw new Error(`gateway HTTP ${res.status}`);
      const data = await res.json();
      const results = (data.results || [])
        .map((r) => ({ title: r.title || '', url: r.url || '', snippet: r.snippet || r.content || '' }))
        .filter((r) => r.url);
      tc.status = 'done';
      tc.results = results.slice(0, 10).map((r) => ({ title: r.title, url: r.url, snippet: r.snippet }));
      return JSON.stringify({
        source: data.provider || 'multi',
        results: tc.results.slice(0, 10).map((r) => ({
          title: r.title, url: r.url, snippet: r.snippet.slice(0, 300),
        })),
      });
    } catch (e) {
      tc.status = 'error';
      tc.error = e.name === 'AbortError' ? 'search timed out' : e.message;
      return JSON.stringify({ error: tc.error });
    } finally {
      clearTimeout(timer);
      if (abortCtrl) abortCtrl.signal.removeEventListener('abort', onOuterAbort);
    }
  }

  async function runWebFetch(tc) {
    const url = String((tc.arguments && tc.arguments.url) || '').trim();
    if (!/^https?:\/\//i.test(url)) {
      tc.status = 'error'; tc.error = 'Invalid URL';
      return JSON.stringify({ error: 'invalid url' });
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 45000);
    const onOuterAbort = () => ctrl.abort();
    linkAbort(timer, ctrl, onOuterAbort);
    try {
      const res = await fetch(`${nebBase()}/api/v1/fetch`, {
        method: 'POST', signal: ctrl.signal, headers: nebHeaders(true),
        body: JSON.stringify({ url, max_chars: 6000 }),
      });
      if (!res.ok) throw new Error(`gateway HTTP ${res.status}`);
      const data = await res.json();
      tc.status = 'done';
      tc.results = [{ title: data.url || url, url: data.url || url, snippet: (data.markdown || '').slice(0, 300) }];
      return JSON.stringify({
        url: data.url || url,
        provider: data.provider || 'plain',
        markdown: (data.markdown || '').slice(0, 6000),
      });
    } catch (e) {
      tc.status = 'error';
      tc.error = e.name === 'AbortError' ? 'fetch timed out' : e.message;
      return JSON.stringify({ error: tc.error });
    } finally {
      clearTimeout(timer);
      if (abortCtrl) abortCtrl.signal.removeEventListener('abort', onOuterAbort);
    }
  }

  async function runMultiFetch(tc) {
    const urls = Array.isArray(tc.arguments && tc.arguments.urls)
      ? (tc.arguments.urls || []).map((u) => String(u).trim()).filter((u) => /^https?:\/\//i.test(u))
      : [];
    if (!urls.length) {
      tc.status = 'error'; tc.error = 'No valid URLs';
      return JSON.stringify({ error: 'no valid urls' });
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 60000);
    const onOuterAbort = () => ctrl.abort();
    linkAbort(timer, ctrl, onOuterAbort);
    try {
      const res = await fetch(`${nebBase()}/api/v1/fetch/multi`, {
        method: 'POST', signal: ctrl.signal, headers: nebHeaders(true),
        body: JSON.stringify({ urls, max_chars: 6000 }),
      });
      if (!res.ok) throw new Error(`gateway HTTP ${res.status}`);
      const data = await res.json();
      const pages = (data || []).map((p) => ({
        url: p.url || '',
        provider: p.provider || 'plain',
        markdown: (p.markdown || '').slice(0, 6000),
        error: p.error || null,
      }));
      tc.status = 'done';
      tc.results = pages.slice(0, 10).map((p) => ({ title: p.url, url: p.url, snippet: (p.markdown || '').slice(0, 200) }));
      return JSON.stringify({ pages });
    } catch (e) {
      tc.status = 'error';
      tc.error = e.name === 'AbortError' ? 'fetch timed out' : e.message;
      return JSON.stringify({ error: tc.error });
    } finally {
      clearTimeout(timer);
      if (abortCtrl) abortCtrl.signal.removeEventListener('abort', onOuterAbort);
    }
  }

  async function runSandboxTool(tool, tc) {
    const args = tc.arguments || {};
    const payload = { tool, ...args };
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 70000);
    const onOuterAbort = () => ctrl.abort();
    linkAbort(timer, ctrl, onOuterAbort);
    try {
      const res = await fetch(`${nebBase()}/api/v1/agent/sandbox`, {
        method: 'POST', signal: ctrl.signal, headers: nebHeaders(true),
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`sandbox HTTP ${res.status}`);
      const data = await res.json();
      tc.status = 'done';
      tc.results = [{
        title: tool === 'exec' ? (args.cmd || '').slice(0, 60)
          : tool === 'fs_read' ? (args.path || '')
          : tool === 'fs_list' ? ((data.path || '') + ' — ' + (data.entries ? data.entries.length + ' entries' : ''))
          : tool === 'fs_search' ? ((data.hits || []).length + ' hits')
          : (args.path || ''),
        url: '',
        snippet: sandboxSummary(tool, data),
      }];
      return JSON.stringify(data);
    } catch (e) {
      tc.status = 'error';
      tc.error = e.name === 'AbortError' ? 'sandbox timed out' : e.message;
      return JSON.stringify({ error: tc.error });
    } finally {
      clearTimeout(timer);
      if (abortCtrl) abortCtrl.signal.removeEventListener('abort', onOuterAbort);
    }
  }

  function sandboxSummary(tool, data) {
    try {
      if (tool === 'exec') {
        const out = (data.stdout || '') + (data.stderr || '');
        return `exit ${data.exit_code} · ${out.slice(0, 300)}`;
      }
      if (tool === 'fs_read') return (data.content || '').slice(0, 300);
      if (tool === 'fs_list') {
        return (data.entries || []).slice(0, 20)
          .map((e) => (e.type === 'dir' ? `${e.name}/` : e.name)).join(', ');
      }
      if (tool === 'fs_search') {
        return (data.hits || []).slice(0, 10)
          .map((h) => `${h.file}:${h.line} ${h.text}`).join('\n').slice(0, 300);
      }
      return JSON.stringify(data).slice(0, 300);
    } catch { return JSON.stringify(data).slice(0, 300); }
  }

  function lastUserMessageText(conv) {
    for (let i = conv.messages.length - 1; i >= 0; i--) {
      const m = conv.messages[i];
      if (m.role === 'user') return (m.content || '').trim();
    }
    return '';
  }

  // Manual fallback search (forced "on" mode): run web_search ourselves and
  // record it as a valid tool turn — a synthetic assistant tool-card message
  // plus the `role: "tool"` result — so the follow-up model request arrives
  // already grounded. Keeps the conversation OpenAI-shaped.
  async function preSearch(conv, query) {
    const id = 'manual_' + uid();
    const call = { id, name: 'web_search', arguments: { query }, status: 'running', results: null, error: null };
    const cardId = uid();
    conv.messages.push({ id: cardId, role: 'assistant', content: '', toolCalls: [call], ts: Date.now() });
    saveState(true);
    renderThread();
    const content = await runSearxngSearch(call);
    // Sync the live card state back onto the stored message.
    const card = conv.messages.find((m) => m.id === cardId);
    if (card && card.toolCalls && card.toolCalls[0]) {
      card.toolCalls[0].status = call.status;
      card.toolCalls[0].results = call.results;
      card.toolCalls[0].error = call.error;
    }
    conv.messages.push({
      id: uid(), role: 'tool', tool_call_id: id, name: 'web_search', content, ts: Date.now(),
    });
    saveState(true);
    renderThread();
  }

  // Ask the model to finish a response that was cut off. The truncated
  // assistant turn is already in the history, so a plain nudge suffices.
  function continueGeneration() {
    const conv = activeConv();
    if (!conv || busy) return;
    const last = conv.messages[conv.messages.length - 1];
    if (!last || last.role !== 'assistant' || !isTruncated(last)) return;
    conv.messages.push({
      id: uid(), role: 'user',
      content: 'Continue the previous answer from exactly where it stopped.',
      ts: Date.now(),
    });
    conv.updatedAt = Date.now();
    saveState(true);
    renderThread();
    renderSidebar();
    updateRegenerateState();
    sendChat(conv.id);
  }

  async function safeErrBody(res) {
    try {
      const b = await res.json();
      if (b.error) return { message: b.error.message };
      return {};
    } catch { return {}; }
  }

  function finishAssistant(assistant, conv, keepBusy = false, isError = false) {
    if (streamSaveTimer) { clearTimeout(streamSaveTimer); streamSaveTimer = null; }
    // Cancel a pending rAF re-render: it would fire after the final render and
    // re-apply `streaming: true` (re-adding the cursor) to a finished message.
    if (streamRenderId) { cancelAnimationFrame(streamRenderId); streamRenderId = null; streamRenderMsg = null; }
    assistant.streaming = false;
    const last = conv.messages[conv.messages.length - 1];
    if (last && last.id === assistant.id) {
      if (assistant.error) last.error = assistant.error;
      if (isError && !assistant.content && !assistant.reasoning) {
        last.error = last.error || 'Generation failed';
      }
    }
    if (!keepBusy) {
      busy = false;
      abortCtrl = null;
      setBusyUI(false);
    }
    saveState(true);
    renderThread();
    updateRegenerateState();
  }

  /* ══════════════════════════════════════════════════════════════════
     RENDERING
     ══════════════════════════════════════════════════════════════════ */
  function resolveModel() {
    if (settings.model && settings.model !== 'auto') return settings.model;
    return $('#modelSelect').value || 'default';
  }

  function findAssistantEl(id) {
    return $(`[data-msg-id="${id}"]`);
  }

  const ICON_CHAT = '<svg class="conv-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>';
  const ICON_TRASH = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2m3 0v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/></svg>';

  function renderSidebar() {
    const list = $('#convList');
    const q = $('#chatSearch').value.trim().toLowerCase();
    const convs = state.conversations
      .filter((c) => !q || c.title.toLowerCase().includes(q))
      .sort((a, b) => b.updatedAt - a.updatedAt);

    if (!convs.length) {
      list.innerHTML = `<div class="conv-empty">${state.conversations.length ? 'No chats match your search.' : 'No conversations yet.<br>Start a new chat to begin.'}</div>`;
      return;
    }
    list.innerHTML = convs.map((c) => `
      <div class="conv-item ${c.id === state.activeId ? 'active' : ''}" data-id="${c.id}" role="button" tabindex="0" title="${esc(c.title)}">
        ${ICON_CHAT}
        <span class="conv-title">${esc(c.title)}</span>
        <button class="conv-del" data-del="${c.id}" title="Delete chat">${ICON_TRASH}</button>
      </div>`).join('');
  }

  function activeConv() {
    return state.conversations.find((c) => c.id === state.activeId) || null;
  }

  function renderThread() {
    const conv = activeConv();
    const messagesEl = $('#messages');
    const welcome = $('#welcome');
    if (!conv || conv.messages.length === 0) {
      welcome.hidden = false;
      messagesEl.innerHTML = '';
      return;
    }
    welcome.hidden = true;
    messagesEl.innerHTML = conv.messages.map((m) => messageHtml(m, conv)).join('');
    // ensure streaming cursor element alive
    const last = conv.messages[conv.messages.length - 1];
    if (busy && last && last.role === 'assistant' && !last.error) {
      updateAssistantBubble(last, true);
    }
    scrollThread();
  }

  function messageHtml(m, conv) {
    if (m.role === 'user') {
      return `
      <div class="msg msg-user" data-msg-id="${m.id}">
        <div class="msg-body">
          <div class="msg-bubble">${esc(m.content).replace(/\n/g, '<br>')}</div>
          <div class="msg-tools">
            <button class="t-edit" title="Edit and resend"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>Edit</button>
            <button class="t-copy" title="Copy message"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>Copy</button>
          </div>
        </div>
      </div>`;
    }
    if (m.role === 'system') {
      return `
      <div class="msg msg-assistant msg-system" data-msg-id="${m.id}">
        <div class="msg-avatar">⚙</div>
        <div class="msg-body">
          <div class="msg-name">System</div>
          <div class="msg-bubble md">${cachedMarkdown(m.content)}</div>
        </div>
      </div>`;
    }
    if (m.role === 'tool') {
      // Tool results live inside the assistant's tool card; keep this history
      // row invisible so the thread stays a clean user/assistant timeline.
      return '';
    }
    // assistant
    const isErr = !!m.error && !m.content && !m.reasoning;
    const avatarTxt = isErr ? '!' : '✦';
    // Truncation notices (Continue / Regenerate) only make sense on the
    // message the conversation currently ends with.
    const lastMsg = conv && conv.messages[conv.messages.length - 1];
    const isLast = !!lastMsg && lastMsg.id === m.id;
    const tools = `
      <div class="msg-tools">
        <button class="t-copy" title="Copy response"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>Copy</button>
      </div>`;
    return `
    <div class="msg msg-assistant ${isErr ? 'msg-error' : ''}" data-msg-id="${m.id}">
      <div class="msg-avatar">${avatarTxt}</div>
      <div class="msg-body">
        <div class="msg-name">Nebula</div>
        ${m.error ? `<div class="msg-bubble" data-err>${esc(m.error)}</div>` : ''}
        ${assistantBubbleHtml(m, isLast)}
        ${tools}
      </div>
    </div>`;
  }

  function assistantBubbleHtml(m, isLast = false) {
    let inner = '';
    // Reasoning block — only when there is actual text (a whitespace-only
    // `<think></think>` would otherwise render a clickable box with a blank
    // body). REALTIME THINKING: while tokens stream the block stays auto-open
    // so the user watches the chain-of-thought build live; the moment it
    // finishes it collapses to a tidy summary, unless the user toggled it.
    const reasoning = (m.reasoning || '').trim();
    if (reasoning) {
      const done = !m.streaming;
      const open = m.streaming ? !m.reasoningCollapsed : !!m.reasoningOpen;
      inner += `
      <div class="thinking ${done ? 'done' : ''} ${open ? 'open' : ''}">
        <button class="thinking-head">
          <span class="thinking-spinner"></span>
          <svg class="t-chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m9 6 6 6-6 6"/></svg>
          Reasoning${m.streaming ? ' <span class="think-live">· live</span>' : ''}
        </button>
        <div class="thinking-body">${esc(reasoning)}</div>
      </div>`;
    }
    // Tool calls — rendered as cards that grow results as the search lands.
    if (m.toolCalls && m.toolCalls.length) {
      inner += `<div class="tool-cards">${m.toolCalls.map((tc) => toolCardHtml(tc)).join('')}</div>`;
    }
    if (m.content || m.streaming) {
      if (m.streaming && m.content) {
        // Streaming: show raw text (fast) — no markdown re-parse per frame.
        // Full markdown render happens when streaming ends (final render).
        inner += `<div class="msg-bubble md md-raw">${esc(m.content)}<span class="stream-cursor"></span></div>`;
      } else if (m.content) {
        inner += `<div class="msg-bubble md">${cachedMarkdown(m.content)}</div>`;
      } else {
        inner += `<div class="msg-bubble md md-raw"><span class="stream-cursor"></span></div>`;
      }
    }
    // Truncation. Trust the server's finish_reason when present; when absent
    // (infernix always reports "stop") fall back to a heuristic — a finished
    // answer ending without any closing punctuation / code fence is suspect.
    if (!m.streaming && isLast && !m.aborted && isTruncated(m)) {
      const hard = m.finishReason === 'length';
      inner += `<div class="msg-trunc ${hard ? 'strong' : ''}">${
        hard
          ? '⚠ This response hit the max-token limit and was cut off.'
          : 'This response looks like it was cut off.'
      } <button class="btn-continue">Continue</button> <button class="btn-regen">Regenerate</button></div>`;
    }
    if (m.usage && !m.streaming) {
      inner += `<div class="msg-tokens" style="margin-top:6px;font-size:.68rem;color:var(--text-3)">⚡ ${m.usage.prompt_tokens} → ${m.usage.completion_tokens} tokens${m.finishReason ? ` · ${m.finishReason}` : ''}</div>`;
    }
    if (!inner && !m.error) inner = `<div class="msg-bubble msg-empty">${
      m.toolCalls && m.toolCalls.length
        ? 'The model did not produce a response after the search results.'
        : 'The model returned an empty response.'
    } <button class="btn-regen">Regenerate</button></div>`;
    return inner;
  }

  function toolCardHtml(tc) {
    const a = tc.arguments || {};
    const q = String(a.query || a.raw || (a.queries && a.queries.join(', ')) || (a.cmd && a.cmd.slice(0, 60)) || (a.path || a.url || a.urls) || '');
    const names = {
      web_search: ['Web search', '🔎'],
      web_search_multi: ['Multi search', '🌐'],
      web_fetch: ['Fetch page', '📄'],
      web_fetch_multi: ['Fetch pages', '📚'],
      terminal: ['Terminal', '⌨️'],
      file_list: ['List files', '📁'],
      file_read: ['Read file', '📄'],
      file_write: ['Write file', '✏️'],
      file_search: ['Search files', '🔍'],
    };
    const [label, icon] = names[tc.name] || ['Tool call', '⚙'];
    const isSearch = tc.name.startsWith('web_search');
    const isFetch = tc.name.startsWith('web_fetch');
    const isTerm = tc.name === 'terminal';
    let status;
    if (tc.status === 'error') status = `<span class="tool-status err">⚠ ${esc(tc.error || 'failed')}</span>`;
    else if (tc.status === 'running') status = `<span class="tool-status run"><span class="thinking-spinner"></span> ${isTerm ? 'running…' : 'working…'}</span>`;
    else if (tc.status === 'done') status = `<span class="tool-status ok">✓ ${isSearch ? tc.results.length + ' result' + (tc.results.length === 1 ? '' : 's') : isTerm ? (tc.exit_code === 0 ? 'exit 0' : 'exit ' + (tc.exit_code ?? '?')) : 'ok'}</span>`;
    else status = '<span class="tool-status">…</span>';
    let results = '';
    if (tc.status === 'done' && tc.results && tc.results.length) {
      if (isSearch) {
        // http(s) links only — a malicious search hit could otherwise smuggle a
        // `javascript:` URL into the page's context via the result <a href>.
        results = `<div class="tool-results">${tc.results.slice(0, 8).map((r) => {
          if (!/^https?:\/\//i.test(r.url)) return '';
          return `<a class="tool-result" href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">
            <span class="tr-title">${esc(r.title || r.url)}</span>
            <span class="tr-snippet">${esc((r.snippet || '').slice(0, 200))}</span>
          </a>`;
        }).join('')}</div>`;
      } else if (isTerm || !isFetch) {
        // Terminal / file tools: monospace output block.
        results = `<div class="tool-results"><pre class="tool-term">${esc((tc.results[0].snippet || '').slice(0, 800))}</pre></div>`;
      } else {
        results = `<div class="tool-results">${tc.results.slice(0, 8).map((r) => {
          if (!/^https?:\/\//i.test(r.url)) return '';
          return `<a class="tool-result" href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">
            <span class="tr-title">${esc(r.title || r.url)}</span>
            <span class="tr-snippet">${esc((r.snippet || '').slice(0, 200))}</span>
          </a>`;
        }).join('')}</div>`;
      }
    }
    return `
    <div class="tool-card">
      <div class="tool-head">
        <span class="tool-icon">${icon}</span>
        <span class="tool-name">${esc(label)}</span>
        ${q ? `<span class="tool-query">“${esc(q.slice(0, 60))}”</span>` : ''}
        ${status}
      </div>
      ${results}
    </div>`;
  }

  // True when a finished assistant message was cut short. Trusted signal:
  // finish_reason "length". Fallback heuristic for servers that always report
  // "stop": no closing punctuation and no closed code fence = suspicious.
  function isTruncated(m) {
    if (m.finishReason === 'length') return true;
    if (m.finishReason && m.finishReason !== 'length') return false;
    if (m.toolCalls && m.toolCalls.length) return false;
    const t = (m.content || '').trim();
    if (!t) return false;
    const fences = (m.content.match(/```/g) || []).length;
    if (fences % 2 === 1) return true;
    const last = t[t.length - 1];
    return !/[.!?…)\]}>"'*`|~-]/.test(last);
  }

  // Coalesce streaming re-renders to one per animation frame.
  function scheduleStreamRender(m) {
    streamRenderMsg = m;
    if (streamRenderId) return;
    streamRenderId = requestAnimationFrame(() => {
      streamRenderId = null;
      const msg = streamRenderMsg;
      streamRenderMsg = null;
      if (msg) updateAssistantBubble(msg, true);
    });
  }

  function updateAssistantBubble(m, streaming) {
    m.streaming = streaming;
    const el = findAssistantEl(m.id);
    if (!el) return;

    // Incremental update during streaming: append new text only. Avoids
    // calling renderMarkdown on the FULL content every frame — that was the
    // bottleneck making long responses crawl (O(n²) per chunk).
    if (streaming && el._streamInit) {
      // Live reasoning: the reasoning deltas stream BEFORE content, but the
      // thinking block only rendered on the first full rebuild — so the user
      // saw nothing but a jumping cursor until the answer finished, then the
      // whole chain-of-thought popped in AFTER the reply. Build the block on
      // first reasoning bytes, then append deltas incrementally (no markdown,
      // plain text, cheap per frame).
      const reasoning = (m.reasoning || '').trim();
      if (reasoning) {
        let head = $('.thinking', el);
        if (!head) {
          const body = $('.msg-body', el);
          if (body) {
            head = document.createElement('div');
            head.className = 'thinking open';
            head.innerHTML = `
              <button class="thinking-head">
                <span class="thinking-spinner"></span>
                <svg class="t-chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m9 6 6 6-6 6"/></svg>
                Reasoning <span class="think-live">· live</span>
              </button>
              <div class="thinking-body"></div>`;
            // Insert before the content bubble / tool cards so reasoning
            // sits above the answer (matches the final render order).
            const anchor = $('.msg-bubble:not([data-err])', body) || $('.tool-cards', body);
            if (anchor) body.insertBefore(head, anchor);
            else body.appendChild(head);
          }
        }
        if (head) {
          const tb = $('.thinking-body', head);
          if (tb) {
            const prevLen = el._reasoningLen || 0;
            const newR = (m.reasoning || '').slice(prevLen);
            if (newR) {
              // Auto-open while streaming if the user hasn't collapsed it.
              if (!m.reasoningCollapsed) head.classList.add('open');
              tb.appendChild(document.createTextNode(newR));
            }
            el._reasoningLen = (m.reasoning || '').length;
          }
        }
      }
      const bubble = $('.msg-bubble.md-raw', el);
      if (bubble) {
        const prev = el._contentLen || 0;
        const newText = (m.content || '').slice(prev);
        if (newText) {
          const cursor = bubble.querySelector('.stream-cursor');
          if (cursor) cursor.before(document.createTextNode(esc(newText)));
          else bubble.appendChild(document.createTextNode(esc(newText)));
        }
      }
      el._contentLen = (m.content || '').length;
      scrollThreadIfPinned();
      return;
    }

    // First render or stream-ended: build the full HTML (including markdown).
    el._streamInit = true;
    el._contentLen = (m.content || '').length;
    el._reasoningLen = (m.reasoning || '').length;
    el.classList.toggle('msg-error', !!m.error && !m.content && !m.reasoning);
    const body = $('.msg-body', el);
    const tools = $('.msg-tools', el);
    // Replace content sections, keeping the error div (data-err)
    $$('.thinking, .tool-cards, .msg-trunc, .msg-bubble:not([data-err]), .msg-tokens', el).forEach((n) => n.remove());
    body.insertAdjacentHTML('beforeend', assistantBubbleHtml(m));
    // re-attach tool buttons
    if (tools) body.appendChild(tools);
    scrollThreadIfPinned();
  }

  function scrollThread() {
    const thread = $('#thread');
    thread.scrollTop = thread.scrollHeight;
  }
  function isPinned() {
    const t = $('#thread');
    return t.scrollHeight - t.scrollTop - t.clientHeight < 120;
  }
  function scrollThreadIfPinned() { if (isPinned()) scrollThread(); }

  /* ── Composer / header state ─────────────────────────────────────── */
  function setBusyUI(isBusy) {
    busy = isBusy;
    $('#btnSend').classList.toggle('stopping', isBusy);
    $('#btnSend').title = isBusy ? 'Stop' : 'Send (Enter)';
    $('#btnRegenerate').disabled = isBusy || !canRegenerate();
    updateInputState();
  }

  function canRegenerate() {
    const conv = activeConv();
    if (!conv || busy) return false;
    return conv.messages.some((m) => m.role === 'user');
  }
  function updateRegenerateState() {
    $('#btnRegenerate').disabled = busy || !canRegenerate();
  }

  function updateInputState() {
    const input = $('#input');
    const has = input.value.trim().length > 0;
    const send = $('#btnSend');
    send.disabled = busy ? false : !has;
  }

  function resizeInput() {
    const input = $('#input');
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 200) + 'px';
  }

  function updateComposerMeta() {
    const txt = $('#input').value.trim();
    $('#composerMeta').textContent = txt ? `≈ ${estimateTokens(txt)} tok` : '';
  }

  /* ── Conversations ───────────────────────────────────────────────── */
  function newChat() {
    const conv = { id: uid(), title: 'New chat', messages: [], createdAt: Date.now(), updatedAt: Date.now() };
    state.conversations.unshift(conv);
    state.activeId = conv.id;
    $('#chatSearch').value = '';
    saveState(true);
    renderSidebar();
    renderThread();
    if (window.innerWidth <= 820) closeSidebar();
    $('#input').focus();
  }

  function selectChat(id) {
    state.activeId = id;
    saveState(true);
    renderSidebar();
    renderThread();
    updateRegenerateState();
    if (window.innerWidth <= 820) closeSidebar();
  }

  function deleteChat(id) {
    state.conversations = state.conversations.filter((c) => c.id !== id);
    if (state.activeId === id) {
      state.activeId = state.conversations[0]?.id || null;
    }
    saveState(true);
    renderSidebar();
    renderThread();
    updateRegenerateState();
    toast('Chat deleted');
  }

  function renameChatFromFirstMessage(conv) {
    const firstUser = conv.messages.find((m) => m.role === 'user');
    if (firstUser && conv.title === 'New chat') {
      conv.title = newTitle(firstUser.content);
      saveState(true);
      renderSidebar();
    }
  }

  /* ── Main send entry ─────────────────────────────────────────────── */
  function handleSend() {
    if (busy) { // stop
      if (abortCtrl) abortCtrl.abort();
      return;
    }
    const input = $('#input');
    const text = input.value.trim();
    if (!text) return;
    input.value = '';
    resizeInput();
    updateInputState();
    updateComposerMeta();

    let conv = activeConv();
    if (!conv) newChat();
    conv = activeConv();

    // ensure system prompt
    if (settings.systemPrompt.trim() && !conv.messages.some((m) => m.role === 'system')) {
      conv.messages.unshift({ id: uid(), role: 'system', content: settings.systemPrompt.trim(), ts: Date.now() });
    }
    conv.messages.push({ id: uid(), role: 'user', content: text, ts: Date.now() });
    conv.updatedAt = Date.now();
    renameChatFromFirstMessage(conv);
    saveState(true);
    renderThread();
    renderSidebar();
    updateRegenerateState();
    sendChat(conv.id);
  }

  function regenerate() {
    const conv = activeConv();
    if (!conv || busy) return;
    const lastUser = [...conv.messages].reverse().find((m) => m.role === 'user');
    if (!lastUser) return;
    // drop trailing assistant messages after the last user message
    const idx = conv.messages.findIndex((m) => m.id === lastUser.id);
    conv.messages = conv.messages.slice(0, idx + 1);
    saveState(true);
    renderThread();
    sendChat(conv.id, { regenerate: true });
  }

  function editUserMessage(id) {
    const conv = activeConv();
    if (!conv || busy) return;
    const idx = conv.messages.findIndex((m) => m.id === id);
    if (idx === -1) return;
    const msg = conv.messages[idx];
    const input = $('#input');
    input.value = msg.content;
    conv.messages = conv.messages.slice(0, idx + 1);
    saveState(true);
    renderThread();
    resizeInput();
    updateInputState();
    updateComposerMeta();
    input.focus();
    input.setSelectionRange(input.value.length, input.value.length);
    toast('Edit your message, then press Enter to resend');
  }

  /* ── Model picker ────────────────────────────────────────────────── */
  async function refreshModelPicker() {
    const select = $('#modelSelect');
    const models = await fetchModels();
    const prev = select.value;
    select.innerHTML = '';
    const addOpt = (v, label) => {
      const o = document.createElement('option');
      o.value = v; o.textContent = label; select.appendChild(o);
    };
    if (!models.length) {
      addOpt('auto', 'auto');
    } else {
      models.forEach((m, i) => addOpt(m, m));
    }
    if (settings.model && settings.model !== 'auto' && models.includes(settings.model)) {
      select.value = settings.model;
    } else if (prev && models.includes(prev)) {
      select.value = prev;
    } else {
      select.value = models[0] || 'auto';
    }
    $('#welcomeEndpoint').textContent = base();
    updateModelBadge(select.value);
    return models;
  }

  function updateModelBadge(model) {
    const badge = $('#modelBadge');
    if (model && model !== 'auto') {
      badge.hidden = false;
      $('#modelBadgeText').textContent = model;
    } else {
      badge.hidden = true;
    }
  }

  /* ── Status polling ──────────────────────────────────────────────── */
  async function refreshStatus() {
    const el = $('#serverStatus');
    const txt = $('#statusText');
    const warn = $('#apiWarning');
    const ok = await checkHealth();
    if (ok.online) {
      el.classList.remove('offline'); el.classList.add('online');
      txt.textContent = ok.modelLoaded === false ? 'Server up · no model loaded' : 'Server online';
      el.title = `Connected to ${base()}`;
      if (warn) warn.hidden = true;
    } else if (busy) {
      // A probe timed out / failed while a response is streaming or a search
      // is running. That means the server is busy with our own request, not
      // gone — the generation holds the model mutex and the connection.
      // Flipping to "offline" here is the bogus "server connection off although
      // its running" report. Keep the online styling and show a neutral
      // "working" label instead.
      el.classList.remove('offline'); el.classList.add('online');
      txt.textContent = 'Server working…';
      el.title = `Generating — health probe timed out (${base()})`;
      if (warn) warn.hidden = true;
    } else {
      el.classList.remove('online'); el.classList.add('offline');
      txt.textContent = 'Server offline';
      el.title = `Could not reach ${base()}`;
      if (warn) {
        const url = esc(base());
        let msg = `Could not reach your API at <code>${url}</code>.`;
        if (apiPortCollidesWithPage()) {
          msg += ` The UI is being served from the same port as the API (${esc(location.origin)}). ` +
            `Serve the web UI on a different port — e.g. <code>python3 -m http.server 8080</code> — ` +
            `so its <code>/v1/*</code> requests don't hit the static file server.`;
        } else {
          msg += ' Check that the API server is running there, or fix the Base URL in Settings.';
        }
        warn.innerHTML = msg;
        warn.hidden = false;
      }
    }
  }

  /* ── Settings modal ──────────────────────────────────────────────── */
  function ensureSystemMsg(conv) {
    if (settings.systemPrompt.trim() && !conv.messages.some((m) => m.role === 'system')) {
      conv.messages.unshift({ id: uid(), role: 'system', content: settings.systemPrompt.trim(), ts: Date.now() });
    }
  }

  /* ── Account modal ───────────────────────────────────────────────── */
  let authTab = 'login';
  function openAuth() {
    const body = $('#authBody');
    const foot = $('#authFoot');
    if (loggedIn()) {
      const u = session.user || {};
      body.innerHTML = `
        <div class="auth-user">
          <div class="user-row">
            <div class="user-avatar">${esc((u.username || '?')[0].toUpperCase())}</div>
            <div>
              <div class="user-name">${esc(u.username || '')}</div>
              <div class="user-sub">${esc(u.email || 'no email')} · ${esc(u.role || 'user') === 'admin' ? 'admin' : 'user'}</div>
            </div>
          </div>
          <div class="auth-error" id="authErr"></div>
        </div>`;
      foot.innerHTML = `
        <button class="btn-secondary" id="btnOpenMemory">My memory</button>
        <span class="models-hint" style="flex:1"></span>
        <button class="btn-danger" id="btnLogout">Log out</button>`;
      $('#btnOpenMemory').addEventListener('click', () => { closeAuth(); openMemory(); });
      $('#btnLogout').addEventListener('click', async () => {
        await logout();
        closeAuth();
        toast('Signed out');
      });
    } else {
      const tab = authTab === 'register' ? 'register' : 'login';
      body.innerHTML = `
        <div class="auth-tabs">
          <button data-tab="login" class="${tab === 'login' ? 'active' : ''}">Log in</button>
          <button data-tab="register" class="${tab === 'register' ? 'active' : ''}">Create account</button>
        </div>
        <div class="auth-panel">
          ${tab === 'register' ? `
          <div class="field"><label for="aUser">Username</label>
            <input id="aUser" placeholder="3–32 chars: letters, digits, . _ -" autocomplete="username"></div>
          <div class="field"><label for="aEmail">Email <span class="opt">optional</span></label>
            <input id="aEmail" type="email" placeholder="you@example.com" autocomplete="email"></div>
          ` : `
          <div class="field"><label for="aUser">Username or email</label>
            <input id="aUser" placeholder="you@example.com" autocomplete="username"></div>
          `}
          <div class="field"><label for="aPass">Password</label>
            <input id="aPass" type="password" placeholder="at least 8 characters" autocomplete="current-password"></div>
          <div class="auth-error" id="authErr"></div>
        </div>`;
      body.querySelectorAll('.auth-tabs button').forEach((b) => {
        b.addEventListener('click', () => { authTab = b.dataset.tab; openAuth(); });
      });
      const doSubmit = async () => {
        const errEl = $('#authErr');
        const pass = $('#aPass').value;
        const user = $('#aUser').value;
        const email = $('#aEmail') ? $('#aEmail').value.trim() : '';
        errEl.textContent = '';
        try {
          if (tab === 'register') {
            if (!user) { errEl.textContent = 'username is required'; return; }
            await register(user, email, pass);
            toast('Account created — welcome!');
          } else {
            await login(user, pass);
            toast('Signed in');
          }
          closeAuth();
          loadBackendChats().then(() => renderSidebar());
          syncCurrentChat();
        } catch (e) {
          errEl.textContent = e.message || 'request failed';
        }
      };
      body.addEventListener('keydown', (e) => { if (e.key === 'Enter') doSubmit(); });
      foot.innerHTML = `
        <button class="btn-secondary" id="btnAuthCancel">Cancel</button>
        <button class="btn-primary" id="btnAuthSubmit">${tab === 'register' ? 'Create account' : 'Log in'}</button>`;
      $('#btnAuthSubmit').addEventListener('click', doSubmit);
      $('#btnAuthCancel').addEventListener('click', closeAuth);
    }
    $('#authModal').hidden = false;
    setTimeout(() => { const el = $('#aUser'); if (el) el.focus(); }, 30);
  }
  function closeAuth() { $('#authModal').hidden = true; }

  /* ── Memory modal ────────────────────────────────────────────────── */
  async function openMemory() {
    $('#memoryModal').hidden = false;
    $('#memHint').textContent = 'Loading…';
    $('#memList').innerHTML = '';
    await refreshMemoryList();
  }
  function closeMemory() { $('#memoryModal').hidden = true; }

  async function refreshMemoryList() {
    const list = $('#memList');
    const hint = $('#memHint');
    const count = $('#memCount');
    try {
      const mems = await fetchMemories();
      hint.textContent = mems.length ? 'Select ✕ to delete, or edit in place.' : '';
      count.textContent = mems.length ? `${mems.length} memory ${mems.length === 1 ? 'entry' : 'entries'}` : '';
      if (!mems.length) {
        list.innerHTML = `<div class="mem-empty">No memories yet. Add one above — Nebula will recall it when relevant.</div>`;
        return;
      }
      list.innerHTML = mems.map((m) => `
        <div class="mem-item" data-key="${esc(m.key)}">
          <span class="mem-text">${esc(m.text)}</span>
          <input class="mem-edit-input" value="${esc(m.text)}" hidden spellcheck="false">
          <div class="mem-actions">
            <button class="mem-edit" title="Edit">✎</button>
            <button class="mem-del" title="Delete">✕</button>
          </div>
        </div>`).join('');
    } catch (e) {
      hint.textContent = `⚠ ${e.message || 'failed to load memories'}`;
      hint.classList.add('bad');
    }
  }

  /* ── Settings modal ──────────────────────────────────────────────── */
  function openSettings() {
    const s = settings;
    $('#setBaseUrl').value = s.baseUrl;
    $('#setApiKey').value = s.apiKey;
    $('#setModel').value = s.model === 'auto' ? '' : s.model;
    $('#setSystemPrompt').value = s.systemPrompt;
    $('#setTemperature').value = s.temperature; $('#valTemperature').textContent = s.temperature;
    $('#setMaxTokens').value = s.maxTokens; $('#valMaxTokens').textContent = s.maxTokens;
    $('#setTopP').value = s.topP; $('#valTopP').textContent = s.topP;
    $('#setTopK').value = s.topK; $('#valTopK').textContent = s.topK;
    $('#setRepeat').value = s.repeatPenalty; $('#valRepeat').textContent = s.repeatPenalty;
    $('#setSeed').value = s.seed; $('#valSeed').textContent = s.seed < 0 ? 'random' : s.seed;
    $('#setStream').checked = s.stream;
    $('#setSearxngUrl').value = s.searxngUrl;
    const sm = $('#setSearchMode');
    if (sm) sm.value = s.searchMode || 'off';
    populateModelDatalist();
    loadSkillsPanel();
    $('#settingsModal').hidden = false;
    requestAnimationFrame(() => $('#setBaseUrl').focus());
  }

  async function loadSkillsPanel() {
    const el = $('#skillsList');
    if (!el) return;
    try {
      const res = await fetch(`${nebBase()}/api/v1/skills`, { headers: nebHeaders(), signal: AbortSignal.timeout(5000) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const skills = data.skills || [];
      if (!skills.length) { el.innerHTML = '<span class="models-hint">No skills installed.</span>'; return; }
      el.innerHTML = skills.map((s) => `
        <div class="skill-chip" title="${esc((s.description || '').slice(0, 160))}">
          <span class="skill-ico">⚡</span><span>${esc(s.name)}</span>
        </div>`).join('');
    } catch {
      el.innerHTML = '<span class="models-hint">Skills server unreachable.</span>';
    }
  }

  function closeSettings() {
    $('#settingsModal').hidden = true;
  }

  function readSettingsForm() {
    return {
      baseUrl: $('#setBaseUrl').value.trim() || 'http://127.0.0.1:8000',
      apiKey: $('#setApiKey').value.trim(),
      model: $('#setModel').value.trim() || 'auto',
      systemPrompt: $('#setSystemPrompt').value,
      temperature: parseFloat($('#setTemperature').value),
      maxTokens: parseInt($('#setMaxTokens').value, 10),
      topP: parseFloat($('#setTopP').value),
      topK: parseInt($('#setTopK').value, 10),
      repeatPenalty: parseFloat($('#setRepeat').value),
      seed: parseInt($('#setSeed').value, 10),
      stream: $('#setStream').checked,
      searxngUrl: $('#setSearxngUrl').value.trim() || 'http://127.0.0.1:8082',
      searchMode: ($('#setSearchMode') || { value: 'off' }).value || 'off',
    };
  }

  function saveSettingsForm() {
    settings = { ...settings, ...readSettingsForm() };
    saveSettings();
    closeSettings();
    refreshStatus();
    refreshModelPicker();
    $('#welcomeEndpoint').textContent = base();
    updateSearchToggle();
    updateComposerMeta();
    toast('Settings saved');
  }

  /* ── Web search ──────────────────────────────────────────────────── */
  // Three-state: 'auto' (model decides), 'on' (always pre-search), 'off'.
  // The session override (from the 🌐 button) wins over the settings default.
  function webSearchMode() {
    return sessionSearchOverride || settings.searchMode || 'off';
  }
  function updateSearchToggle() {
    const mode = webSearchMode();
    const btn = $('#btnSearchToggle');
    btn.classList.toggle('active', mode === 'on');
    btn.classList.toggle('off', mode === 'off');
    btn.setAttribute('aria-pressed', String(mode === 'on'));
    btn.title = mode === 'on' ? 'Web search: always on (click: on → auto → off)'
      : mode === 'off' ? 'Web search: off (click: off → auto → on)'
      : 'Web search: auto — AI decides (click: auto → off → on)';
  }

  async function populateModelDatalist() {
    const [models, health] = await Promise.all([fetchModels(), checkHealth()]);
    const dl = $('#modelList');
    dl.innerHTML = '';
    models.forEach((m) => {
      const o = document.createElement('option'); o.value = m; dl.appendChild(o);
    });
    $('#modelsHint').textContent = models.length
      ? `${models.length} model(s) found`
      : (health.online ? 'Server is online but reported no models' : `Can't reach ${base()} — check the Base URL in settings`);
  }

  /* ── Sidebar mobile ──────────────────────────────────────────────── */
  function openSidebar() {
    // The sidebar is permanently visible on desktop — nothing to slide in.
    if (window.innerWidth > 820) return;
    $('#sidebar').classList.add('open');
    $('#scrim').classList.add('show');
  }
  function closeSidebar() { $('#sidebar').classList.remove('open'); $('#scrim').classList.remove('show'); }

  /* ── Share / copy ────────────────────────────────────────────────── */
  function shareConversation() {
    const conv = activeConv();
    if (!conv) { toast('Nothing to copy yet'); return; }
    const txt = conv.messages
      .filter((m) => m.role === 'user' || m.role === 'assistant')
      .map((m) => `${m.role === 'user' ? 'You' : 'Assistant'}:\n${m.content || ''}`)
      .join('\n\n');
    copyText(txt).then((ok) => toast(ok ? 'Conversation copied to clipboard' : 'Copy failed'));
  }

  /* ── Event wiring ────────────────────────────────────────────────── */
  function wireEvents() {
    $('#btnNewChat').addEventListener('click', newChat);
    $('#btnAccount').addEventListener('click', openAuth);
    $('#btnHamburger').addEventListener('click', () => {
      $('#sidebar').classList.contains('open') ? closeSidebar() : openSidebar();
    });
    $('#scrim').addEventListener('click', closeSidebar);

    $('#convList').addEventListener('click', (e) => {
      const del = e.target.closest('[data-del]');
      if (del) { e.stopPropagation(); deleteChat(del.dataset.del); return; }
      const item = e.target.closest('.conv-item');
      if (item) selectChat(item.dataset.id);
    });
    $('#convList').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        const item = e.target.closest('.conv-item');
        if (item) selectChat(item.dataset.id);
      }
    });
    $('#chatSearch').addEventListener('input', renderSidebar);

    // input
    const input = $('#input');
    input.addEventListener('input', () => {
      resizeInput(); updateInputState(); updateComposerMeta();
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        handleSend();
      }
    });

    $('#btnSend').addEventListener('click', handleSend);
    $('#btnRegenerate').addEventListener('click', regenerate);
    $('#btnShare').addEventListener('click', shareConversation);
    $('#btnSearchToggle').addEventListener('click', () => {
      const cycle = ['auto', 'off', 'on'];
      const cur = webSearchMode();
      sessionSearchOverride = cycle[(cycle.indexOf(cur) + 1) % cycle.length];
      updateSearchToggle();
      const labels = { auto: 'auto — AI decides', on: 'always on', off: 'off' };
      toast('Web search: ' + (labels[sessionSearchOverride] || sessionSearchOverride));
    });

    // messages delegation
    $('#messages').addEventListener('click', (e) => {
      const copyBtn = e.target.closest('.t-copy');
      if (copyBtn) {
        const row = copyBtn.closest('.msg');
        const id = row.dataset.msgId;
        const conv = activeConv();
        const m = conv && conv.messages.find((x) => x.id === id);
        if (m) copyText(m.content || '').then((ok) => { toast(ok ? 'Copied' : 'Copy failed'); });
        return;
      }
      const editBtn = e.target.closest('.t-edit');
      if (editBtn) {
        editUserMessage(editBtn.closest('.msg').dataset.msgId);
        return;
      }
      const copyCode = e.target.closest('.btn-copy');
      if (copyCode) {
        const code = decodeURIComponent(copyCode.dataset.copy);
        copyText(code).then((ok) => {
          copyCode.classList.add('copied');
          copyCode.textContent = '✓ Copied';
          setTimeout(() => { copyCode.classList.remove('copied'); copyCode.textContent = 'Copy'; }, 1600);
        });
        return;
      }
      const cont = e.target.closest('.btn-continue');
      if (cont) { continueGeneration(); return; }
      const regen = e.target.closest('.btn-regen');
      if (regen) { regenerate(); return; }
      const thinkHead = e.target.closest('.thinking-head');
      if (thinkHead) {
        const t = thinkHead.closest('.thinking');
        const opening = !t.classList.contains('open');
        t.classList.toggle('open', opening);
        const id = t.closest('.msg').dataset.msgId;
        const conv = activeConv();
        const m = conv && conv.messages.find((x) => x.id === id);
        if (m) {
          // While streaming the block auto-opens; a manual click overrides
          // that (collapse keeps it collapsed until the stream ends).
          if (m.streaming) m.reasoningCollapsed = !opening;
          else m.reasoningOpen = opening;
        }
        return;
      }
    });

    // suggestion chips live in the welcome screen, not in #messages
    $('#welcome').addEventListener('click', (e) => {
      const chip = e.target.closest('.suggestion-chip');
      if (chip) {
        $('#input').value = chip.dataset.prompt;
        resizeInput(); updateInputState(); updateComposerMeta();
        handleSend();
      }
    });

    // header
    $('#modelSelect').addEventListener('change', (e) => {
      updateModelBadge(e.target.value);
      if (settings.model !== 'auto') {
        settings.model = e.target.value;
        saveSettings();
      }
    });

    // settings
    $('#btnSettings').addEventListener('click', openSettings);
    // click the backdrop (outside the modal card) to dismiss
    $('#settingsModal').addEventListener('click', (e) => {
      if (e.target === e.currentTarget) closeSettings();
    });
    $('#btnCloseSettings').addEventListener('click', closeSettings);
    $('#btnCancelSettings').addEventListener('click', closeSettings);
    $('#btnSaveSettings').addEventListener('click', saveSettingsForm);
    $('#btnToggleKey').addEventListener('click', () => {
      const k = $('#setApiKey');
      k.type = k.type === 'password' ? 'text' : 'password';
    });
    $('#btnRefreshModels').addEventListener('click', () => {
      populateModelDatalist().then((models) => { if (models) $('#modelsHint').textContent = `${models.length} model(s) found`; });
    });
    // SearXNG connectivity probe from the settings form.
    $('#btnTestSearch').addEventListener('click', async () => {
      const base = $('#setSearxngUrl').value.trim().replace(/\/+$/, '') || 'http://127.0.0.1:8080';
      const btn = $('#btnTestSearch');
      const hint = $('#searxngHint');
      btn.disabled = true;
      hint.textContent = 'Testing…';
      try {
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 6000);
        const res = await fetch(`${base}/search?${new URLSearchParams({ q: 'test', format: 'json' })}`, { signal: ctrl.signal });
        clearTimeout(timer);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json().catch(() => ({}));
        const n = (data.results || []).length;
        hint.textContent = n ? `✓ Reachable — ${n} results for “test”` : '✓ Reachable (no results) — CORS is the likely issue if the browser still blocks it';
        hint.classList.remove('bad');
      } catch (e) {
        hint.textContent = `✗ ${e.name === 'AbortError' ? 'timed out' : e.message} — check the URL and that SearXNG is running (or that the browser isn't blocked by CORS)`;
        hint.classList.add('bad');
      } finally {
        btn.disabled = false;
      }
    });
    $('#btnWipe').addEventListener('click', () => {
      if (confirm('Delete ALL conversations stored in this browser? This cannot be undone.')) {
        state = { conversations: [], activeId: null };
        saveState(true);
        renderSidebar(); renderThread(); updateRegenerateState();
        toast('All conversations cleared');
      }
    });
    ['setTemperature', 'setMaxTokens', 'setTopP', 'setTopK', 'setRepeat', 'setSeed'].forEach((id) => {
      const el = $(`#${id}`);
      const valEl = $(`#val${id[3].toUpperCase()}${id.slice(4)}`) || $(({ setTemperature: '#valTemperature', setMaxTokens: '#valMaxTokens', setTopP: '#valTopP', setTopK: '#valTopK', setRepeat: '#valRepeat', setSeed: '#valSeed' })[id]);
      el.addEventListener('input', () => {
        const v = el.value;
        valEl.textContent = id === 'setSeed' && parseFloat(v) < 0 ? 'random' : v;
      });
    });

    // global keys
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (!$('#settingsModal').hidden) closeSettings();
        else if ($('#sidebar').classList.contains('open')) closeSidebar();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'n') {
        e.preventDefault(); newChat();
      }
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 's') {
        e.preventDefault(); openSettings();
      }
    });

    window.addEventListener('resize', () => {
      if (window.innerWidth > 820) closeSidebar();
    });
  }

  /* ── Init ────────────────────────────────────────────────────────── */
  function init() {
    wireEvents();
    // restore active chat
    if (!state.conversations.length) {
      state.activeId = null;
    } else {
      if (!state.conversations.some((c) => c.id === state.activeId)) {
        state.activeId = state.conversations[0].id;
      }
    }
    renderSidebar();
    renderThread();
    updateRegenerateState();
    updateInputState();
    updateSearchToggle();
    $('#welcomeEndpoint').textContent = base();
    refreshModelPicker();
    refreshStatus();
    // Self-scheduling poll: the next probe only starts after the previous one
    // resolved, so slow/busy probes can never pile up and stampede the server
    // (the old setInterval could run overlapping health checks when a probe
    // took close to its timeout).
    const pollStatus = () => {
      refreshStatus().then(() => setTimeout(pollStatus, 10000));
    };
    pollStatus();
    $('#input').focus();
  }

  if (typeof document === 'undefined') {
    // Node test hook (no DOM): expose pure renderers.
    if (typeof module !== 'undefined') {
      module.exports = { renderMarkdown, highlight, inlineFormat };
    }
  } else {
    init();
  }
})();
