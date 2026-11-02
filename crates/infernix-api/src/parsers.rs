//! Output parsers for reasoning models and tool calling.
//!
//! Surfaces a model's raw text as OpenAI-shaped structured fields:
//!
//!   * **Reasoning parser** — splits a `<think> … </think>` chain-of-thought
//!     prefix out of the answer into `reasoning_content`. Matches the
//!     DeepSeek-R1 / Qwen3 convention (`--reasoning-format deepseek`).
//!   * **Tool-call parser** — extracts Hermes/Qwen `<tool_call>{json}</tool_call>`
//!     blocks and surfaces them as OpenAI `tool_calls` (function name + a
//!     JSON-string arguments field).
//!
//! The logic is transcribed from vLLM's `reasoning/` + `tool_parsers/` and
//! llama.cpp's chat parsing — plain string scanning (no regex dependency),
//! mirroring vLLM's own `find()`-based Hermes extractor. Both parsers are
//! no-ops when their markers are absent, so they are safe to always run.

use serde::Serialize;

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_OPEN: &str = "<tool_call>";
pub const TOOL_CLOSE: &str = "</tool_call>";

/// One parsed tool call in OpenAI shape (`type: "function"`).
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    /// OpenAI spec: arguments is a JSON-encoded STRING, not an object.
    pub arguments: String,
}

/// Fresh OpenAI-style tool-call id (`chatcmpl-tool-<uuid>`), matching vLLM.
pub fn new_tool_call_id() -> String {
    format!("chatcmpl-tool-{}", uuid::Uuid::new_v4().simple())
}

/// Result of a complete (non-streaming) parse.
#[derive(Debug, Default, PartialEq)]
pub struct ParsedMessage {
    /// Visible answer text (None if the turn was reasoning + tool calls only).
    pub content: Option<String>,
    /// Chain-of-thought, when a `<think>` block was present and reasoning is on.
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Split a `<think> … </think>` prefix. Returns `(reasoning, rest)`.
///
/// Handles the four shapes seen in the wild:
///   * `"<think>R</think>C"` -> `(Some(R), "C")`
///   * `"R</think>C"`        -> `(Some(R), "C")`  (template injected the opener)
///   * `"<think>R"`          -> `(Some(R), "")`   (unterminated thought)
///   * no think markers      -> `(None, text)`
pub fn split_reasoning(text: &str) -> (Option<String>, String) {
    if let Some(close) = text.find(THINK_CLOSE) {
        let before = &text[..close];
        let reasoning = before.strip_prefix(THINK_OPEN).unwrap_or(before);
        let rest = &text[close + THINK_CLOSE.len()..];
        (Some(reasoning.trim().to_string()), rest.to_string())
    } else if let Some(open) = text.find(THINK_OPEN) {
        let reasoning = &text[open + THINK_OPEN.len()..];
        (Some(reasoning.trim().to_string()), String::new())
    } else {
        (None, text.to_string())
    }
}

/// Streaming counterpart to [`split_reasoning`].
///
/// The REPL prints tokens as they are produced, so the non-streaming split is
/// too late. This holds text back only until it can tell reasoning from answer:
///
///   * `<think>R</think>C` — opener seen, so we enter reasoning and discard `R`.
///   * `R</think>C`        — no opener (some templates inject `<think>` into the
///     prompt, so the model emits only the closing tag). Nothing is emitted
///     until `</think>` appears; everything before it is reasoning.
///   * neither tag       — ordinary text. Emitted immediately once the
///     hold-back window passes without a delimiter.
///
/// The hold-back is bounded by `MAX_HOLD`: a model that rambles past it without
/// any delimiter is treated as plain text, so a long non-reasoning answer still
/// streams instead of buffering forever.
pub struct ReasoningFilter {
    held: String,
    in_reasoning: bool,
    /// Bytes held before we conclude "no reasoning tags here".
    hold_budget: usize,
    /// Streaming decision for the REPL (`for_turn`): `Some(true)` = plain text,
    /// pass every chunk through; `Some(false)` = decide from the first
    /// non-space characters; `None` = the bounded hold-back of `new()`.
    plain: Option<bool>,
}

/// Hold-back ceiling (chars) before concluding a reply has no reasoning block.
const MAX_HOLD: usize = 4096;

impl ReasoningFilter {
    pub fn new() -> Self {
        ReasoningFilter { held: String::new(), in_reasoning: false, hold_budget: MAX_HOLD, plain: None }
    }

    /// Filter for one REPL turn that streams as soon as it can. Holding up to
    /// MAX_HOLD chars before deciding made every reply of a model without a
    /// reasoning block appear at once at the end instead of token by token.
    /// - the vocab has no `</think>`: no reasoning is possible, pass through;
    /// - the prompt ends inside an open `<think>` (template-injected): start
    ///   in reasoning, so text up to `</think>` is dropped;
    /// - otherwise: only the reply's first non-space characters are held,
    ///   until they show whether it opens with `<think>`.
    pub fn for_turn(model_has_think: bool, prompt: &str) -> Self {
        let mut f = Self::new();
        if !model_has_think {
            f.plain = Some(true);
        } else if prompt.trim_end().ends_with(THINK_OPEN) {
            f.in_reasoning = true;
        } else {
            f.plain = Some(false);
        }
        f
    }

    /// Feed one decoded chunk; returns whatever is now safe to print.
    pub fn push(&mut self, chunk: &str) -> String {
        if chunk.is_empty() { return String::new(); }
        if self.plain == Some(true) && !self.in_reasoning { return chunk.to_string(); }
        self.held.push_str(chunk);
        if self.plain == Some(false) && !self.in_reasoning {
            let t = self.held.trim_start();
            if t.is_empty() { return String::new(); }
            if !t.starts_with(THINK_OPEN) && !THINK_OPEN.starts_with(t) {
                self.plain = Some(true);   // not a reasoning reply: stream from here
                return std::mem::take(&mut self.held);
            }
        }
        self.drain()
    }

    /// End of generation. Matches [`split_reasoning`]'s contract: if we are
    /// still inside a reasoning block at EOS, that text is reasoning and is
    /// dropped (an unterminated `<think>` means the answer never started).
    /// Otherwise the held text is ordinary answer text and is flushed, so
    /// nothing visible is ever lost.
    pub fn finish(&mut self) -> String {
        let out = if self.in_reasoning { String::new() } else { std::mem::take(&mut self.held) };
        self.in_reasoning = false;
        out
    }

    fn drain(&mut self) -> String {
        if self.in_reasoning {
            match self.held.find(THINK_CLOSE) {
                Some(i) => {
                    // Everything up to and including `</think>` is reasoning.
                    self.held.drain(..i + THINK_CLOSE.len());
                    self.in_reasoning = false;
                    // Whatever followed the close tag is answer text; hold it
                    // only until the budget is spent (a second block is legal).
                    self.drain()
                }
                None => String::new(),
            }
        } else {
            if let Some(i) = self.held.find(THINK_OPEN) {
                self.held.drain(..i + THINK_OPEN.len());
                self.in_reasoning = true;
                return self.drain();
            }
            if let Some(i) = self.held.find(THINK_CLOSE) {
                // Unterminated opener: everything before the close is reasoning.
                let rest = self.held.split_off(i + THINK_CLOSE.len());
                let _ = std::mem::replace(&mut self.held, rest);
                return self.held.split_off(0);
            }
            // No delimiter yet. Once the budget is spent, treat it as plain text
            // so long answers still stream.
            if self.held.len() >= self.hold_budget {
                return std::mem::take(&mut self.held);
            }
            String::new()
        }
    }
}

impl Default for ReasoningFilter {
    fn default() -> Self { Self::new() }
}

/// Extract Hermes/Qwen `<tool_call>{json}</tool_call>` blocks.
/// Returns `(tool_calls, leading_content)`, where content is whatever precedes
/// the first `<tool_call>` (matching vLLM Hermes). A block whose body is not
/// valid `{"name", "arguments"}` JSON is skipped — best-effort, never panics.
pub fn parse_tool_calls(text: &str) -> (Vec<ToolCall>, String) {
    let first = match text.find(TOOL_OPEN) {
        Some(i) => i,
        None => return (Vec::new(), text.to_string()),
    };
    let content = text[..first].to_string();
    let mut calls = Vec::new();
    let mut pos = first;
    while let Some(rel) = text[pos..].find(TOOL_OPEN) {
        let json_start = pos + rel + TOOL_OPEN.len();
        let body = match text[json_start..].find(TOOL_CLOSE) {
            Some(end) => {
                let s = text[json_start..json_start + end].trim();
                pos = json_start + end + TOOL_CLOSE.len();
                s
            }
            None => {
                let s = text[json_start..].trim();
                pos = text.len();
                s
            }
        };
        if let Some(tc) = parse_one_tool_call(body) {
            calls.push(tc);
        }
        if pos >= text.len() {
            break;
        }
    }
    (calls, content)
}

/// Parse one `{"name": ..., "arguments": ...}` body into a [`ToolCall`].
///
/// Strict parse first, then a salvage pass. Models emit malformed tool JSON
/// routinely, and the most common failure is `arguments` written as a quoted
/// string whose inner quotes were never escaped:
///
/// ```text
/// {"name": "get_weather", "arguments": "{"city": "Dhaka"}"}
/// ```
///
/// That is not valid JSON — the string value ends at `"{"` and the rest is
/// garbage — so `serde_json` rejects the whole object and the call used to be
/// dropped. The visible symptom is not a parse error: the block falls through
/// as ordinary content, so the client receives the model's broken JSON as
/// assistant *text*, concludes the SERVER serialized it wrong, and any strict
/// SDK gives up. Recovering it here is what makes tool calling work with
/// anything short of a frontier model.
fn parse_one_tool_call(body: &str) -> Option<ToolCall> {
    if body.trim_start().starts_with("<function=") {
        return parse_xml_tool_call(body);
    }
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
            // `arguments` may arrive as an object (normal) or already a string.
            // OpenAI wants a JSON-encoded string either way.
            let arguments = match v.get("arguments") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => serde_json::to_string(other).ok()?,
                None => "{}".to_string(),
            };
            return Some(ToolCall {
                id: new_tool_call_id(),
                kind: "function".into(),
                function: FunctionCall { name: name.to_string(), arguments },
            });
        }
    }
    salvage_tool_call(body)
}

/// Qwen3-Coder / Qwen3.5 XML call body (what those models are trained to emit):
///
/// ```text
/// <function=read_file>
/// <parameter=path>
/// src/main.rs
/// </parameter>
/// </function>
/// ```
///
/// Each parameter value is kept as JSON when it parses as a number, bool,
/// null, array or object, otherwise as a string — the template renders
/// non-string arguments with `tojson`, so this round-trips. An unterminated
/// tail (generation stopped mid-call) keeps what was complete.
fn parse_xml_tool_call(body: &str) -> Option<ToolCall> {
    let b = body.trim_start();
    let name_start = b.find("<function=")? + "<function=".len();
    let name_end = name_start + b[name_start..].find('>')?;
    let name = b[name_start..name_end].trim().to_string();
    if name.is_empty() { return None; }
    let mut args = serde_json::Map::new();
    let mut rest = &b[name_end + 1..];
    while let Some(p) = rest.find("<parameter=") {
        let k0 = p + "<parameter=".len();
        let Some(k1) = rest[k0..].find('>').map(|i| k0 + i) else { break };
        let key = rest[k0..k1].trim().to_string();
        let vstart = k1 + 1;
        let (raw, next) = match rest[vstart..].find("</parameter>") {
            Some(e) => (&rest[vstart..vstart + e], vstart + e + "</parameter>".len()),
            None => match rest[vstart..].find("</function>") {
                Some(e) => (&rest[vstart..vstart + e], rest.len()),
                None => (&rest[vstart..], rest.len()),
            },
        };
        let v = raw.strip_prefix('\n').unwrap_or(raw);
        let v = v.strip_suffix('\n').unwrap_or(v);
        let val = match serde_json::from_str::<serde_json::Value>(v.trim()) {
            Ok(j) if !j.is_string() => j,
            _ => serde_json::Value::String(v.to_string()),
        };
        args.insert(key, val);
        rest = &rest[next..];
    }
    Some(ToolCall {
        id: new_tool_call_id(),
        kind: "function".into(),
        function: FunctionCall { name, arguments: serde_json::Value::Object(args).to_string() },
    })
}

/// Best-effort recovery from a tool-call body `serde_json` rejected.
///
/// Pulls `name` out with a minimal scan, then takes the balanced `{...}` that
/// follows `"arguments"` whether or not the model wrapped it in quotes. The
/// recovered span is re-parsed: if it is valid JSON on its own the canonical
/// serialization is used, otherwise the raw span is kept.
///
/// Either way the value leaves as a Rust `String`, so serde escapes it on the
/// way out and the emitted response is always valid JSON. The client never sees
/// the model's malformed bytes.
fn salvage_tool_call(body: &str) -> Option<ToolCall> {
    let name = scan_json_string_field(body, "name")?;
    let arguments = match find_balanced_object_after(body, "arguments") {
        Some(raw) => match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) => serde_json::to_string(&v).ok()?,
            // Unparseable even in isolation — pass the span through rather than
            // inventing arguments. A call with the right name and suspect
            // arguments is recoverable by the caller; a dropped call is not.
            Err(_) => raw,
        },
        None => "{}".to_string(),
    };
    Some(ToolCall {
        id: new_tool_call_id(),
        kind: "function".into(),
        function: FunctionCall { name, arguments },
    })
}

/// Value of `"<key>": "<value>"`, honouring backslash escapes. Only used on
/// bodies that already failed a strict parse.
fn scan_json_string_field(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let k = s.find(&pat)?;
    let rest = &s[k + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let mut it = after.chars();
    if it.next()? != '"' { return None; }
    let mut out = String::new();
    let mut esc = false;
    for c in it {
        if esc { out.push(c); esc = false; continue; }
        match c {
            '\\' => esc = true,
            '"' => return Some(out),
            _ => out.push(c),
        }
    }
    None
}

/// The brace-balanced `{...}` span following `"<key>"`, skipping an opening
/// quote if the model wrapped the object in one. Brace counting ignores braces
/// inside strings, so a value like `{"q": "}"}` does not terminate early.
fn find_balanced_object_after(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let k = s.find(&pat)?;
    let rest = &s[k + pat.len()..];
    let colon = rest.find(':')?;
    let after = &rest[colon + 1..];
    let start = after.find('{')?;
    let bytes = after.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for i in start..bytes.len() {
        let c = bytes[i] as char;
        if in_str {
            if esc { esc = false; }
            else if c == '\\' { esc = true; }
            else if c == '"' { in_str = false; }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 { return Some(after[start..=i].to_string()); }
            }
            _ => {}
        }
    }
    None
}

/// Full non-streaming parse: reasoning first (it always precedes the answer),
/// then tool calls on the remainder. `reasoning` toggles the `<think>` splitter
/// (`--reasoning off` / `--reasoning-format none` pass `false`); `tools` toggles
/// the `<tool_call>` extractor (off when the request sent no tools, so a literal
/// `<tool_call>` in prose is preserved as content). `opens_in_reasoning`: the
/// prompt ended inside `<think>` (the template opened it), so a reply that
/// never closes the thought — e.g. cut by `max_tokens` — is all reasoning,
/// as llama.cpp reports it.
pub fn parse_complete(text: &str, reasoning: bool, tools: bool, opens_in_reasoning: bool) -> ParsedMessage {
    let (reasoning_content, rest) = if reasoning {
        if opens_in_reasoning && !text.contains(THINK_OPEN) && !text.contains(THINK_CLOSE) {
            (Some(text.trim().to_string()), String::new())
        } else {
            split_reasoning(text)
        }
    } else {
        (None, text.to_string())
    };
    let (tool_calls, content) = if tools {
        parse_tool_calls(&rest)
    } else {
        (Vec::new(), rest)
    };
    let content = {
        let c = content.trim();
        if c.is_empty() { None } else { Some(c.to_string()) }
    };
    ParsedMessage { content, reasoning_content, tool_calls }
}

// ── Streaming ──────────────────────────────────────────────────────────────

/// A typed delta emitted during streaming.
#[derive(Debug, PartialEq)]
pub enum StreamPiece {
    /// A chunk of chain-of-thought (goes to the `reasoning_content` delta field).
    Reasoning(String),
    /// A chunk of visible answer text (goes to the `content` delta field).
    Content(String),
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    /// Deciding whether the turn opens with `<think>` (only when reasoning on).
    Detect,
    Reasoning,
    Content,
    /// `<tool_call>` seen — buffer the rest; calls are flushed by `finish()`.
    Tools,
}

/// Incremental parser for SSE. Reasoning and plain content stream live (token
/// by token); tool calls are buffered and flushed by [`StreamParser::finish`]
/// (their arguments arrive as one delta, which is what tool-running clients
/// consume anyway — they wait for a complete call before executing).
///
/// Partial markers split across token boundaries are held back: a tail that is
/// a proper prefix of `<think>`, `</think>` or `<tool_call>` is not emitted
/// until the next token disambiguates it.
pub struct StreamParser {
    buf: String,
    emitted: usize,
    phase: Phase,
    tools: bool,
    /// Leading whitespace of the content is dropped (the non-streaming
    /// response trims it) until the first visible byte goes out.
    content_started: bool,
}

impl StreamParser {
    pub fn new(reasoning: bool, tools: bool) -> Self {
        StreamParser {
            buf: String::new(),
            emitted: 0,
            phase: if reasoning { Phase::Detect } else { Phase::Content },
            tools,
            content_started: false,
        }
    }

    /// The prompt already opened the thought (the chat template ended it with
    /// `<think>`), so the reply begins inside the reasoning block and only its
    /// `</think>` will appear in the generated text.
    pub fn start_in_reasoning(&mut self) {
        if matches!(self.phase, Phase::Detect) { self.phase = Phase::Reasoning; }
    }

    /// Whether a `<tool_call>` opener has been seen in this turn.
    ///
    /// The streaming path needs this to choose `finish_reason` — OpenAI reports
    /// `"tool_calls"` rather than `"stop"` when a turn ends in tool calls, and
    /// clients branch on it. Two tests referenced this and it did not exist, so
    /// the whole `parsers` test module failed to compile and none of its
    /// coverage — including the tool-call cases — had been running.
    #[cfg(test)]
    pub fn saw_tool_call(&self) -> bool {
        self.tools && self.buf.contains(TOOL_OPEN)
    }

    /// Feed the next raw token text. Returns any pieces now safe to emit.
    pub fn push(&mut self, delta: &str) -> Vec<StreamPiece> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        // Loop so a single token that crosses a marker (e.g. "...</think>...")
        // produces multiple pieces in one call.
        loop {
            match self.phase {
                Phase::Detect => {
                    let tail = &self.buf[self.emitted..];
                    let lead_ws = tail.len() - tail.trim_start().len();
                    let t = &tail[lead_ws..];
                    if t.starts_with(THINK_OPEN) {
                        self.emitted += lead_ws + THINK_OPEN.len();
                        self.phase = Phase::Reasoning;
                        continue;
                    }
                    // Still possibly the opener arriving char by char, or only
                    // whitespace so far — wait for more.
                    if t.is_empty() || THINK_OPEN.starts_with(t) {
                        break;
                    }
                    // Definitely no opener -> treat from here as content. The
                    // leading whitespace is dropped, as the non-streaming
                    // response trims it, so both paths return the same text.
                    self.emitted += lead_ws;
                    self.phase = Phase::Content;
                    continue;
                }
                Phase::Reasoning => {
                    let tail = &self.buf[self.emitted..];
                    if let Some(c) = tail.find(THINK_CLOSE) {
                        if c > 0 {
                            out.push(StreamPiece::Reasoning(tail[..c].to_string()));
                        }
                        self.emitted += c + THINK_CLOSE.len();
                        self.phase = Phase::Content;
                        continue;
                    }
                    let safe = safe_len(tail, &[THINK_CLOSE]);
                    if safe > 0 {
                        out.push(StreamPiece::Reasoning(tail[..safe].to_string()));
                        self.emitted += safe;
                    }
                    break;
                }
                Phase::Content => {
                    if !self.content_started {
                        let t = &self.buf[self.emitted..];
                        self.emitted += t.len() - t.trim_start().len();
                        if self.emitted == self.buf.len() { break; }
                        self.content_started = true;
                    }
                    let tail = &self.buf[self.emitted..];
                    if !self.tools {
                        // No tool parsing requested — nothing to hold back.
                        if !tail.is_empty() {
                            out.push(StreamPiece::Content(tail.to_string()));
                            self.emitted = self.buf.len();
                        }
                        break;
                    }
                    if let Some(c) = tail.find(TOOL_OPEN) {
                        if c > 0 {
                            out.push(StreamPiece::Content(tail[..c].to_string()));
                        }
                        // Leave `emitted` at the `<tool_call>` for finish().
                        self.emitted += c;
                        self.phase = Phase::Tools;
                        break;
                    }
                    let safe = safe_len(tail, &[TOOL_OPEN]);
                    if safe > 0 {
                        out.push(StreamPiece::Content(tail[..safe].to_string()));
                        self.emitted += safe;
                    }
                    break;
                }
                Phase::Tools => break,
            }
        }
        out
    }

    /// Flush trailing text and parse any buffered tool calls. Call once the
    /// token stream ends.
    pub fn finish(&mut self) -> (Vec<StreamPiece>, Vec<ToolCall>) {
        let mut pieces = Vec::new();
        let tail = self.buf[self.emitted..].to_string();
        match self.phase {
            Phase::Tools => {
                let (calls, _content) = parse_tool_calls(&tail);
                self.emitted = self.buf.len();
                return (pieces, calls);
            }
            Phase::Reasoning => {
                let t = tail.trim_end();
                if !t.is_empty() {
                    pieces.push(StreamPiece::Reasoning(t.to_string()));
                }
            }
            Phase::Content | Phase::Detect => {
                let tail = if self.content_started { tail } else { tail.trim_start().to_string() };
                if !tail.is_empty() {
                    pieces.push(StreamPiece::Content(tail));
                }
            }
        }
        self.emitted = self.buf.len();
        (pieces, Vec::new())
    }
}

/// Bytes of `s` safe to emit: everything except the longest suffix that is a
/// proper prefix of any marker in `markers` (a partial tag still arriving).
/// All markers are ASCII and begin with `<`, which never appears inside a
/// UTF-8 continuation byte, so every cut lands on a char boundary.
fn safe_len(s: &str, markers: &[&str]) -> usize {
    let mut hold = 0usize;
    for m in markers {
        let max = (m.len() - 1).min(s.len());
        for k in (1..=max).rev() {
            if s.is_char_boundary(s.len() - k) && s.as_bytes().ends_with(m[..k].as_bytes()) {
                hold = hold.max(k);
                break;
            }
        }
    }
    s.len() - hold
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_explicit_open_close() {
        let (r, rest) = split_reasoning("<think>weighing options</think>The answer is 4.");
        assert_eq!(r.as_deref(), Some("weighing options"));
        assert_eq!(rest, "The answer is 4.");
    }

    #[test]
    fn reasoning_implicit_open() {
        // Template injected the opener; output only has the closer.
        let (r, rest) = split_reasoning("just thinking</think>Done.");
        assert_eq!(r.as_deref(), Some("just thinking"));
        assert_eq!(rest, "Done.");
    }

    #[test]
    fn reasoning_absent() {
        let (r, rest) = split_reasoning("plain answer, no think tags");
        assert_eq!(r, None);
        assert_eq!(rest, "plain answer, no think tags");
    }

    #[test]
    fn tool_single() {
        let text = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let (calls, content) = parse_tool_calls(text);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"Paris\"}");
        assert_eq!(calls[0].kind, "function");
    }

    #[test]
    fn tool_multiple_with_lead_content() {
        let text = "Sure, let me check.\n\
            <tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>\
            <tool_call>{\"name\":\"b\",\"arguments\":{\"x\":1}}</tool_call>";
        let (calls, content) = parse_tool_calls(text);
        assert_eq!(content, "Sure, let me check.\n");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.name, "b");
        assert_eq!(calls[1].function.arguments, "{\"x\":1}");
    }

    #[test]
    /// The exact shape reported from the field: `arguments` quoted but with
    /// its inner quotes unescaped. Invalid JSON, so the strict parse fails and
    /// the salvage path must recover it. Before this the whole call was
    /// dropped and the broken text surfaced as assistant content.
    #[test]
    fn tool_unescaped_arguments_string_is_salvaged() {
        let raw = r#"<tool_call>{"name": "get_weather", "arguments": "{"city": "Dhaka"}"}</tool_call>"#;
        let (calls, _) = parse_tool_calls(raw);
        assert_eq!(calls.len(), 1, "salvage must recover the call, not drop it");
        assert_eq!(calls[0].function.name, "get_weather");
        // Canonicalised, because the inner span parses on its own.
        assert_eq!(calls[0].function.arguments, r#"{"city":"Dhaka"}"#);
        // And the emitted JSON must be parseable by a strict client, with
        // `arguments` a STRING (OpenAI spec), not a nested object.
        let j = serde_json::to_string(&calls[0]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&j).expect("must be valid JSON");
        let args = v["function"]["arguments"].as_str().expect("arguments must be a string");
        assert_eq!(args, r#"{"city":"Dhaka"}"#);
        let inner: serde_json::Value = serde_json::from_str(args).unwrap();
        assert_eq!(inner["city"], "Dhaka");
    }

    /// Braces inside a string value must not end the balanced span early.
    #[test]
    fn tool_salvage_respects_braces_in_strings() {
        let raw = r#"<tool_call>{"name": "f", "arguments": "{"q": "a}b", "n": 1}"}</tool_call>"#;
        let (calls, _) = parse_tool_calls(raw);
        assert_eq!(calls.len(), 1);
        let v: serde_json::Value =
            serde_json::from_str(&calls[0].function.arguments).expect("balanced span");
        assert_eq!(v["q"], "a}b");
        assert_eq!(v["n"], 1);
    }

    /// Salvage recovers malformed JSON, but a body with no recoverable `name`
    /// is still dropped — the fallback must not invent a call out of prose.
    #[test]
    fn tool_malformed_is_skipped() {
        let (calls, _) = parse_tool_calls("<tool_call>not json</tool_call>");
        assert!(calls.is_empty());
        // Nor from a body that merely mentions the word.
        let (calls, _) = parse_tool_calls("<tool_call>{arguments: oops}</tool_call>");
        assert!(calls.is_empty());
    }

    #[test]
    fn complete_reasoning_then_tool() {
        let p = parse_complete(
            "<think>need weather</think><tool_call>{\"name\":\"w\",\"arguments\":{\"c\":\"NYC\"}}</tool_call>",
            true,
            true,
            false,
        );
        assert_eq!(p.reasoning_content.as_deref(), Some("need weather"));
        assert_eq!(p.content, None);
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].function.name, "w");
    }

    #[test]
    fn complete_opened_thought_cut_short_is_reasoning() {
        // Template ended the prompt with `<think>`; max_tokens cut the thought.
        let p = parse_complete("The user asks X. The answer is", true, false, true);
        assert_eq!(p.reasoning_content.as_deref(), Some("The user asks X. The answer is"));
        assert_eq!(p.content, None);
        // Closed thought: split as usual.
        let p = parse_complete("think</think>Paris", true, false, true);
        assert_eq!(p.reasoning_content.as_deref(), Some("think"));
        assert_eq!(p.content.as_deref(), Some("Paris"));
        // No opened thought: plain text stays content.
        let p = parse_complete("Paris", true, false, false);
        assert_eq!(p.content.as_deref(), Some("Paris"));
    }

    #[test]
    fn complete_reasoning_disabled_keeps_inline() {
        let p = parse_complete("<think>x</think>hello", false, false, false);
        assert_eq!(p.reasoning_content, None);
        assert_eq!(p.content.as_deref(), Some("<think>x</think>hello"));
    }

    #[test]
    fn stream_reasoning_then_content() {
        let mut sp = StreamParser::new(true, false);
        let mut reasoning = String::new();
        let mut content = String::new();
        // Feed token by token, including a marker split across tokens.
        for tok in ["<th", "ink>I am ", "reason", "ing</thi", "nk>The ", "answer."] {
            for piece in sp.push(tok) {
                match piece {
                    StreamPiece::Reasoning(s) => reasoning.push_str(&s),
                    StreamPiece::Content(s) => content.push_str(&s),
                }
            }
        }
        let (rest, calls) = sp.finish();
        for piece in rest {
            match piece {
                StreamPiece::Reasoning(s) => reasoning.push_str(&s),
                StreamPiece::Content(s) => content.push_str(&s),
            }
        }
        assert_eq!(reasoning, "I am reasoning");
        assert_eq!(content, "The answer.");
        assert!(calls.is_empty());
        assert!(!sp.saw_tool_call());
    }

    #[test]
    fn stream_content_then_tool_call() {
        let mut sp = StreamParser::new(false, true);
        let mut content = String::new();
        for tok in ["Let me ", "check.", "<tool", "_call>{\"name\":\"f\",", "\"arguments\":{}}", "</tool_call>"] {
            for piece in sp.push(tok) {
                if let StreamPiece::Content(s) = piece {
                    content.push_str(&s);
                }
            }
        }
        assert!(sp.saw_tool_call());
        let (rest, calls) = sp.finish();
        for piece in rest {
            if let StreamPiece::Content(s) = piece {
                content.push_str(&s);
            }
        }
        assert_eq!(content, "Let me check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "f");
    }

    #[test]
    fn stream_plain_content_no_markers() {
        let mut sp = StreamParser::new(true, false);
        let mut content = String::new();
        for tok in ["Hello", ", ", "world!"] {
            for piece in sp.push(tok) {
                if let StreamPiece::Content(s) = piece {
                    content.push_str(&s);
                }
            }
        }
        let (rest, _) = sp.finish();
        for piece in rest {
            if let StreamPiece::Content(s) = piece {
                content.push_str(&s);
            }
        }
        assert_eq!(content, "Hello, world!");
    }
}

#[cfg(test)]
mod reasoning_filter_tests {

    #[test]
    fn qwen3_coder_xml_tool_call() {
        let text = "Let me look.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>";
        let (calls, content) = crate::parsers::parse_tool_calls(text);
        assert_eq!(content.trim(), "Let me look.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read_file");
        let a: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(a["path"], "src/main.rs");
        assert_eq!(a["limit"], 20);
    }

    use super::{ReasoningFilter, THINK_CLOSE};

    fn run(chunks: &[&str]) -> String {
        let mut f = ReasoningFilter::new();
        let mut out = String::new();
        for c in chunks { out.push_str(&f.push(c)); }
        out.push_str(&f.finish());
        out
    }

    #[test]
    fn drops_full_think_block() {
        assert_eq!(run(&["<think>weighing</think>The answer is 4."]), "The answer is 4.");
    }

    #[test]
    fn drops_unopened_reasoning_then_tag() {
        // The shape Ornith actually emits: template injected `<think>`, so the
        // model streams reasoning text and only the CLOSING tag arrives.
        assert_eq!(run(&["The user said hi. I should greet.", THINK_CLOSE, "Hello!"]), "Hello!");
    }

    #[test]
    fn token_by_token_split() {
        let toks = ["<thi", "nk>rea", "son", "ing</thi", "nk>ans", "wer"];
        assert_eq!(run(&toks), "answer");
    }

    #[test]
    fn for_turn_streams_plain_replies_immediately() {
        let mut f = ReasoningFilter::for_turn(false, "user: hi");
        assert_eq!(f.push("Hel"), "Hel");
        let mut f = ReasoningFilter::for_turn(true, "user: hi");
        assert_eq!(f.push("  "), "");
        assert_eq!(f.push("Hello"), "  Hello");
        assert_eq!(f.push(" there"), " there");
    }

    #[test]
    fn for_turn_handles_reasoning_openers() {
        let mut f = ReasoningFilter::for_turn(true, "user: hi");
        let mut out = String::new();
        for c in ["<thi", "nk>plan</think>", "Answer"] { out.push_str(&f.push(c)); }
        out.push_str(&f.finish());
        assert_eq!(out, "Answer");
        // Template injected the opener: everything before `</think>` is dropped.
        let mut f = ReasoningFilter::for_turn(true, "assistant\n<think>\n");
        let mut out = String::new();
        for c in ["The user said hi.", THINK_CLOSE, "Hello!"] { out.push_str(&f.push(c)); }
        out.push_str(&f.finish());
        assert_eq!(out, "Hello!");
    }

    #[test]
    fn plain_text_is_preserved() {
        assert_eq!(run(&["plain ", "answer"]), "plain answer");
    }

    #[test]
    fn unterminated_reasoning_is_dropped() {
        assert_eq!(run(&["<think>never closed"]), "");
    }

    #[test]
    fn long_plain_answer_still_emits() {
        // No tags at all, longer than the hold-back: must stream, not buffer.
        let long = "x".repeat(5000);
        let out = run(&[&long]);
        assert_eq!(out.len(), 5000);
    }
}
