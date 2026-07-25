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
fn parse_one_tool_call(body: &str) -> Option<ToolCall> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    // `arguments` may arrive as an object (normal) or already a string.
    // OpenAI wants a JSON-encoded string either way.
    let arguments = match v.get("arguments") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other).ok()?,
        None => "{}".to_string(),
    };
    Some(ToolCall {
        id: new_tool_call_id(),
        kind: "function".into(),
        function: FunctionCall { name, arguments },
    })
}

/// Full non-streaming parse: reasoning first (it always precedes the answer),
/// then tool calls on the remainder. `reasoning` toggles the `<think>` splitter
/// (`--reasoning off` / `--reasoning-format none` pass `false`); `tools` toggles
/// the `<tool_call>` extractor (off when the request sent no tools, so a literal
/// `<tool_call>` in prose is preserved as content).
pub fn parse_complete(text: &str, reasoning: bool, tools: bool) -> ParsedMessage {
    let (reasoning_content, rest) = if reasoning {
        split_reasoning(text)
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
}

impl StreamParser {
    pub fn new(reasoning: bool, tools: bool) -> Self {
        StreamParser {
            buf: String::new(),
            emitted: 0,
            phase: if reasoning { Phase::Detect } else { Phase::Content },
            tools,
        }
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
                    // Definitely no opener -> treat from here as content.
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
    fn tool_malformed_is_skipped() {
        let (calls, _) = parse_tool_calls("<tool_call>not json</tool_call>");
        assert!(calls.is_empty());
    }

    #[test]
    fn complete_reasoning_then_tool() {
        let p = parse_complete(
            "<think>need weather</think><tool_call>{\"name\":\"w\",\"arguments\":{\"c\":\"NYC\"}}</tool_call>",
            true,
            true,
        );
        assert_eq!(p.reasoning_content.as_deref(), Some("need weather"));
        assert_eq!(p.content, None);
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].function.name, "w");
    }

    #[test]
    fn complete_reasoning_disabled_keeps_inline() {
        let p = parse_complete("<think>x</think>hello", false, false);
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
