//! Chat template rendering.
//!
//! Two layers:
//!   1. [`ChatTemplate`] — the real Jinja2 path. Sources a template from the
//!      GGUF (`tokenizer.chat_template`), a `--chat-template` string, a
//!      `--chat-template-file`, or a download, and renders it via the
//!      pure-Rust [`crate::jinja`] engine. This is what gives universal HF
//!      coverage (every HF model ships a Jinja chat template).
//!   2. Hardcoded `render_*` fallbacks (ChatML/Llama3/Gemma/Mistral) for GGUFs
//!      that lack an embedded template.

use std::collections::BTreeMap;

use infernix_core::ChatMessage;

use crate::jinja::{self, Value};

/// A resolved chat template plus the model's special-token strings.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    /// Jinja2 source.
    pub source: String,
    /// `bos_token` variable for the template.
    pub bos: String,
    /// `eos_token` variable for the template.
    pub eos: String,
}

impl ChatTemplate {
    /// Wrap a raw Jinja source (bos/eos empty until set).
    pub fn from_source<S: Into<String>>(source: S) -> ChatTemplate {
        ChatTemplate { source: source.into(), bos: String::new(), eos: String::new() }
    }

    /// Set the bos/eos token strings (used by `{{ bos_token }}` etc.).
    pub fn with_tokens(mut self, bos: String, eos: String) -> Self {
        self.bos = bos; self.eos = eos; self
    }

    /// Build from a GGUF's embedded `tokenizer.chat_template` (+ bos/eos).
    /// Returns `None` if the GGUF has no embedded template.
    pub fn from_gguf(gguf: &crate::gguf::GgufReader) -> Option<ChatTemplate> {
        let source = gguf.chat_template()?.to_string();
        Some(ChatTemplate {
            source,
            bos: gguf.bos_token_str().unwrap_or_default(),
            eos: gguf.eos_token_str().unwrap_or_default(),
        })
    }

    /// Load a Jinja template from a file (`--chat-template-file`).
    pub fn from_file(path: &str) -> std::io::Result<ChatTemplate> {
        Ok(ChatTemplate::from_source(std::fs::read_to_string(path)?))
    }

    /// Download a repo's chat template from HF tokenizer_config.json.
    pub fn download(repo: &str, revision: &str) -> infernix_core::Result<ChatTemplate> {
        Ok(ChatTemplate::from_source(crate::hf::chat_template_from_repo(repo, revision)?))
    }

    /// Render messages to a prompt string. Returns `Err` if the template calls
    /// `raise_exception(...)` or hits an internal limit.
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String, String> {
        self.render_ext(messages, None, add_generation_prompt)
    }

    /// Whether the template renders an OpenAI `tools` list itself (Qwen3,
    /// Qwen3-Coder, Hermes, Llama-3.1, ...). Such a template carries the
    /// model's TRAINED tool contract, which beats any generic injected one.
    pub fn handles_tools(&self) -> bool {
        self.source.contains("tools") && self.source.contains("tool_call")
    }

    /// Whether the template renders assistant `tool_calls` and `tool`-role
    /// results natively (so they must not be flattened to plain text).
    pub fn handles_tool_messages(&self) -> bool {
        self.source.contains("tool_calls")
            && (self.source.contains("\"tool\"") || self.source.contains("'tool'"))
    }

    /// `render` with the request's `tools` in the template context.
    pub fn render_ext(&self, messages: &[ChatMessage], tools: Option<&[serde_json::Value]>,
                      add_generation_prompt: bool) -> Result<String, String> {
        let msg_values: Vec<Value> = messages.iter().map(|m| {
            match serde_json::to_value(m) {
                Ok(j) => jinja::from_json(&j),
                Err(_) => {
                    let mut mm = jinja::JMap::new();
                    mm.insert("role".into(), Value::Str(m.role.clone()));
                    mm.insert("content".into(), Value::Str(m.content.clone()));
                    Value::Map(mm)
                }
            }
        }).collect();
        let mut ctx = BTreeMap::new();
        ctx.insert("messages".into(), Value::List(msg_values));
        ctx.insert("add_generation_prompt".into(), Value::Bool(add_generation_prompt));
        if let Some(t) = tools.filter(|t| !t.is_empty()) {
            ctx.insert("tools".into(), jinja::from_json(&serde_json::Value::Array(t.to_vec())));
        }
        ctx.insert("bos_token".into(), Value::Str(self.bos.clone()));
        ctx.insert("eos_token".into(), Value::Str(self.eos.clone()));
        TEMPLATE_KWARGS.with(|k| {
            if let Some(serde_json::Value::Object(m)) = k.borrow().as_ref() {
                for (key, v) in m { ctx.insert(key.clone(), jinja::from_json(v)); }
            }
        });
        jinja::render_template(&self.source, ctx)
    }
}

/// Prepend a system message describing the available `tools` (OpenAI JSON
/// schema) so the model knows to emit `<tool_call>` blocks. Returns a NEW
/// `Vec<ChatMessage>` — the caller's `req.messages` is untouched.
///
/// If the first message is already `role=="system"`, we APPEND the tool
/// contract to that system's content so we don't duplicate the leading system
/// turn (which some chat templates handle poorly). Otherwise we insert a new
/// system message at index 0.
///
/// Called by the /v1/chat/completions handler when `req.tools` is non-empty
/// and `tool_choice != "none"` (see `ChatCompletionRequest::tools_enabled`).
/// Kept intentionally simple — it emits a stable minimal contract; heavier
/// tool-calling formats (Hermes / Functionary / Qwen-Agent) can be added as
/// separate helpers keyed off the arch string.
pub fn inject_tools(
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
) -> Vec<ChatMessage> {
    if tools.is_empty() {
        return messages.to_vec();
    }
    // Render the tool list as a JSON array in a fenced block. This matches
    // the "<tools>[...]</tools>" contract used by Qwen-Agent, Hermes, and
    // most modern OpenAI-compat function-calling chat templates.
    let tools_json = serde_json::Value::Array(tools.to_vec());
    let tools_str = serde_json::to_string(&tools_json)
        .unwrap_or_else(|_| "[]".to_string());
    let contract = format!(
        "You have access to the following tools. Call one by emitting exactly:\n\
         <tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>\n\
         <tools>{}</tools>",
        tools_str
    );

    let mut out = Vec::with_capacity(messages.len() + 1);
    match messages.first() {
        Some(m) if m.role == "system" => {
            // Fold into the existing system turn to avoid two leading systems.
            let combined = format!("{}\n\n{}", m.content, contract);
            out.push(ChatMessage {
                role: "system".into(),
                content: combined,
                name: m.name.clone(),
                tool_calls: m.tool_calls.clone(),
                tool_call_id: m.tool_call_id.clone(),
            });
            out.extend(messages.iter().skip(1).cloned());
        }
        _ => {
            out.push(ChatMessage {
                role: "system".into(),
                content: contract,
                name: None,
                tool_calls: None,
                tool_call_id: None,
            });
            out.extend(messages.iter().cloned());
        }
    }
    out
}

thread_local! {
    static TEMPLATE_KWARGS: std::cell::RefCell<Option<serde_json::Value>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` with extra template variables in scope for every render on this
/// thread — the request's `chat_template_kwargs` (vLLM / llama-server), e.g.
/// `{"enable_thinking": false}` or `{"reasoning_effort": "low"}` for the
/// Qwen3.x templates. Restored afterwards, so one request never leaks into
/// the next.
pub fn with_template_kwargs<R>(kwargs: Option<&serde_json::Value>, f: impl FnOnce() -> R) -> R {
    let prev = TEMPLATE_KWARGS.with(|k| k.replace(kwargs.cloned()));
    let r = f();
    TEMPLATE_KWARGS.with(|k| *k.borrow_mut() = prev);
    r
}

/// Render a chat request whose `tools` (possibly empty) the model may call.
///
/// A template that knows tools renders them, the assistant `tool_calls` and the
/// `tool` results in the model's own trained format (Qwen3-Coder's XML
/// `<function=..>` calls, Hermes JSON, ...). OpenAI clients send
/// `tool_calls[].function.arguments` as a JSON STRING, while such templates
/// iterate it as a mapping, so arguments are decoded first (as vLLM and
/// llama.cpp do). Anything else — no template, a template without tool
/// support, or a render error — falls back to the generic contract
/// (`inject_tools` + flattened tool turns).
pub fn render_chat(
    template: Option<&ChatTemplate>,
    arch: &str,
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    add_generation_prompt: bool,
) -> String {
    let has_tool_turns = messages.iter().any(|m| m.tool_calls.is_some() || m.role == "tool");
    if let Some(t) = template {
        let native = (tools.is_empty() || t.handles_tools())
            && (!has_tool_turns || t.handles_tool_messages());
        if native && (!tools.is_empty() || has_tool_turns) {
            let msgs: Vec<ChatMessage> = messages.iter().map(decode_tool_call_args).collect();
            if let Ok(s) = t.render_ext(&msgs, Some(tools), add_generation_prompt) {
                return s;
            }
        }
    }
    let msgs = if tools.is_empty() { messages.to_vec() } else { inject_tools(messages, tools) };
    render_messages(template, arch, &msgs, add_generation_prompt)
}

/// Copy of `m` with every `tool_calls[].function.arguments` JSON string decoded
/// to an object; anything that does not parse is left as it was.
fn decode_tool_call_args(m: &ChatMessage) -> ChatMessage {
    let mut m = m.clone();
    if let Some(calls) = m.tool_calls.as_mut() {
        for c in calls.iter_mut() {
            if let Some(f) = c.get_mut("function") {
                let parsed = f.get("arguments").and_then(|a| a.as_str())
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
                if let (Some(v), Some(obj)) = (parsed, f.as_object_mut()) {
                    obj.insert("arguments".into(), v);
                }
            }
        }
    }
    m
}

/// Top-level helper: render via a Jinja [`ChatTemplate`] when available,
/// falling back to a built-in arch template on absence or error. This never
/// fails — generation always gets *some* prompt.
pub fn render_messages(
    template: Option<&ChatTemplate>,
    arch: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> String {
    // Flatten the OpenAI tool-call/tool-result turns into text blocks the
    // model's own template can render. Many templates (Qwen2.5, Qwen3 base)
    // only special-case `user`/`system`/`assistant` and silently DROP
    // `role: "tool"` messages and `tool_calls` — the model then never sees
    // its own tool call or the result, so the agent loop repeats the same
    // call forever. Rewriting assistant tool_calls as `<tool_call>{json}
    // </tool_call>` text and results as `<tool_response>{text}</tool_response>`
    // under a `user` role matches the format Qwen-family models were trained
    // to consume, and degrades gracefully on every other template.
    let flat = flatten_tool_messages(messages);
    if let Some(t) = template {
        let first = t.render(&flat, add_generation_prompt);
        // Templates without a system role (Mistral v0.3, Gemma) raise on one.
        // Fold the system text into the first user turn and try again — the
        // model's own format with the instruction kept beats a foreign format.
        let rendered = match first {
            Err(_) if flat.iter().any(|m| m.role == "system") => {
                t.render(&fold_system_into_user(&flat), add_generation_prompt).or(first)
            }
            other => other,
        };
        match rendered {
            Ok(s) => return s,
            Err(e) => {
                // Warn ONCE per process, not once per turn.
                //
                // Whether the model's own template accepts our message shape is
                // a property of the pair, so it fails on every request or none.
                // Printing it per turn puts a line of noise between the user's
                // prompt and the reply for the whole session while adding
                // nothing after the first. The fallback produces a correct
                // prompt, so this is informational rather than an error.
                static TEMPLATE_WARNED: std::sync::Once = std::sync::Once::new();
                let family = template_family(&t.source).unwrap_or(arch);
                TEMPLATE_WARNED.call_once(|| {
                    tracing::warn!(
                        "chat template render failed ({e}); using the built-in {family} \
                         template for this session (further occurrences suppressed)");
                });
                return render_for_arch(family, &flat);
            }
        }
    }
    render_for_arch(arch, &flat)
}

/// Which built-in format a Jinja template is written for, from the turn
/// markers it emits. The GGUF arch string cannot answer this: Mistral and
/// Llama-2 checkpoints ship as `llama`, so an arch-keyed fallback rendered
/// them with Llama-3 header tokens their vocabulary does not contain.
fn template_family(source: &str) -> Option<&'static str> {
    if source.contains("<|start_header_id|>") { Some("llama3") }
    else if source.contains("[INST]") { Some("mistral") }
    else if source.contains("<start_of_turn>") { Some("gemma") }
    else if source.contains("<|im_start|>") { Some("qwen2") }
    else { None }
}

/// Merge leading system content into the first user message (and drop the
/// system turns), for templates that only accept alternating user/assistant.
fn fold_system_into_user(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let sys: Vec<&str> = messages.iter().filter(|m| m.role == "system")
        .map(|m| m.content.as_str()).collect();
    let mut out: Vec<ChatMessage> = messages.iter().filter(|m| m.role != "system").cloned().collect();
    if let Some(u) = out.iter_mut().find(|m| m.role == "user") {
        u.content = format!("{}\n\n{}", sys.join("\n\n"), u.content);
    }
    out
}

/// Convert OpenAI assistant `tool_calls` and `role: "tool"` result messages
/// into plain text the template can render, so multi-turn agent loops work
/// with templates that have no native tool support.
///
/// * assistant turns carrying `tool_calls` get their calls appended to
///   `content` as `<tool_call>{json}</tool_call>` blocks (Qwen-native shape);
/// * `role: "tool"` messages become `role: "user"` with the result wrapped
///   in `<tool_response>…</tool_response>`.
fn flatten_tool_messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut has_tools = false;
    for m in messages {
        if m.tool_calls.is_some() || m.role == "tool" {
            has_tools = true;
            break;
        }
    }
    if !has_tools {
        return messages.to_vec();
    }
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        if m.role == "tool" {
            let result = m.content.clone();
            let resp = format!("<tool_response>\n{result}\n</tool_response>");
            out.push(ChatMessage {
                role: "user".into(),
                content: resp,
                name: m.name.clone(),
                tool_calls: None,
                tool_call_id: None,
            });
            continue;
        }
        if let Some(calls) = &m.tool_calls {
            let mut blocks = String::new();
            for call in calls {
                let name = call
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .unwrap_or("");
                let arguments = call
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|a| a.as_str())
                    .unwrap_or("{}");
                let body = format!(
                    "{{\"name\": {name_json}, \"arguments\": {args}}}",
                    name_json = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into()),
                    args = arguments,
                );
                blocks.push_str(&format!("<tool_call>{body}</tool_call>"));
            }
            let content = if m.content.is_empty() {
                blocks
            } else {
                format!("{}\n{}", m.content, blocks)
            };
            out.push(ChatMessage {
                role: "assistant".into(),
                content,
                name: m.name.clone(),
                tool_calls: None,
                tool_call_id: None,
            });
            continue;
        }
        out.push(m.clone());
    }
    out
}

/// Render messages into a Llama 3.x style prompt string.
pub fn render_llama3(messages: &[ChatMessage], bos: &str, eos: &str) -> String {
    let mut out = String::new();
    out.push_str(bos);
    for msg in messages {
        out.push_str(&format!("<|start_of_text|><|{}|>\n{}{}\n", msg.role, msg.content, eos));
    }
    out.push_str("<|start_of_text|><|assistant|>\n");
    out
}

/// Generic fallback: just concatenate role: content lines.
pub fn render_generic(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(&format!("{}: {}\n", msg.role, msg.content));
    }
    out.push_str("assistant: ");
    out
}

/// ChatML template (Qwen2/Qwen3, Yi, many modern instruct models, and the safe
/// universal default). Uses the `<|im_start|>` / `<|im_end|>` special tokens.
pub fn render_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", msg.role, msg.content));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Llama 3.x instruct template.
pub fn render_llama3_instruct(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<|begin_of_text|>");
    for msg in messages {
        out.push_str(&format!(
            "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
            msg.role, msg.content
        ));
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

/// Gemma 2/3 template (no system role; merged into first user turn upstream).
pub fn render_gemma(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<bos>");
    for msg in messages {
        let role = if msg.role == "assistant" { "model" } else { "user" };
        out.push_str(&format!("<start_of_turn>{}\n{}<end_of_turn>\n", role, msg.content));
    }
    out.push_str("<start_of_turn>model\n");
    out
}

/// Mistral / Mixtral instruct template ([INST] ... [/INST]).
pub fn render_mistral(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<s>");
    let mut sys = String::new();
    for msg in messages {
        match msg.role.as_str() {
            "system" => sys = msg.content.clone(),
            "user" => {
                let body = if sys.is_empty() { msg.content.clone() } else { format!("{}\n\n{}", sys, msg.content) };
                sys.clear();
                out.push_str(&format!("[INST] {} [/INST]", body));
            }
            _ => out.push_str(&format!(" {}</s>", msg.content)),
        }
    }
    out
}

/// Select a built-in template by GGUF architecture string and render.
/// Falls back to ChatML, the safest modern default.
pub fn render_for_arch(arch: &str, messages: &[ChatMessage]) -> String {
    match arch {
        "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "yi" => render_chatml(messages),
        "llama3" => render_llama3_instruct(messages),
        // `llama` covers Llama-2 / Mistral / Llama-3 checkpoints alike; only a
        // template (see `template_family`) can tell them apart, so without one
        // keep the historical Llama-3 default.
        "llama" => render_llama3_instruct(messages),
        "gemma" | "gemma2" | "gemma3" => render_gemma(messages),
        "mistral" | "mixtral" => render_mistral(messages),
        "phi3" | "phi2" => render_chatml(messages),
        _ => render_chatml(messages),
    }
}

#[cfg(test)]
mod fallback_tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage { role: role.into(), content: content.into(), name: None,
                      tool_calls: None, tool_call_id: None }
    }

    /// A template that, like Mistral v0.3, only accepts alternating
    /// user/assistant turns must still get the system instruction — folded into
    /// the first user turn — and keep its own `[INST]` format rather than fall
    /// back to a foreign one.
    #[test]
    fn system_turn_is_folded_for_alternating_templates() {
        let t = ChatTemplate {
            source: "{{ bos_token }}{% for message in messages %}\
                     {% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}\
                     {{ raise_exception('Conversation roles must alternate') }}{% endif %}\
                     {% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}\
                     {% else %}{{ message['content'] + eos_token }}{% endif %}{% endfor %}".into(),
            bos: "<s>".into(),
            eos: "</s>".into(),
        };
        let out = render_messages(Some(&t), "llama",
            &[msg("system", "Be brief."), msg("user", "Hi?")], true);
        assert_eq!(out, "<s>[INST] Be brief.\n\nHi? [/INST]");
    }

    #[test]
    fn fallback_family_comes_from_template_markers() {
        assert_eq!(template_family("x [INST] y"), Some("mistral"));
        assert_eq!(template_family("<|start_header_id|>"), Some("llama3"));
        assert_eq!(template_family("<|im_start|>"), Some("qwen2"));
        assert_eq!(template_family("<start_of_turn>"), Some("gemma"));
        assert_eq!(template_family("plain"), None);
    }
}
