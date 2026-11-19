//! Axum HTTP server — OpenAI-compatible API with SSE streaming.

use std::sync::Arc;

use axum::{
    extract::State,
    http::StatusCode,
    response::sse::{Event, Sse},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use tokio_stream::StreamExt;

use infernix_core::{ChatMessage, RequestContext};
use infernix_engine::InfernixEngine;

#[derive(Clone)]
struct AppState {
    hub: Arc<crate::hub::Hub>,
    started: std::time::Instant,
}

// ── Request / Response Models ────────────────────────────────────────────

#[derive(Deserialize)]
#[allow(dead_code)]
struct ChatCompletionRequest {
    /// Optional, as in llama-server: empty means the loaded model.
    #[serde(default)]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_top_k")]
    top_k: i32,
    /// Min-p filter — llama.cpp / vLLM knob. 0.0 disables.
    #[serde(default = "default_min_p")]
    min_p: f32,
    /// Typical-p — llama.cpp knob. 1.0 disables.
    #[serde(default = "default_typical_p")]
    typical_p: f32,
    #[serde(default = "default_repetition_penalty")]
    repetition_penalty: f32,
    /// OpenAI-style presence penalty.
    #[serde(default = "default_presence_penalty")]
    presence_penalty: f32,
    /// OpenAI-style frequency penalty.
    #[serde(default = "default_frequency_penalty")]
    frequency_penalty: f32,
    /// Penalty window in recent tokens.
    #[serde(default = "default_repeat_last_n")]
    repeat_last_n: i32,
    /// RNG seed. -1 = non-deterministic.
    #[serde(default = "default_seed")]
    seed: i64,
    /// llama.cpp `--ignore-eos`.
    #[serde(default = "default_ignore_eos")]
    ignore_eos: bool,
    // NEW-066 fix: OpenAI clients legitimately send `"stop": "\\n"` as a bare
    // string. Accept string OR array (string is wrapped into a 1-element list).
    #[serde(default, deserialize_with = "deserialize_stop")]
    stop: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    /// Extra chat-template variables (vLLM / llama-server
    /// `chat_template_kwargs`), e.g. `{"enable_thinking": false}`.
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    /// OpenAI `reasoning_effort`, passed to templates that read it.
    #[serde(default)]
    reasoning_effort: Option<String>,
    /// `"none"` disables tool calling for this request even if `tools` is set
    /// (OpenAI spec). `"auto"`/`"required"`/a specific function are treated as
    /// "tools enabled". May be a string or an object; we only special-case
    /// the `"none"` string.
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default = "default_n")]
    n: usize,
    /// OpenAI structured output:
    ///   `{"type": "json_object"}`
    ///   `{"type": "json_schema", "json_schema": {"schema": {...}}}`
    ///   `{"type": "text"}`  (no constraint)
    #[serde(default)]
    response_format: Option<serde_json::Value>,
    /// vLLM / SGLang extension — JSON schema, as an object or a string.
    #[serde(default)]
    guided_json: Option<serde_json::Value>,
    /// vLLM / SGLang extension — regex the completion must match.
    #[serde(default)]
    guided_regex: Option<String>,
    /// vLLM / SGLang extension — GBNF source (llama.cpp compatible).
    #[serde(default)]
    guided_grammar: Option<String>,
    /// llama-server's own fields: GBNF source and a JSON schema.
    #[serde(default)]
    grammar: Option<String>,
    #[serde(default)]
    json_schema: Option<serde_json::Value>,
}

impl ChatCompletionRequest {
    /// Tools are active when the request carries a non-empty `tools` array and
    /// `tool_choice` is not the string `"none"`.
    fn tools_enabled(&self) -> bool {
        let has_tools = self.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
        let disabled = matches!(self.tool_choice.as_ref().and_then(|v| v.as_str()), Some("none"));
        has_tools && !disabled
    }

    /// Resolve the constrained-decoding request, if any.
    ///
    /// Precedence follows vLLM: the explicit `guided_*` extensions beat
    /// `response_format`, since a caller sending both is using the more
    /// specific API deliberately. Inside `response_format`, `type: "text"`
    /// and any unknown type mean "no constraint", so clients that always send
    /// the field stay on the zero-overhead path.
    fn grammar_spec(&self) -> Option<infernix_core::GrammarSpec> {
        use infernix_core::GrammarSpec;

        if let Some(g) = self.guided_grammar.as_ref().or(self.grammar.as_ref()).filter(|g| !g.is_empty()) {
            return Some(GrammarSpec::Gbnf(g.clone()));
        }
        if let Some(r) = &self.guided_regex {
            return Some(GrammarSpec::Regex(r.clone()));
        }
        if let Some(j) = self.guided_json.as_ref().or(self.json_schema.as_ref()) {
            // Accept either a JSON object or a pre-serialized schema string.
            let schema = match j {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            return Some(GrammarSpec::JsonSchema(schema));
        }

        if let Some(rf) = self.response_format.as_ref() {
            match rf.get("type").and_then(|t| t.as_str()) {
                Some("json_object") => return Some(GrammarSpec::JsonObject),
                Some("json_schema") => {
                    // OpenAI nests the schema at response_format.json_schema.schema,
                    // but several clients flatten it by a level. Accept both, and
                    // degrade to unconstrained JSON rather than rejecting the
                    // request outright.
                    let schema = rf
                        .get("json_schema")
                        .and_then(|js| js.get("schema").or(Some(js)))
                        .or_else(|| rf.get("schema"));
                    return match schema {
                        Some(s) => Some(GrammarSpec::JsonSchema(s.to_string())),
                        None => Some(GrammarSpec::JsonObject),
                    };
                }
                _ => {}
            }
        }

        // CLI/server-time defaults (exported by `inx serve` via export_runtime_env /
        // export_sampling_env) when the request itself carries no grammar.
        // Same precedence as the explicit fields above.
        if let Ok(g) = std::env::var("INFERNIX_GRAMMAR") {
            if !g.is_empty() { return Some(GrammarSpec::Gbnf(g)); }
        }
        if let Ok(gf) = std::env::var("INFERNIX_GRAMMAR_FILE") {
            if !gf.is_empty() {
                if let Ok(s) = std::fs::read_to_string(&gf) {
                    return Some(GrammarSpec::Gbnf(s));
                }
            }
        }
        if let Ok(gj) = std::env::var("INFERNIX_GUIDED_JSON") {
            if !gj.is_empty() { return Some(GrammarSpec::JsonSchema(gj)); }
        }
        if let Ok(js) = std::env::var("INFERNIX_JSON_SCHEMA") {
            if !js.is_empty() { return Some(GrammarSpec::JsonSchema(js)); }
        }
        if let Ok(gr) = std::env::var("INFERNIX_GUIDED_REGEX") {
            if !gr.is_empty() { return Some(GrammarSpec::Regex(gr)); }
        }
        None
    }
}

/// Whether the `<think>` reasoning splitter should run, from the serve-time
/// flags `--reasoning on|off|auto` and `--reasoning-format deepseek|none`
/// (exported as `INFERNIX_REASONING` / `INFERNIX_REASONING_FORMAT`). The
/// chain-of-thought is only surfaced in a separate `reasoning_content` field
/// when the format is `deepseek`; `none` leaves it inline (so we skip the
/// splitter entirely). `off` disables it; `auto`/`on` enable it (harmless when
/// the model emits no `<think>`).
fn reasoning_enabled() -> bool {
    let mode = std::env::var("INFERNIX_REASONING").unwrap_or_else(|_| "auto".into());
    let format = std::env::var("INFERNIX_REASONING_FORMAT").unwrap_or_else(|_| "deepseek".into());
    mode != "off" && format != "none"
}

/// Read `key` from env, parsed as `T`, else `fallback`. Lets `serve --temp …`
/// (which exports `INFERNIX_*`) set the server-side default for omitted fields.
fn env_or<T: std::str::FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}
fn default_max_tokens() -> usize { env_or("INFERNIX_MAX_TOKENS", 2048) }
fn default_temperature() -> f32 { env_or("INFERNIX_TEMPERATURE", 0.7) }
fn default_top_p() -> f32 { env_or("INFERNIX_TOP_P", 1.0) }
fn default_top_k() -> i32 { env_or("INFERNIX_TOP_K", 0) }
fn default_min_p() -> f32 { env_or("INFERNIX_MIN_P", 0.0) }
fn default_typical_p() -> f32 { env_or("INFERNIX_TYPICAL_P", 1.0) }
fn default_repetition_penalty() -> f32 { env_or("INFERNIX_REPEAT_PENALTY", 1.0) }
fn default_presence_penalty() -> f32 { env_or("INFERNIX_PRESENCE_PENALTY", 0.0) }
fn default_frequency_penalty() -> f32 { env_or("INFERNIX_FREQUENCY_PENALTY", 0.0) }
fn default_repeat_last_n() -> i32 { env_or("INFERNIX_REPEAT_LAST_N", 64) }
/// Seed: -1 means "unset" both at the env layer and in the request. When -1
/// the sampler picks a fresh random seed. Any non-negative value is used as
/// the deterministic seed.
fn default_seed() -> i64 { env_or("INFERNIX_SEED", -1) }
fn default_ignore_eos() -> bool {
    std::env::var("INFERNIX_IGNORE_EOS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}
/// NEW-066: accept `"stop": "text"` (string), `"stop": ["a","b"]` (array), or
/// null. OpenAI's schema allows all three.
fn deserialize_stop<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where D: serde::Deserializer<'de> {
    let v: Option<serde_json::Value> = Option::deserialize(deserializer)?;
    Ok(match v {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(vec![s]),
        Some(serde_json::Value::Array(arr)) => Some(
            arr.into_iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect(),
        ),
        Some(other) => {
            return Err(serde::de::Error::custom(format!(
                "invalid `stop`: expected string or array of strings, got {}",
                other
            )));
        }
    })
}

fn default_n() -> usize { 1 }

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: UsageInfo,
    /// llama.cpp server `timings` (prompt / generation counts and speeds).
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<Timings>,
}

/// llama.cpp-compatible per-request timings.
#[derive(Serialize)]
struct Timings {
    cache_n: usize,
    prompt_n: usize,
    prompt_ms: f64,
    prompt_per_token_ms: f64,
    prompt_per_second: f64,
    predicted_n: usize,
    predicted_ms: f64,
    predicted_per_token_ms: f64,
    predicted_per_second: f64,
}

impl Timings {
    /// From the engine's result: prefill = time to first token, the rest is
    /// generation. None when the backend did not record a prefill time.
    fn from_gen(gen: &infernix_core::GenerationResult, cached: usize) -> Option<Self> {
        if gen.time_to_first_token_ms <= 0.0 { return None; }
        let prompt_n = gen.prompt_tokens.saturating_sub(cached);
        let prompt_ms = gen.time_to_first_token_ms;
        let predicted_n = gen.completion_tokens;
        let predicted_ms = (gen.total_time_ms - prompt_ms).max(0.0);
        let per = |ms: f64, n: usize| if n > 0 { ms / n as f64 } else { 0.0 };
        let rate = |ms: f64, n: usize| if ms > 0.0 { n as f64 * 1000.0 / ms } else { 0.0 };
        Some(Timings {
            cache_n: cached, prompt_n, prompt_ms,
            prompt_per_token_ms: per(prompt_ms, prompt_n), prompt_per_second: rate(prompt_ms, prompt_n),
            predicted_n, predicted_ms,
            predicted_per_token_ms: per(predicted_ms, predicted_n), predicted_per_second: rate(predicted_ms, predicted_n),
        })
    }
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: ChatMessageResponse,
    finish_reason: Option<String>,
}

#[derive(Serialize)]
struct ChatMessageResponse {
    role: String,
    /// Per OpenAI, `content` is `null` (present, not omitted) when the turn
    /// carries only `tool_calls`.
    content: Option<String>,
    /// Chain-of-thought when a `<think>` block was parsed (`--reasoning-format
    /// deepseek`). Non-standard but matches vLLM / llama.cpp / DeepSeek.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<crate::parsers::ToolCall>>,
}

#[derive(Serialize)]
struct UsageInfo {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    /// OpenAI `prompt_tokens_details.cached_tokens`: prompt tokens served from
    /// the prefix cache. Agent harnesses show their cache-hit rate from it.
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Serialize)]
struct PromptTokensDetails {
    cached_tokens: usize,
}

/// Usage of the generation that just finished (prompt counts recorded by the engine).
fn last_usage(completion_tokens: usize) -> UsageInfo {
    use std::sync::atomic::Ordering::Relaxed;
    let prompt_tokens = infernix_engine::LAST_PROMPT_TOKENS.load(Relaxed);
    UsageInfo {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: infernix_engine::LAST_PROMPT_CACHED.load(Relaxed).min(prompt_tokens),
        },
    }
}

#[derive(Serialize)]
struct ChatStreamChunk {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<StreamChoice>,
}

#[derive(Serialize)]
struct StreamChoice {
    index: usize,
    delta: StreamDelta,
    finish_reason: Option<String>,
}

#[derive(Serialize)]
struct StreamDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<StreamToolCall>>,
}

impl StreamDelta {
    fn empty() -> Self {
        StreamDelta { role: None, content: None, reasoning_content: None, tool_calls: None }
    }
    fn content(s: String) -> Self {
        StreamDelta { content: Some(s), ..Self::empty() }
    }
    fn reasoning(s: String) -> Self {
        StreamDelta { reasoning_content: Some(s), ..Self::empty() }
    }
}

/// OpenAI streaming tool-call delta entry — carries an `index` so clients can
/// assemble calls that arrive across multiple chunks (we send each complete).
#[derive(Serialize)]
struct StreamToolCall {
    index: usize,
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: crate::parsers::FunctionCall,
}

#[derive(Serialize)]
struct ModelInfo {
    id: String,
    object: String,
    created: i64,
    owned_by: String,
    /// Non-standard extension: GGUF arch ("qwen2", "olmoe", "falcon-h1", ...).
    /// llama.cpp's server reports this on /v1/models too; harmless for OpenAI
    /// clients that ignore unknown fields.
    #[serde(skip_serializing_if = "Option::is_none")]
    arch: Option<String>,
    /// Non-standard extension: absolute path of the loaded GGUF. Useful for
    /// tools that want to inspect/swap the file.
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
}

#[derive(Serialize)]
struct ModelsResponse {
    object: String,
    data: Vec<ModelInfo>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: String,
    uptime_seconds: f64,
    model_loaded: bool,
    backend: String,
    /// Speculative decoding (MTP/n-gram/DFlash) acceptance counters.
    /// Absent when the loaded model has no drafter.
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_decode: Option<SpecDecodeStats>,
}

#[derive(serde::Serialize)]
struct SpecDecodeStats {
    accepted_tokens: u64,
    drafted_tokens: u64,
    steps: u64,
    /// Fraction of drafted tokens the target accepted (0.0–1.0).
    acceptance_rate: f64,
    /// Mean accepted tokens per verify step (the actual speedup lever).
    mean_accepted_per_step: f64,
}

// ── Handlers ─────────────────────────────────────────────────────────────

/// Serialize one SSE `chat.completion.chunk`. Free function (not a closure) so
/// no borrow of `request_id`/`model` is held across an `.await` in the stream.
fn stream_chunk_json(
    request_id: &str,
    model: &str,
    delta: StreamDelta,
    finish_reason: Option<String>,
) -> String {
    serde_json::to_string(&ChatStreamChunk {
        id: format!("chatcmpl-{request_id}"),
        object: "chat.completion.chunk".into(),
        created: chrono::Utc::now().timestamp(),
        model: model.to_string(),
        choices: vec![StreamChoice { index: 0, delta, finish_reason }],
    })
    .unwrap_or_default()
}

/// Drop every JSON `null` from an object before typed deserialization.
///
/// `#[serde(default = "...")]` fills a MISSING field but not one that is
/// present and null, so `{"max_tokens": null}` failed with
/// `invalid type: null, expected usize` and a hard 422. That is not an exotic
/// request — the OpenAI schema marks most sampling knobs nullable, and the
/// official SDKs plus most agent frameworks serialize an unset optional as an
/// explicit `null`. A client that simply did not set `max_tokens` could
/// therefore never call this server.
///
/// Stripping nulls at the edge makes "null" and "absent" mean the same thing
/// for every field at once, including ones added later — far safer than
/// annotating thirteen scalars and remembering to annotate the fourteenth.
/// Nulls inside `messages` are left alone: content shape is the caller's
/// business and a null there is a real error worth reporting.
fn strip_top_level_nulls(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(obj) = v.as_object_mut() {
        obj.retain(|k, val| !(val.is_null() && k != "content"));
    }
    v
}

/// Legacy `/v1/completions` (text completion).
///
/// Still used by autocomplete/FIM features in several coding assistants, and by
/// older SDK versions. It previously 404'd, which those clients report as "the
/// endpoint is down" rather than "unsupported".
///
/// The prompt is forwarded as a single user message and the chat template is
/// suppressed, so the model sees the raw text — a completion request means
/// "continue this string", not "answer this question". Response is remapped to
/// the `text` shape the legacy schema requires.
async fn completions(
    State(state): State<AppState>,
    Json(raw): Json<serde_json::Value>,
) -> impl IntoResponse {
    let mut v = strip_top_level_nulls(raw);
    // `prompt` may be a string or an array of strings (legacy batch form). Only
    // the first element is honoured; n>1 prompts are not supported and silently
    // dropping the rest would be worse than answering the first.
    let prompt = match v.get("prompt") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(a)) => a.first()
            .and_then(|x| x.as_str()).unwrap_or("").to_string(),
        _ => String::new(),
    };
    if let Some(obj) = v.as_object_mut() {
        obj.remove("prompt");
        obj.insert("messages".into(), serde_json::json!([
            {"role": "user", "content": prompt}
        ]));
        // Raw continuation, not a chat turn.
        obj.insert("__raw_completion".into(), serde_json::Value::Bool(true));
    }
    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    if stream {
        // Streaming legacy completions would need its own chunk shape
        // (`choices[].text` rather than `choices[].delta`). Rather than emit
        // chat-shaped chunks a legacy client cannot parse, say so.
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": {
                "message": "streaming is not supported on /v1/completions; \
                            use /v1/chat/completions with stream=true",
                "type": "invalid_request_error", "code": null, "param": "stream",
            }})),
        ).into_response();
    }
    let resp = chat_completions(State(state), Json(v)).await.into_response();
    let (parts, body) = resp.into_parts();
    let bytes = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(b) => b,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string(),
                "type": "server_error", "code": null, "param": null}}))).into_response(),
    };
    let Ok(mut j) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return (parts.status, bytes).into_response();
    };
    // chat shape -> legacy shape: choices[].message.content becomes
    // choices[].text, and the object tag changes.
    if let Some(choices) = j.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for c in choices.iter_mut() {
            let text = c.get("message").and_then(|m| m.get("content"))
                .and_then(|t| t.as_str()).unwrap_or("").to_string();
            if let Some(o) = c.as_object_mut() {
                o.remove("message");
                o.insert("text".into(), serde_json::Value::String(text));
            }
        }
    }
    if let Some(o) = j.as_object_mut() {
        o.insert("object".into(), serde_json::Value::String("text_completion".into()));
        // Legacy completions ids are `cmpl-`, not `chatcmpl-`. Some SDKs assert
        // on the prefix to tell the two response shapes apart, so returning the
        // chat prefix here fails them even though the body is otherwise right.
        if let Some(id) = o.get("id").and_then(|v| v.as_str()) {
            let fixed = id.strip_prefix("chat").unwrap_or(id).to_string();
            o.insert("id".into(), serde_json::Value::String(fixed));
        }
    }
    (parts.status, Json(j)).into_response()
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(raw): Json<serde_json::Value>,
) -> impl IntoResponse {
    let mut raw = strip_top_level_nulls(raw);
    // `max_completion_tokens` is the current OpenAI name (opencode / the AI SDK
    // send it); `max_tokens` the legacy one. Either sets the budget.
    let include_usage = raw.get("stream_options").and_then(|o| o.get("include_usage"))
        .and_then(|b| b.as_bool()).unwrap_or(false);
    if let Some(o) = raw.as_object_mut() {
        if let Some(v) = o.remove("max_completion_tokens") {
            o.entry("max_tokens").or_insert(v);
        }
    }
    // Images (`image_url` parts, base64 data URIs): taken out of the request
    // in order, each replaced by the Qwen-VL image slot the chat template
    // renders and the engine expands (needs --mmproj).
    let images = match take_images(&mut raw) {
        Ok(v) => v,
        Err(m) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": {
            "message": m, "type": "invalid_request_error", "code": null, "param": "messages"}}))).into_response(),
    };
    let mut req: ChatCompletionRequest = match serde_json::from_value(raw) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": {
                    "message": format!("invalid request body: {e}"),
                    "type": "invalid_request_error",
                    "code": null,
                    "param": null,
                }})),
            ).into_response();
        }
    };
    // The model this request names (`--multiple-model`: loaded on demand;
    // single-model serve answers every name with its one model).
    let Some(model_idx) = state.hub.resolve(&req.model) else {
        let names: Vec<&str> = state.hub.models.iter().map(|m| m.id.as_str()).collect();
        return (StatusCode::NOT_FOUND, Json(serde_json::json!({"error": {
            "message": format!("model '{}' not found; available: {}", req.model, names.join(", ")),
            "type": "invalid_request_error", "code": "model_not_found", "param": "model"}}))).into_response();
    };
    let t_req = std::time::Instant::now();
    let lease = match state.hub.acquire(model_idx).await {
        Ok(l) => l,
        Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error": {
            "message": e.to_string(), "type": "service_unavailable", "code": "model_load_failed", "param": "model"}}))).into_response(),
    };
    let engine = lease.engine.clone();
    if req.model.is_empty() || state.hub.models.len() > 1 {
        req.model = if state.hub.models.len() > 1 { lease.model_id.clone() } else { engine.served_model_name() };
    }
    let wait_ms = t_req.elapsed().as_millis();
    // OpenAI requires at least one message. Accepting an empty array and
    // generating from nothing produced a 200 with an invented reply, which is
    // worse than an error: the caller believes their (dropped) messages were
    // used.
    if req.messages.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": {
                "message": "'messages' must contain at least one message",
                "type": "invalid_request_error",
                "code": null,
                "param": "messages",
            }})),
        ).into_response();
    }
    if !engine.is_loaded() {
        // OpenAI-spec error: { "error": { "message", "type", "code", "param" } }.
        // Plain `{ "error": "..." }` (string body) trips strict OpenAI clients,
        // which surfaces upstream as JSONDecodeError (WP-08).
        return (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({
            "error": {
                "message": "no model loaded",
                "type": "service_unavailable",
                "code": "no_model_loaded",
                "param": serde_json::Value::Null,
            }
        }))).into_response();
    }

    // Apply the chat template, mirroring llama.cpp's
    // `common_chat_apply_template` resolution order:
    //   1. The model's own Jinja template embedded in the GGUF
    //      (`tokenizer.chat_template`) — every HF-uploaded GGUF ships one.
    //      This is the authoritative source: it knows the exact special
    //      tokens, the per-arch quirks (Qwen2 uses ChatML, Qwen2.5 changes
    //      the system prompt placement, Mistral has 4 different versions,
    //      Llama3 wants `<|begin_of_text|>`, etc.) — none of which a
    //      per-arch hardcoded fallback can keep up with as upstream evolves.
    //   2. Per-arch hardcoded template fallback (ChatML / Llama3 / Gemma /
    //      Mistral / Phi3) — only fires if the GGUF shipped without a
    //      template OR if our Jinja engine returns an error rendering it.
    //
    // `render_messages` implements both steps and never panics — it always
    // returns a non-empty prompt so the backend never sees zero prefill.
    let arch = engine.loaded_model_arch().unwrap_or("qwen2").to_string();

    // Output-parsing toggles, resolved once per request:
    //   do_tools     — the request carries a usable `tools` array (and
    //                  `tool_choice` != "none"); enables both the Hermes/Qwen
    //                  `<tools>` system-prompt injection and `<tool_call>`
    //                  parsing of the model's output.
    //   do_reasoning — `<think>` chain-of-thought should be split into a
    //                  separate `reasoning_content` field (serve-time flags).
    let do_tools = req.tools_enabled();
    let do_reasoning = reasoning_enabled();
    // Resolve constrained decoding before `req.messages` is moved below.
    // `None` is the common case and keeps generation on the unconstrained
    // fast path.
    let grammar = req.grammar_spec();

    // When tools are active, inject the function signatures into the message
    // list (merged into the leading system turn, or prepended) BEFORE applying
    // the chat template — the model only knows how to emit `<tool_call>` blocks
    // if it was shown the `<tools>` contract. `inject_tools` clones, leaving
    // `req.messages` intact for the RequestContext below.
    let mut tkw = req.chat_template_kwargs.clone().filter(|v| v.is_object());
    if let Some(e) = req.reasoning_effort.as_ref() {
        let m = tkw.get_or_insert_with(|| serde_json::json!({}));
        if m.get("reasoning_effort").is_none() { m["reasoning_effort"] = serde_json::Value::String(e.clone()); }
    }
    let (prompt, prompt_stable_len) = infernix_model::chat_template::with_template_kwargs(tkw.as_ref(), || {
        // The model's own template renders the tools, its tool calls and the
        // tool results when it supports them (`render_chat`); otherwise the
        // generic contract is injected. Same call for both renders below.
        let tools: &[serde_json::Value] = if do_tools { req.tools.as_deref().unwrap_or(&[]) } else { &[] };
        let full = infernix_model::chat_template::render_chat(
            engine.loaded_chat_template(), &arch, &req.messages, tools, true);
        // The same messages without the generation tail: where the next turn
        // of the conversation is guaranteed to agree with this one.
        let stable = infernix_model::chat_template::render_chat(
            engine.loaded_chat_template(), &arch, &req.messages, tools, false);
        let stable_len = (stable.len() < full.len() && full.starts_with(&stable)).then_some(stable.len());
        if infernix_core::env_on("INFERNIX_DEBUG_TOKENS") && stable_len.is_none() {
            let common = full.bytes().zip(stable.bytes()).take_while(|(a, b)| a == b).count();
            eprintln!("  [PREFIX] stable render is not a prefix: full {} stable {} common {}; full tail {:?} stable tail {:?}",
                full.len(), stable.len(), common,
                &full[full.floor_char_boundary(common.saturating_sub(40))..full.floor_char_boundary((common + 60).min(full.len()))],
                &stable[stable.floor_char_boundary(common.saturating_sub(40))..stable.floor_char_boundary((common + 60).min(stable.len()))]);
        }
        // Debug: append every rendered prompt to a file to inspect the template.
        if let Some(path) = std::env::var_os("INFERNIX_DEBUG_PROMPT") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(f, "===== PROMPT ({} bytes, stable {:?}) =====\n{full}", full.len(), stable_len);
            }
        }
        (full, stable_len)
    });

    let request = RequestContext {
        model_id: req.model.clone(),
        messages: req.messages,
        prompt,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        typical_p: req.typical_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repeat_last_n: req.repeat_last_n,
        // -1 in the wire format means "no explicit seed" (matches llama.cpp).
        seed: if req.seed < 0 { None } else { Some(req.seed as u64) },
        ignore_eos: req.ignore_eos,
        stop: req.stop,
        stream: req.stream,
        grammar,
        prompt_stable_len,
        images,
        ..Default::default()
    };

    // One line per request in the server log: what came in, how long it
    // waited for its model, and (at the end) how it went.
    eprintln!("[req] {} model={} stream={} messages={} tools={} prompt={}B waited={}ms",
              request.request_id, req.model, req.stream, request.messages.len(),
              req.tools.as_ref().map_or(0, |t| t.len()), request.prompt.len(), wait_ms);
    if req.stream {
        // SSE streaming — true token-by-token delivery
        let model = req.model.clone();
        let request_id = request.request_id.clone();
        let max_tokens = request.max_tokens;
        // A template that opens the thought in the prompt (`...assistant\n<think>\n`)
        // means the reply starts INSIDE the reasoning block, with no opener.
        let opens_in_reasoning = request.prompt.trim_end().ends_with(crate::parsers::THINK_OPEN);

        let stream = async_stream::stream! {
            // Held until the stream ends, so the model is not switched away mid-reply.
            let _lease = lease;
            let t0 = std::time::Instant::now();
            // Role delta first (OpenAI opens with a chunk that only sets
            // `role: "assistant"`).
            yield Ok::<_, Infallible>(Event::default().data(stream_chunk_json(
                &request_id, &model,
                StreamDelta { role: Some("assistant".into()), ..StreamDelta::empty() },
                None,
            )));

            // Incremental reasoning / tool-call parser. Reasoning and content
            // stream live (token-by-token, with partial-tag holdback); any
            // `<tool_call>` blocks are buffered and flushed at stream end as a
            // single `tool_calls` delta — a half-built arguments string is
            // useless to a client, and OpenAI assembles calls from the index.
            let mut sp = crate::parsers::StreamParser::new(do_reasoning, do_tools);
            if do_reasoning && opens_in_reasoning { sp.start_in_reasoning(); }
            let mut had_error = false;
            // Tokens received; reaching max_tokens means finish_reason "length".
            let mut n_tokens = 0usize;

            // Stream tokens one by one as they're generated.
            match engine.stream_tokens(&request).await {
                Ok(mut token_stream) => {
                    'outer: while let Some(token_result) = token_stream.next().await {
                        match token_result {
                            Ok(token) => {
                                n_tokens += 1;
                                for piece in sp.push(&token.text) {
                                    let delta = match piece {
                                        crate::parsers::StreamPiece::Reasoning(s) => StreamDelta::reasoning(s),
                                        crate::parsers::StreamPiece::Content(s) => StreamDelta::content(s),
                                    };
                                    yield Ok(Event::default().data(stream_chunk_json(
                                        &request_id, &model, delta, None,
                                    )));
                                }
                                if token.finished {
                                    break 'outer;
                                }
                            }
                            Err(e) => {
                                // WP-08 fix: emit a VALID JSON error chunk so
                                // SSE consumers don't choke. Raw "error: …"
                                // string used to surface as JSONDecodeError.
                                let err_payload = serde_json::json!({
                                    "error": {
                                        "message": e.to_string(),
                                        "type": "stream_error",
                                        "code": "stream_token_failed",
                                        "param": serde_json::Value::Null,
                                    }
                                });
                                yield Ok(Event::default().data(err_payload.to_string()));
                                had_error = true;
                                break 'outer;
                            }
                        }
                    }
                }
                Err(e) => {
                    let err_payload = serde_json::json!({
                        "error": {
                            "message": e.to_string(),
                            "type": "stream_error",
                            "code": "stream_start_failed",
                            "param": serde_json::Value::Null,
                        }
                    });
                    yield Ok(Event::default().data(err_payload.to_string()));
                    had_error = true;
                }
            }

            // Flush whatever the parser held back, then close with the correct
            // finish_reason. Skipped on error (the error frame already went out;
            // the terminal [DONE] still follows).
            if !had_error {
                let (rest, tool_calls) = sp.finish();
                for piece in rest {
                    let delta = match piece {
                        crate::parsers::StreamPiece::Reasoning(s) => StreamDelta::reasoning(s),
                        crate::parsers::StreamPiece::Content(s) => StreamDelta::content(s),
                    };
                    yield Ok(Event::default().data(stream_chunk_json(
                        &request_id, &model, delta, None,
                    )));
                }

                let finish_reason = if tool_calls.is_empty() {
                    if n_tokens >= max_tokens { "length" } else { "stop" }
                } else {
                    // Emit the assembled tool calls as one delta before the
                    // terminal finish chunk.
                    let stream_calls: Vec<StreamToolCall> = tool_calls.into_iter().enumerate()
                        .map(|(i, tc)| StreamToolCall {
                            index: i,
                            id: tc.id,
                            kind: tc.kind,
                            function: tc.function,
                        })
                        .collect();
                    yield Ok(Event::default().data(stream_chunk_json(
                        &request_id, &model,
                        StreamDelta { tool_calls: Some(stream_calls), ..StreamDelta::empty() },
                        None,
                    )));
                    "tool_calls"
                };

                // Terminal chunk: empty delta + finish_reason (OpenAI style).
                yield Ok(Event::default().data(stream_chunk_json(
                    &request_id, &model,
                    StreamDelta::empty(),
                    Some(finish_reason.into()),
                )));
                // `stream_options.include_usage`: one more chunk, no choices, with usage.
                if include_usage {
                    yield Ok(Event::default().data(serde_json::json!({
                        "id": format!("chatcmpl-{request_id}"),
                        "object": "chat.completion.chunk",
                        "created": chrono::Utc::now().timestamp(),
                        "model": model,
                        "choices": [],
                        "usage": last_usage(n_tokens),
                    }).to_string()));
                }
            }

            eprintln!("[req] {request_id} done: {n_tokens} tokens in {:.1}s{}", t0.elapsed().as_secs_f64(),
                      if had_error { " (error)" } else { "" });
            // Final done marker — always sent, even after an error frame, so
            // every SSE consumer sees the terminator and can close cleanly
            // (mitigates WP-09 retry loops on dangling connections).
            yield Ok(Event::default().data("[DONE]"));
        };

        Sse::new(stream).keep_alive(axum::response::sse::KeepAlive::default()).into_response()
    } else {
        // Non-streaming
        let opens_in_reasoning = request.prompt.trim_end().ends_with(crate::parsers::THINK_OPEN);
        let t0 = std::time::Instant::now();
        let result = engine.generate(&request).await;
        drop(lease);
        match &result {
            Ok(g) => eprintln!("[req] {} done: prompt {} + {} tokens in {:.1}s (first token {:.0} ms)", request.request_id,
                               g.prompt_tokens, g.completion_tokens, t0.elapsed().as_secs_f64(), g.time_to_first_token_ms),
            Err(e) => eprintln!("[req] {} failed: {e}", request.request_id),
        }
        match result {
            Ok(gen) => {
                // Split the raw output into reasoning / content / tool_calls.
                // With both toggles off this is a cheap passthrough (content =
                // the full text, no tool_calls, no reasoning_content).
                if infernix_core::env_on("INFERNIX_DEBUG_TOKENS") {
                    eprintln!("[dbg] gen: {} tokens, text={:?} reasoning={} tools={} first3={:?}",
                              gen.tokens.len(), gen.text(), do_reasoning, do_tools,
                              gen.tokens.iter().take(3).map(|t| (t.token_id, t.text.as_str())).collect::<Vec<_>>());
                }
                let parsed = crate::parsers::parse_complete(&gen.text(), do_reasoning, do_tools, opens_in_reasoning);
                if infernix_core::env_on("INFERNIX_DEBUG_TOKENS") {
                    eprintln!("[dbg] parsed content={:?} reasoning={:?}",
                              parsed.content, parsed.reasoning_content.as_deref().map(|r| &r[..r.len().min(60)]));
                }
                let has_tools = !parsed.tool_calls.is_empty();
                // OpenAI reports finish_reason "tool_calls" when the turn ends in
                // a function call; otherwise keep the backend's reason.
                let finish_reason = if has_tools {
                    "tool_calls".to_string()
                } else {
                    gen.finish_reason.clone()
                };
                let resp = ChatCompletionResponse {
                    id: format!("chatcmpl-{}", gen.request_id),
                    object: "chat.completion".into(),
                    created: chrono::Utc::now().timestamp(),
                    model: gen.model_id.clone(),
                    choices: vec![ChatChoice {
                        index: 0,
                        message: ChatMessageResponse {
                            role: "assistant".into(),
                            content: parsed.content,
                            reasoning_content: parsed.reasoning_content,
                            tool_calls: if has_tools { Some(parsed.tool_calls) } else { None },
                        },
                        finish_reason: Some(finish_reason),
                    }],
                    usage: {
                        let mut u = last_usage(gen.completion_tokens);
                        u.prompt_tokens = gen.prompt_tokens;
                        u.total_tokens = gen.total_tokens;
                        u.prompt_tokens_details.cached_tokens = u.prompt_tokens_details.cached_tokens.min(gen.prompt_tokens);
                        u
                    },
                    timings: Timings::from_gen(&gen, infernix_engine::LAST_PROMPT_CACHED
                        .load(std::sync::atomic::Ordering::Relaxed).min(gen.prompt_tokens)),
                };
                (StatusCode::OK, Json(resp)).into_response()
            }
            Err(e) => {
                // Map common backend errors to specific status codes so
                // clients can decide retry vs abort (WP-09 amplification).
                // `InvalidRequest` is matched on the variant, not on the
                // rendered string: it means the caller asked for something we
                // understand but cannot do (e.g. guided_regex), which is a 400,
                // not a server fault. Checked first so it cannot be shadowed by
                // a substring heuristic below.
                let invalid_request = matches!(
                    e,
                    infernix_core::error::InfernixError::InvalidRequest(_)
                );
                let msg = e.to_string();
                let (status, code, type_) = if invalid_request {
                    (StatusCode::BAD_REQUEST, "invalid_request", "invalid_request_error")
                } else if msg.contains("context length exceeded") {
                    (StatusCode::BAD_REQUEST, "context_length_exceeded", "invalid_request_error")
                } else if msg.contains("CUDA_ERROR_OUT_OF_MEMORY") || msg.contains("out of memory") {
                    (StatusCode::SERVICE_UNAVAILABLE, "out_of_memory", "service_unavailable")
                } else if msg.contains("CUDA_ERROR_") {
                    (StatusCode::INTERNAL_SERVER_ERROR, "cuda_error", "backend_error")
                } else if msg.contains("not yet supported") {
                    (StatusCode::NOT_IMPLEMENTED, "arch_unsupported", "invalid_request_error")
                } else {
                    (StatusCode::INTERNAL_SERVER_ERROR, "internal_error", "backend_error")
                };
                (status, Json(serde_json::json!({
                    "error": {
                        "message": msg,
                        "type": type_,
                        "code": code,
                        "param": serde_json::Value::Null,
                    }
                }))).into_response()
            }
        }
    }
}

async fn list_models(State(state): State<AppState>) -> Json<ModelsResponse> {
    let data = if state.hub.models.len() > 1 {
        // Every servable model; the resident one carries its arch.
        let cur = state.hub.current();
        state.hub.models.iter().map(|m| {
            let e = cur.as_ref().filter(|(id, _)| *id == m.id).map(|(_, e)| e.clone());
            ModelInfo {
                id: m.id.clone(), object: "model".into(),
                created: e.as_ref().map_or(0, |e| e.loaded_model_created()),
                owned_by: "infernix".into(),
                arch: e.as_ref().and_then(|e| e.loaded_model_arch().map(|s| s.to_string())),
                path: Some(m.path.clone()),
            }
        }).collect()
    } else {
        match state.hub.current() {
            Some((_, e)) if e.is_loaded() => vec![ModelInfo {
                id: e.served_model_name(),
                object: "model".into(),
                created: e.loaded_model_created(),
                owned_by: "infernix".into(),
                arch: e.loaded_model_arch().map(|s| s.to_string()),
                path: e.loaded_model_path().map(|s| s.to_string()),
            }],
            _ => Vec::new(),
        }
    };

    Json(ModelsResponse {
        object: "list".into(),
        data,
    })
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let cur = state.hub.current().map(|(_, e)| e);
    let spec_decode = cur.as_ref().and_then(|e| e.spec_decode_stats()).map(|(acc, draft, steps)| {
        let rate = if draft > 0 { acc as f64 / draft as f64 } else { 0.0 };
        let per_step = if steps > 0 { acc as f64 / steps as f64 } else { 0.0 };
        SpecDecodeStats {
            accepted_tokens: acc,
            drafted_tokens: draft,
            steps,
            acceptance_rate: (rate * 1000.0).round() / 1000.0,
            mean_accepted_per_step: (per_step * 1000.0).round() / 1000.0,
        }
    });
    Json(HealthResponse {
        status: "ok".into(),
        uptime_seconds: state.started.elapsed().as_secs_f64(),
        model_loaded: cur.as_ref().is_some_and(|e| e.is_loaded()),
        backend: cur.as_ref().map_or("none".to_string(), |e| e.backend_name().to_string()),
        spec_decode,
    })
}

// ── Server ───────────────────────────────────────────────────────────────

/// Pull every image part out of `raw.messages[*].content` (OpenAI
/// `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`,
/// also `image_url` as a bare string and `input_image`), decode it, and put
/// the Qwen-VL image slot text in its place. Only data URIs: fetching URLs
/// from the server would let a request reach the server's network.
fn take_images(raw: &mut serde_json::Value) -> Result<Vec<Vec<u8>>, String> {
    use base64::Engine as _;
    let mut out = Vec::new();
    let Some(msgs) = raw.get_mut("messages").and_then(|m| m.as_array_mut()) else { return Ok(out) };
    for m in msgs {
        let Some(parts) = m.get_mut("content").and_then(|c| c.as_array_mut()) else { continue };
        for p in parts.iter_mut() {
            let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if !matches!(ty, "image_url" | "input_image" | "image") { continue; }
            let url = p.get("image_url").and_then(|u| u.get("url").or(Some(u))).and_then(|u| u.as_str())
                .or_else(|| p.get("url").and_then(|u| u.as_str()))
                .ok_or("image part without a url")?;
            let data = url.strip_prefix("data:").and_then(|d| d.split_once(','))
                .filter(|(meta, _)| meta.ends_with(";base64"))
                .map(|(_, b)| b)
                .ok_or("images must be base64 data URIs (data:image/...;base64,...); remote URLs are not fetched")?;
            let bytes = base64::engine::general_purpose::STANDARD.decode(data.trim())
                .map_err(|e| format!("image data URI: {e}"))?;
            out.push(bytes);
            *p = serde_json::json!({"type": "text", "text": "<|vision_start|><|image_pad|><|vision_end|>"});
        }
    }
    Ok(out)
}

pub async fn run(hub: Arc<crate::hub::Hub>, host: String, port: u16) -> Result<(), anyhow::Error> {
    let state = AppState { hub, started: std::time::Instant::now() };

    // Route aliases matter more than they look. A client configured with a base
    // URL of `http://host:port` (rather than `.../v1`) hits `/chat/completions`
    // and got a bare 404 with nothing to explain it; several agent frameworks
    // and the Ollama-compatible configs default to exactly that. Registering
    // both spellings costs nothing and removes a whole class of "it just
    // doesn't connect".
    let app = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/completions", post(completions))
        .route("/v1/models", get(list_models))
        .route("/models", get(list_models))
        .route("/health", get(health))
        .route("/v1/health", get(health))
        // `--api-key`: every route but /health needs `Authorization: Bearer
        // <key>` (or `x-api-key: <key>`), as llama-server does. Innermost, so
        // the CORS layer still answers OPTIONS preflights, which carry no key.
        .layer(axum::middleware::from_fn(|req: axum::extract::Request, next: axum::middleware::Next| async move {
            static KEY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
            let key = KEY.get_or_init(|| std::env::var("INFERNIX_API_KEY").ok().filter(|k| !k.is_empty()));
            let Some(key) = key else { return next.run(req).await };
            if matches!(req.uri().path(), "/health" | "/v1/health") { return next.run(req).await; }
            let h = req.headers();
            let given = h.get(axum::http::header::AUTHORIZATION).and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer ")).map(str::trim)
                .or_else(|| h.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim));
            // Length plus XOR fold: the time taken does not depend on where the
            // first wrong byte is.
            let ok = given.is_some_and(|g| g.len() == key.len()
                && g.bytes().zip(key.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0);
            if ok { return next.run(req).await; }
            (StatusCode::UNAUTHORIZED, Json(serde_json::json!({
                "error": {"code": 401, "message": "Invalid API Key", "type": "authentication_error"}
            }))).into_response()
        }))
        // Browser-hosted clients (VS Code webviews, local web UIs) send an
        // OPTIONS preflight before any cross-origin POST. Without a handler
        // axum answers 405 and the real request is never sent, so the failure
        // surfaces on the client as an opaque network error.
        .layer(
            tower_http::cors::CorsLayer::new()
                .allow_origin(tower_http::cors::Any)
                .allow_methods(tower_http::cors::Any)
                .allow_headers(tower_http::cors::Any),
        )
        // JSON is UTF-8 by RFC 8259 and axum omits the parameter, which is
        // legal. Some clients nonetheless decode by the header alone and fall
        // back to latin-1 without it, mangling every non-ASCII byte. Stating it
        // costs one header and removes a whole class of encoding complaint.
        .layer(axum::middleware::from_fn(|req: axum::extract::Request, next: axum::middleware::Next| async move {
            let mut resp = next.run(req).await;
            let h = resp.headers_mut();
            if let Some(ct) = h.get(axum::http::header::CONTENT_TYPE) {
                if ct.as_bytes() == b"application/json" {
                    h.insert(axum::http::header::CONTENT_TYPE,
                        axum::http::HeaderValue::from_static("application/json; charset=utf-8"));
                }
            }
            resp
        }))
        .with_state(state);

    let addr = format!("{host}:{port}");
    tracing::info!("Infernix server starting on {addr}");

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
