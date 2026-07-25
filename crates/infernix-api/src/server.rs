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
    engine: Arc<InfernixEngine>,
}

// ── Request / Response Models ────────────────────────────────────────────

#[derive(Deserialize)]
#[allow(dead_code)]
struct ChatCompletionRequest {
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
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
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

        if let Some(g) = &self.guided_grammar {
            return Some(GrammarSpec::Gbnf(g.clone()));
        }
        if let Some(r) = &self.guided_regex {
            return Some(GrammarSpec::Regex(r.clone()));
        }
        if let Some(j) = &self.guided_json {
            // Accept either a JSON object or a pre-serialized schema string.
            let schema = match j {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            return Some(GrammarSpec::JsonSchema(schema));
        }

        let rf = self.response_format.as_ref()?;
        match rf.get("type").and_then(|t| t.as_str()) {
            Some("json_object") => Some(GrammarSpec::JsonObject),
            Some("json_schema") => {
                // OpenAI nests the schema at response_format.json_schema.schema,
                // but several clients flatten it by a level. Accept both, and
                // degrade to unconstrained JSON rather than rejecting the
                // request outright.
                let schema = rf
                    .get("json_schema")
                    .and_then(|js| js.get("schema").or(Some(js)))
                    .or_else(|| rf.get("schema"));
                match schema {
                    Some(s) => Some(GrammarSpec::JsonSchema(s.to_string())),
                    None => Some(GrammarSpec::JsonObject),
                }
            }
            _ => None,
        }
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
fn default_n() -> usize { 1 }

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: UsageInfo,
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

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> impl IntoResponse {
    if !state.engine.is_loaded() {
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
    let arch = state.engine.loaded_model_arch().unwrap_or("qwen2").to_string();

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
    let prompt = {
        let rendered = if do_tools {
            infernix_model::chat_template::inject_tools(
                &req.messages,
                req.tools.as_deref().unwrap_or(&[]),
            )
        } else {
            req.messages.clone()
        };
        infernix_model::chat_template::render_messages(
            state.engine.loaded_chat_template(),
            &arch,
            &rendered,
            /*add_generation_prompt=*/ true,
        )
    };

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
        ..Default::default()
    };

    if req.stream {
        // SSE streaming — true token-by-token delivery
        let engine = state.engine.clone();
        let model = req.model.clone();
        let request_id = request.request_id.clone();

        let stream = async_stream::stream! {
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
            let mut had_error = false;

            // Stream tokens one by one as they're generated.
            match engine.stream_tokens(&request).await {
                Ok(mut token_stream) => {
                    'outer: while let Some(token_result) = token_stream.next().await {
                        match token_result {
                            Ok(token) => {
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
                    "stop"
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
            }

            // Final done marker — always sent, even after an error frame, so
            // every SSE consumer sees the terminator and can close cleanly
            // (mitigates WP-09 retry loops on dangling connections).
            yield Ok(Event::default().data("[DONE]"));
        };

        Sse::new(stream).keep_alive(axum::response::sse::KeepAlive::default()).into_response()
    } else {
        // Non-streaming
        let result = state.engine.generate(&request).await;
        match result {
            Ok(gen) => {
                // Split the raw output into reasoning / content / tool_calls.
                // With both toggles off this is a cheap passthrough (content =
                // the full text, no tool_calls, no reasoning_content).
                let parsed = crate::parsers::parse_complete(&gen.text(), do_reasoning, do_tools);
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
                    usage: UsageInfo {
                        prompt_tokens: gen.prompt_tokens,
                        completion_tokens: gen.completion_tokens,
                        total_tokens: gen.total_tokens,
                    },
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
    let data = if state.engine.is_loaded() {
        vec![ModelInfo {
            id: state.engine.served_model_name(),
            object: "model".into(),
            created: state.engine.loaded_model_created(),
            owned_by: "infernix".into(),
            arch: state.engine.loaded_model_arch().map(|s| s.to_string()),
            path: state.engine.loaded_model_path().map(|s| s.to_string()),
        }]
    } else {
        Vec::new()
    };

    Json(ModelsResponse {
        object: "list".into(),
        data,
    })
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".into(),
        uptime_seconds: state.engine.uptime().as_secs_f64(),
        model_loaded: state.engine.is_loaded(),
        backend: state.engine.backend_name().to_string(),
    })
}

// ── Server ───────────────────────────────────────────────────────────────

pub async fn run(engine: Arc<InfernixEngine>) -> Result<(), anyhow::Error> {
    let host = engine.config.server.host.clone();
    let port = engine.config.server.port;

    let state = AppState { engine };

    let app = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route("/health", get(health))
        .with_state(state);

    let addr = format!("{host}:{port}");
    tracing::info!("Infernix server starting on {addr}");

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
