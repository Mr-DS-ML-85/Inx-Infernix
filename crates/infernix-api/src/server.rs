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
    #[serde(default = "default_repetition_penalty")]
    repetition_penalty: f32,
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default = "default_n")]
    n: usize,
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
fn default_repetition_penalty() -> f32 { env_or("INFERNIX_REPEAT_PENALTY", 1.0) }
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
    content: String,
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

    let request = RequestContext {
        model_id: req.model.clone(),
        messages: req.messages,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        repetition_penalty: req.repetition_penalty,
        stop: req.stop,
        stream: req.stream,
        ..Default::default()
    };

    if req.stream {
        // SSE streaming — true token-by-token delivery
        let engine = state.engine.clone();
        let model = req.model.clone();
        let request_id = request.request_id.clone();

        let stream = async_stream::stream! {
            // Send role delta first
            let chunk = ChatStreamChunk {
                id: format!("chatcmpl-{request_id}"),
                object: "chat.completion.chunk".into(),
                created: chrono::Utc::now().timestamp(),
                model: model.clone(),
                choices: vec![StreamChoice {
                    index: 0,
                    delta: StreamDelta { role: Some("assistant".into()), content: None },
                    finish_reason: None,
                }],
            };
            yield Ok::<_, Infallible>(Event::default().data(serde_json::to_string(&chunk).unwrap()));

            // Stream tokens one by one as they're generated
            match engine.stream_tokens(&request).await {
                Ok(mut token_stream) => {
                    while let Some(token_result) = token_stream.next().await {
                        match token_result {
                            Ok(token) => {
                                let chunk = ChatStreamChunk {
                                    id: format!("chatcmpl-{request_id}"),
                                    object: "chat.completion.chunk".into(),
                                    created: chrono::Utc::now().timestamp(),
                                    model: model.clone(),
                                    choices: vec![StreamChoice {
                                        index: 0,
                                        delta: StreamDelta { role: None, content: Some(token.text.clone()) },
                                        finish_reason: if token.finished { Some("stop".into()) } else { None },
                                    }],
                                };
                                yield Ok(Event::default().data(serde_json::to_string(&chunk).unwrap()));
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
                                break;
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
                }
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
                let resp = ChatCompletionResponse {
                    id: format!("chatcmpl-{}", gen.request_id),
                    object: "chat.completion".into(),
                    created: chrono::Utc::now().timestamp(),
                    model: gen.model_id.clone(),
                    choices: vec![ChatChoice {
                        index: 0,
                        message: ChatMessageResponse {
                            role: "assistant".into(),
                            content: gen.text(),
                        },
                        finish_reason: Some(gen.finish_reason.clone()),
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
                let msg = e.to_string();
                let (status, code, type_) = if msg.contains("context length exceeded") {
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
