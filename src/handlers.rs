use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::task::{Context, Poll};
use std::time::Instant;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes as ByteChunk;
use futures::{Stream, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::OwnedSemaphorePermit;
use tower_http::limit::RequestBodyLimitLayer;

use crate::AppState;
use crate::admission::{AdmissionError, KeyPermit};
use crate::config::RouteError;
use crate::db::{ApiKey, UsageEvent};
use crate::metrics::Metrics;
use crate::openai::{
    self, ChatReject, PreparedChat, PreparedEmbedding, TokenUsage, completion_words_from_value,
    embedding_text, estimate_tokens, prepare_chat_body, prepare_embedding_body, prompt_text,
    usage_from_json,
};
use crate::rng::random_hex;

const MAX_REQUEST_BODY: usize = 8 * 1024 * 1024;
const MAX_UPSTREAM_BODY: usize = 32 * 1024 * 1024;
const MOCK_REPLY: &str = "Hearth mock model received your request.";

struct Ticket {
    _permit: OwnedSemaphorePermit,
    _key: Option<KeyPermit>,
    metrics: Arc<Metrics>,
}

impl Ticket {
    fn new(permit: OwnedSemaphorePermit, metrics: Arc<Metrics>) -> Self {
        metrics.in_flight.fetch_add(1, Ordering::Relaxed);
        Self {
            _permit: permit,
            _key: None,
            metrics,
        }
    }

    fn attach(&mut self, permit: Option<KeyPermit>) {
        self._key = permit;
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.metrics.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Clone)]
struct Attempt {
    key_id: i64,
    key_prefix: String,
    request_id: String,
    requested_at: chrono::DateTime<chrono::Utc>,
    model: String,
    upstream: String,
    prompt_estimate: i64,
    stream: bool,
    /// When the backend omits usage, bill a completion estimate. Embeddings bill prompt tokens only.
    estimate_completion: bool,
    started: Instant,
}

struct StreamEnd {
    usage: Option<TokenUsage>,
    failed: bool,
    completion_words: i64,
}

struct MeteredStream {
    inner: Pin<Box<dyn Stream<Item = Result<ByteChunk, std::io::Error>> + Send>>,
    buf: Vec<u8>,
    usage: Option<TokenUsage>,
    completion_words: i64,
    on_end: Option<Box<dyn FnOnce(StreamEnd) + Send>>,
    _ticket: Option<Ticket>,
}

impl MeteredStream {
    fn observe(&mut self, chunk: &[u8]) {
        openai::push_sse(
            &mut self.buf,
            chunk,
            &mut self.usage,
            &mut self.completion_words,
        );
    }

    fn finish(&mut self, failed: bool) {
        let Some(on_end) = self.on_end.take() else {
            return;
        };
        if !self.buf.is_empty() {
            openai::push_sse(
                &mut self.buf,
                b"\n",
                &mut self.usage,
                &mut self.completion_words,
            );
        }
        on_end(StreamEnd {
            usage: self.usage,
            failed,
            completion_words: self.completion_words,
        });
    }
}

impl Stream for MeteredStream {
    type Item = Result<ByteChunk, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                this.observe(&chunk);
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                this.finish(true);
                Poll::Ready(Some(Err(err)))
            }
            Poll::Ready(None) => {
                this.finish(false);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for MeteredStream {
    fn drop(&mut self) {
        self.finish(false);
    }
}

#[derive(Debug, Deserialize)]
struct UsageQuery {
    since: Option<String>,
}

pub(crate) fn api_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/usage", get(usage))
        .fallback(unknown_route)
        .layer(RequestBodyLimitLayer::new(MAX_REQUEST_BODY))
        .with_state(state)
}

pub(crate) fn metrics_router(state: AppState) -> Router {
    Router::new()
        .route("/metrics", get(metrics))
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> Response {
    let mode = if state.config.is_mock() {
        "mock"
    } else {
        "proxy"
    };
    json_response(StatusCode::OK, &json!({ "status": "ok", "mode": mode }))
}

async fn unknown_route() -> Response {
    error_response(
        StatusCode::NOT_FOUND,
        "unknown endpoint",
        "invalid_request_error",
        "unknown_endpoint",
    )
}

async fn metrics(State(state): State<AppState>) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/plain; version=0.0.4")
        .body(Body::from(state.metrics.render()))
        .expect("metrics response")
}

async fn models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let key = match authenticate(&state, &headers) {
        Ok(key) => key,
        Err(response) => return response,
    };
    if !state.config.models.is_empty() || state.config.is_mock() {
        return model_catalog(&state, &key);
    }
    let url = format!("{}/models", state.config.upstream);
    let mut request = state.http.get(url);
    if let Some(api_key) = &state.config.upstream_api_key {
        request = request.bearer_auth(api_key);
    }
    let response = match request.send().await {
        Ok(response) => response,
        Err(err) => {
            tracing::warn!(%err, "upstream models request failed");
            return error_response(
                StatusCode::BAD_GATEWAY,
                "upstream request failed",
                "server_error",
                "upstream_unavailable",
            );
        }
    };
    if response.status().as_u16() == 401 || response.status().as_u16() == 403 {
        return error_response(
            StatusCode::BAD_GATEWAY,
            "upstream rejected the gateway credential",
            "server_error",
            "upstream_auth",
        );
    }
    let status = response.status();
    let content_type = content_type_of(&response, "application/json");
    match response.bytes().await {
        Ok(bytes) => match filter_upstream_models(&bytes, &key) {
            Ok(filtered) => bytes_response(status, content_type, ByteChunk::from(filtered)),
            Err(err) => {
                tracing::warn!(%err, "upstream models response could not be filtered");
                error_response(
                    StatusCode::BAD_GATEWAY,
                    "upstream request failed",
                    "server_error",
                    "upstream_unavailable",
                )
            }
        },
        Err(err) => {
            tracing::warn!(%err, "reading upstream models response failed");
            error_response(
                StatusCode::BAD_GATEWAY,
                "upstream request failed",
                "server_error",
                "upstream_unavailable",
            )
        }
    }
}

async fn usage(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<UsageQuery>,
) -> Response {
    let key = match authenticate(&state, &headers) {
        Ok(key) => key,
        Err(response) => return response,
    };
    let since = match parse_since(query.since) {
        Ok(since) => since,
        Err(response) => return response,
    };
    match usage_body(&state, &key, since.as_deref()) {
        Ok(body) => json_response(StatusCode::OK, &body),
        Err(err) => {
            tracing::error!(%err, "usage query failed");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "usage query failed",
                "server_error",
                "internal",
            )
        }
    }
}

async fn embeddings(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let request_id = random_hex(8);
    let requested_at = chrono::Utc::now();
    let started = Instant::now();
    let key = match authenticate(&state, &headers) {
        Ok(key) => key,
        Err(response) => return tag(response, &request_id),
    };
    let mut prepared = match prepare_embedding_body(&body) {
        Ok(prepared) => prepared,
        Err(reject) => return tag(reject_response(&reject), &request_id),
    };
    let route = match state.config.resolve_model(&prepared.model) {
        Ok(route) => route,
        Err(RouteError::NotFound) => return tag(model_not_found(), &request_id),
    };
    if let Err(response) = enforce_allowlist(&state, &key, &prepared.model) {
        return tag(response, &request_id);
    }
    if route.upstream_model != prepared.model
        && let Some(obj) = prepared.body.as_object_mut()
    {
        obj.insert(
            "model".to_string(),
            Value::String(route.upstream_model.clone()),
        );
    }
    if let Err(response) = enforce_budget(&state, &key) {
        return tag(response, &request_id);
    }
    let key_permit = match acquire_key_slot(&state, &key).await {
        Ok(permit) => permit,
        Err(response) => return tag(response, &request_id),
    };
    let mut ticket = match admit(&state).await {
        Ok(ticket) => ticket,
        Err(response) => {
            drop(key_permit);
            return tag(response, &request_id);
        }
    };
    ticket.attach(key_permit);
    let attempt = Attempt {
        key_id: key.id,
        key_prefix: key.prefix,
        request_id: request_id.clone(),
        requested_at,
        model: prepared.model.clone(),
        upstream: route.upstream,
        prompt_estimate: estimate_tokens(&embedding_text(&prepared.body)),
        stream: false,
        estimate_completion: false,
        started,
    };
    let response = if crate::config::Config::is_mock_upstream(&attempt.upstream) {
        mock_embedding(&state, ticket, &attempt, &prepared)
    } else {
        proxy_embedding(&state, ticket, &attempt, &prepared).await
    };
    tag(response, &request_id)
}

fn mock_embedding(
    state: &AppState,
    ticket: Ticket,
    attempt: &Attempt,
    prepared: &PreparedEmbedding,
) -> Response {
    let prompt_tokens = estimate_tokens(&embedding_text(&prepared.body));
    let body = json!({
        "object": "list",
        "data": [{
            "object": "embedding",
            "index": 0,
            "embedding": [0.0, 0.1, 0.2]
        }],
        "model": prepared.model,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens
        }
    });
    let parsed = embedding_usage(&body);
    commit_usage(
        &state.db,
        &state.metrics,
        attempt,
        StatusCode::OK.as_u16(),
        parsed,
        0,
    );
    drop(ticket);
    json_response(StatusCode::OK, &body)
}

async fn proxy_embedding(
    state: &AppState,
    ticket: Ticket,
    attempt: &Attempt,
    prepared: &PreparedEmbedding,
) -> Response {
    let url = format!("{}/embeddings", attempt.upstream);
    let payload = match serde_json::to_vec(&prepared.body) {
        Ok(payload) => payload,
        Err(err) => {
            tracing::error!(%err, "failed to encode embedding request");
            commit_usage(&state.db, &state.metrics, attempt, 500, None, 0);
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to encode request",
                "server_error",
                "internal",
            );
        }
    };
    let mut request = state
        .http
        .post(url)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, "application/json")
        .header(header::USER_AGENT, "hearth/0.1.0")
        .body(payload);
    if let Some(api_key) = &state.config.upstream_api_key {
        request = request.bearer_auth(api_key);
    }
    let response = match request.send().await {
        Ok(response) => response,
        Err(err) => {
            tracing::warn!(%err, "upstream embedding request failed");
            commit_usage(&state.db, &state.metrics, attempt, 502, None, 0);
            return error_response(
                StatusCode::BAD_GATEWAY,
                "upstream request failed",
                "server_error",
                "upstream_unavailable",
            );
        }
    };
    if response.status().as_u16() == 401 || response.status().as_u16() == 403 {
        commit_usage(&state.db, &state.metrics, attempt, 502, None, 0);
        return error_response(
            StatusCode::BAD_GATEWAY,
            "upstream rejected the gateway credential",
            "server_error",
            "upstream_auth",
        );
    }
    let status = response.status();
    let content_type = content_type_of(&response, "application/json");
    let bytes = match response.bytes().await {
        Ok(bytes) if bytes.len() > MAX_UPSTREAM_BODY => {
            commit_usage(&state.db, &state.metrics, attempt, 502, None, 0);
            return error_response(
                StatusCode::BAD_GATEWAY,
                "upstream response is too large",
                "server_error",
                "upstream_too_large",
            );
        }
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(%err, "reading upstream embedding response failed");
            commit_usage(&state.db, &state.metrics, attempt, 502, None, 0);
            return error_response(
                StatusCode::BAD_GATEWAY,
                "upstream request failed",
                "server_error",
                "upstream_unavailable",
            );
        }
    };
    let parsed = serde_json::from_slice::<Value>(&bytes).ok();
    let usage = parsed.as_ref().and_then(embedding_usage);
    commit_usage(
        &state.db,
        &state.metrics,
        attempt,
        status.as_u16(),
        usage,
        0,
    );
    drop(ticket);
    bytes_response(status, content_type, bytes)
}

fn embedding_usage(value: &Value) -> Option<TokenUsage> {
    let usage = value.get("usage")?;
    if usage.is_null() {
        return None;
    }
    let prompt_tokens = usage.get("prompt_tokens")?.as_i64()?;
    let completion_tokens = usage
        .get("completion_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    Some(TokenUsage {
        prompt_tokens,
        completion_tokens,
        reasoning_tokens: None,
    })
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let request_id = random_hex(8);
    let requested_at = chrono::Utc::now();
    let started = Instant::now();
    let key = match authenticate(&state, &headers) {
        Ok(key) => key,
        Err(response) => return tag(response, &request_id),
    };
    let mut prepared = match prepare_chat_body(&body, state.config.force_include_usage) {
        Ok(prepared) => prepared,
        Err(reject) => return tag(reject_response(&reject), &request_id),
    };
    let route = match state.config.resolve_model(&prepared.model) {
        Ok(route) => route,
        Err(RouteError::NotFound) => return tag(model_not_found(), &request_id),
    };
    if let Err(response) = enforce_allowlist(&state, &key, &prepared.model) {
        return tag(response, &request_id);
    }
    if route.upstream_model != prepared.model
        && let Some(obj) = prepared.body.as_object_mut()
    {
        obj.insert(
            "model".to_string(),
            Value::String(route.upstream_model.clone()),
        );
    }
    let remaining = match enforce_budget(&state, &key) {
        Ok(remaining) => remaining,
        Err(response) => return tag(response, &request_id),
    };
    if let Some(remaining) = remaining {
        openai::cap_output_tokens(&mut prepared.body, remaining);
    }
    let key_permit = match acquire_key_slot(&state, &key).await {
        Ok(permit) => permit,
        Err(response) => {
            if response.status() == StatusCode::TOO_MANY_REQUESTS {
                tracing::info!(key = %key.prefix, model = %prepared.model, "key concurrency timeout");
            }
            return tag(response, &request_id);
        }
    };
    let mut ticket = match admit(&state).await {
        Ok(ticket) => ticket,
        Err(response) => {
            drop(key_permit);
            if response.status() == StatusCode::TOO_MANY_REQUESTS {
                tracing::info!(key = %key.prefix, model = %prepared.model, "queue timeout");
            }
            return tag(response, &request_id);
        }
    };
    ticket.attach(key_permit);
    let mock = crate::config::Config::is_mock_upstream(&route.upstream);
    if mock && state.config.mock_latency_ms > 0 {
        tokio::time::sleep(std::time::Duration::from_millis(
            state.config.mock_latency_ms,
        ))
        .await;
    }
    let attempt = Attempt {
        key_id: key.id,
        key_prefix: key.prefix,
        request_id: request_id.clone(),
        requested_at,
        model: prepared.model.clone(),
        upstream: route.upstream,
        prompt_estimate: estimate_tokens(&prompt_text(&prepared.body)),
        stream: prepared.stream,
        estimate_completion: true,
        started,
    };
    let response = if mock {
        mock_completion(&state, ticket, &attempt, &prepared)
    } else {
        proxy_completion(&state, ticket, &attempt, &prepared).await
    };
    tag(response, &request_id)
}

fn mock_completion(
    state: &AppState,
    ticket: Ticket,
    attempt: &Attempt,
    prepared: &PreparedChat,
) -> Response {
    let id = format!("chatcmpl-{}", random_hex(12));
    let created = chrono::Utc::now().timestamp();
    let prompt_tokens = estimate_tokens(&prompt_text(&prepared.body));
    let completion_tokens = estimate_tokens(MOCK_REPLY);
    let usage = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    });

    if prepared.stream {
        let chunks = vec![
            sse(&json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": prepared.model,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": null
                }]
            })),
            sse(&json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": prepared.model,
                "choices": [{
                    "index": 0,
                    "delta": { "content": MOCK_REPLY },
                    "finish_reason": null
                }]
            })),
            sse(&json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": prepared.model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            })),
            sse(&json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": prepared.model,
                "choices": [],
                "usage": usage
            })),
            ByteChunk::from_static(b"data: [DONE]\n\n"),
        ];
        let inner = Box::pin(futures::stream::iter(chunks.into_iter().map(Ok)));
        return event_stream(state, ticket, attempt, StatusCode::OK, inner);
    }

    let body = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": prepared.model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": MOCK_REPLY },
            "finish_reason": "stop"
        }],
        "usage": usage
    });
    let bytes = ByteChunk::from(body.to_string());
    let parsed = usage_from_json(&body);
    commit_usage(
        &state.db,
        &state.metrics,
        attempt,
        StatusCode::OK.as_u16(),
        parsed,
        estimate_tokens(MOCK_REPLY),
    );
    drop(ticket);
    bytes_response(
        StatusCode::OK,
        HeaderValue::from_static("application/json"),
        bytes,
    )
}

async fn proxy_completion(
    state: &AppState,
    ticket: Ticket,
    attempt: &Attempt,
    prepared: &PreparedChat,
) -> Response {
    let url = format!("{}/chat/completions", attempt.upstream);
    let payload = match serde_json::to_vec(&prepared.body) {
        Ok(payload) => payload,
        Err(err) => {
            tracing::error!(%err, "failed to encode upstream request");
            commit_usage(&state.db, &state.metrics, attempt, 500, None, 0);
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to encode request",
                "server_error",
                "internal",
            );
        }
    };
    let accept = if prepared.stream {
        "text/event-stream, application/json"
    } else {
        "application/json"
    };
    let mut request = state
        .http
        .post(url)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, accept)
        .header(header::USER_AGENT, "hearth/0.1.0")
        .body(payload);
    if let Some(api_key) = &state.config.upstream_api_key {
        request = request.bearer_auth(api_key);
    }

    let response = match request.send().await {
        Ok(response) => response,
        Err(err) => {
            tracing::warn!(%err, "upstream request failed");
            commit_usage(&state.db, &state.metrics, attempt, 502, None, 0);
            return error_response(
                StatusCode::BAD_GATEWAY,
                "upstream request failed",
                "server_error",
                "upstream_unavailable",
            );
        }
    };
    if response.status().as_u16() == 401 || response.status().as_u16() == 403 {
        commit_usage(&state.db, &state.metrics, attempt, 502, None, 0);
        return error_response(
            StatusCode::BAD_GATEWAY,
            "upstream rejected the gateway credential",
            "server_error",
            "upstream_auth",
        );
    }

    let status = response.status();
    if prepared.stream && is_event_stream(&response) {
        let content_type = content_type_of(&response, "text/event-stream");
        let inner = Box::pin(
            response
                .bytes_stream()
                .map(|chunk| chunk.map_err(std::io::Error::other)),
        );
        return event_stream_with_type(state, ticket, attempt, status, content_type, inner);
    }

    let content_type = content_type_of(&response, "application/json");
    let bytes = match response.bytes().await {
        Ok(bytes) if bytes.len() > MAX_UPSTREAM_BODY => {
            commit_usage(&state.db, &state.metrics, attempt, 502, None, 0);
            return error_response(
                StatusCode::BAD_GATEWAY,
                "upstream response is too large",
                "server_error",
                "upstream_too_large",
            );
        }
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(%err, "reading upstream response failed");
            commit_usage(&state.db, &state.metrics, attempt, 502, None, 0);
            return error_response(
                StatusCode::BAD_GATEWAY,
                "upstream request failed",
                "server_error",
                "upstream_unavailable",
            );
        }
    };
    let parsed = serde_json::from_slice::<Value>(&bytes).ok();
    let usage = parsed.as_ref().and_then(usage_from_json);
    let completion_words = parsed
        .as_ref()
        .map(completion_words_from_value)
        .unwrap_or(0);
    commit_usage(
        &state.db,
        &state.metrics,
        attempt,
        status.as_u16(),
        usage,
        completion_words,
    );
    drop(ticket);
    bytes_response(status, content_type, bytes)
}

fn event_stream(
    state: &AppState,
    ticket: Ticket,
    attempt: &Attempt,
    status: StatusCode,
    inner: Pin<Box<dyn Stream<Item = Result<ByteChunk, std::io::Error>> + Send>>,
) -> Response {
    event_stream_with_type(
        state,
        ticket,
        attempt,
        status,
        HeaderValue::from_static("text/event-stream"),
        inner,
    )
}

fn event_stream_with_type(
    state: &AppState,
    ticket: Ticket,
    attempt: &Attempt,
    status: StatusCode,
    content_type: HeaderValue,
    inner: Pin<Box<dyn Stream<Item = Result<ByteChunk, std::io::Error>> + Send>>,
) -> Response {
    let upstream_status = status.as_u16();
    let db = Arc::clone(&state.db);
    let metrics = Arc::clone(&state.metrics);
    let attempt = attempt.clone();
    let on_end = move |end: StreamEnd| {
        let status = if end.failed && upstream_status < 400 {
            502
        } else {
            upstream_status
        };
        commit_usage(
            &db,
            &metrics,
            &attempt,
            status,
            end.usage,
            end.completion_words,
        );
    };
    let metered = MeteredStream {
        inner,
        buf: Vec::new(),
        usage: None,
        completion_words: 0,
        on_end: Some(Box::new(on_end)),
        _ticket: Some(ticket),
    };
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(metered))
        .expect("stream response")
}

fn settle_usage(
    status: u16,
    reported: Option<TokenUsage>,
    prompt_estimate: i64,
    completion_words: i64,
    estimate_completion: bool,
) -> (Option<i64>, Option<i64>, Option<i64>, bool) {
    if let Some(usage) = reported {
        return (
            Some(usage.prompt_tokens),
            Some(usage.completion_tokens),
            usage.reasoning_tokens,
            false,
        );
    }
    if status < 400 {
        let completion = if estimate_completion {
            completion_words.max(1)
        } else {
            0
        };
        return (Some(prompt_estimate.max(1)), Some(completion), None, true);
    }
    (None, None, None, false)
}

fn commit_usage(
    db: &crate::db::Database,
    metrics: &Metrics,
    attempt: &Attempt,
    status: u16,
    usage: Option<TokenUsage>,
    completion_words: i64,
) {
    let latency_ms = i64::try_from(attempt.started.elapsed().as_millis()).unwrap_or(i64::MAX);
    let (prompt_tokens, completion_tokens, reasoning_tokens, estimated) = settle_usage(
        status,
        usage,
        attempt.prompt_estimate,
        completion_words,
        attempt.estimate_completion,
    );
    if estimated {
        metrics.estimated_requests.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(prompt) = prompt_tokens.filter(|value| *value >= 0) {
        metrics
            .prompt_tokens
            .fetch_add(prompt as u64, Ordering::Relaxed);
    }
    if let Some(completion) = completion_tokens.filter(|value| *value >= 0) {
        metrics
            .completion_tokens
            .fetch_add(completion as u64, Ordering::Relaxed);
    }
    if let Some(reasoning) = reasoning_tokens.filter(|value| *value >= 0) {
        metrics
            .reasoning_tokens
            .fetch_add(reasoning as u64, Ordering::Relaxed);
    }
    metrics.requests.fetch_add(1, Ordering::Relaxed);
    if status >= 400 {
        metrics.errors.fetch_add(1, Ordering::Relaxed);
    }
    tracing::info!(
        key = %attempt.key_prefix,
        request_id = %attempt.request_id,
        model = %attempt.model,
        %status,
        stream = attempt.stream,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        estimated,
        latency_ms,
        "chat completion"
    );
    let event = UsageEvent {
        key_id: attempt.key_id,
        request_id: attempt.request_id.clone(),
        requested_at: attempt.requested_at,
        model: Some(attempt.model.clone()),
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        estimated,
        latency_ms,
        status,
        stream: attempt.stream,
    };
    if let Err(err) = db.record_usage(&event) {
        tracing::error!(%err, "failed to record usage");
    }
}

fn authenticate(state: &AppState, headers: &HeaderMap) -> Result<ApiKey, Response> {
    let Some(token) = bearer(headers) else {
        state.metrics.auth_failures.fetch_add(1, Ordering::Relaxed);
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "missing bearer token",
            "authentication_error",
            "missing_api_key",
        ));
    };
    match state.db.authenticate(token) {
        Ok(Some(key)) => Ok(key),
        Ok(None) => {
            state.metrics.auth_failures.fetch_add(1, Ordering::Relaxed);
            Err(error_response(
                StatusCode::UNAUTHORIZED,
                "invalid api key",
                "authentication_error",
                "invalid_api_key",
            ))
        }
        Err(err) => {
            tracing::error!(%err, "authentication database error");
            Err(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "authentication failed",
                "server_error",
                "internal",
            ))
        }
    }
}

fn usage_body(state: &AppState, key: &ApiKey, since: Option<&str>) -> anyhow::Result<Value> {
    let totals = state.db.usage_for_key(key.id, since)?;
    let days = state.db.days_for_key(key.id, since)?;
    let days = days
        .into_iter()
        .map(|day| {
            json!({
                "day": day.day,
                "requests": day.requests,
                "prompt_tokens": day.prompt_tokens,
                "completion_tokens": day.completion_tokens,
                "reasoning_tokens": day.reasoning_tokens,
                "estimated_requests": day.estimated_requests,
                "total_tokens": day.prompt_tokens + day.completion_tokens,
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "object": "hearth.usage",
        "key_prefix": key.prefix,
        "since": since,
        "requests": totals.requests,
        "prompt_tokens": totals.prompt_tokens,
        "completion_tokens": totals.completion_tokens,
        "reasoning_tokens": totals.reasoning_tokens,
        "estimated_requests": totals.estimated_requests,
        "total_tokens": totals.prompt_tokens + totals.completion_tokens,
        "days": days,
    }))
}

fn model_catalog(state: &AppState, key: &ApiKey) -> Response {
    let created = chrono::Utc::now().timestamp();
    let names = if state.config.models.is_empty() {
        vec!["hearth-mock".to_string()]
    } else {
        state
            .config
            .models
            .iter()
            .map(|route| route.name.clone())
            .collect()
    };
    let data = names
        .into_iter()
        .filter(|name| key_allows(key, name))
        .map(|name| {
            json!({
                "id": name,
                "object": "model",
                "created": created,
                "owned_by": "hearth"
            })
        })
        .collect::<Vec<_>>();
    json_response(StatusCode::OK, &json!({ "object": "list", "data": data }))
}

fn filter_upstream_models(bytes: &[u8], key: &ApiKey) -> anyhow::Result<Vec<u8>> {
    if key.models.is_none() {
        return Ok(bytes.to_vec());
    }
    let mut value: Value = serde_json::from_slice(bytes)?;
    let Some(data) = value.get_mut("data").and_then(Value::as_array_mut) else {
        anyhow::bail!("model list has no data array");
    };
    data.retain(|item| {
        item.get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| key_allows(key, id))
    });
    Ok(serde_json::to_vec(&value)?)
}

fn key_allows(key: &ApiKey, model: &str) -> bool {
    key.models
        .as_ref()
        .is_none_or(|names| names.iter().any(|name| name == model))
}

fn enforce_allowlist(state: &AppState, key: &ApiKey, model: &str) -> Result<(), Response> {
    if key_allows(key, model) {
        return Ok(());
    }
    state.metrics.model_denials.fetch_add(1, Ordering::Relaxed);
    tracing::info!(key = %key.prefix, %model, "model not allowed");
    Err(error_response(
        StatusCode::FORBIDDEN,
        "model is not allowed for this key",
        "permission_error",
        "model_not_allowed",
    ))
}

fn model_not_found() -> Response {
    error_response(
        StatusCode::NOT_FOUND,
        "model does not exist",
        "invalid_request_error",
        "model_not_found",
    )
}

fn enforce_budget(state: &AppState, key: &ApiKey) -> Result<Option<i64>, Response> {
    let Some(budget) = key.token_budget else {
        return Ok(None);
    };
    match state.db.tokens_used(key.id) {
        Ok(used) if used >= budget => {
            state
                .metrics
                .budget_rejections
                .fetch_add(1, Ordering::Relaxed);
            Err(error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "token budget is spent",
                "insufficient_quota",
                "budget_exceeded",
            ))
        }
        Ok(used) => Ok(Some(budget - used)),
        Err(err) => {
            tracing::error!(%err, "token budget query failed");
            Err(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "token budget query failed",
                "server_error",
                "internal",
            ))
        }
    }
}

async fn acquire_key_slot(state: &AppState, key: &ApiKey) -> Result<Option<KeyPermit>, Response> {
    let Some(limit) = key.max_in_flight else {
        return Ok(None);
    };
    let limit = usize::try_from(limit).unwrap_or(usize::MAX);
    match state
        .key_slots
        .acquire(
            key.id,
            limit,
            std::time::Duration::from_millis(state.config.queue_timeout_ms),
        )
        .await
    {
        Ok(permit) => Ok(Some(permit)),
        Err(AdmissionError::Timeout) => {
            state
                .metrics
                .key_queue_timeouts
                .fetch_add(1, Ordering::Relaxed);
            let mut response = error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "key concurrency limit is full; retry shortly",
                "rate_limit_error",
                "key_in_flight",
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            Err(response)
        }
        Err(AdmissionError::Closed) => Err(error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "gateway is shutting down",
            "server_error",
            "shutting_down",
        )),
    }
}

async fn admit(state: &AppState) -> Result<Ticket, Response> {
    match state.admission.acquire().await {
        Ok(permit) => Ok(Ticket::new(permit, Arc::clone(&state.metrics))),
        Err(AdmissionError::Timeout) => {
            state.metrics.queue_timeouts.fetch_add(1, Ordering::Relaxed);
            let mut response = error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "inference capacity is full; retry shortly",
                "rate_limit_error",
                "queue_timeout",
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            Err(response)
        }
        Err(AdmissionError::Closed) => Err(error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "gateway is shutting down",
            "server_error",
            "shutting_down",
        )),
    }
}

fn bearer(headers: &HeaderMap) -> Option<&str> {
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let token = value
        .strip_prefix("Bearer ")
        .or_else(|| value.strip_prefix("bearer "))?
        .trim();
    if token.is_empty() { None } else { Some(token) }
}

fn parse_since(raw: Option<String>) -> Result<Option<String>, Response> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    let valid = raw.len() <= 40
        && raw.chars().all(|c| {
            c.is_ascii_digit() || matches!(c, '-' | ':' | '+' | '.' | 'T' | 'Z' | 't' | 'z')
        });
    if !valid {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "since must be an ISO-8601 timestamp",
            "invalid_request_error",
            "invalid_since",
        ));
    }
    Ok(Some(raw.to_string()))
}

fn reject_response(reject: &ChatReject) -> Response {
    error_response(
        StatusCode::BAD_REQUEST,
        &reject.to_string(),
        "invalid_request_error",
        reject.code(),
    )
}

fn error_response(status: StatusCode, message: &str, typ: &str, code: &str) -> Response {
    json_response(
        status,
        &json!({
            "error": {
                "message": message,
                "type": typ,
                "code": code,
            }
        }),
    )
}

fn json_response(status: StatusCode, body: &Value) -> Response {
    bytes_response(
        status,
        HeaderValue::from_static("application/json"),
        ByteChunk::from(body.to_string()),
    )
}

fn bytes_response(status: StatusCode, content_type: HeaderValue, bytes: ByteChunk) -> Response {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from(bytes))
        .expect("response")
}

fn content_type_of(response: &reqwest::Response, fallback: &'static str) -> HeaderValue {
    response
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .filter(|value| value.to_str().is_ok())
        .unwrap_or_else(|| HeaderValue::from_static(fallback))
}

fn is_event_stream(response: &reqwest::Response) -> bool {
    response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.contains("text/event-stream"))
}

fn sse(value: &Value) -> ByteChunk {
    ByteChunk::from(format!("data: {value}\n\n"))
}

fn tag(mut response: Response, request_id: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(request_id) {
        response.headers_mut().insert("x-request-id", value);
    }
    response
}
