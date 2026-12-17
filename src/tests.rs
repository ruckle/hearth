use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Router, serve};
use serde_json::{Value, json};
use tokio::net::TcpListener;

use crate::config::{Config, ModelRoute};
use crate::db::{Database, KeyPolicy};
use crate::spawn;

struct Running {
    server: crate::Server,
    secret: String,
    prefix: String,
    _dir: tempfile::TempDir,
}

async fn boot(configure: impl FnOnce(&mut Config)) -> Running {
    boot_key(configure, KeyPolicy::default()).await
}

async fn boot_key(configure: impl FnOnce(&mut Config), policy: KeyPolicy) -> Running {
    let dir = tempfile::tempdir().unwrap();
    let mut config = Config {
        bind: "127.0.0.1:0".into(),
        metrics_bind: "127.0.0.1:0".into(),
        data_dir: dir.path().to_str().unwrap().to_string(),
        ..Config::default()
    };
    configure(&mut config);
    let created = {
        let db = Database::open(&config.db_path()).unwrap();
        db.create_key("test", policy).unwrap()
    };
    let server = spawn(config).await.unwrap();
    wait_ready(server.addr).await;
    Running {
        server,
        secret: created.secret,
        prefix: created.prefix,
        _dir: dir,
    }
}

async fn wait_ready(addr: SocketAddr) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(200))
        .build()
        .unwrap();
    let url = format!("http://{addr}/health");
    for _ in 0..50 {
        if let Ok(response) = client.get(&url).send().await
            && response.status().is_success()
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("server did not become ready on {addr}");
}

fn auth(secret: &str) -> String {
    format!("Bearer {secret}")
}

fn chat_body(stream: bool) -> Value {
    json!({
        "model": "hearth-mock",
        "messages": [{"role": "user", "content": "Hello from the test"}],
        "stream": stream
    })
}

#[tokio::test]
async fn mock_chat_records_usage_and_rejects_bad_requests() {
    let running = boot(|_| {}).await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", running.server.addr);

    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["mode"], "mock");

    let missing = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), StatusCode::UNAUTHORIZED);

    let models = client
        .get(format!("{base}/v1/models"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap();
    assert_eq!(models.status(), StatusCode::OK);
    let models: Value = models.json().await.unwrap();
    assert_eq!(models["data"][0]["id"], "hearth-mock");

    let ok = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    let request_id = ok
        .headers()
        .get("x-request-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let body: Value = ok.json().await.unwrap();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Hearth mock model received your request."
    );
    let prompt = body["usage"]["prompt_tokens"].as_i64().unwrap();
    let completion = body["usage"]["completion_tokens"].as_i64().unwrap();
    assert!(prompt > 0 && completion > 0);

    let usage: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["requests"], 1);
    assert_eq!(usage["prompt_tokens"], prompt);
    assert_eq!(usage["completion_tokens"], completion);
    assert_eq!(usage["reasoning_tokens"], 0);
    assert_eq!(usage["days"][0]["day"].as_str().unwrap().len(), 10);
    assert_eq!(usage["key_prefix"], running.prefix);

    let future: Value = client
        .get(format!("{base}/v1/usage?since=2999-01-01"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(future["requests"], 0);

    let bad = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .body("not-json")
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    let streamed = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(true))
        .send()
        .await
        .unwrap();
    assert_eq!(streamed.status(), StatusCode::OK);
    let text = streamed.text().await.unwrap();
    assert!(text.contains("data: [DONE]"));
    assert!(text.contains("\"usage\""));

    let after: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after["requests"], 2);

    let metrics_gone = client.get(format!("{base}/metrics")).send().await.unwrap();
    assert_eq!(metrics_gone.status(), StatusCode::NOT_FOUND);
    let missing_route = client
        .get(format!("{base}/v1/responses"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_route.status(), StatusCode::NOT_FOUND);
    let missing_route: Value = missing_route.json().await.unwrap();
    assert_eq!(missing_route["error"]["code"], "unknown_endpoint");

    let metrics = client
        .get(format!("http://{}/metrics", running.server.metrics_addr))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("hearth_requests_total 2"));

    let db = Database::open(&running._dir.path().join("hearth.db")).unwrap();
    let lines = db.recent_events(5).unwrap();
    assert!(lines.iter().any(|line| line.request_id == request_id));
    db.revoke(&running.prefix).unwrap();
    let revoked = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(revoked.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn queue_timeout_when_capacity_is_full() {
    let running = boot(|config| {
        config.max_in_flight = 1;
        config.queue_timeout_ms = 200;
        config.mock_latency_ms = 1_000;
    })
    .await;
    let client = reqwest::Client::new();
    let url = format!("http://{}/v1/chat/completions", running.server.addr);
    let secret = running.secret.clone();

    let first = client
        .post(url.clone())
        .header("authorization", auth(&secret))
        .json(&chat_body(false))
        .send();
    let second = client
        .post(url)
        .header("authorization", auth(&secret))
        .json(&chat_body(false))
        .send();
    let (first, second) = tokio::join!(first, second);
    let statuses = [first.unwrap().status(), second.unwrap().status()];
    assert!(
        statuses.contains(&StatusCode::OK) && statuses.contains(&StatusCode::TOO_MANY_REQUESTS),
        "statuses: {statuses:?}"
    );
}

#[derive(Clone)]
struct UpstreamState {
    auth: &'static str,
}

async fn spawn_upstream() -> SocketAddr {
    let app = Router::new()
        .route("/v1/chat/completions", post(upstream_chat))
        .route("/v1/models", get(upstream_models))
        .with_state(UpstreamState {
            auth: "upstream-secret",
        });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve(listener, app).await;
    });
    addr
}

async fn upstream_chat(
    State(state): State<UpstreamState>,
    headers: HeaderMap,
    body: Bytes,
) -> axum::response::Response {
    if headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        != Some(&format!("Bearer {}", state.auth))
    {
        return axum::response::Response::builder()
            .status(StatusCode::UNAUTHORIZED)
            .body(axum::body::Body::from("nope"))
            .unwrap();
    }
    let value: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["temperature"], json!(0.2));
    if value["stream"] == json!(true) {
        assert_eq!(value["stream_options"]["include_usage"], json!(true));
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"from-upstream\"}}]}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4,\"total_tokens\":7,\"completion_tokens_details\":{\"reasoning_tokens\":1}}}\n\n",
            "data: [DONE]\n\n"
        );
        return axum::response::Response::builder()
            .header("content-type", "text/event-stream")
            .body(axum::body::Body::from(sse))
            .unwrap();
    }
    axum::response::Json(json!({
        "id": "chatcmpl-up",
        "object": "chat.completion",
        "created": 0,
        "model": value["model"],
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "from-upstream"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 1}}
    }))
    .into_response()
}

async fn upstream_models(
    State(state): State<UpstreamState>,
    headers: HeaderMap,
) -> axum::response::Response {
    if headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        != Some(&format!("Bearer {}", state.auth))
    {
        return axum::response::Response::builder()
            .status(StatusCode::UNAUTHORIZED)
            .body(axum::body::Body::empty())
            .unwrap();
    }
    axum::response::Json(json!({
        "object": "list",
        "data": [{"id": "upstream-model", "object": "model", "owned_by": "test"}]
    }))
    .into_response()
}

#[tokio::test]
async fn proxies_to_an_openai_compatible_upstream() {
    let upstream = spawn_upstream().await;
    let running = boot(|config| {
        config.upstream = format!("http://{upstream}/v1");
        config.upstream_api_key = Some("upstream-secret".to_string());
        config.force_include_usage = true;
    })
    .await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", running.server.addr);
    let payload = json!({
        "model": "upstream-model",
        "temperature": 0.2,
        "messages": [{"role": "user", "content": "ping"}]
    });

    let ok = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    let body: Value = ok.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "from-upstream");

    let mut streamed_payload = payload.clone();
    streamed_payload["stream"] = json!(true);
    let streamed = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&streamed_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(streamed.status(), StatusCode::OK);
    let text = streamed.text().await.unwrap();
    assert!(text.contains("from-upstream"));
    assert!(text.contains("[DONE]"));

    let usage: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["requests"], 2);
    assert_eq!(usage["prompt_tokens"], 6);
    assert_eq!(usage["completion_tokens"], 8);
    assert_eq!(usage["reasoning_tokens"], 2);
    assert_eq!(usage["days"][0]["requests"], 2);

    let models: Value = client
        .get(format!("{base}/v1/models"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["id"], "upstream-model");
}

#[tokio::test]
async fn spent_budget_is_rejected_before_the_model() {
    let running = boot_key(
        |_| {},
        KeyPolicy {
            token_budget: Some(0),
            ..KeyPolicy::default()
        },
    )
    .await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", running.server.addr);
    let rejected = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    let body: Value = rejected.json().await.unwrap();
    assert_eq!(body["error"]["code"], "budget_exceeded");

    let usage: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["requests"], 0);
    let metrics = client
        .get(format!("http://{}/metrics", running.server.metrics_addr))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("hearth_budget_rejections_total 1"));
}

#[tokio::test]
async fn key_limit_rejects_a_second_request() {
    let running = boot_key(
        |config| {
            config.max_in_flight = 8;
            config.queue_timeout_ms = 200;
            config.mock_latency_ms = 1_000;
        },
        KeyPolicy {
            max_in_flight: Some(1),
            ..KeyPolicy::default()
        },
    )
    .await;
    let client = reqwest::Client::new();
    let url = format!("http://{}/v1/chat/completions", running.server.addr);
    let secret = running.secret.clone();
    let first = client
        .post(url.clone())
        .header("authorization", auth(&secret))
        .json(&chat_body(false))
        .send();
    let second = client
        .post(url)
        .header("authorization", auth(&secret))
        .json(&chat_body(false))
        .send();
    let (first, second) = tokio::join!(first, second);
    let mut saw_ok = false;
    let mut saw_key_limit = false;
    for response in [first.unwrap(), second.unwrap()] {
        if response.status() == StatusCode::OK {
            saw_ok = true;
        } else if response.status() == StatusCode::TOO_MANY_REQUESTS {
            let body: Value = response.json().await.unwrap();
            assert_eq!(body["error"]["code"], "key_in_flight");
            saw_key_limit = true;
        }
    }
    assert!(saw_ok && saw_key_limit);
}

async fn spawn_silent_upstream() -> SocketAddr {
    let app = Router::new().route("/v1/chat/completions", post(silent_chat));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve(listener, app).await;
    });
    addr
}

async fn silent_chat(body: Bytes) -> axum::response::Response {
    let value: Value = serde_json::from_slice(&body).unwrap();
    if value["stream"] == json!(true) {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"alpha beta\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        return axum::response::Response::builder()
            .header("content-type", "text/event-stream")
            .body(axum::body::Body::from(sse))
            .unwrap();
    }
    axum::response::Json(json!({
        "choices": [{
            "message": {"role": "assistant", "content": "alpha beta"}
        }]
    }))
    .into_response()
}

#[tokio::test]
async fn missing_usage_is_estimated_and_spends_the_budget() {
    let upstream = spawn_silent_upstream().await;
    let running = boot_key(
        |config| {
            config.upstream = format!("http://{upstream}/v1");
        },
        KeyPolicy {
            token_budget: Some(6),
            ..KeyPolicy::default()
        },
    )
    .await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", running.server.addr);
    let ok = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);

    let usage: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["requests"], 1);
    assert_eq!(usage["estimated_requests"], 1);
    assert_eq!(usage["prompt_tokens"], 4);
    assert_eq!(usage["completion_tokens"], 2);
    assert_eq!(usage["days"][0]["estimated_requests"], 1);

    let db = Database::open(&running._dir.path().join("hearth.db")).unwrap();
    let line = &db.recent_events(1).unwrap()[0];
    assert!(line.estimated);
    assert_eq!(line.prompt_tokens, Some(4));
    assert_eq!(line.completion_tokens, Some(2));

    let rejected = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(true))
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    let body: Value = rejected.json().await.unwrap();
    assert_eq!(body["error"]["code"], "budget_exceeded");
    let after: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after["requests"], 1);
}

#[tokio::test]
async fn stream_without_usage_estimates_the_visible_words() {
    let upstream = spawn_silent_upstream().await;
    let running = boot(|config| {
        config.upstream = format!("http://{upstream}/v1");
    })
    .await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", running.server.addr);
    let streamed = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(true))
        .send()
        .await
        .unwrap();
    assert_eq!(streamed.status(), StatusCode::OK);
    let text = streamed.text().await.unwrap();
    assert!(text.contains("alpha beta"));
    let usage: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["estimated_requests"], 1);
    assert_eq!(usage["prompt_tokens"], 4);
    assert_eq!(usage["completion_tokens"], 2);
}

#[tokio::test]
async fn allowlist_hides_and_rejects_other_models() {
    let running = boot_key(
        |_| {},
        KeyPolicy {
            models: Some(vec!["other".to_string()]),
            ..KeyPolicy::default()
        },
    )
    .await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", running.server.addr);
    let denied = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
    let body: Value = denied.json().await.unwrap();
    assert_eq!(body["error"]["code"], "model_not_allowed");
    let models: Value = client
        .get(format!("{base}/v1/models"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(models["data"].as_array().unwrap().is_empty());
    let usage: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["requests"], 0);
}

#[derive(Clone)]
struct RouteHits {
    hits: Arc<AtomicUsize>,
}

async fn routed_chat(State(state): State<RouteHits>, body: Bytes) -> axum::response::Response {
    state.hits.fetch_add(1, Ordering::Relaxed);
    let value: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["model"], "internal");
    axum::response::Json(json!({
        "choices": [{"message": {"content": "routed"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    }))
    .into_response()
}

#[tokio::test]
async fn model_routes_select_an_upstream_and_reject_unknown_names() {
    let hits = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/v1/chat/completions", post(routed_chat))
        .with_state(RouteHits {
            hits: Arc::clone(&hits),
        });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve(listener, app).await;
    });
    let running = boot(|config| {
        config.upstream = "mock".into();
        config.models = vec![ModelRoute {
            name: "public".into(),
            upstream: Some(format!("http://{upstream}/v1")),
            upstream_model: Some("internal".into()),
        }];
    })
    .await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", running.server.addr);
    let payload = json!({
        "model": "public",
        "messages": [{"role": "user", "content": "ping"}]
    });
    let ok = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    let body: Value = ok.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "routed");
    assert_eq!(hits.load(Ordering::Relaxed), 1);

    let missing = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", auth(&running.secret))
        .json(&chat_body(false))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let missing: Value = missing.json().await.unwrap();
    assert_eq!(missing["error"]["code"], "model_not_found");
    assert_eq!(hits.load(Ordering::Relaxed), 1);

    let models: Value = client
        .get(format!("{base}/v1/models"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["id"], "public");
    assert_eq!(models["data"].as_array().unwrap().len(), 1);

    let usage: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&running.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["requests"], 1);
    assert_eq!(usage["estimated_requests"], 0);
}

async fn echo_chat(body: Bytes) -> axum::response::Response {
    let value: Value = serde_json::from_slice(&body).unwrap();
    axum::response::Json(json!({
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        "echo": {
            "max_tokens": value.get("max_tokens").cloned().unwrap_or(Value::Null),
            "max_completion_tokens": value.get("max_completion_tokens").cloned().unwrap_or(Value::Null),
            "tools": value.get("tools").cloned().unwrap_or(Value::Null),
            "tool_choice": value.get("tool_choice").cloned().unwrap_or(Value::Null)
        }
    }))
    .into_response()
}

#[tokio::test]
async fn budget_caps_output_and_forwards_tool_fields() {
    let app = Router::new().route("/v1/chat/completions", post(echo_chat));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve(listener, app).await;
    });
    let running = boot_key(
        |config| {
            config.upstream = format!("http://{upstream}/v1");
        },
        KeyPolicy {
            token_budget: Some(100),
            ..KeyPolicy::default()
        },
    )
    .await;
    let client = reqwest::Client::new();
    let url = format!("http://{}/v1/chat/completions", running.server.addr);

    let high = client
        .post(&url)
        .header("authorization", auth(&running.secret))
        .json(&json!({
            "model": "local",
            "max_tokens": 500,
            "messages": [{"role": "user", "content": "ping"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(high.status(), StatusCode::OK);
    let high: Value = high.json().await.unwrap();
    assert_eq!(high["echo"]["max_tokens"], json!(100));

    let open = client
        .post(&url)
        .header("authorization", auth(&running.secret))
        .json(&json!({
            "model": "local",
            "messages": [{"role": "user", "content": "ping"}]
        }))
        .send()
        .await
        .unwrap();
    let open: Value = open.json().await.unwrap();
    assert_eq!(open["echo"]["max_tokens"], json!(97));

    let tools = client
        .post(&url)
        .header("authorization", auth(&running.secret))
        .json(&json!({
            "model": "local",
            "max_tokens": 2,
            "tool_choice": "auto",
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "messages": [{"role": "user", "content": "ping"}]
        }))
        .send()
        .await
        .unwrap();
    let tools: Value = tools.json().await.unwrap();
    assert_eq!(tools["echo"]["max_tokens"], json!(2));
    assert_eq!(tools["echo"]["tools"][0]["function"]["name"], "lookup");
    assert_eq!(tools["echo"]["tool_choice"], "auto");
}

async fn embedding_upstream(body: Bytes) -> axum::response::Response {
    let value: Value = serde_json::from_slice(&body).unwrap();
    axum::response::Json(json!({
        "object": "list",
        "model": value["model"],
        "data": [{"object": "embedding", "index": 0, "embedding": [0.5]}],
        "usage": {"prompt_tokens": 4, "total_tokens": 4}
    }))
    .into_response()
}

#[tokio::test]
async fn embeddings_are_proxied_and_metered() {
    let running = boot(|_| {}).await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", running.server.addr);
    let mock = client
        .post(format!("{base}/v1/embeddings"))
        .header("authorization", auth(&running.secret))
        .json(&json!({"model": "hearth-mock", "input": "two words"}))
        .send()
        .await
        .unwrap();
    assert_eq!(mock.status(), StatusCode::OK);
    let mock: Value = mock.json().await.unwrap();
    assert_eq!(mock["data"][0]["embedding"][1], json!(0.1));
    assert!(mock["usage"]["prompt_tokens"].as_i64().unwrap() >= 1);

    let app = Router::new().route("/v1/embeddings", post(embedding_upstream));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve(listener, app).await;
    });
    let proxied = boot(|config| {
        config.upstream = format!("http://{upstream}/v1");
    })
    .await;
    let client = reqwest::Client::new();
    let base = format!("http://{}", proxied.server.addr);
    let ok = client
        .post(format!("{base}/v1/embeddings"))
        .header("authorization", auth(&proxied.secret))
        .json(&json!({
            "model": "embed-small",
            "input": ["alpha", "beta"]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    let body: Value = ok.json().await.unwrap();
    assert_eq!(body["data"][0]["embedding"][0], json!(0.5));
    let usage: Value = client
        .get(format!("{base}/v1/usage"))
        .header("authorization", auth(&proxied.secret))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["prompt_tokens"], 4);
    assert_eq!(usage["completion_tokens"], 0);

    let blocked = boot_key(
        |_| {},
        KeyPolicy {
            token_budget: Some(0),
            ..KeyPolicy::default()
        },
    )
    .await;
    let rejected = client
        .post(format!("http://{}/v1/embeddings", blocked.server.addr))
        .header("authorization", auth(&blocked.secret))
        .json(&json!({"model": "hearth-mock", "input": "hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
}

#[derive(Clone)]
struct FixtureUpstream {
    body: Value,
    generation_ms: u64,
}

async fn fixture_chat(State(state): State<FixtureUpstream>) -> axum::response::Response {
    tokio::time::sleep(Duration::from_millis(state.generation_ms)).await;
    axum::response::Json(state.body).into_response()
}

#[tokio::test]
async fn overhead_fixture_matches_direct_and_proxied_text() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/overhead.json");
    let fixture: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("overhead fixture")).unwrap();
    let generation_ms = fixture["generation_ms"].as_u64().unwrap();
    let request = fixture["request"].clone();
    let app = Router::new()
        .route("/v1/chat/completions", post(fixture_chat))
        .with_state(FixtureUpstream {
            body: fixture["upstream"].clone(),
            generation_ms,
        });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let direct_started = Instant::now();
    let direct: Value = client
        .post(format!("http://{upstream}/v1/chat/completions"))
        .json(&request)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let direct_ms = direct_started.elapsed().as_millis();

    let running = boot(|config| {
        config.upstream = format!("http://{upstream}/v1");
    })
    .await;
    let hearth_started = Instant::now();
    let through = client
        .post(format!(
            "http://{}/v1/chat/completions",
            running.server.addr
        ))
        .header("authorization", auth(&running.secret))
        .json(&request)
        .send()
        .await
        .unwrap();
    assert_eq!(through.status(), StatusCode::OK);
    let through: Value = through.json().await.unwrap();
    let hearth_ms = hearth_started.elapsed().as_millis();

    let direct_text = direct["choices"][0]["message"]["content"].as_str().unwrap();
    let hearth_text = through["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert_eq!(hearth_text, direct_text);
    assert_eq!(
        through["usage"]["prompt_tokens"],
        direct["usage"]["prompt_tokens"]
    );
    assert_eq!(
        through["usage"]["completion_tokens"],
        direct["usage"]["completion_tokens"]
    );
    assert!(
        hearth_ms < direct_ms + 1_000,
        "hearth {hearth_ms}ms, direct {direct_ms}ms"
    );
    assert_eq!(fixture["recorded"]["direct_text"], direct_text);
    assert_eq!(fixture["recorded"]["hearth_text"], hearth_text);
}

#[test]
fn live_overhead_record_matches() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/live-overhead.json");
    let fixture: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("live overhead record")).unwrap();
    assert_eq!(fixture["direct_status"], 200);
    assert_eq!(fixture["hearth_status"], 200);
    assert_eq!(fixture["direct_text"], fixture["hearth_text"]);
    assert_eq!(fixture["direct_reasoning"], fixture["hearth_reasoning"]);
    assert_eq!(
        fixture["direct_prompt_tokens"],
        fixture["hearth_prompt_tokens"]
    );
    assert_eq!(
        fixture["direct_completion_tokens"],
        fixture["hearth_completion_tokens"]
    );
    let direct_ms = fixture["direct_ms"].as_u64().unwrap();
    let hearth_ms = fixture["hearth_ms"].as_u64().unwrap();
    assert!(
        hearth_ms < direct_ms + 1_000,
        "recorded hearth {hearth_ms}ms, direct {direct_ms}ms"
    );
}
