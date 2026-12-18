# Hearth

<img src="assets/logo.png" alt="Hearth" width="140">

Private OpenAI-compatible inference gateway. Hearth is the front door you run on your own machines: API keys, concurrency limits, and a token ledger, in front of a local model server.

The upstream engine loads the weights and batches generations. Hearth admits requests so one tenant cannot fill the machine, checks API keys, and records prompt and completion tokens.

Logs include the key prefix, model, status, token counts, and latency. Prompt and completion text stays out of the log.

The site is in `site/` and deploys to Cloudflare Pages as `hearthgateway`, for [hearthgateway.io](https://hearthgateway.io). Register that domain, add it to the same Cloudflare account, and set repository secrets `CLOUDFLARE_API_TOKEN` (Pages edit) and `CLOUDFLARE_ACCOUNT_ID`. Pushes to `main` that touch `site/` then publish. Point the domain at `hearthgateway.pages.dev` and attach it as a custom domain on the Pages project.

## Run

```bash
cargo run -- serve
```

With no config file, Hearth listens on `127.0.0.1:8080` and answers with a built-in mock model.

```bash
cargo run -- keys create --name demo
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer hk_..." \
  -H "Content-Type: application/json" \
  -d '{"model":"hearth-mock","messages":[{"role":"user","content":"Hello"}]}'
```

`GET /v1/usage` returns totals for the calling key, plus a `days` array. `reasoning_tokens` is the thinking portion already included in `completion_tokens`. `GET /health` is on the API port. `GET /metrics` is on `metrics_bind` (default `127.0.0.1:9090`) and is not served from the API port. Both default to localhost.

## Point it at a local model

Copy `hearth.example.toml` to `hearth.toml`. Ollama's OpenAI-compatible API is typically `http://127.0.0.1:11434/v1`. llama.cpp and vLLM use the same path on their own ports.

```toml
bind = "127.0.0.1:8080"
metrics_bind = "127.0.0.1:9090"
upstream = "http://127.0.0.1:11434/v1"
max_in_flight = 8
queue_timeout_ms = 60000
request_timeout_secs = 600
data_dir = "./data"
force_include_usage = true
```

Ready-made files for the three local servers are `examples/ollama.toml`, `examples/llamacpp.toml`, and `examples/vllm.toml`. Hearth does not load the weights. Limits apply inside one Hearth process; a second process does not share the in-flight cap.

Streaming requests are forwarded with `stream_options.include_usage` set so the ledger can see token counts. If a finished call still has no token counts, Hearth bills a local word estimate and marks that row estimated. Failed calls are not estimated. `estimated_requests` on `GET /v1/usage` counts those rows, and `hearth usage --events` prints `yes` in the estimated column.

## Keys and usage

```bash
cargo run -- keys create --name acme --max-in-flight 2 --token-budget 1000000
cargo run -- keys limit hk_1a2b3c4d --token-budget 2000000
cargo run -- keys list
cargo run -- keys revoke hk_1a2b3c4d
cargo run -- usage
cargo run -- usage --events
cargo run -- usage --csv
```

`--csv` writes the most recent 10,000 calls to stdout. The columns are request id, day, key prefix, model, prompt tokens, completion tokens, reasoning tokens, estimated, and status. The file does not contain prompt or completion text.

`--max-in-flight` caps how many generations that key may run at once. A call that cannot get a slot within `queue_timeout_ms` returns 429 `key_in_flight`. `--token-budget` is prompt plus completion tokens, including estimates. Once that sum is reached, the next call returns 429 `budget_exceeded` and is not sent to the model. While tokens remain, Hearth sets `max_tokens` to the tokens still left, unless the client asked for a lower ceiling. `max_completion_tokens` is lowered the same way. Prompt tokens on that call can still carry the total slightly past the budget, and a model that ignores the ceiling can finish over it. Omit either flag to leave that limit unset. The gateway `max_in_flight` still applies to every key.

`--model` limits a key to named models. Repeat it to allow more than one. A call outside the list returns 403 `model_not_allowed` and is not recorded. `keys allow <prefix> --clear` removes the list.

```bash
cargo run -- keys create --name acme --model qwen3:8b
cargo run -- keys allow hk_1a2b3c4d --model qwen3:8b --model other
```

## Routes

With no `[[models]]` entries, every model name is forwarded to `upstream`. Add entries to accept only those names. A missing name returns 404 `model_not_found`. `upstream_model` is the name sent upstream when it differs from the name clients use.

```toml
[[models]]
name = "chat"
upstream = "http://127.0.0.1:11434/v1"
upstream_model = "qwen3:8b"
```

## API surface

These routes are implemented:

| Method | Path | Auth | What it does |
| --- | --- | --- | --- |
| `GET` | `/health` | no | Process is up. Reports `mock` or `proxy`. |
| `GET` | `/metrics` | no | Prometheus text, on `metrics_bind` only. |
| `GET` | `/v1/models` | bearer key | Models this key may call. |
| `POST` | `/v1/chat/completions` | bearer key | Chat, including `stream: true`. Tool fields are forwarded. |
| `POST` | `/v1/embeddings` | bearer key | Proxied when the upstream has embeddings. The mock returns a three-number vector. |
| `GET` | `/v1/usage` | bearer key | Token totals and a `days` array for the calling key. |

Any other path on the API port returns 404 `unknown_endpoint` in the OpenAI error shape. The Responses API is not implemented.

`fixtures/overhead.json` is replayed in tests: one completion is served directly and through Hearth, and the text and token counts must match. `fixtures/live-overhead.json` records a warmed run on 16 December 2026 against local Ollama `qwen3:8b`. Both answers were the word hearth, with 18 prompt tokens and 173 completion tokens. Direct took 9095 ms and Hearth took 9079 ms.

## Install

GitHub Releases for `v*` tags attach `hearth-macos-arm64` and `hearth-linux-x86_64`.

```bash
cargo build --release
./target/release/hearth serve
```

`packaging/hearth.service` is a systemd unit. `packaging/dev.hearth.gateway.plist` is a launchd agent. Both expect the binary at `/usr/local/bin/hearth` and a config file beside it. Copy one of the example configs and keep `bind` on localhost.

## License

Hearth is licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. The Apache license adds an explicit patent grant, which is the usual pair for a Rust project that other people and companies can depend on.
