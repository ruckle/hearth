# Hearth

Private OpenAI-compatible inference gateway. Hearth is the front door you run on your own machines: API keys, concurrency limits, and a token ledger, in front of a local model server.

The upstream engine loads the weights and batches generations. Hearth admits requests so one tenant cannot fill the machine, checks API keys, and records prompt and completion tokens.

Logs include the key prefix, model, status, token counts, and latency. Prompt and completion text stays out of the log.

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

`GET /v1/usage` returns totals for the calling key, plus a `days` array. `reasoning_tokens` is the thinking portion already included in `completion_tokens`. `GET /health` and `GET /metrics` are open on the bind address, so bind to localhost unless a private network is in front.

## Point it at a local model

Copy `hearth.example.toml` to `hearth.toml`. Ollama's OpenAI-compatible API is typically `http://127.0.0.1:11434/v1`. llama.cpp and vLLM use the same path on their own ports.

```toml
bind = "127.0.0.1:8080"
upstream = "http://127.0.0.1:11434/v1"
max_in_flight = 8
queue_timeout_ms = 60000
request_timeout_secs = 600
data_dir = "./data"
force_include_usage = true
```

Streaming requests are forwarded with `stream_options.include_usage` set so the ledger can see token counts. If a finished call still has no token counts, Hearth bills a local word estimate and marks that row estimated. Failed calls are not estimated. `estimated_requests` on `GET /v1/usage` counts those rows, and `hearth usage --events` prints `yes` in the estimated column.

## Keys and usage

```bash
cargo run -- keys create --name acme --max-in-flight 2 --token-budget 1000000
cargo run -- keys limit hk_1a2b3c4d --token-budget 2000000
cargo run -- keys list
cargo run -- keys revoke hk_1a2b3c4d
cargo run -- usage
cargo run -- usage --events
```

`--max-in-flight` caps how many generations that key may run at once. A call that cannot get a slot within `queue_timeout_ms` returns 429 `key_in_flight`. `--token-budget` is prompt plus completion tokens, including estimates. Once that sum is reached, the next call returns 429 `budget_exceeded` and is not sent to the model. A call already in flight may finish over the budget. Omit either flag to leave that limit unset. The gateway `max_in_flight` still applies to every key.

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

Release binary:

```bash
cargo build --release
./target/release/hearth serve
```

## License

Hearth is licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. The Apache license adds an explicit patent grant, which is the usual pair for a Rust project that other people and companies can depend on.
