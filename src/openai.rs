use serde_json::Value;
use thiserror::Error;

#[derive(Debug, Clone)]
pub(crate) struct PreparedChat {
    pub model: String,
    pub stream: bool,
    pub body: Value,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub(crate) enum ChatReject {
    #[error("request body is not valid JSON")]
    InvalidJson,
    #[error("request body must be a JSON object")]
    NotObject,
    #[error("model is required")]
    ModelRequired,
    #[error("messages must be a non-empty array")]
    MessagesRequired,
    #[error("stream must be a boolean")]
    StreamType,
    #[error("stream_options must be an object")]
    StreamOptionsType,
    #[error("input is required")]
    InputRequired,
}

impl ChatReject {
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::InvalidJson | Self::NotObject => "invalid_json",
            Self::ModelRequired => "model_required",
            Self::MessagesRequired => "messages_required",
            Self::StreamType => "invalid_stream",
            Self::StreamOptionsType => "invalid_stream_options",
            Self::InputRequired => "input_required",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedEmbedding {
    pub model: String,
    pub body: Value,
}

pub(crate) fn prepare_chat_body(
    bytes: &[u8],
    force_include_usage: bool,
) -> Result<PreparedChat, ChatReject> {
    let mut value: Value = serde_json::from_slice(bytes).map_err(|_| ChatReject::InvalidJson)?;
    let obj = value.as_object_mut().ok_or(ChatReject::NotObject)?;
    let model = match obj.get("model") {
        Some(Value::String(model)) if !model.trim().is_empty() => model.clone(),
        _ => return Err(ChatReject::ModelRequired),
    };
    match obj.get("messages") {
        Some(Value::Array(messages)) if !messages.is_empty() => {}
        _ => return Err(ChatReject::MessagesRequired),
    }
    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(stream)) => *stream,
        Some(_) => return Err(ChatReject::StreamType),
    };
    if stream && force_include_usage {
        let entry = obj
            .entry("stream_options")
            .or_insert_with(|| serde_json::json!({}));
        let Some(options) = entry.as_object_mut() else {
            return Err(ChatReject::StreamOptionsType);
        };
        options.insert("include_usage".to_string(), Value::Bool(true));
    }
    Ok(PreparedChat {
        model,
        stream,
        body: value,
    })
}

pub(crate) fn prepare_embedding_body(bytes: &[u8]) -> Result<PreparedEmbedding, ChatReject> {
    let mut value: Value = serde_json::from_slice(bytes).map_err(|_| ChatReject::InvalidJson)?;
    let obj = value.as_object_mut().ok_or(ChatReject::NotObject)?;
    let model = match obj.get("model") {
        Some(Value::String(model)) if !model.trim().is_empty() => model.clone(),
        _ => return Err(ChatReject::ModelRequired),
    };
    match obj.get("input") {
        Some(Value::String(text)) if !text.is_empty() => {}
        Some(Value::Array(items)) if !items.is_empty() => {}
        _ => return Err(ChatReject::InputRequired),
    }
    Ok(PreparedEmbedding { model, body: value })
}

/// Lowers `max_tokens` and `max_completion_tokens` to the tokens still left
/// on the key. When the client set neither, inserts `max_tokens`.
pub(crate) fn cap_output_tokens(body: &mut Value, remaining: i64) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    if remaining <= 0 {
        return;
    }
    let mut saw_limit = false;
    for key in ["max_tokens", "max_completion_tokens"] {
        if !obj.contains_key(key) {
            continue;
        }
        saw_limit = true;
        let current = obj.get(key).and_then(json_i64);
        if current.is_none_or(|value| value > remaining) {
            obj.insert(key.to_string(), Value::from(remaining));
        }
    }
    if !saw_limit {
        obj.insert("max_tokens".to_string(), Value::from(remaining));
    }
}

fn json_i64(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| {
        value
            .as_u64()
            .and_then(|number| i64::try_from(number).ok())
            .or_else(|| {
                value.as_f64().and_then(|number| {
                    if number.is_finite() && number >= 0.0 {
                        Some(number.floor() as i64)
                    } else {
                        None
                    }
                })
            })
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TokenUsage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    /// Reasoning tokens reported inside the completion total. Absent when the
    /// backend did not split them out.
    pub reasoning_tokens: Option<i64>,
}

pub(crate) fn usage_from_json(value: &Value) -> Option<TokenUsage> {
    let usage = value.get("usage")?;
    if usage.is_null() {
        return None;
    }
    let prompt_tokens = usage.get("prompt_tokens")?.as_i64()?;
    let completion_tokens = usage.get("completion_tokens")?.as_i64()?;
    let reasoning_tokens = usage
        .pointer("/completion_tokens_details/reasoning_tokens")
        .or_else(|| usage.pointer("/output_tokens_details/reasoning_tokens"))
        .or_else(|| usage.get("reasoning_tokens"))
        .and_then(Value::as_i64);
    Some(TokenUsage {
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
    })
}

pub(crate) fn usage_from_sse_line(line: &str) -> Option<TokenUsage> {
    let rest = line.trim().strip_prefix("data:")?;
    let rest = rest.trim();
    if rest.is_empty() || rest == "[DONE]" {
        return None;
    }
    let value: Value = serde_json::from_str(rest).ok()?;
    usage_from_json(&value)
}

pub(crate) fn push_sse(
    buf: &mut Vec<u8>,
    chunk: &[u8],
    usage: &mut Option<TokenUsage>,
    completion_words: &mut i64,
) {
    buf.extend_from_slice(chunk);
    while let Some(pos) = buf.iter().position(|byte| *byte == b'\n') {
        let line: Vec<u8> = buf.drain(..=pos).collect();
        let line = trim_ascii(&line);
        if let Ok(text) = std::str::from_utf8(line) {
            if let Some(parsed) = usage_from_sse_line(text) {
                *usage = Some(parsed);
            }
            *completion_words += completion_words_from_sse_line(text);
        }
    }
    if buf.len() > 2 * 1024 * 1024 {
        buf.clear();
    }
}

pub(crate) fn completion_words_from_value(value: &Value) -> i64 {
    let Some(choices) = value.get("choices").and_then(Value::as_array) else {
        return 0;
    };
    let mut words = 0;
    for choice in choices {
        for key in ["message", "delta"] {
            if let Some(message) = choice.get(key) {
                words += words_in(message.get("content"));
                words += words_in(message.get("reasoning"));
            }
        }
    }
    words
}

fn completion_words_from_sse_line(line: &str) -> i64 {
    let Some(rest) = line.trim().strip_prefix("data:") else {
        return 0;
    };
    let rest = rest.trim();
    if rest.is_empty() || rest == "[DONE]" {
        return 0;
    }
    serde_json::from_str::<Value>(rest)
        .map(|value| completion_words_from_value(&value))
        .unwrap_or(0)
}

pub(crate) fn embedding_text(body: &Value) -> String {
    match body.get("input") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| item.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

pub(crate) fn prompt_text(body: &Value) -> String {
    let mut out = String::new();
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return out;
    };
    for message in messages {
        match message.get("content") {
            Some(Value::String(text)) => {
                out.push_str(text);
                out.push('\n');
            }
            Some(Value::Array(parts)) => {
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        out.push_str(text);
                        out.push('\n');
                    }
                }
            }
            _ => {}
        }
    }
    out
}

pub(crate) fn estimate_tokens(text: &str) -> i64 {
    words_in_str(text).max(1)
}

fn words_in(value: Option<&Value>) -> i64 {
    match value {
        Some(Value::String(text)) => words_in_str(text),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .map(words_in_str)
                    .unwrap_or(0)
            })
            .sum(),
        _ => 0,
    }
}

fn words_in_str(text: &str) -> i64 {
    text.split_whitespace().count() as i64
}

fn trim_ascii(line: &[u8]) -> &[u8] {
    let start = line
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .unwrap_or(line.len());
    let end = line
        .iter()
        .rposition(|byte| !byte.is_ascii_whitespace())
        .map(|index| index + 1)
        .unwrap_or(start);
    &line[start..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prepare_preserves_fields_and_requests_usage() {
        let raw = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"temperature":0.2}"#;
        let prepared = prepare_chat_body(raw.as_bytes(), true).unwrap();
        assert!(prepared.stream);
        assert_eq!(prepared.model, "m");
        assert_eq!(prepared.body["temperature"], json!(0.2));
        assert_eq!(
            prepared.body["stream_options"]["include_usage"],
            json!(true)
        );

        let plain = prepare_chat_body(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
            true,
        )
        .unwrap();
        assert!(!plain.stream);
        assert!(plain.body.get("stream_options").is_none());
        assert!(prepare_chat_body(br#"{"model":"m"}"#, true).is_err());
    }

    #[test]
    fn output_cap_lowers_only_a_higher_ceiling() {
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 500,
            "tools": [{"type": "function", "function": {"name": "lookup"}}]
        });
        cap_output_tokens(&mut body, 40);
        assert_eq!(body["max_tokens"], json!(40));
        assert_eq!(body["tools"][0]["function"]["name"], "lookup");

        let mut smaller = json!({"max_tokens": 2});
        cap_output_tokens(&mut smaller, 40);
        assert_eq!(smaller["max_tokens"], json!(2));

        let mut open = json!({"model": "m"});
        cap_output_tokens(&mut open, 15);
        assert_eq!(open["max_tokens"], json!(15));

        let mut completion = json!({"max_completion_tokens": 90});
        cap_output_tokens(&mut completion, 15);
        assert_eq!(completion["max_completion_tokens"], json!(15));
        assert!(completion.get("max_tokens").is_none());
    }

    #[test]
    fn embedding_body_requires_model_and_input() {
        let prepared = prepare_embedding_body(
            br#"{"model":"embed","input":"hello","encoding_format":"float"}"#,
        )
        .unwrap();
        assert_eq!(prepared.model, "embed");
        assert_eq!(prepared.body["encoding_format"], json!("float"));
        assert!(prepare_embedding_body(br#"{"model":"embed"}"#).is_err());
    }

    #[test]
    fn sse_usage_survives_split_chunks() {
        let raw = b"data: {\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":8,\"total_tokens\":17}}\n\ndata: [DONE]\n\n";
        let mut buf = Vec::new();
        let mut usage = None;
        let mut words = 0;
        push_sse(&mut buf, &raw[..10], &mut usage, &mut words);
        assert_eq!(usage, None);
        push_sse(&mut buf, &raw[10..], &mut usage, &mut words);
        assert_eq!(
            usage,
            Some(TokenUsage {
                prompt_tokens: 9,
                completion_tokens: 8,
                reasoning_tokens: None,
            })
        );
    }

    #[test]
    fn usage_splits_reasoning_tokens() {
        let value = json!({
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 64,
                "total_tokens": 84,
                "completion_tokens_details": { "reasoning_tokens": 40 }
            }
        });
        let usage = usage_from_json(&value).unwrap();
        assert_eq!(usage.prompt_tokens, 20);
        assert_eq!(usage.completion_tokens, 64);
        assert_eq!(usage.reasoning_tokens, Some(40));
    }

    #[test]
    fn completion_words_count_content_and_reasoning() {
        let value = json!({
            "choices": [{
                "message": {"content": "two words", "reasoning": "three more words"}
            }]
        });
        assert_eq!(completion_words_from_value(&value), 5);
        let line = "data: {\"choices\":[{\"delta\":{\"content\":\"alpha beta\"}}]}";
        assert_eq!(completion_words_from_sse_line(line), 2);
    }
}
