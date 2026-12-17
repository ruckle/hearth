use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Default)]
pub(crate) struct Metrics {
    pub requests: AtomicU64,
    pub errors: AtomicU64,
    pub queue_timeouts: AtomicU64,
    pub key_queue_timeouts: AtomicU64,
    pub budget_rejections: AtomicU64,
    pub model_denials: AtomicU64,
    pub auth_failures: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub reasoning_tokens: AtomicU64,
    pub estimated_requests: AtomicU64,
    pub in_flight: AtomicU64,
}

impl Metrics {
    pub(crate) fn render(&self) -> String {
        let mut out = String::new();
        counter(
            &mut out,
            "hearth_requests_total",
            "Model attempts completed by the gateway.",
            self.requests.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_request_errors_total",
            "Model attempts that finished with an HTTP error.",
            self.errors.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_queue_timeouts_total",
            "Requests rejected because inference capacity stayed full.",
            self.queue_timeouts.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_key_queue_timeouts_total",
            "Requests rejected because a key's concurrency limit stayed full.",
            self.key_queue_timeouts.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_budget_rejections_total",
            "Requests rejected because a key's token budget was spent.",
            self.budget_rejections.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_model_denials_total",
            "Requests rejected because the key may not call that model.",
            self.model_denials.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_auth_failures_total",
            "Requests rejected for a missing or unknown API key.",
            self.auth_failures.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_prompt_tokens_total",
            "Prompt tokens reported by completed attempts.",
            self.prompt_tokens.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_completion_tokens_total",
            "Completion tokens reported by completed attempts.",
            self.completion_tokens.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_reasoning_tokens_total",
            "Reasoning tokens reported inside completed completions.",
            self.reasoning_tokens.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "hearth_estimated_requests_total",
            "Completed calls billed from a local estimate because the backend omitted usage.",
            self.estimated_requests.load(Ordering::Relaxed),
        );
        gauge(
            &mut out,
            "hearth_in_flight",
            "Requests currently admitted to a model.",
            self.in_flight.load(Ordering::Relaxed),
        );
        out
    }
}

fn counter(out: &mut String, name: &str, help: &str, value: u64) {
    out.push_str(&format!(
        "# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}\n"
    ));
}

fn gauge(out: &mut String, name: &str, help: &str, value: u64) {
    out.push_str(&format!(
        "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {value}\n"
    ));
}
