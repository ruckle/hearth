use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelRoute {
    pub name: String,
    pub upstream: Option<String>,
    pub upstream_model: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedRoute {
    pub upstream: String,
    pub upstream_model: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RouteError {
    NotFound,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub(crate) bind: String,
    /// Prometheus metrics. A different port from `bind`.
    pub(crate) metrics_bind: String,
    pub(crate) upstream: String,
    pub(crate) upstream_api_key: Option<String>,
    pub(crate) max_in_flight: usize,
    pub(crate) queue_timeout_ms: u64,
    pub(crate) request_timeout_secs: u64,
    pub(crate) data_dir: String,
    pub(crate) force_include_usage: bool,
    pub(crate) mock_latency_ms: u64,
    /// When empty, every model name is forwarded to `upstream`.
    /// When set, only these names are accepted.
    pub(crate) models: Vec<ModelRoute>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8080".to_string(),
            metrics_bind: "127.0.0.1:9090".to_string(),
            upstream: "mock".to_string(),
            upstream_api_key: None,
            max_in_flight: 8,
            queue_timeout_ms: 60_000,
            request_timeout_secs: 600,
            data_dir: "./data".to_string(),
            force_include_usage: true,
            mock_latency_ms: 0,
            models: Vec::new(),
        }
    }
}

impl Config {
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let Some(path) = resolve_path(path)? else {
            return Self::default().validated();
        };
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let config: Self =
            toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        config.validated()
    }

    pub(crate) fn is_mock(&self) -> bool {
        Self::is_mock_upstream(&self.upstream)
    }

    pub(crate) fn is_mock_upstream(upstream: &str) -> bool {
        upstream.eq_ignore_ascii_case("mock") || upstream.to_ascii_lowercase().starts_with("mock:")
    }

    pub(crate) fn resolve_model(&self, name: &str) -> Result<ResolvedRoute, RouteError> {
        if self.models.is_empty() {
            return Ok(ResolvedRoute {
                upstream: self.upstream.clone(),
                upstream_model: name.to_string(),
            });
        }
        let Some(route) = self.models.iter().find(|route| route.name == name) else {
            return Err(RouteError::NotFound);
        };
        Ok(ResolvedRoute {
            upstream: route
                .upstream
                .clone()
                .unwrap_or_else(|| self.upstream.clone()),
            upstream_model: route
                .upstream_model
                .clone()
                .unwrap_or_else(|| route.name.clone()),
        })
    }

    pub fn db_path(&self) -> PathBuf {
        PathBuf::from(&self.data_dir).join("hearth.db")
    }

    fn validated(mut self) -> anyhow::Result<Self> {
        if self.max_in_flight == 0 {
            anyhow::bail!("max_in_flight must be at least 1");
        }
        if self.queue_timeout_ms == 0 {
            anyhow::bail!("queue_timeout_ms must be at least 1");
        }
        if self.request_timeout_secs == 0 {
            anyhow::bail!("request_timeout_secs must be at least 1");
        }

        self.bind = self.bind.trim().to_string();
        if self.bind.is_empty() {
            anyhow::bail!("bind must not be empty");
        }
        self.metrics_bind = self.metrics_bind.trim().to_string();
        if self.metrics_bind.is_empty() {
            anyhow::bail!("metrics_bind must not be empty");
        }
        if same_nonzero_port(&self.bind, &self.metrics_bind) {
            anyhow::bail!("metrics_bind must use a different port from bind");
        }

        self.upstream = normalize_upstream(&self.upstream)?;
        let mut seen = HashSet::new();
        for route in &mut self.models {
            route.name = route.name.trim().to_string();
            if route.name.is_empty() || route.name.len() > 128 {
                anyhow::bail!("model route name must be 1 to 128 characters");
            }
            if !seen.insert(route.name.clone()) {
                anyhow::bail!("duplicate model route {}", route.name);
            }
            if let Some(upstream) = route.upstream.as_mut() {
                *upstream = normalize_upstream(upstream)?;
            }
            if let Some(model) = route.upstream_model.as_mut() {
                *model = model.trim().to_string();
                if model.is_empty() || model.len() > 128 {
                    anyhow::bail!("upstream_model must be 1 to 128 characters");
                }
            }
        }

        self.upstream_api_key = self
            .upstream_api_key
            .take()
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());

        self.data_dir = self.data_dir.trim().to_string();
        if self.data_dir.is_empty() {
            anyhow::bail!("data_dir must not be empty");
        }
        Ok(self)
    }
}

fn same_nonzero_port(left: &str, right: &str) -> bool {
    match (left.rsplit_once(':'), right.rsplit_once(':')) {
        (Some((_, left_port)), Some((_, right_port))) => {
            left_port == right_port && left_port != "0" && !left_port.is_empty()
        }
        _ => false,
    }
}

fn normalize_upstream(raw: &str) -> anyhow::Result<String> {
    let upstream = raw.trim().trim_end_matches('/').to_string();
    if upstream.is_empty() {
        anyhow::bail!("upstream must not be empty");
    }
    if !Config::is_mock_upstream(&upstream)
        && !(upstream.starts_with("http://") || upstream.starts_with("https://"))
    {
        anyhow::bail!("upstream must be \"mock\" or an http(s) URL");
    }
    Ok(upstream)
}

fn resolve_path(path: Option<&Path>) -> anyhow::Result<Option<PathBuf>> {
    if let Some(path) = path {
        if !path.exists() {
            anyhow::bail!("config file {} does not exist", path.display());
        }
        return Ok(Some(path.to_path_buf()));
    }
    let default = PathBuf::from("hearth.toml");
    if default.exists() {
        Ok(Some(default))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_toml_and_applies_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hearth.toml");
        std::fs::write(
            &path,
            r#"
            bind = "0.0.0.0:9000"
            upstream = "http://127.0.0.1:11434/v1/"
            max_in_flight = 2
            "#,
        )
        .unwrap();

        let config = Config::load(Some(&path)).unwrap();
        assert_eq!(config.bind, "0.0.0.0:9000");
        assert_eq!(config.metrics_bind, "127.0.0.1:9090");
        assert_eq!(config.upstream, "http://127.0.0.1:11434/v1");
        assert_eq!(config.max_in_flight, 2);
        assert_eq!(config.queue_timeout_ms, 60_000);
        assert!(config.force_include_usage);
        assert!(!config.is_mock());
        assert!(config.models.is_empty());
    }

    #[test]
    fn routes_are_closed_when_configured() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hearth.toml");
        std::fs::write(
            &path,
            r#"
            upstream = "mock"
            [[models]]
            name = "cheap"
            upstream = "http://127.0.0.1:11434/v1/"
            upstream_model = "qwen3:8b"
            [[models]]
            name = "local"
            "#,
        )
        .unwrap();
        let config = Config::load(Some(&path)).unwrap();
        let cheap = config.resolve_model("cheap").unwrap();
        assert_eq!(cheap.upstream, "http://127.0.0.1:11434/v1");
        assert_eq!(cheap.upstream_model, "qwen3:8b");
        let local = config.resolve_model("local").unwrap();
        assert_eq!(local.upstream, "mock");
        assert_eq!(local.upstream_model, "local");
        assert!(config.resolve_model("other").is_err());

        let duplicate = dir.path().join("dup.toml");
        std::fs::write(
            &duplicate,
            "[[models]]\nname = \"a\"\n[[models]]\nname = \"a\"\n",
        )
        .unwrap();
        assert!(Config::load(Some(&duplicate)).is_err());
    }

    #[test]
    fn rejects_unknown_fields_and_zero_capacity() {
        let dir = tempfile::tempdir().unwrap();
        let unknown = dir.path().join("unknown.toml");
        std::fs::write(&unknown, "upstream = \"mock\"\nextra = 1\n").unwrap();
        assert!(Config::load(Some(&unknown)).is_err());

        let zero = dir.path().join("zero.toml");
        std::fs::write(&zero, "max_in_flight = 0\n").unwrap();
        assert!(Config::load(Some(&zero)).is_err());

        let shared = dir.path().join("shared.toml");
        std::fs::write(
            &shared,
            "bind = \"127.0.0.1:8080\"\nmetrics_bind = \"127.0.0.1:8080\"\n",
        )
        .unwrap();
        assert!(Config::load(Some(&shared)).is_err());
    }
}
