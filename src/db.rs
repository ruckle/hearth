use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};

use crate::rng::random_hex;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyPolicy {
    pub max_in_flight: Option<u32>,
    pub token_budget: Option<i64>,
    /// `None` allows every model. `Some` is the only set of names this key may call.
    pub models: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub(crate) struct ApiKey {
    pub id: i64,
    pub prefix: String,
    pub max_in_flight: Option<u32>,
    pub token_budget: Option<i64>,
    pub models: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct CreatedKey {
    pub prefix: String,
    pub secret: String,
}

#[derive(Debug, Clone)]
pub struct KeyRecord {
    pub id: i64,
    pub name: String,
    pub prefix: String,
    pub created_at: String,
    pub revoked_at: Option<String>,
    pub max_in_flight: Option<i64>,
    pub token_budget: Option<i64>,
    pub models: Option<Vec<String>>,
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub reasoning_tokens: i64,
    pub estimated_requests: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UsageDay {
    pub day: String,
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub reasoning_tokens: i64,
    pub estimated_requests: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageLine {
    pub prefix: String,
    pub request_id: String,
    pub day: String,
    pub model: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub reasoning_tokens: Option<i64>,
    pub estimated: bool,
    pub status: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevokeOutcome {
    Revoked { prefix: String },
    AlreadyRevoked { prefix: String },
    NotFound,
    Ambiguous,
}

#[derive(Debug, Clone)]
pub(crate) struct UsageTotals {
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub reasoning_tokens: i64,
    pub estimated_requests: i64,
}

#[derive(Debug, Clone)]
pub(crate) struct UsageEvent {
    pub key_id: i64,
    pub request_id: String,
    pub requested_at: chrono::DateTime<chrono::Utc>,
    pub model: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub reasoning_tokens: Option<i64>,
    pub estimated: bool,
    pub latency_ms: i64,
    pub status: u16,
    pub stream: bool,
}

pub struct Database {
    conn: Mutex<Connection>,
}

impl Database {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        let _: String = conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0))?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS api_keys (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                prefix TEXT NOT NULL,
                created_at TEXT NOT NULL,
                revoked_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_api_keys_prefix ON api_keys(prefix);
            CREATE TABLE IF NOT EXISTS usage_events (
                id INTEGER PRIMARY KEY,
                key_id INTEGER NOT NULL REFERENCES api_keys(id),
                requested_at TEXT NOT NULL,
                model TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                latency_ms INTEGER NOT NULL,
                status INTEGER NOT NULL,
                stream INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_usage_key_time
                ON usage_events(key_id, requested_at);
            ",
        )?;
        migrate(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn create_key(&self, name: &str, mut policy: KeyPolicy) -> anyhow::Result<CreatedKey> {
        let name = name.trim();
        if name.is_empty() {
            anyhow::bail!("key name must not be empty");
        }
        if name.len() > 64 {
            anyhow::bail!("key name must be 64 characters or fewer");
        }
        validate_policy(&mut policy)?;
        let models_json = models_json(policy.models.as_ref())?;

        for _ in 0..5 {
            let secret = format!("hk_{}", random_hex(24));
            let prefix = secret[..11].to_string();
            let hash = hash_key(&secret);
            let now = chrono::Utc::now().to_rfc3339();
            let conn = self.lock()?;
            let taken: i64 = conn.query_row(
                "SELECT COUNT(*) FROM api_keys WHERE prefix = ?1",
                params![prefix],
                |row| row.get(0),
            )?;
            if taken > 0 {
                continue;
            }
            conn.execute(
                "INSERT INTO api_keys (
                    name, key_hash, prefix, created_at, max_in_flight, token_budget, models
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    name,
                    hash,
                    prefix,
                    now,
                    policy.max_in_flight.map(i64::from),
                    policy.token_budget,
                    models_json,
                ],
            )?;
            return Ok(CreatedKey { prefix, secret });
        }
        anyhow::bail!("could not allocate a unique key prefix");
    }

    pub(crate) fn authenticate(&self, secret: &str) -> anyhow::Result<Option<ApiKey>> {
        let hash = hash_key(secret);
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, prefix, max_in_flight, token_budget, models
             FROM api_keys WHERE key_hash = ?1 AND revoked_at IS NULL",
        )?;
        let key = stmt
            .query_row(params![hash], |row| {
                let max_in_flight: Option<i64> = row.get(2)?;
                let models: Option<String> = row.get(4)?;
                Ok(ApiKey {
                    id: row.get(0)?,
                    prefix: row.get(1)?,
                    max_in_flight: max_in_flight.and_then(|value| u32::try_from(value).ok()),
                    token_budget: row.get(3)?,
                    models: parse_models(models)?,
                })
            })
            .optional()?;
        Ok(key)
    }

    pub fn list_keys(&self) -> anyhow::Result<Vec<KeyRecord>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "
            SELECT k.id, k.name, k.prefix, k.created_at, k.revoked_at,
                   k.max_in_flight, k.token_budget, k.models,
                   COUNT(u.id),
                   CAST(COALESCE(SUM(u.prompt_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(u.completion_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(u.reasoning_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(u.estimated), 0) AS INTEGER)
            FROM api_keys k
            LEFT JOIN usage_events u ON u.key_id = k.id
            GROUP BY k.id, k.name, k.prefix, k.created_at, k.revoked_at,
                     k.max_in_flight, k.token_budget, k.models
            ORDER BY k.id
            ",
        )?;
        let rows = stmt.query_map([], |row| {
            let models: Option<String> = row.get(7)?;
            Ok(KeyRecord {
                id: row.get(0)?,
                name: row.get(1)?,
                prefix: row.get(2)?,
                created_at: row.get(3)?,
                revoked_at: row.get(4)?,
                max_in_flight: row.get(5)?,
                token_budget: row.get(6)?,
                models: parse_models(models)?,
                requests: row.get(8)?,
                prompt_tokens: row.get(9)?,
                completion_tokens: row.get(10)?,
                reasoning_tokens: row.get(11)?,
                estimated_requests: row.get(12)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn revoke(&self, prefix_or_secret: &str) -> anyhow::Result<RevokeOutcome> {
        let token = prefix_or_secret.trim();
        if token.is_empty() {
            return Ok(RevokeOutcome::NotFound);
        }
        let by_secret = token.starts_with("hk_") && token.len() > 20;
        let param = if by_secret {
            hash_key(token)
        } else {
            token.to_string()
        };
        let sql = if by_secret {
            "SELECT prefix, revoked_at IS NOT NULL FROM api_keys WHERE key_hash = ?1"
        } else {
            "SELECT prefix, revoked_at IS NOT NULL FROM api_keys WHERE prefix = ?1"
        };

        let conn = self.lock()?;
        let hits = {
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map(params![param], |row| {
                let revoked: i64 = row.get(1)?;
                Ok((row.get::<_, String>(0)?, revoked != 0))
            })?;
            rows.collect::<Result<Vec<(String, bool)>, _>>()?
        };

        match hits.as_slice() {
            [] => Ok(RevokeOutcome::NotFound),
            [(prefix, true)] => Ok(RevokeOutcome::AlreadyRevoked {
                prefix: prefix.clone(),
            }),
            [(prefix, false)] => {
                let now = chrono::Utc::now().to_rfc3339();
                conn.execute(
                    "UPDATE api_keys SET revoked_at = ?1 WHERE prefix = ?2 AND revoked_at IS NULL",
                    params![now, prefix],
                )?;
                Ok(RevokeOutcome::Revoked {
                    prefix: prefix.clone(),
                })
            }
            _ => Ok(RevokeOutcome::Ambiguous),
        }
    }

    pub fn set_limits(
        &self,
        prefix: &str,
        max_in_flight: Option<u32>,
        token_budget: Option<i64>,
    ) -> anyhow::Result<String> {
        if max_in_flight.is_none() && token_budget.is_none() {
            anyhow::bail!("set max_in_flight, token_budget, or both");
        }
        validate_policy(&mut KeyPolicy {
            max_in_flight,
            token_budget,
            models: None,
        })?;
        let prefix = prefix.trim();
        let conn = self.lock()?;
        let matches: i64 = conn.query_row(
            "SELECT COUNT(*) FROM api_keys WHERE prefix = ?1",
            params![prefix],
            |row| row.get(0),
        )?;
        match matches {
            0 => anyhow::bail!("no key matches {prefix}"),
            1 => {}
            _ => anyhow::bail!("prefix {prefix} matches more than one key"),
        }
        if let Some(limit) = max_in_flight {
            conn.execute(
                "UPDATE api_keys SET max_in_flight = ?1 WHERE prefix = ?2",
                params![i64::from(limit), prefix],
            )?;
        }
        if let Some(budget) = token_budget {
            conn.execute(
                "UPDATE api_keys SET token_budget = ?1 WHERE prefix = ?2",
                params![budget, prefix],
            )?;
        }
        Ok(prefix.to_string())
    }

    pub fn set_models(&self, prefix: &str, models: Option<Vec<String>>) -> anyhow::Result<String> {
        let mut policy = KeyPolicy {
            models,
            ..KeyPolicy::default()
        };
        validate_policy(&mut policy)?;
        let models_json = models_json(policy.models.as_ref())?;
        let prefix = prefix.trim();
        let conn = self.lock()?;
        let matches: i64 = conn.query_row(
            "SELECT COUNT(*) FROM api_keys WHERE prefix = ?1",
            params![prefix],
            |row| row.get(0),
        )?;
        match matches {
            0 => anyhow::bail!("no key matches {prefix}"),
            1 => {}
            _ => anyhow::bail!("prefix {prefix} matches more than one key"),
        }
        conn.execute(
            "UPDATE api_keys SET models = ?1 WHERE prefix = ?2",
            params![models_json, prefix],
        )?;
        Ok(prefix.to_string())
    }

    pub(crate) fn record_usage(&self, event: &UsageEvent) -> anyhow::Result<()> {
        let requested_at = event.requested_at.to_rfc3339();
        let day = event.requested_at.format("%Y-%m-%d").to_string();
        let conn = self.lock()?;
        conn.execute(
            "
            INSERT INTO usage_events (
                key_id, request_id, requested_at, day, model, prompt_tokens,
                completion_tokens, reasoning_tokens, estimated, latency_ms, status, stream
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
            ",
            params![
                event.key_id,
                event.request_id,
                requested_at,
                day,
                event.model,
                event.prompt_tokens,
                event.completion_tokens,
                event.reasoning_tokens,
                i64::from(u8::from(event.estimated)),
                event.latency_ms,
                i64::from(event.status),
                i64::from(u8::from(event.stream)),
            ],
        )?;
        Ok(())
    }

    pub(crate) fn usage_for_key(
        &self,
        key_id: i64,
        since: Option<&str>,
    ) -> anyhow::Result<UsageTotals> {
        let conn = self.lock()?;
        let (requests, prompt_tokens, completion_tokens, reasoning_tokens, estimated_requests) =
            conn.query_row(
                "
            SELECT COUNT(*),
                   CAST(COALESCE(SUM(prompt_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(completion_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(reasoning_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(estimated), 0) AS INTEGER)
            FROM usage_events
            WHERE key_id = ?1 AND (?2 IS NULL OR requested_at >= ?2)
            ",
                params![key_id, since],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                    ))
                },
            )?;
        Ok(UsageTotals {
            requests,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            estimated_requests,
        })
    }

    pub(crate) fn tokens_used(&self, key_id: i64) -> anyhow::Result<i64> {
        let conn = self.lock()?;
        conn.query_row(
            "
            SELECT CAST(
                COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0)
                AS INTEGER
            )
            FROM usage_events
            WHERE key_id = ?1
            ",
            params![key_id],
            |row| row.get(0),
        )
        .map_err(Into::into)
    }

    pub(crate) fn days_for_key(
        &self,
        key_id: i64,
        since: Option<&str>,
    ) -> anyhow::Result<Vec<UsageDay>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "
            SELECT COALESCE(day, substr(requested_at, 1, 10)),
                   COUNT(*),
                   CAST(COALESCE(SUM(prompt_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(completion_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(reasoning_tokens), 0) AS INTEGER),
                   CAST(COALESCE(SUM(estimated), 0) AS INTEGER)
            FROM usage_events
            WHERE key_id = ?1 AND (?2 IS NULL OR requested_at >= ?2)
            GROUP BY 1
            ORDER BY 1
            ",
        )?;
        let rows = stmt.query_map(params![key_id, since], |row| {
            Ok(UsageDay {
                day: row.get(0)?,
                requests: row.get(1)?,
                prompt_tokens: row.get(2)?,
                completion_tokens: row.get(3)?,
                reasoning_tokens: row.get(4)?,
                estimated_requests: row.get(5)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn recent_events(&self, limit: i64) -> anyhow::Result<Vec<UsageLine>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "
            SELECT k.prefix,
                   COALESCE(u.request_id, ''),
                   COALESCE(u.day, substr(u.requested_at, 1, 10)),
                   u.model,
                   u.prompt_tokens,
                   u.completion_tokens,
                   u.reasoning_tokens,
                   u.estimated,
                   u.status
            FROM usage_events u
            JOIN api_keys k ON k.id = u.key_id
            ORDER BY u.id DESC
            LIMIT ?1
            ",
        )?;
        let rows = stmt.query_map(params![limit], |row| {
            Ok(UsageLine {
                prefix: row.get(0)?,
                request_id: row.get(1)?,
                day: row.get(2)?,
                model: row.get(3)?,
                prompt_tokens: row.get(4)?,
                completion_tokens: row.get(5)?,
                reasoning_tokens: row.get(6)?,
                estimated: row.get::<_, i64>(7)? != 0,
                status: row.get(8)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    fn lock(&self) -> anyhow::Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow::anyhow!("database lock poisoned"))
    }
}

pub fn usage_csv(lines: &[UsageLine]) -> String {
    let mut out = String::from(
        "request_id,day,prefix,model,prompt_tokens,completion_tokens,reasoning_tokens,estimated,status\n",
    );
    for line in lines {
        let fields = [
            csv_cell(&line.request_id),
            csv_cell(&line.day),
            csv_cell(&line.prefix),
            csv_cell(line.model.as_deref().unwrap_or("")),
            csv_cell(&opt_num(line.prompt_tokens)),
            csv_cell(&opt_num(line.completion_tokens)),
            csv_cell(&opt_num(line.reasoning_tokens)),
            csv_cell(if line.estimated { "yes" } else { "no" }),
            csv_cell(&line.status.to_string()),
        ];
        out.push_str(&fields.join(","));
        out.push('\n');
    }
    out
}

fn opt_num(value: Option<i64>) -> String {
    value.map(|item| item.to_string()).unwrap_or_default()
}

fn csv_cell(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

fn hash_key(secret: &str) -> String {
    hex::encode(Sha256::digest(secret.as_bytes()))
}

fn validate_policy(policy: &mut KeyPolicy) -> anyhow::Result<()> {
    if let Some(0) = policy.max_in_flight {
        anyhow::bail!("max_in_flight must be at least 1");
    }
    if let Some(budget) = policy.token_budget
        && budget < 0
    {
        anyhow::bail!("token_budget must be zero or greater");
    }
    policy.models = normalize_models(policy.models.take())?;
    Ok(())
}

fn normalize_models(models: Option<Vec<String>>) -> anyhow::Result<Option<Vec<String>>> {
    let Some(models) = models else {
        return Ok(None);
    };
    if models.is_empty() {
        anyhow::bail!("model allowlist must name at least one model");
    }
    if models.len() > 32 {
        anyhow::bail!("a key may allow at most 32 models");
    }
    let mut names = Vec::with_capacity(models.len());
    for name in models {
        let name = name.trim().to_string();
        if name.is_empty() || name.len() > 128 {
            anyhow::bail!("model name must be 1 to 128 characters");
        }
        if names.iter().any(|existing: &String| existing == &name) {
            anyhow::bail!("model {name} is listed more than once");
        }
        names.push(name);
    }
    Ok(Some(names))
}

fn models_json(models: Option<&Vec<String>>) -> anyhow::Result<Option<String>> {
    models
        .map(serde_json::to_string)
        .transpose()
        .map_err(|err| anyhow::anyhow!("encoding model allowlist: {err}"))
}

fn parse_models(raw: Option<String>) -> rusqlite::Result<Option<Vec<String>>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let names: Vec<String> = serde_json::from_str(&raw).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(err))
    })?;
    Ok(Some(names))
}

fn migrate(conn: &Connection) -> anyhow::Result<()> {
    add_column(conn, "api_keys", "max_in_flight", "INTEGER")?;
    add_column(conn, "api_keys", "token_budget", "INTEGER")?;
    add_column(conn, "api_keys", "models", "TEXT")?;
    add_column(conn, "usage_events", "request_id", "TEXT")?;
    add_column(
        conn,
        "usage_events",
        "estimated",
        "INTEGER NOT NULL DEFAULT 0",
    )?;
    add_column(conn, "usage_events", "day", "TEXT")?;
    add_column(conn, "usage_events", "reasoning_tokens", "INTEGER")?;
    conn.execute(
        "UPDATE usage_events SET day = substr(requested_at, 1, 10) WHERE day IS NULL",
        [],
    )?;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_usage_request_id ON usage_events(request_id)",
        [],
    )?;
    Ok(())
}

fn add_column(conn: &Connection, table: &str, column: &str, decl: &str) -> anyhow::Result<()> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let names = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<Result<Vec<_>, _>>()?;
    if !names.iter().any(|name| name == column) {
        conn.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {column} {decl}"),
            [],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip_and_usage() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("hearth.db")).unwrap();
        let created = db
            .create_key(
                "acme",
                KeyPolicy {
                    max_in_flight: Some(2),
                    token_budget: Some(100),
                    models: Some(vec!["hearth-mock".to_string()]),
                },
            )
            .unwrap();
        assert!(created.secret.starts_with(&created.prefix));

        let authed = db.authenticate(&created.secret).unwrap().unwrap();
        assert_eq!(authed.prefix, created.prefix);
        assert_eq!(authed.max_in_flight, Some(2));
        assert_eq!(authed.token_budget, Some(100));
        assert_eq!(
            authed.models.as_deref(),
            Some(["hearth-mock".to_string()].as_slice())
        );
        assert!(db.authenticate("hk_not-a-real-key").unwrap().is_none());

        let requested_at = chrono::Utc::now();
        db.record_usage(&UsageEvent {
            key_id: authed.id,
            request_id: "req-1".to_string(),
            requested_at,
            model: Some("hearth-mock".to_string()),
            prompt_tokens: Some(3),
            completion_tokens: Some(4),
            reasoning_tokens: Some(2),
            estimated: false,
            latency_ms: 12,
            status: 200,
            stream: false,
        })
        .unwrap();
        let totals = db.usage_for_key(authed.id, None).unwrap();
        assert_eq!(totals.requests, 1);
        assert_eq!(totals.prompt_tokens, 3);
        assert_eq!(totals.completion_tokens, 4);
        assert_eq!(totals.reasoning_tokens, 2);
        assert_eq!(totals.estimated_requests, 0);
        assert_eq!(db.tokens_used(authed.id).unwrap(), 7);
        let days = db.days_for_key(authed.id, None).unwrap();
        assert_eq!(days.len(), 1);
        assert_eq!(days[0].day, requested_at.format("%Y-%m-%d").to_string());
        let lines = db.recent_events(10).unwrap();
        assert_eq!(lines[0].request_id, "req-1");
        assert_eq!(lines[0].reasoning_tokens, Some(2));
        assert!(!lines[0].estimated);
        db.record_usage(&UsageEvent {
            key_id: authed.id,
            request_id: "req-est".to_string(),
            requested_at,
            model: Some("hearth-mock".to_string()),
            prompt_tokens: Some(4),
            completion_tokens: Some(1),
            reasoning_tokens: None,
            estimated: true,
            latency_ms: 8,
            status: 200,
            stream: true,
        })
        .unwrap();
        assert_eq!(db.tokens_used(authed.id).unwrap(), 12);
        let listed = db.list_keys().unwrap();
        assert_eq!(listed[0].estimated_requests, 1);
        assert_eq!(
            listed[0].models.as_deref(),
            Some(["hearth-mock".to_string()].as_slice())
        );
        db.set_models(&created.prefix, None).unwrap();
        let cleared = db.authenticate(&created.secret).unwrap().unwrap();
        assert!(cleared.models.is_none());
        let future = db.usage_for_key(authed.id, Some("2999-01-01")).unwrap();
        assert_eq!(future.requests, 0);

        let outcome = db.revoke(&created.prefix).unwrap();
        assert_eq!(
            outcome,
            RevokeOutcome::Revoked {
                prefix: created.prefix.clone(),
            }
        );
        assert!(db.authenticate(&created.secret).unwrap().is_none());
        assert!(matches!(
            db.revoke(&created.secret).unwrap(),
            RevokeOutcome::AlreadyRevoked { .. }
        ));
        assert_eq!(db.revoke("hk_missing").unwrap(), RevokeOutcome::NotFound);
        assert!(db.create_key("  ", KeyPolicy::default()).is_err());
    }

    #[test]
    fn usage_csv_quotes_model_names() {
        let csv = usage_csv(&[UsageLine {
            prefix: "hk_abc".into(),
            request_id: "req-1".into(),
            day: "2026-12-16".into(),
            model: Some("qwen,8b".into()),
            prompt_tokens: Some(3),
            completion_tokens: None,
            reasoning_tokens: Some(1),
            estimated: true,
            status: 200,
        }]);
        assert!(csv.starts_with(
            "request_id,day,prefix,model,prompt_tokens,completion_tokens,reasoning_tokens,estimated,status\n"
        ));
        assert!(csv.contains("req-1,2026-12-16,hk_abc,\"qwen,8b\",3,,1,yes,200\n"));
    }
}
