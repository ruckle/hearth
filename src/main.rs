use std::path::PathBuf;

use clap::{Parser, Subcommand};

use hearth::{Config, Database, KeyPolicy, RevokeOutcome, serve, usage_csv};

#[derive(Parser)]
#[command(
    name = "hearth",
    version,
    about = "Private OpenAI-compatible inference gateway"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Listen for OpenAI-compatible API requests
    Serve {
        /// Path to hearth.toml. Defaults to ./hearth.toml when that file exists.
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Create, list, and revoke API keys
    Keys {
        #[command(subcommand)]
        command: KeyCommands,
    },
    /// Print token usage by API key
    Usage {
        /// Path to hearth.toml. Defaults to ./hearth.toml when that file exists.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Print recent calls with request id, day, and reasoning tokens
        #[arg(long)]
        events: bool,
        /// Write the most recent calls as CSV on stdout
        #[arg(long)]
        csv: bool,
    },
}

#[derive(Subcommand)]
enum KeyCommands {
    /// Create a key. The secret is printed once.
    Create {
        #[arg(long)]
        config: Option<PathBuf>,
        /// Name stored beside the key
        #[arg(long)]
        name: String,
        /// How many generations this key may run at once
        #[arg(long)]
        max_in_flight: Option<u32>,
        /// Prompt plus completion tokens this key may spend. Further calls are rejected.
        #[arg(long)]
        token_budget: Option<i64>,
        /// Model this key may call. Repeat to allow more than one. Omit to allow every model.
        #[arg(long = "model")]
        models: Vec<String>,
    },
    /// Change the concurrency limit or token budget for a key
    Limit {
        #[arg(long)]
        config: Option<PathBuf>,
        prefix: String,
        #[arg(long)]
        max_in_flight: Option<u32>,
        #[arg(long)]
        token_budget: Option<i64>,
    },
    /// Replace the models a key may call
    Allow {
        #[arg(long)]
        config: Option<PathBuf>,
        prefix: String,
        /// Model to allow. Repeat for more than one.
        #[arg(long = "model")]
        models: Vec<String>,
        /// Remove the allowlist so the key may call every model
        #[arg(long)]
        clear: bool,
    },
    /// List keys and their status
    List {
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Revoke a key by prefix or by the full secret
    Revoke {
        #[arg(long)]
        config: Option<PathBuf>,
        prefix: String,
    },
}

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

async fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Serve { config } => {
            init_tracing();
            let config = Config::load(config.as_deref())?;
            serve(config).await?;
        }
        Commands::Keys { command } => match command {
            KeyCommands::Create {
                config,
                name,
                max_in_flight,
                token_budget,
                models,
            } => {
                let (_config, db) = open_db(config)?;
                let created = db.create_key(
                    &name,
                    KeyPolicy {
                        max_in_flight,
                        token_budget,
                        models: optional_models(models),
                    },
                )?;
                println!("{}", created.secret);
                eprintln!("prefix: {}", created.prefix);
                eprintln!("Store this key now. It will not be shown again.");
            }
            KeyCommands::Limit {
                config,
                prefix,
                max_in_flight,
                token_budget,
            } => {
                let (_config, db) = open_db(config)?;
                let prefix = db.set_limits(&prefix, max_in_flight, token_budget)?;
                println!("updated {prefix}");
            }
            KeyCommands::Allow {
                config,
                prefix,
                models,
                clear,
            } => {
                let (_config, db) = open_db(config)?;
                if clear == !models.is_empty() {
                    anyhow::bail!("pass --model or --clear");
                }
                let models = if clear { None } else { Some(models) };
                let prefix = db.set_models(&prefix, models)?;
                println!("updated {prefix}");
            }
            KeyCommands::List { config } => {
                let (_config, db) = open_db(config)?;
                print_keys(&db.list_keys()?, false);
            }
            KeyCommands::Revoke { config, prefix } => {
                let (_config, db) = open_db(config)?;
                match db.revoke(&prefix)? {
                    RevokeOutcome::Revoked { prefix } => println!("revoked {prefix}"),
                    RevokeOutcome::AlreadyRevoked { prefix } => {
                        anyhow::bail!("key {prefix} is already revoked")
                    }
                    RevokeOutcome::NotFound => anyhow::bail!("no key matches {}", safe_id(&prefix)),
                    RevokeOutcome::Ambiguous => {
                        anyhow::bail!("prefix {} matches more than one key", safe_id(&prefix))
                    }
                }
            }
        },
        Commands::Usage {
            config,
            events,
            csv,
        } => {
            let (_config, db) = open_db(config)?;
            if csv {
                print!("{}", usage_csv(&db.recent_events(10_000)?));
            } else if events {
                print_events(&db.recent_events(50)?);
            } else {
                print_keys(&db.list_keys()?, true);
            }
        }
    }
    Ok(())
}

fn open_db(config: Option<PathBuf>) -> anyhow::Result<(Config, Database)> {
    let config = Config::load(config.as_deref())?;
    let db = Database::open(&config.db_path())?;
    Ok((config, db))
}

fn print_keys(keys: &[hearth::KeyRecord], with_usage: bool) {
    if keys.is_empty() {
        println!("no keys yet");
        return;
    }
    if with_usage {
        println!(
            "{:<12} {:<16} {:>8} {:>8} {:>10} {:>10} {:>9}  STATUS",
            "PREFIX", "NAME", "REQUESTS", "PROMPT", "COMPLETION", "REASONING", "ESTIMATED"
        );
    } else {
        println!(
            "{:<12} {:<16} {:>10} {:>12}  {:<24} STATUS",
            "PREFIX", "NAME", "IN_FLIGHT", "BUDGET", "MODELS"
        );
    }
    for key in keys {
        let status = if key.revoked_at.is_some() {
            "revoked"
        } else {
            "active"
        };
        if with_usage {
            println!(
                "{:<12} {:<16} {:>8} {:>8} {:>10} {:>10} {:>9}  {status}",
                key.prefix,
                key.name,
                key.requests,
                key.prompt_tokens,
                key.completion_tokens,
                key.reasoning_tokens,
                key.estimated_requests
            );
        } else {
            println!(
                "{:<12} {:<16} {:>10} {:>12}  {:<24} {status}",
                key.prefix,
                key.name,
                blank(key.max_in_flight),
                blank(key.token_budget),
                models_label(&key.models)
            );
        }
    }
}

fn print_events(lines: &[hearth::UsageLine]) {
    if lines.is_empty() {
        println!("no usage yet");
        return;
    }
    println!(
        "{:<12} {:<12} {:<18} {:<16} {:>8} {:>10} {:>10} {:>9} {:>6}",
        "DAY",
        "PREFIX",
        "REQUEST",
        "MODEL",
        "PROMPT",
        "COMPLETION",
        "REASONING",
        "ESTIMATED",
        "STATUS"
    );
    for line in lines {
        println!(
            "{:<12} {:<12} {:<18} {:<16} {:>8} {:>10} {:>10} {:>9} {:>6}",
            line.day,
            line.prefix,
            line.request_id,
            line.model.as_deref().unwrap_or("-"),
            blank(line.prompt_tokens),
            blank(line.completion_tokens),
            blank(line.reasoning_tokens),
            if line.estimated { "yes" } else { "-" },
            line.status
        );
    }
}

fn optional_models(models: Vec<String>) -> Option<Vec<String>> {
    if models.is_empty() {
        None
    } else {
        Some(models)
    }
}

fn models_label(models: &Option<Vec<String>>) -> String {
    match models {
        Some(names) => names.join(","),
        None => "-".to_string(),
    }
}

fn blank(value: Option<i64>) -> String {
    value
        .map(|item| item.to_string())
        .unwrap_or_else(|| "-".into())
}

fn safe_id(token: &str) -> String {
    if token.starts_with("hk_") && token.len() > 20 {
        token.chars().take(11).collect()
    } else {
        token.to_string()
    }
}

fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("hearth=info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}
