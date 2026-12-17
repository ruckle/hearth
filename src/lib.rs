//! Private OpenAI-compatible inference gateway.

mod admission;
mod config;
mod db;
mod handlers;
mod metrics;
mod openai;
mod rng;

pub use config::Config;
pub use db::{CreatedKey, Database, KeyPolicy, KeyRecord, RevokeOutcome, UsageLine};

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

#[derive(Clone)]
pub(crate) struct AppState {
    pub config: Arc<Config>,
    pub db: Arc<Database>,
    pub http: reqwest::Client,
    pub admission: Arc<admission::AdmissionControl>,
    pub key_slots: Arc<admission::KeySlots>,
    pub metrics: Arc<metrics::Metrics>,
}

impl AppState {
    fn try_new(config: Config, db: Arc<Database>) -> anyhow::Result<Self> {
        let request_timeout = Duration::from_secs(config.request_timeout_secs);
        let connect_timeout = request_timeout.min(Duration::from_secs(10));
        let http = reqwest::Client::builder()
            .timeout(request_timeout)
            .connect_timeout(connect_timeout)
            .user_agent("hearth/0.1.0")
            .build()?;
        let admission = Arc::new(admission::AdmissionControl::new(
            config.max_in_flight,
            Duration::from_millis(config.queue_timeout_ms),
        ));
        Ok(Self {
            config: Arc::new(config),
            db,
            http,
            admission,
            key_slots: Arc::new(admission::KeySlots::new()),
            metrics: Arc::new(metrics::Metrics::default()),
        })
    }
}

pub struct Server {
    pub addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl Server {
    pub async fn shutdown(mut self) {
        self.signal_shutdown();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }

    fn signal_shutdown(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.signal_shutdown();
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

pub(crate) async fn spawn(config: Config) -> anyhow::Result<Server> {
    let db = Arc::new(Database::open(&config.db_path())?);
    let listener = TcpListener::bind(&config.bind).await?;
    let addr = listener.local_addr()?;
    let state = AppState::try_new(config, db)?;
    let app = handlers::router(state);
    let (tx, rx) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });
    Ok(Server {
        addr,
        shutdown: Some(tx),
        task: Some(task),
    })
}

pub async fn serve(config: Config) -> anyhow::Result<()> {
    let upstream = config.upstream.clone();
    let max_in_flight = config.max_in_flight;
    let routes = config.models.len();
    let server = spawn(config).await?;
    tracing::info!(%server.addr, %upstream, max_in_flight, routes, "listening");
    shutdown_signal().await;
    tracing::info!("shutting down");
    server.shutdown().await;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("install terminate handler");
        tokio::select! {
            _ = ctrl_c => {}
            _ = terminate.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        ctrl_c.await;
    }
}

#[cfg(test)]
mod tests;
