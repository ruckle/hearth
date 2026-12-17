//! Private OpenAI-compatible inference gateway.

mod admission;
mod config;
mod db;
mod handlers;
mod metrics;
mod openai;
mod rng;

pub use config::Config;
pub use db::{CreatedKey, Database, KeyPolicy, KeyRecord, RevokeOutcome, UsageLine, usage_csv};

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::sync::watch;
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
    pub metrics_addr: SocketAddr,
    shutdown: Option<watch::Sender<bool>>,
    tasks: Vec<JoinHandle<()>>,
}

impl Server {
    pub async fn shutdown(mut self) {
        self.signal_shutdown();
        for task in self.tasks.drain(..) {
            let _ = task.await;
        }
    }

    fn signal_shutdown(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(true);
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.signal_shutdown();
        for task in self.tasks.drain(..) {
            task.abort();
        }
    }
}

pub(crate) async fn spawn(config: Config) -> anyhow::Result<Server> {
    let db = Arc::new(Database::open(&config.db_path())?);
    let listener = TcpListener::bind(&config.bind).await?;
    let addr = listener.local_addr()?;
    let metrics_listener = TcpListener::bind(&config.metrics_bind).await?;
    let metrics_addr = metrics_listener.local_addr()?;
    let state = AppState::try_new(config, db)?;
    let app = handlers::api_router(state.clone());
    let metrics = handlers::metrics_router(state);
    let (tx, rx) = watch::channel(false);
    let mut api_rx = rx.clone();
    let mut metrics_rx = rx.clone();
    let api_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = api_rx.wait_for(|stop| *stop).await;
            })
            .await;
    });
    let metrics_task = tokio::spawn(async move {
        let _ = axum::serve(metrics_listener, metrics)
            .with_graceful_shutdown(async move {
                let _ = metrics_rx.wait_for(|stop| *stop).await;
            })
            .await;
    });
    Ok(Server {
        addr,
        metrics_addr,
        shutdown: Some(tx),
        tasks: vec![api_task, metrics_task],
    })
}

pub async fn serve(config: Config) -> anyhow::Result<()> {
    let upstream = config.upstream.clone();
    let max_in_flight = config.max_in_flight;
    let routes = config.models.len();
    let server = spawn(config).await?;
    tracing::info!(
        %server.addr,
        metrics = %server.metrics_addr,
        %upstream,
        max_in_flight,
        routes,
        "listening"
    );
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
