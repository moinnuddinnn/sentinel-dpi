mod chain;
mod commands;
mod evidence;
mod policy;
mod types;
mod shadow;

mod cortex_pb {
    tonic::include_proto!("sentinel.cortex.v1");
}
mod pb {
    tonic::include_proto!("sentinel.v1");
}
use anyhow::{Context, Result};
use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{get, post},
};
use ed25519_dalek::{SigningKey, VerifyingKey};
use sqlx::{
    Row,
    sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions},
};
use std::{collections::HashMap, env, fs, path::PathBuf, sync::Arc, time::Duration};
use types::{App, POLICY};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().with_target(false).init();
    let _ = rustls::crypto::ring::default_provider().install_default();
    let data = PathBuf::from(env::var("SENTINEL_STATE").unwrap_or_else(|_| ".state".into()));
    let db = SqlitePoolOptions::new()
        .max_connections(5)
        .connect_with(
            SqliteConnectOptions::new()
                .filename(data.join("state.db"))
                .journal_mode(SqliteJournalMode::Wal)
                .busy_timeout(Duration::from_secs(8))
                .foreign_keys(true),
        )
        .await?;
    let mut keys = HashMap::new();
    for r in sqlx::query("SELECT id,role,pub FROM principals")
        .fetch_all(&db)
        .await?
    {
        let raw: [u8; 32] = hex::decode(r.get::<String, _>("pub"))?
            .try_into()
            .ok()
            .context("wrong key size")?;
        keys.insert(
            r.get::<String, _>("id"),
            (r.get::<String, _>("role"), VerifyingKey::from_bytes(&raw)?),
        );
    }
    let sk: [u8; 32] = hex::decode(fs::read_to_string(data.join("gateway.key"))?.trim())?
        .try_into()
        .ok()
        .context("wrong signing key size")?;
    let signer = SigningKey::from_bytes(&sk);
    anyhow::ensure!(
        keys.get("gateway").context("unprovisioned gateway")?.1 == signer.verifying_key(),
        "gateway key mismatch"
    );
    let model = include_bytes!("../../risk/weights.json");
    let threshold = serde_json::from_slice::<serde_json::Value>(model)?["threshold"]
        .as_f64()
        .context("model threshold")?;
    let risk = tonic::transport::Endpoint::from_shared(
        env::var("RISK_URL").unwrap_or_else(|_| "http://127.0.0.1:50051".into()),
    )?
    .connect_lazy();
    let shadow = shadow::Shadow::start(db.clone()).await;

    let app = App {
        db,
        shadow,
        keys: Arc::new(keys),
        signer: Arc::new(signer),
        policy: Arc::new(POLICY.parse()?),
        policy_hash: types::hash(POLICY),
        model: types::hash(model),
        threshold,
        risk: pb::risk_client::RiskClient::new(risk),
        token: env::var("INTERNAL_TOKEN")?,
    };
    let batch_app = app.clone();
    tokio::spawn(async move {
        loop {
            if let Err(e) = evidence::seal(&batch_app).await {
                tracing::warn!(reason = e.1, "checkpoint delayed")
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    });
    if let Ok(address) = env::var("ANCHOR_ADDRESS") {
        let address = address.parse()?;
        let url = env::var("EVM_RPC")?;
        let parsed = reqwest::Url::parse(&url)?;
        anyhow::ensure!(
            matches!(parsed.host_str(), Some("127.0.0.1" | "localhost")),
            "unlocked publisher requires local Anvil"
        );
        let publisher = app.clone();
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()?;
        tokio::spawn(async move {
            loop {
                if let Err(e) = chain::publish(&publisher, &client, &url, address).await {
                    tracing::warn!(error=%e,"ledger publication delayed")
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        });
    }
    let server = pb::evidence_server::EvidenceServer::new(app.clone());
    let grpc = env::var("EVIDENCE_LISTEN")
        .unwrap_or_else(|_| "127.0.0.1:50052".into())
        .parse()?;
    let http: std::net::SocketAddr = env::var("GATEWAY_LISTEN")
        .unwrap_or_else(|_| "127.0.0.1:8081".into())
        .parse()?;
    let routes = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/command", post(commands::run))
        .layer(DefaultBodyLimit::max(16384))
        .with_state(app);
    tracing::info!(%http,%grpc,"gateway ready");
    let api = async move {
        match (env::var("TLS_CERT"), env::var("TLS_KEY")) {
            (Ok(cert), Ok(key)) => {
                let cfg = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key).await?;
                axum_server::bind_rustls(http, cfg)
                    .serve(routes.into_make_service())
                    .await?;
            }
            (Err(_), Err(_)) => {
                axum::serve(tokio::net::TcpListener::bind(http).await?, routes).await?
            }
            _ => anyhow::bail!("configure both TLS_CERT and TLS_KEY"),
        };
        Ok::<(), anyhow::Error>(())
    };
    let stream = async move {
        tonic::transport::Server::builder()
            .add_service(server)
            .serve(grpc)
            .await?;
        Ok::<(), anyhow::Error>(())
    };
    tokio::try_join!(api, stream)?;
    Ok(())
}
