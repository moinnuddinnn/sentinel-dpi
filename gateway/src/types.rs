use crate::pb::risk_client::RiskClient;
use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use cedar_policy::PolicySet;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rand::{RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sqlx::SqlitePool;
use std::{
    collections::HashMap,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};
use tonic::transport::Channel;

pub const AUD: &str = "sentinel-local-v1";
pub const POLICY: &str = include_str!("../../policy/benefit.cedar");
#[derive(Clone)]
pub struct App {
    pub db: SqlitePool,
    pub shadow: Option<crate::shadow::Shadow>,
    pub keys: Arc<HashMap<String, (String, VerifyingKey)>>,
    pub signer: Arc<SigningKey>,
    pub policy: Arc<PolicySet>,
    pub policy_hash: String,
    pub model: String,
    pub threshold: f64,
    pub risk: RiskClient<Channel>,
    pub token: String,
}
#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    pub payload: String,
    pub signature: String,
}
#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Command {
    pub actor: String,
    pub kind: String,
    pub aud: String,
    pub at: i64,
    pub nonce: String,
    pub data: Value,
}
#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Access {
    pub session: String,
    pub holder: String,
    pub mandate: String,
    pub resource: String,
    pub operation: String,
    pub purpose: String,
    pub jurisdiction: String,
    pub currency: String,
    pub amount: i64,
    pub policy: String,
}
#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Terms {
    pub holder: String,
    pub recipient: String,
    pub resource: String,
    pub operation: String,
    pub purpose: String,
    pub jurisdiction: String,
    pub currency: String,
    pub per_use: i64,
    pub total: i64,
    pub uses: i64,
    pub interval: i64,
    pub until: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grant {
    pub expected: i64,
    pub terms: Terms,
}
#[derive(Deserialize)]
pub struct Credential {
    pub issuer: String,
    pub holder: String,
    pub holder_key: String,
    pub eligible: bool,
    pub until: i64,
}

pub type Result<T> = std::result::Result<T, Error>;
pub struct Error(pub StatusCode, pub &'static str);
impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error":self.1}))).into_response()
    }
}
impl From<sqlx::Error> for Error {
    fn from(e: sqlx::Error) -> Self {
        tracing::error!(error=%e,"database operation failed");
        Self(StatusCode::SERVICE_UNAVAILABLE, "storage_unavailable")
    }
}
pub fn bad() -> Error {
    Error(StatusCode::BAD_REQUEST, "invalid_command")
}
pub fn forbidden() -> Error {
    Error(StatusCode::FORBIDDEN, "actor_not_authorized")
}
pub fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}
pub fn random(n: usize) -> String {
    let mut b = vec![0; n];
    OsRng.fill_bytes(&mut b);
    hex::encode(b)
}
pub fn hash(b: impl AsRef<[u8]>) -> String {
    hex::encode(Sha256::digest(b))
}
pub fn signed(key: &SigningKey, body: &str) -> String {
    hex::encode(key.sign(body.as_bytes()).to_bytes())
}
pub fn verified(key: &VerifyingKey, body: &str, sig: &str) -> bool {
    hex::decode(sig)
        .ok()
        .and_then(|s| Signature::from_slice(&s).ok())
        .is_some_and(|s| key.verify_strict(body.as_bytes(), &s).is_ok())
}
pub fn decode<T: serde::de::DeserializeOwned>(v: &Value) -> Result<T> {
    serde_json::from_value(v.clone()).map_err(|_| bad())
}
pub type Tx<'a> = sqlx::Transaction<'a, sqlx::Sqlite>;
