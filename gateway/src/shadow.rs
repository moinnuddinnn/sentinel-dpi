use crate::{
    cortex_pb::cortex_shadow_client::CortexShadowClient,
    cortex_pb::{ShadowAssessment, ShadowEvent},
    policy::Snapshot,
    types::{Access, Tx, hash},
};

use std::{env, time::Duration};

use prost::Message;
use sqlx::SqlitePool;
use tonic::{Request, transport::Endpoint};

#[derive(Clone)]
pub struct Shadow {
    alias_key: String,
    digest: String,
}

fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn pseudonym(token: &str, kind: &str, value: &str) -> String {
    hash(format!("{token}\0{kind}\0{value}"))
}

fn valid_response(response: &ShadowAssessment, event_id: &str, digest: &str) -> bool {
    response.event_id == event_id
        && response.model_sha256 == digest
        && response.advisory_only
        && response.risk_probability.is_finite()
        && (0.0..=1.0).contains(&response.risk_probability)
        && response.predictive_uncertainty.is_finite()
        && (0.0..=1.0).contains(&response.predictive_uncertainty)
        && response.observations > 0
}

impl Shadow {
    pub async fn start(db: SqlitePool) -> Option<Self> {
        let (Ok(token), Ok(digest), Ok(internal_token)) = (
            env::var("CORTEX_SHADOW_TOKEN"),
            env::var("CORTEX_SHADOW_DIGEST"),
            env::var("INTERNAL_TOKEN"),
        ) else {
            return None;
        };

        if !valid_digest(&token) || !valid_digest(&digest) {
            tracing::warn!("invalid cortex shadow configuration");
            return None;
        }

        if sqlx::query(include_str!("../shadow.sql"))
            .execute(&db)
            .await
            .is_err()
        {
            tracing::warn!("cortex outbox initialization failed");
            return None;
        }

        // Stable within the same provisioned synthetic federation.
        // Separate from the rotating shadow transport credential.
        let alias_key = hash(format!("sentinel-shadow-alias-v1:{internal_token}"));

        let metadata: tonic::metadata::MetadataValue<tonic::metadata::Ascii> =
            token.parse().ok()?;

        let channel = Endpoint::from_static("http://127.0.0.1:50053").connect_lazy();

        let mut client = CortexShadowClient::new(channel);

        let worker_digest = digest.clone();

        tokio::spawn(async move {
            loop {
                let pending = sqlx::query_as::<_, (i64, Vec<u8>)>(
                    "SELECT seq,payload FROM cortex_outbox
                     WHERE model_digest=? AND response IS NULL
                     ORDER BY seq LIMIT 1",
                )
                .bind(&worker_digest)
                .fetch_optional(&db)
                .await;

                let (sequence, payload) = match pending {
                    Ok(Some(row)) => row,
                    Ok(None) => {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                        continue;
                    }
                    Err(_) => {
                        tracing::warn!("cortex outbox read failed");
                        tokio::time::sleep(Duration::from_secs(1)).await;
                        continue;
                    }
                };

                let Ok(mut event) = ShadowEvent::decode(payload.as_slice()) else {
                    tracing::warn!("invalid cortex outbox payload");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    continue;
                };

                event.sequence = sequence as u64;
                event.model_sha256 = worker_digest.clone();

                let event_id = event.event_id.clone();

                let mut request = Request::new(event);

                request
                    .metadata_mut()
                    .insert("authorization", metadata.clone());

                let answer =
                    tokio::time::timeout(Duration::from_secs(2), client.observe(request)).await;

                match answer {
                    Ok(Ok(reply)) => {
                        let response = reply.into_inner();

                        if valid_response(&response, &event_id, &worker_digest)
                            && response.sequence == sequence as u64
                        {
                            let stored = sqlx::query(
                                "UPDATE cortex_outbox
                                 SET response=?
                                 WHERE seq=? AND model_digest=?
                                 AND response IS NULL",
                            )
                            .bind(response.encode_to_vec())
                            .bind(sequence)
                            .bind(&worker_digest)
                            .execute(&db)
                            .await;

                            if stored.is_ok() {
                                tracing::info!(
                                    sequence,
                                    risk = response.risk_probability,
                                    uncertainty = response.predictive_uncertainty,
                                    observations = response.observations,
                                    memory_epoch = response.memory_epoch,
                                    "cortex shadow accepted"
                                );

                                continue;
                            }

                            tracing::warn!("cortex acknowledgment storage failed");
                        } else {
                            tracing::warn!("cortex shadow rejected");
                        }
                    }

                    Ok(Err(status)) => {
                        tracing::warn!(
                            code=?status.code(),
                            "cortex shadow unavailable"
                        );
                    }

                    Err(_) => {
                        tracing::warn!("cortex shadow unavailable");
                    }
                }

                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });

        Some(Self { alias_key, digest })
    }

    pub async fn record(&self, tx: &mut Tx<'_>, mut event: ShadowEvent) -> anyhow::Result<bool> {
        let previous: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(observed_ms),0)
             FROM cortex_outbox WHERE model_digest=?",
        )
        .bind(&self.digest)
        .fetch_one(&mut **tx)
        .await?;

        let timestamp = i64::try_from(event.timestamp_ms)?;

        // Preserve nondecreasing model time if the host
        // wall clock moves backwards.
        let timestamp = timestamp.max(previous);

        event.timestamp_ms = timestamp as u64;
        event.model_sha256 = self.digest.clone();

        let inserted = sqlx::query(
            "INSERT INTO cortex_outbox
             (model_digest,event_id,observed_ms,payload)
             SELECT ?,?,?,?
             WHERE (SELECT COUNT(*) FROM cortex_outbox) < 4096
             ON CONFLICT(model_digest,event_id) DO NOTHING",
        )
        .bind(&self.digest)
        .bind(&event.event_id)
        .bind(timestamp)
        .bind(event.encode_to_vec())
        .execute(&mut **tx)
        .await?;

        Ok(inserted.rows_affected() == 1)
    }

    pub fn observation(
        &self,
        q: &Access,
        snap: &Snapshot,
        actor: &str,
        event_id: &str,
        timestamp: i64,
    ) -> Option<ShadowEvent> {
        // Research integration restricted to synthetic demo data.
        if q.jurisdiction != "demo" {
            return None;
        }

        let features = snap.features.as_ref()?;
        let device = snap.device.as_ref()?;

        if !features.recent_failures.is_finite()
            || !(0.0..=1_000_000.0).contains(&features.recent_failures)
        {
            return None;
        }

        let timestamp_ms = u64::try_from(timestamp).ok()?.checked_mul(1000)?;

        let amount = u64::try_from(q.amount).ok()?;

        let alias = |kind: &str, value: &str| pseudonym(&self.alias_key, kind, value);

        Some(ShadowEvent {
            event_id: event_id.to_owned(),
            timestamp_ms,
            citizen_id: alias("citizen", &q.holder),
            device_id: alias("device", device),
            institution_id: alias("institution", actor),
            issuer_id: alias("institution", "issuer"),
            credential_id: alias("credential", &q.holder),
            session_id: alias("session", &q.session),
            consent_id: alias("consent", &q.mandate),
            resource_id: alias("resource", &q.resource),
            amount_minor: amount,
            failed_attempts: features.recent_failures as u32,

            // Cedar passed the fixture's strong-session check.
            // This is not independent live MFA verification.
            strong_session_proxy: true,
            sequence: 0,
            model_sha256: String::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_are_domain_separated() {
        assert_ne!(
            pseudonym("token", "citizen", "one"),
            pseudonym("token", "device", "one")
        );
    }

    #[test]
    fn aliases_are_run_specific() {
        assert_ne!(
            pseudonym("first", "citizen", "one"),
            pseudonym("second", "citizen", "one")
        );
    }

    #[test]
    fn invalid_neural_response_rejected() {
        let mut response = ShadowAssessment {
            event_id: "event".into(),
            model_sha256: "digest".into(),
            risk_probability: 0.5,
            predictive_uncertainty: 0.5,
            advisory_only: true,
            observations: 1,
            ..Default::default()
        };

        assert!(valid_response(&response, "event", "digest"));

        assert!(!valid_response(&response, "event", "wrong"));

        response.risk_probability = f64::NAN;

        assert!(!valid_response(&response, "event", "digest"));

        response.risk_probability = 0.5;
        response.advisory_only = false;

        assert!(!valid_response(&response, "event", "digest"));
    }
}

#[cfg(test)]
mod outbox_tests {
    use super::*;

    async fn database() -> SqlitePool {
        let db = sqlx::sqlite::SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();

        sqlx::query(include_str!("../shadow.sql"))
            .execute(&db)
            .await
            .unwrap();

        db
    }

    fn shadow() -> Shadow {
        Shadow {
            alias_key: "test".into(),
            digest: "a".repeat(64),
        }
    }

    fn observation(id: &str, timestamp: u64) -> ShadowEvent {
        ShadowEvent {
            event_id: id.into(),
            timestamp_ms: timestamp,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn rollback_discards_observation() {
        let db = database().await;
        let shadow = shadow();

        let mut tx = db.begin().await.unwrap();

        assert!(
            shadow
                .record(&mut tx, observation("event-1", 1000))
                .await
                .unwrap()
        );

        tx.rollback().await.unwrap();

        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM cortex_outbox")
            .fetch_one(&db)
            .await
            .unwrap();

        assert_eq!(count, 0);
    }

    #[tokio::test]
    async fn committed_observations_are_ordered() {
        let db = database().await;
        let shadow = shadow();

        let mut tx = db.begin().await.unwrap();

        assert!(
            shadow
                .record(&mut tx, observation("event-1", 2000))
                .await
                .unwrap()
        );

        assert!(
            shadow
                .record(&mut tx, observation("event-2", 1000))
                .await
                .unwrap()
        );

        assert!(
            !shadow
                .record(&mut tx, observation("event-2", 1000))
                .await
                .unwrap()
        );

        tx.commit().await.unwrap();

        let rows = sqlx::query_as::<_, (i64, String, i64)>(
            "SELECT seq,event_id,observed_ms
             FROM cortex_outbox ORDER BY seq",
        )
        .fetch_all(&db)
        .await
        .unwrap();

        assert_eq!(rows.len(), 2);
        assert!(rows[0].0 < rows[1].0);

        assert_eq!(rows[0].1, "event-1");
        assert_eq!(rows[1].1, "event-2");

        assert_eq!(rows[0].2, 2000);
        assert_eq!(rows[1].2, 2000);
    }
}
