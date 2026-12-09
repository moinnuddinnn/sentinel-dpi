use crate::{
    cortex_pb::cortex_shadow_client::CortexShadowClient,
    cortex_pb::{ShadowAssessment, ShadowEvent},
    policy::Snapshot,
    types::{Access, hash},
};

use std::{env, time::Duration};

use tokio::sync::mpsc;
use tonic::{Request, transport::Endpoint};

#[derive(Clone)]
pub struct Shadow {
    sender: mpsc::Sender<ShadowEvent>,
    token: String,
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
    pub fn start() -> Option<Self> {
        let (Ok(token), Ok(digest)) = (
            env::var("CORTEX_SHADOW_TOKEN"),
            env::var("CORTEX_SHADOW_DIGEST"),
        ) else {
            return None;
        };

        if !valid_digest(&token) || !valid_digest(&digest) {
            tracing::warn!("invalid cortex shadow configuration");
            return None;
        }

        let metadata: tonic::metadata::MetadataValue<tonic::metadata::Ascii> =
            token.parse().ok()?;

        let channel = Endpoint::from_static("http://127.0.0.1:50053").connect_lazy();

        let mut client = CortexShadowClient::new(channel);

        let (sender, mut receiver) = mpsc::channel::<ShadowEvent>(64);

        tokio::spawn(async move {
            while let Some(event) = receiver.recv().await {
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

                        if valid_response(&response, &event_id, &digest) {
                            tracing::info!(
                                risk = response.risk_probability,
                                uncertainty = response.predictive_uncertainty,
                                observations = response.observations,
                                memory_epoch = response.memory_epoch,
                                "cortex shadow accepted"
                            );
                        } else {
                            tracing::warn!("cortex shadow rejected");
                        }
                    }

                    Ok(Err(status)) => {
                        tracing::warn!(
                            code = ?status.code(),
                            "cortex shadow unavailable"
                        );
                    }

                    Err(_) => {
                        tracing::warn!("cortex shadow unavailable");
                    }
                }
            }
        });

        Some(Self { sender, token })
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

        let alias = |kind: &str, value: &str| pseudonym(&self.token, kind, value);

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

    pub fn enqueue(&self, event: ShadowEvent) {
        if self.sender.try_send(event).is_err() {
            tracing::warn!("cortex shadow observation dropped");
        }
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
