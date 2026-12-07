use crate::{pb::Features, types::*};
use cedar_policy::{Authorizer, Context, Decision, Entities, EntityUid, Request};
use serde_json::json;
use sqlx::Row;

pub struct Snapshot {
    pub outcome: Option<(&'static str, &'static str)>,
    pub epoch: i64,
    pub credential_epoch: i64,
    pub features: Option<Features>,
    pub device: Option<String>,
}

pub async fn evaluate(
    app: &App,
    tx: &mut Tx<'_>,
    actor: &str,
    q: &Access,
    t: i64,
) -> Result<Snapshot> {
    let mut s = Snapshot {
        outcome: None,
        epoch: 0,
        credential_epoch: 0,
        features: None,
        device: None,
    };
    let m = sqlx::query("SELECT * FROM mandates WHERE id=? AND holder=?")
        .bind(&q.mandate)
        .bind(&q.holder)
        .fetch_optional(&mut **tx)
        .await?;
    let cred = sqlx::query("SELECT * FROM credentials WHERE subject=?")
        .bind(&q.holder)
        .fetch_optional(&mut **tx)
        .await?;
    let session = sqlx::query("SELECT * FROM sessions WHERE id=? AND holder=? AND institution=?")
        .bind(&q.session)
        .bind(&q.holder)
        .bind(actor)
        .fetch_optional(&mut **tx)
        .await?;
    let (Some(m), Some(c), Some(session)) = (m, cred, session) else {
        s.outcome = Some(("DENY", "unknown_binding"));
        return Ok(s);
    };
    s.epoch = m.get("epoch");
    let grant_body: String = m.get("signed_terms");
    let proof_body: String = c.get("payload");
    let terms = serde_json::from_str::<Command>(&grant_body)
        .ok()
        .filter(|cmd| cmd.actor == q.holder && cmd.kind == "grant" && cmd.aud == AUD)
        .and_then(|cmd| serde_json::from_value::<Grant>(cmd.data).ok());
    let proof = serde_json::from_str::<Credential>(&proof_body).ok();
    let holder = app.keys.get(&q.holder);
    let Some((terms, proof, holder)) = terms
        .zip(proof)
        .and_then(|(g, p)| holder.map(|h| (g.terms, p, h)))
    else {
        s.outcome = Some(("DENY", "invalid_evidence"));
        return Ok(s);
    };
    s.credential_epoch = c.get("epoch");
    let identities:i64=sqlx::query_scalar("SELECT COUNT(*) FROM principals WHERE active=1 AND ((id='issuer' AND role='issuer') OR (id=? AND role='holder'))")
        .bind(&q.holder).fetch_one(&mut **tx).await?;
    let issuer = &app.keys.get("issuer").ok_or(bad())?.1;
    let status_ok = if s.credential_epoch == 0 {
        c.get::<Option<String>, _>("status_payload").is_none()
    } else {
        let payload = c
            .get::<Option<String>, _>("status_payload")
            .unwrap_or_default();
        let signature = c
            .get::<Option<String>, _>("status_signature")
            .unwrap_or_default();
        verified(issuer, &payload, &signature)
            && serde_json::from_str::<Command>(&payload).is_ok_and(|status| {
                status.actor == "issuer"
                    && status.aud == AUD
                    && status.kind == "credential_status"
                    && status.data["holder"].as_str() == Some(&q.holder)
                    && status.data["active"].as_bool() == Some(c.get("active"))
                    && status.data["expected"].as_i64() == Some(s.credential_epoch - 1)
            })
    };
    let credential = identities == 2
        && status_ok
        && proof.issuer == "issuer"
        && proof.holder == q.holder
        && proof.eligible
        && proof.until > t
        && c.get::<bool, _>("active")
        && proof.holder_key == hex::encode(holder.1.as_bytes())
        && verified(issuer, &proof_body, c.get("signature"));
    let trusted: bool = sqlx::query_scalar("SELECT active FROM principals WHERE id=?")
        .bind(actor)
        .fetch_one(&mut **tx)
        .await?;
    let strong = session.get::<i64, _>("strength") >= 2 && session.get::<i64, _>("expires") > t;
    let active = m.get::<bool, _>("active")
        && terms.until > t
        && verified(&holder.1, &grant_body, m.get("signature"));
    let bound = terms.holder == q.holder
        && terms.recipient == actor
        && terms.resource == q.resource
        && terms.operation == q.operation
        && terms.purpose == q.purpose
        && terms.jurisdiction == q.jurisdiction
        && terms.currency == q.currency;
    let within = q.amount > 0
        && q.amount <= terms.per_use
        && q.amount <= terms.total - m.get::<i64, _>("spent")
        && m.get::<i64, _>("used") < terms.uses
        && t - m.get::<i64, _>("last_use") >= terms.interval;
    let current = q.policy == "benefit-v1";
    let facts = json!({"credential":credential,"trusted":trusted,"strong":strong,"active":active,
    "bound":bound,"withinLimits":within,"policyCurrent":current});
    if !cedar_permits(&app.policy, actor, &q.operation, &q.resource, facts)? {
        let reason = if !active {
            "mandate_inactive"
        } else if !bound {
            "scope_mismatch"
        } else if !within {
            "mandate_limit"
        } else if !credential {
            "credential_invalid"
        } else if !strong {
            "session_invalid"
        } else {
            "policy_denied"
        };
        s.outcome = Some(("DENY", reason));
        return Ok(s);
    }
    if session.get::<i64, _>("observed") < t - 86400 {
        s.outcome = Some(("HOLD", "stale_telemetry"));
        return Ok(s);
    }
    let device: String = session.get("device");
    let d:f64=sqlx::query_scalar("SELECT COALESCE(AVG(pressure),0.0) FROM (SELECT pressure FROM edges WHERE institution=? AND device=? AND at>=? AND at<? ORDER BY at DESC,rowid DESC LIMIT 12)")
    .bind(actor).bind(&device).bind(t-1800).bind(t).fetch_one(&mut **tx).await?;
    let i:f64=sqlx::query_scalar("SELECT COALESCE(AVG(pressure),0.0) FROM (SELECT pressure FROM edges WHERE institution=? AND at>=? AND at<? ORDER BY at DESC,rowid DESC LIMIT 12)")
    .bind(actor).bind(t-1800).bind(t).fetch_one(&mut **tx).await?;
    s.device = Some(device);
    s.features = Some(Features {
        recent_failures: session.get::<i64, _>("failures") as f64,
        device_age_hours: session.get::<i64, _>("device_age") as f64,
        device_neighbors: d,
        institution_neighbors: i,
    });
    Ok(s)
}

fn cedar_permits(
    policy: &cedar_policy::PolicySet,
    actor: &str,
    operation: &str,
    resource: &str,
    facts: serde_json::Value,
) -> Result<bool> {
    let uid = |ty: &str, id: &str| -> Result<EntityUid> {
        format!("{}::{}", ty, serde_json::to_string(id).map_err(|_| bad())?)
            .parse()
            .map_err(|_| bad())
    };
    let ctx = Context::from_json_value(facts, None).map_err(|_| bad())?;
    let req = Request::new(
        uid("Institution", actor)?,
        uid("Action", operation)?,
        uid("Resource", resource)?,
        ctx,
        None,
    )
    .map_err(|_| bad())?;
    let auth = Authorizer::new().is_authorized(&req, policy, &Entities::empty());
    Ok(auth.decision() == Decision::Allow && auth.diagnostics().errors().next().is_none())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cedar_matches_the_mandatory_conjunction() {
        let policy = POLICY.parse().unwrap();
        let names = [
            "credential",
            "trusted",
            "strong",
            "active",
            "bound",
            "withinLimits",
            "policyCurrent",
        ];
        for mask in 0..128 {
            let mut facts = serde_json::Map::new();
            for (i, k) in names.iter().enumerate() {
                facts.insert(k.to_string(), json!((mask & (1 << i)) != 0));
            }
            let run = |operation, resource| {
                cedar_permits(&policy, "treasury", operation, resource, json!(facts)).ok()
            };
            assert_eq!(run("disburse", "benefit"), Some(mask == 127));
            assert_eq!(run("read", "benefit"), Some(false));
            assert_eq!(run("disburse", "health"), Some(false));
        }
    }
}
