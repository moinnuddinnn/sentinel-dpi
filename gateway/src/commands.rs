use crate::{evidence, policy, types::*};
use axum::{Json, extract::State, http::StatusCode};
use serde_json::{Value, json};
use sqlx::Row;

pub async fn run(State(app): State<App>, Json(env): Json<Envelope>) -> Result<Json<Value>> {
    let cmd: Command = serde_json::from_str(&env.payload).map_err(|_| bad())?;
    let (role, key) = app.keys.get(&cmd.actor).ok_or(forbidden())?;
    if !verified(key, &env.payload, &env.signature) {
        return Err(Error(StatusCode::UNAUTHORIZED, "invalid_signature"));
    }
    let mut tx = app.db.begin_with("BEGIN IMMEDIATE").await?;
    // Sample effect time after obtaining the same writer lock used for revocation.
    let t = now();
    if cmd.aud != AUD
        || t.abs_diff(cmd.at) > 60
        || cmd.nonce.len() != 32
        || hex::decode(&cmd.nonce).is_err()
    {
        return Err(bad());
    }
    let active: bool = sqlx::query_scalar("SELECT active FROM principals WHERE id=?")
        .bind(&cmd.actor)
        .fetch_one(&mut *tx)
        .await?;
    if !active {
        return Err(forbidden());
    }
    sqlx::query("DELETE FROM nonces WHERE at<?")
        .bind(t - 180)
        .execute(&mut *tx)
        .await?;
    let inserted = sqlx::query("INSERT OR IGNORE INTO nonces VALUES (?,?,?)")
        .bind(&cmd.actor)
        .bind(&cmd.nonce)
        .bind(t)
        .execute(&mut *tx)
        .await?;
    if inserted.rows_affected() == 0 {
        return Err(Error(StatusCode::CONFLICT, "nonce_replayed"));
    }
    let request = hash(env.payload.as_bytes());
    let data = &cmd.data;
    let mut shadow_event = None;

    let result = match (role.as_str(), cmd.kind.as_str()) {
        ("institution", "authorize" | "reassess") => {
            let case = if cmd.kind == "reassess" {
                Some(data["id"].as_str().ok_or(bad())?)
            } else {
                None
            };
            let q: Access = if let Some(id) = case {
                let saved:String=sqlx::query_scalar("SELECT access FROM review_cases WHERE receipt=? AND institution=? AND resolved_by IS NULL")
                    .bind(id).bind(&cmd.actor).fetch_optional(&mut *tx).await?.ok_or(Error(StatusCode::CONFLICT,"review_case_unavailable"))?;
                let mut original: Access = serde_json::from_str(&saved).map_err(|_| bad())?;
                original.session = data["session"].as_str().ok_or(bad())?.to_owned();
                original
            } else {
                decode(data)?
            };
            let snap = policy::evaluate(&app, &mut tx, &cmd.actor, &q, t).await?;
            if let Some(shadow) = &app.shadow {
                shadow_event = shadow.observation(
                    &q, &snap, &cmd.actor, &request, t
                );
            }

            let mut score = None;
            let mut signals = Vec::new();
            if let Some(f) = &snap.features {
                if f.recent_failures >= 4.0 {
                    signals.push("recent authentication failures");
                }
                if f.device_age_hours < 24.0 {
                    signals.push("newly observed device");
                }
            }
            let (decision, reason) = if let Some(block) = snap.outcome {
                block
            } else {
                let mut req = tonic::Request::new(snap.features.ok_or(bad())?);
                req.metadata_mut()
                    .insert("authorization", app.token.parse().map_err(|_| bad())?);
                let answer = tokio::time::timeout(
                    std::time::Duration::from_millis(900),
                    app.risk.clone().score(req),
                )
                .await;
                match answer {
                    Ok(Ok(answer)) => {
                        let a = answer.into_inner();
                        if a.digest != app.model
                            || !a.probability.is_finite()
                            || !(0.0..=1.0).contains(&a.probability)
                        {
                            ("HOLD", "unverified_model")
                        } else if a.abstain {
                            ("REVIEW", "model_abstained")
                        } else {
                            score = Some(a.probability);
                            if a.probability >= app.threshold {
                                ("REVIEW", "additional_verification")
                            } else {
                                ("PERMIT", "mandate_satisfied")
                            }
                        }
                    }
                    _ => ("HOLD", "risk_unavailable"),
                }
            };
            let receipt=evidence::record(&app,&mut tx,&q.holder,&cmd.actor,json!({"kind":"authorization","request_digest":request,
      "decision":decision,"reason":reason,"epoch":snap.epoch,"credential_epoch":snap.credential_epoch,"model_digest":if score.is_some(){Some(&app.model)}else{None},
      "risk":score,"observations":signals,"review_of":case,"operation":q.operation})).await?;
            let access = serde_json::to_value(&q).map_err(|_| bad())?;
            if case.is_none() && matches!(decision, "REVIEW" | "HOLD") {
                sqlx::query("INSERT INTO review_cases(receipt,institution,access) VALUES(?,?,?)")
                    .bind(receipt["id"].as_str())
                    .bind(&cmd.actor)
                    .bind(access.to_string())
                    .execute(&mut *tx)
                    .await?;
            }
            if let Some(id) = case {
                if decision == "PERMIT" {
                    sqlx::query("UPDATE review_cases SET resolved_by=? WHERE receipt=?")
                        .bind(receipt["id"].as_str())
                        .bind(id)
                        .execute(&mut *tx)
                        .await?;
                }
            }
            let mut res =
                json!({"decision":decision,"reason":reason,"risk":score,"receipt":receipt});
            if decision == "PERMIT" {
                let cap = random(32);
                sqlx::query("INSERT INTO capabilities(digest,request,epoch,credential_epoch,expires,receipt) VALUES(?,?,?,?,?,?)").bind(hash(&cap)).bind(serde_json::to_string(&Command{data:access,..cmd.clone()}).map_err(|_|bad())?)
     .bind(snap.epoch).bind(snap.credential_epoch).bind(t+45).bind(receipt["id"].as_str()).execute(&mut *tx).await?;
                res["capability"] = json!(cap);
            }
            if score.is_some() {
                sqlx::query("INSERT INTO edges SELECT institution,device,?,MIN(1.0,failures/8.0) FROM sessions WHERE id=?")
     .bind(t).bind(&q.session).execute(&mut *tx).await?;
            }
            res
        }
        ("institution", "consume") => {
            let cap = data["capability"].as_str().ok_or(bad())?;
            let r = sqlx::query("SELECT * FROM capabilities WHERE digest=?")
                .bind(hash(cap))
                .fetch_optional(&mut *tx)
                .await?
                .ok_or(forbidden())?;
            let original: Command = serde_json::from_str(r.get("request")).map_err(|_| bad())?;
            if original.actor != cmd.actor {
                return Err(forbidden());
            }
            let q: Access = decode(&original.data)?;
            let snap = policy::evaluate(&app, &mut tx, &cmd.actor, &q, t).await?;
            let (decision, reason) = if r.get::<bool, _>("used") {
                ("DENY", "already_consumed")
            } else if t >= r.get::<i64, _>("expires") {
                ("DENY", "capability_expired")
            } else if let Some(block) = snap.outcome {
                block
            } else if snap.credential_epoch != r.get::<i64, _>("credential_epoch") {
                ("DENY", "credential_epoch_changed")
            } else if snap.epoch != r.get::<i64, _>("epoch") {
                ("DENY", "epoch_changed")
            } else {
                sqlx::query("UPDATE mandates SET spent=spent+?,used=used+1,last_use=? WHERE id=?")
                    .bind(q.amount)
                    .bind(t)
                    .bind(&q.mandate)
                    .execute(&mut *tx)
                    .await?;
                sqlx::query("UPDATE capabilities SET used=1 WHERE digest=?")
                    .bind(hash(cap))
                    .execute(&mut *tx)
                    .await?;
                sqlx::query("INSERT INTO payments VALUES (?,?,?,?)")
                    .bind(r.get::<String, _>("receipt"))
                    .bind(q.amount)
                    .bind(&q.currency)
                    .bind(t)
                    .execute(&mut *tx)
                    .await?;
                ("APPLIED", "payment_recorded")
            };
            let receipt=evidence::record(&app,&mut tx,&q.holder,&cmd.actor,json!({"kind":"effect","authorization":r.get::<String,_>("receipt"),
      "request_digest":request,"decision":decision,"reason":reason,"epoch":snap.epoch,"operation":q.operation})).await?;
            json!({"decision":decision,"reason":reason,"receipt":receipt})
        }
        ("holder", "grant" | "revoke") => {
            let expected = data["expected"].as_i64().ok_or(bad())?;
            let row =
                sqlx::query("SELECT epoch,active FROM mandates WHERE holder=? AND id='benefit-17'")
                    .bind(&cmd.actor)
                    .fetch_one(&mut *tx)
                    .await?;
            if row.get::<i64, _>("epoch") != expected {
                return Err(Error(StatusCode::CONFLICT, "mandate_epoch_changed"));
            }
            if cmd.kind == "grant" {
                let g: Grant = decode(data)?;
                let v = g.terms;
                if row.get::<bool, _>("active")
                    || g.expected != expected
                    || v.holder != cmd.actor
                    || v.recipient != "treasury"
                    || v.operation != "disburse"
                    || v.resource != "benefit"
                    || v.jurisdiction != "demo"
                    || v.currency != "INR"
                    || v.purpose != "student-support"
                    || !(1..=2500).contains(&v.per_use)
                    || !(v.per_use..=10000).contains(&v.total)
                    || !(1..=8).contains(&v.uses)
                    || !(2..=86400).contains(&v.interval)
                    || !(t + 1..=t + 86460).contains(&v.until)
                {
                    return Err(bad());
                }
                sqlx::query("UPDATE mandates SET epoch=epoch+1,active=1,signed_terms=?,signature=?,spent=0,used=0,last_use=0 WHERE holder=?")
      .bind(&env.payload).bind(&env.signature).bind(&cmd.actor).execute(&mut *tx).await?;
            } else {
                if !row.get::<bool, _>("active") {
                    return Err(Error(StatusCode::CONFLICT, "already_revoked"));
                }
                sqlx::query("UPDATE mandates SET active=0,epoch=epoch+1 WHERE holder=?")
                    .bind(&cmd.actor)
                    .execute(&mut *tx)
                    .await?;
            }
            let receipt = evidence::record(
                &app,
                &mut tx,
                &cmd.actor,
                "treasury",
                json!({"kind":"mandate","decision":if cmd.kind=="grant"{"GRANTED"}else{"REVOKED"},
      "epoch":expected+1,"request_digest":request}),
            )
            .await?;
            json!({"epoch":expected+1,"active":cmd.kind=="grant","receipt":receipt})
        }
        ("issuer", "credential_status") => {
            let holder = data["holder"].as_str().ok_or(bad())?;
            let active = data["active"].as_bool().ok_or(bad())?;
            let expected = data["expected"].as_i64().ok_or(bad())?;
            let result=sqlx::query("UPDATE credentials SET active=?,epoch=epoch+1,status_payload=?,status_signature=? WHERE subject=? AND epoch=? AND active!=?")
                .bind(active).bind(&env.payload).bind(&env.signature).bind(holder).bind(expected).bind(active).execute(&mut *tx).await?;
            if result.rows_affected() != 1 {
                return Err(Error(StatusCode::CONFLICT, "credential_state_changed"));
            }
            let receipt=evidence::record(&app,&mut tx,holder,"issuer",json!({"kind":"credential_status","decision":if active{"REACTIVATED"}else{"SUSPENDED"},
                "request_digest":request,"credential_epoch":expected+1})).await?;
            json!({"active":active,"epoch":expected+1,"receipt":receipt})
        }
        ("holder", "appeal") => {
            let id = data["id"].as_str().ok_or(bad())?;
            let count = sqlx::query(
                "INSERT OR IGNORE INTO appeals SELECT id,? FROM receipts WHERE id=? AND owner=?",
            )
            .bind(t)
            .bind(id)
            .bind(&cmd.actor)
            .execute(&mut *tx)
            .await?;
            if count.rows_affected() == 0 {
                return Err(Error(
                    StatusCode::CONFLICT,
                    "case_unavailable_or_already_open",
                ));
            }
            json!({"case":id,"status":"received"})
        }
        ("holder" | "institution" | "auditor", "proof") => {
            evidence::proof(&mut tx, data["id"].as_str().ok_or(bad())?, &cmd.actor, role).await?
        }
        ("holder" | "institution" | "auditor", "status") => {
            let rows=sqlx::query("SELECT r.body,r.batch,c.receipt AS review_id,c.resolved_by,a.created AS appealed FROM receipts r LEFT JOIN review_cases c ON c.receipt=r.id LEFT JOIN appeals a ON r.id=a.receipt WHERE r.owner=? OR r.institution=? OR ?='auditor' ORDER BY r.seq DESC LIMIT 40")
      .bind(&cmd.actor).bind(&cmd.actor).bind(role).fetch_all(&mut *tx).await?;
            let mut list = vec![];
            for r in rows {
                let mut body: Value = serde_json::from_str(r.get("body")).map_err(|_| bad())?;
                body["open_review"] = json!(
                    r.get::<Option<String>, _>("review_id").is_some()
                        && r.get::<Option<String>, _>("resolved_by").is_none()
                );
                body["batch"] = json!(r.get::<Option<i64>, _>("batch"));
                body["appealed"] = json!(r.get::<Option<i64>, _>("appealed").is_some());
                if role == "holder" {
                    body["details"].as_object_mut().map(|d| d.remove("risk"));
                }
                list.push(body);
            }
            let mut v = json!({"actor":cmd.actor,"role":role,"receipts":list,"policy":"benefit-v1","threshold":app.threshold});
            if cmd.actor == "pair-17" || cmd.actor == "treasury" {
                let m = sqlx::query(
                    "SELECT epoch,active,spent,used FROM mandates WHERE id='benefit-17'",
                )
                .fetch_one(&mut *tx)
                .await?;
                v["mandate"] = json!({"id":"benefit-17","epoch":m.get::<i64,_>("epoch"),"active":m.get::<bool,_>("active"),
       "spent":m.get::<i64,_>("spent"),"uses":m.get::<i64,_>("used")});
            }
            v
        }
        _ => return Err(forbidden()),
    };
    // Store the observation before committing authorization.
    // No remote neural inference runs inside this transaction.
    if let (Some(shadow), Some(event)) =
        (&app.shadow, shadow_event)
    {
        match shadow.record(&mut tx, event).await {
            Ok(true) => {}
            Ok(false) => {
                tracing::warn!("cortex outbox full or duplicate");
            }
            Err(_) => {
                tracing::warn!("cortex outbox write failed");
            }
        }
    }

    tx.commit().await?;

    Ok(Json(result))
}
