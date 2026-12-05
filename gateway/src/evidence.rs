use crate::{
    pb::{self, evidence_server::Evidence},
    types::*,
};
use sentinel_gateway::merkle::{self, Hash};
use serde_json::{Value, json};
use sqlx::{Row, sqlite::SqliteRow};
use subtle::ConstantTimeEq;
use tonic::{Request, Response, Status};

pub async fn record(
    app: &App,
    tx: &mut Tx<'_>,
    holder: &str,
    org: &str,
    details: Value,
) -> Result<Value> {
    let id = random(16);
    let body = json!({"type":"sentinel.receipt.v1","id":id,"institution":org,"at":now(),
      "policy_digest":app.policy_hash,"details":details})
    .to_string();
    let sig = signed(&app.signer, &body);
    sqlx::query(
        "INSERT INTO receipts(id,owner,institution,body,signature,salt) VALUES (?,?,?,?,?,?)",
    )
    .bind(&id)
    .bind(holder)
    .bind(org)
    .bind(&body)
    .bind(&sig)
    .bind(random(32))
    .execute(&mut **tx)
    .await?;
    Ok(json!({"id":id,"body":body,"signature":sig}))
}
fn leaves(rows: &[SqliteRow]) -> Result<Vec<Hash>> {
    rows.iter()
        .map(|r| {
            let salt = hex::decode(r.get::<String, _>("salt"))
                .ok()
                .and_then(|b| b.try_into().ok())
                .ok_or(bad())?;
            Ok(merkle::leaf(r.get("body"), r.get("signature"), &salt))
        })
        .collect()
}
pub async fn seal(app: &App) -> Result<()> {
    let mut tx = app.db.begin_with("BEGIN IMMEDIATE").await?;
    let rows = sqlx::query(
        "SELECT seq,body,signature,salt FROM receipts WHERE batch IS NULL ORDER BY seq LIMIT 64",
    )
    .fetch_all(&mut *tx)
    .await?;
    if rows.is_empty() {
        tx.commit().await?;
        return Ok(());
    }
    let last = sqlx::query("SELECT epoch,root FROM batches ORDER BY epoch DESC LIMIT 1")
        .fetch_optional(&mut *tx)
        .await?;
    let (epoch, previous) = last
        .map(|r| (r.get::<i64, _>("epoch") + 1, r.get::<String, _>("root")))
        .unwrap_or((1, "00".repeat(32)));
    let root = hex::encode(merkle::root(&leaves(&rows)?));
    let cp=json!({"type":"sentinel.checkpoint.v1","epoch":epoch,"previous":previous,"root":root,"size":rows.len()}).to_string();
    sqlx::query("INSERT INTO batches VALUES (?,?,?,?,?,?)")
        .bind(epoch)
        .bind(root)
        .bind(previous)
        .bind(rows.len() as i64)
        .bind(&cp)
        .bind(signed(&app.signer, &cp))
        .execute(&mut *tx)
        .await?;
    for (i, row) in rows.iter().enumerate() {
        sqlx::query("UPDATE receipts SET batch=?,position=? WHERE seq=?")
            .bind(epoch)
            .bind(i as i64)
            .bind(row.get::<i64, _>("seq"))
            .execute(&mut *tx)
            .await?;
    }
    tx.commit().await?;
    Ok(())
}
pub async fn proof(tx: &mut Tx<'_>, id: &str, actor: &str, role: &str) -> Result<Value> {
    let r = sqlx::query(
        "SELECT * FROM receipts WHERE id=? AND (owner=? OR institution=? OR ?='auditor')",
    )
    .bind(id)
    .bind(actor)
    .bind(actor)
    .bind(role)
    .fetch_optional(&mut **tx)
    .await?
    .ok_or(forbidden())?;
    let Some(epoch) = r.get::<Option<i64>, _>("batch") else {
        return Ok(json!({"pending":true}));
    };
    let rows =
        sqlx::query("SELECT body,signature,salt FROM receipts WHERE batch=? ORDER BY position")
            .bind(epoch)
            .fetch_all(&mut **tx)
            .await?;
    let c = sqlx::query("SELECT checkpoint,signature FROM batches WHERE epoch=?")
        .bind(epoch)
        .fetch_one(&mut **tx)
        .await?;
    let position: i64 = r.get("position");
    Ok(
        json!({"body":r.get::<String,_>("body"),"signature":r.get::<String,_>("signature"),"salt":r.get::<String,_>("salt"),
    "index":position,"path":merkle::path(&leaves(&rows)?,position as usize),"checkpoint":c.get::<String,_>("checkpoint"),
    "checkpoint_signature":c.get::<String,_>("signature")}),
    )
}
#[tonic::async_trait]
impl Evidence for App {
    async fn next(
        &self,
        request: Request<pb::Cursor>,
    ) -> std::result::Result<Response<pb::Batch>, Status> {
        let supplied = request
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !bool::from(supplied.as_bytes().ct_eq(self.token.as_bytes())) {
            return Err(Status::unauthenticated("service credential required"));
        }
        let after = i64::try_from(request.into_inner().after_epoch)
            .map_err(|_| Status::invalid_argument("cursor"))?;
        let row = sqlx::query("SELECT * FROM batches WHERE epoch>? ORDER BY epoch LIMIT 1")
            .bind(after)
            .fetch_optional(&self.db)
            .await
            .map_err(|_| Status::unavailable("storage"))?;
        Ok(Response::new(
            row.map(|r| pb::Batch {
                epoch: r.get::<i64, _>("epoch") as u64,
                root: r.get("root"),
                previous: r.get("previous"),
                size: r.get::<i64, _>("size") as u32,
                checkpoint: r.get("checkpoint"),
                signature: r.get("signature"),
            })
            .unwrap_or_default(),
        ))
    }
}
