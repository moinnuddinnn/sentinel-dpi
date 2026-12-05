//! Development-only publisher for an explicitly selected local Anvil endpoint.
use crate::types::App;
use alloy_primitives::{Address, B256, U256};
use alloy_sol_types::{SolCall, sol};
use anyhow::{Result, anyhow, ensure};
use reqwest::Client;
use serde_json::{Value, json};
use sqlx::Row;
sol! {
 function anchor(uint256 epoch, bytes32 root, bytes32 previous, uint32 size);
 function lastEpoch() external view returns (uint256);
 function roots(uint256 epoch) external view returns (bytes32);
}
pub async fn rpc(client: &Client, url: &str, method: &str, params: Value) -> Result<Value> {
    let r: Value = client
        .post(url)
        .json(&json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    r.get("result")
        .cloned()
        .ok_or_else(|| anyhow!("RPC {} failed", method))
}
pub async fn publish(app: &App, client: &Client, url: &str, address: Address) -> Result<()> {
    let call = |data: Vec<u8>| json!([{"to":address.to_string(),"data":format!("0x{}",hex::encode(data))},"latest"]);
    let n = rpc(client, url, "eth_call", call(lastEpochCall {}.abi_encode())).await?;
    let n = u64::from_str_radix(
        n.as_str()
            .unwrap_or("")
            .trim_start_matches("0x")
            .trim_start_matches('0'),
        16,
    )
    .or_else(|e| {
        if n.as_str() == Some(&format!("0x{}", "0".repeat(64))) {
            Ok(0)
        } else {
            Err(e)
        }
    })?;
    if n > 0 {
        let local: String = sqlx::query_scalar("SELECT root FROM batches WHERE epoch=?")
            .bind(i64::try_from(n)?)
            .fetch_one(&app.db)
            .await?;
        let remote = rpc(
            client,
            url,
            "eth_call",
            call(
                rootsCall {
                    epoch: U256::from(n),
                }
                .abi_encode(),
            ),
        )
        .await?;
        ensure!(
            remote.as_str() == Some(&format!("0x{local}")),
            "chain disagrees with local checkpoint"
        );
    }
    let row = sqlx::query("SELECT * FROM batches WHERE epoch=?")
        .bind(i64::try_from(n + 1)?)
        .fetch_optional(&app.db)
        .await?;
    if let Some(r) = row {
        let accounts = rpc(client, url, "eth_accounts", json!([])).await?;
        let from = accounts
            .get(0)
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing local publisher"))?;
        let data = anchorCall {
            epoch: U256::from(n + 1),
            root: r.get::<String, _>("root").parse::<B256>()?,
            previous: r.get::<String, _>("previous").parse::<B256>()?,
            size: r.get::<i64, _>("size") as u32,
        }
        .abi_encode();
        rpc(client,url,"eth_sendTransaction",json!([{"from":from,"to":address.to_string(),"data":format!("0x{}",hex::encode(data))}])).await?;
    }
    Ok(())
}
