# SENTINEL DPI

A runnable local prototype of the 5 December 2026 SENTINEL DPI research design. A synthetic student-support payment crosses a citizen wallet, a requesting institution and a resource gateway. Rust makes the authorization decision. A Python model can escalate the request. Two Go institutional nodes independently record signed checkpoints, and an optional local Ethereum contract anchors their roots.

## Run the demo

The archive includes source, the built web studio and Linux x86-64 binaries. The packaged path needs glibc 2.35 or newer, Python 3.10–3.12 with `venv`, GNU Make and internet access on the first run to install Python dependencies. The tested configuration used Python 3.12. No GPU, Docker, Rust compiler, blockchain account, paid API or real records are needed for this path.

```bash
unzip SENTINEL-DPI-MVP.zip
cd sentinel-dpi
make demo
```

On Ubuntu, if the virtual environment or build command is unavailable, install `python3-venv` and `make`. The launcher generates fresh keys and role passwords, starts the local services and prints the sign-in details. Open the Treasury studio at **http://127.0.0.1:8080**. The Clinic studio is at **http://127.0.0.1:8082** and uses the separate `clinic_operator` password.

| Workspace | What you can do |
|---|---|
| Institution desk | Request and apply a payment, inspect decisions, and recheck an open review using a different authenticated fixture session. |
| Citizen wallet | Inspect the mandate, withdraw or regrant consent, inspect receipts and request human review. |
| Audit desk | Inspect receipts, verify evidence in the browser, compare the witness and EVM results, and export or modify a copy of a proof. |
| Clinic node | Try the same operation with a different institution key and check the recipient boundary. |

Use different browser profiles to keep the wallet and institution desk signed in simultaneously. Ctrl-C stops the processes and preserves local state. Restart with the same command. Use `make witness` to run the same workflow with the two signed-log replicas and no EVM process. Local fixture sessions and eligibility expire after 24 hours. For another fresh demonstration, run `.venv/bin/python scripts/run.py --state ./demo-day-2` with an unused directory.

## Four demonstrations

1. **Permit and apply.** At the Treasury institution desk, select **Routine session** and request ₹12.50. PERMIT yields a single-use capability valid for 45 seconds. Click **Apply payment** to commit the synthetic effect. A second use cannot create a second payment.
2. **Review and recheck.** Wait two seconds after a payment, select **Elevated activity** and authorize. REVIEW has no payment capability. Select its receipt to inspect the observed input groups or recheck with the routine session. Reassessment preserves the original recipient, amount and purpose and reruns all mandatory checks. The wallet can file an appeal against a review, hold or denial. The “routine session” is a pre-provisioned strong-session fixture for this exercise.
3. **Revoke after authorization.** Authorize a routine payment and leave it unapplied. Revoke the mandate in the wallet, then apply the old capability at the institution. The gateway denies it. Regranting advances the epoch and the old capability still fails. A new mandate starts a new allowance.
4. **Verify and tamper.** At the audit desk, refresh and select a receipt. Allow a few seconds for the batch and witnesses. Select the receipt again to see the EVM block once indexed. **Test a modified copy** changes the signed decision locally and the browser rejects it. **Export proof** downloads the genuine bundle. The offline verifier can check a Treasury export against the Clinic node’s checkpoint.

To suspend the eligibility credential independently of consent, run `.venv/bin/python scripts/issuer.py suspend --expected-epoch 0`. Use `reactivate --expected-epoch 1` for the next transition. The issuer signs both updates. Reactivation still invalidates capabilities issued at the earlier credential epoch.

The **Stale telemetry** session produces HOLD. Submitting the Treasury mandate from the Clinic node produces DENY for a scope mismatch. The mandate allows ₹25 per payment, ₹100 cumulative, eight uses and a minimum two-second interval. All money is represented internally in integer paise.

## What runs where

| Component | Implementation |
|---|---|
| `gateway/` | Rust, Axum, Tokio, Serde, SQLx/SQLite, Cedar, Ed25519, Rustls, Tonic/Prost, Alloy contract ABI calls and Tracing. The gateway checks request signatures, nonces, audience, role, credential, session, policy, consent and limits. It signs decisions and owns the local resource transaction. A Criterion benchmark covers a 64-leaf Merkle batch. |
| `node/` | Two separate Go processes. Each signs commands for its allowed actors. gRPC-Go pulls committed batches, JetStream replicates them, and acknowledgement follows durable, idempotent witness storage. go-ethereum indexes contract events. Cobra exposes local node status. Prometheus metrics and optional OpenTelemetry spans cover the node. |
| `risk/` | CPU NumPy training and gRPC inference. A small relation-aware, mean-aggregation GNN uses prior institution and device neighbors and current session features. The comparison MLP receives the same four inputs. The gateway checks the loaded model digest against the approved artifact before using a score. |
| `studio/` | TypeScript operator desk, citizen wallet and auditor. Browser WebCrypto verifies signed receipt bytes and signed checkpoint bytes, recomputes inclusion and compares the root with the Go witness and indexed EVM event. |
| `policy/` and `gateway/schema.sql` | Executable Cedar authorization policy and persistent SQL state for principals, credentials, sessions, mandates, nonce consumption, capabilities, payments, review cases, receipts and batches. |
| `contracts/` | Solidity AuditAnchor plus its compiled ABI and deployable bytecode. The publisher submits batch epoch, size, root and predecessor root. Anvil uses a separate development chain per state directory. |
| `formal/` | Offline Z3 checks, a Lean 4 gate theorem and a bounded TLA+ state model for consumption and revocation. |
| `extensions/` | A C++ causal-neighborhood preprocessor callable from Python, and a Circom issuer/status membership and eligibility witness experiment. These run offline. Dart/Flutter is reserved for a future mobile wallet. |

### Decision and effect semantics

A confirmed failed mandatory check yields DENY. Stale telemetry or an unavailable model yields HOLD. An abstaining or above-threshold approved model yields REVIEW. Only a passing Cedar decision, sufficient evidence and a below-threshold score can produce PERMIT. An invalid HTTP envelope is rejected at the transport boundary before a citizen receipt is created. Database unavailability produces an HTTP service error and no effect.

The synthetic provider is colocated with the Rust gateway. SQLite `BEGIN IMMEDIATE` serializes consent changes and effect transactions. A capability binds the requesting institution to the original operation, amount, recipient, policy and mandate epoch. At application time, the gateway checks current state and atomically consumes the capability, debits the allowance, inserts the payment and writes its signed receipt into the audit outbox. The model call during authorization has a 900 ms deadline. Holding the SQLite writer lock during that call trades throughput for a straightforward single-host ordering model.

A signed envelope contains the exact UTF-8 payload string and a hex Ed25519 signature over its bytes. The signed object includes its operation kind, actor, audience, timestamp, nonce and data. Verification uses those original bytes across languages. Re-serializing a parsed request can change the signature input. Requests have a 60-second clock window. SQL stores unique actor/nonce pairs beyond that window.

### Evidence and recovery

Each per-batch tree has 1–64 leaves, ordered by receipt sequence. A leaf hashes the byte `00`, the four-byte big-endian receipt length, exact UTF-8 receipt, lowercase signature hex in ASCII, and a private random 32-byte salt. An internal node hashes the byte `01` followed by the two 32-byte hashes. Odd trees split at the largest power of two strictly below their size. Batch roots form a signed predecessor chain. Only batch metadata goes to JetStream and Anvil.

The auditor needs a pinned gateway public key and a checkpoint obtained from a trusted witness. A self-contained bundle alone cannot establish the authenticity of its own key. Run an independent check with an exported proof:

```bash
.venv/bin/python evidence/verify.py receipt-<id>.json \
    --key .state/gateway.pub --witness-db .state/clinic-witness.db
INSTITUTION=clinic bin/sentinel-node status
```

The demo treats SQLite as authoritative for credentials, policy scope and consent. The ledger asynchronously anchors evidence and can catch up after an interruption. The chain index stores a block cursor and rescans after a detected chain reorganization. The launcher listens on loopback and retries stopped child services. Node metrics are available on `/metrics`. Set `TRACE_STDOUT=1` to enable node spans in the private local logs.

## Verification and model results

Stop a running demo before launching the integration suite. Tests start a disposable federation with separate keys, chain and stores.

```bash
make check
.venv/bin/python tests/acceptance.py --witness-only
```

The included chain-backed suite exercised **37 end-to-end checks** and the recovery suite exercised **7 additional checks**. The witness-only run exercised 30 applicable checks. The browser smoke test covered both desktop desks, the mobile-width wallet, revocation before effect, reassessment and tampered-proof rejection. Rust tests check 384 Cedar input/action/resource combinations and Merkle paths for every position in trees of sizes 1–19. The Go test checks duplicate delivery, conflicting roots, missing predecessors and recovery with the correct successor.

Training used five independent simulator seeds and 4,800 events per seed, ordered into 2,880 training, 960 validation and 960 test events. For each seed and model the review threshold was the 92nd percentile of validation scores. Earlier observed edges may warm a later window. Labels and future events never enter inference. The packaged model uses seed 17. Mean results across held-out synthetic windows:

| Model | Average precision | Brier score | Recall | Review rate |
|---|---:|---:|---:|---:|
| Feature-matched MLP | 0.5972 | 0.0448 | 0.5759 | 7.40% |
| Typed mean-aggregation GNN | 0.5958 | 0.0449 | 0.5735 | 7.37% |

Mean positive prevalence was 7.77%. The MLP slightly exceeded the GNN on average precision. This experiment gives no empirical reason to prefer the graph model. The paper’s 0.85 average-precision target remains open. The 8% validation review budget is a demo choice. Full results are in `risk/evaluation.json`. The paper’s HGT, entity-disjoint experiments, external benchmark and fairness evaluation are later research work.

`make train` regenerates candidate weights and a report under `experiments/retrained/`. The gateway embeds the approved weights digest and threshold at build time. Promoting new weights requires updating `risk/weights.json` and rebuilding the gateway.

### Developer and research commands

```bash
# Rebuild the core applications from source with Rust 1.95+, Go 1.24.6+, a C toolchain and Node 22+
make build
(cd gateway && cargo test --locked)
(cd node && go test -buildvcs=false ./...)
(cd gateway && cargo bench --bench evidence)

# Optional browser test after make setup
.venv/bin/python -m pip install playwright
.venv/bin/python -m playwright install chromium
.venv/bin/python tests/studio.py

# Offline research checks
lean formal/Gate.lean
java -jar /path/to/tla2tools.jar -config formal/Mandate.cfg formal/Mandate.tla
(cd extensions/native && c++ -O2 -std=c++17 -shared -fPIC graph.cpp -o libgraph.so)
.venv/bin/python extensions/native/graph.py
(cd extensions/circom && npm ci && npm run check)
```

Rust builds use the locked dependencies and vendored Protobuf compiler. Go and Python gRPC bindings are checked in and originate from `proto/sentinel.proto`. To rebuild the Solidity artifacts, use solc-js 0.8.28 with optimization enabled on `contracts/AuditAnchor.sol`. A source-only build on another platform also needs a native NATS Server 2.11.3 and Anvil 1.5.0. Place compatible binaries in `bin/` or remove the platform-specific copies from your extracted project and supply the tools on PATH. The supervisor uses POSIX file locking.

### Deployment boundary

This is a synthetic, single-host federation. The two Go nodes have separate keys, witness databases and durable subscriptions, but a host administrator controls all local processes. The Treasury adapter holds the demo wallet and auditor keys behind role-specific sessions. Fixture credentials contain a holder binding and an eligibility assertion. The Clinic deliberately reuses the synthetic subject alias in its rejected cross-recipient test. Production per-domain pseudonym issuance, holder-device custody, live MFA and standard W3C presentations require additional integration.

All demo stores and logs live under the private state directory. SQLite is unencrypted and receipt retention is manual. Domain-specific private logs, independent administration, key management and retention/deletion policies require implementation before handling personal data. One Anvil node demonstrates contract behavior. Consortium consensus and Byzantine fault tolerance remain untested. The starter contract covers evidence anchoring. Institution, model and consent governance use local authorities.

The optional Circom circuit checks synthetic issuance and active-status paths, enrollment, birth-date cutoff, expiry and holder-secret binding to challenge, audience and purpose. Its test compiles constraints and evaluates witnesses. A verifier would still have to authenticate roots and dates, consume challenges and verify a proof. The runtime uses signed credentials. No proving key, trusted setup or deployed ZK verifier is included.

The Lean theorem and Z3 checks describe an abstract decision gate. TLC checked 52 distinct states with three capabilities, a two-unit allowance and one irreversible revocation. These are bounded or model-level results. They do not prove the Rust service, network or legal validity of the policy. The prototype covers one benefit workflow. Healthcare, education and identity integrations have separate trust and authorization requirements.

