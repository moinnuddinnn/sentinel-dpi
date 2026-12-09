"""Run against a fresh federation. All scenarios use the same public interfaces as the studio."""

import argparse, concurrent.futures, copy, http.cookiejar, json, secrets, signal, sqlite3, ssl, subprocess, sys, tempfile, time
from pathlib import Path
from urllib import error, request
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evidence"), str(ROOT / "scripts")]
from verify import verify
from init import terms
from run import wait, rpc
from issuer import update as issuer_update


def check(test, label):
    if not test:
        raise AssertionError(label)
    print("PASS", label, flush=True)


class Desk:
    def __init__(self, url, role, password):
        self.url = url
        self.opener = request.build_opener(
            request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
            request.ProxyHandler({}),
        )
        self.call("/api/login", {"role": role, "password": password})

    def call(self, path, data=None):
        req = request.Request(
            self.url + path,
            None if data is None else json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        )
        with self.opener.open(req, timeout=10) as res:
            return json.load(res)

    def cmd(self, kind, **data):
        return self.call("/api/action", {"kind": kind, "data": data})


def rejected(fn, status):
    try:
        fn()
    except error.HTTPError as e:
        return e.code == status
    return False


def authorize(desk, profile="routine", org="treasury", **override):
    q = dict(
        session=org + "-" + profile,
        holder="pair-17",
        mandate="benefit-17",
        resource="benefit",
        operation="disburse",
        purpose="student-support",
        jurisdiction="demo",
        currency="INR",
        amount=1250,
        policy="benefit-v1",
    )
    return desk.cmd("authorize", **(q | override))


def scenarios(state, chain):
    conf = dict(
        line.split("=", 1) for line in (state / "local.env").read_text().splitlines()
    )
    op, wallet, audit = [
        Desk("http://127.0.0.1:8080", r, conf[r.upper() + "_PASSWORD"])
        for r in ("operator", "wallet", "auditor")
    ]
    clinic = Desk("http://127.0.0.1:8082", "operator", conf["CLINIC_OPERATOR_PASSWORD"])
    a = authorize(op)
    check(
        a["decision"] == "PERMIT" and a["capability"],
        "routine signed request permitted",
    )
    first = a["receipt"]["id"]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        effects = list(
            pool.map(
                lambda _: op.cmd("consume", capability=a["capability"])["decision"],
                range(2),
            )
        )
    check(
        sorted(effects) == ["APPLIED", "DENY"],
        "concurrent redemption produces one effect",
    )
    time.sleep(2.1)
    r = authorize(op, "step-up")
    check(
        r["decision"] == "REVIEW" and "capability" not in r,
        "elevated authorized session sent to review",
    )
    wallet.cmd("appeal", id=r["receipt"]["id"])
    check(
        any(v["appealed"] for v in audit.cmd("status")["receipts"]),
        "citizen appeal visible to review staff",
    )
    rechecked = op.cmd("reassess", id=r["receipt"]["id"], session="treasury-routine")
    check(
        rechecked["decision"] == "PERMIT" and "capability" in rechecked,
        "step-up re-evaluates the original request before issuing a new capability",
    )
    check(
        rejected(
            lambda: op.cmd(
                "reassess", id=r["receipt"]["id"], session="treasury-routine"
            ),
            409,
        ),
        "closed review case cannot issue a second capability",
    )
    check(
        authorize(op, "stale")["decision"] == "HOLD", "stale evidence holds the request"
    )
    check(
        authorize(clinic, org="clinic")["reason"] == "scope_mismatch",
        "second institution cannot use Treasury consent",
    )
    check(
        authorize(op, amount=2501)["reason"] == "mandate_limit",
        "per-payment ceiling enforced",
    )
    check(
        authorize(op, purpose="marketing")["decision"] == "DENY",
        "out-of-purpose request denied",
    )
    check(authorize(op, policy="v0")["decision"] == "DENY", "obsolete policy rejected")
    pending = authorize(op)
    check(pending["decision"] == "PERMIT", "second scoped capability issued")
    check(
        rejected(lambda: clinic.cmd("consume", capability=pending["capability"]), 403),
        "capability bound to issuing institution",
    )
    m = wallet.cmd("status")["mandate"]
    wallet.cmd("revoke", expected=m["epoch"])
    check(
        authorize(op)["reason"] == "mandate_inactive",
        "revocation wins over routine low-risk profile",
    )
    check(
        op.cmd("consume", capability=pending["capability"])["decision"] == "DENY",
        "pre-revocation capability blocked at effect",
    )
    check(
        rejected(
            lambda: wallet.cmd(
                "grant", expected=m["epoch"], terms=terms(int(time.time()))
            ),
            409,
        ),
        "stale grant cannot overwrite a newer epoch",
    )
    wallet.cmd("grant", expected=m["epoch"] + 1, terms=terms(int(time.time())))
    check(
        op.cmd("consume", capability=pending["capability"])["reason"]
        == "epoch_changed",
        "regrant does not revive old capability",
    )
    check(
        rejected(lambda: audit.cmd("consume", capability="x"), 403),
        "auditor cannot initiate an effect",
    )
    check(
        rejected(lambda: clinic.cmd("proof", id=first), 403),
        "cross-institution receipt reads are scoped",
    )
    # Replay the exact signed bytes at the TLS gateway boundary.
    key = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex((state / "treasury.key").read_text())
    )
    raw = json.dumps(
        dict(
            actor="treasury",
            kind="status",
            aud="sentinel-local-v1",
            at=int(time.time()),
            nonce=secrets.token_hex(16),
            data={},
        )
    )
    signed = {"payload": raw, "signature": key.sign(raw.encode()).hex()}
    opener = request.build_opener(
        request.ProxyHandler({}),
        request.HTTPSHandler(
            context=ssl.create_default_context(cafile=str(state / "ca.pem"))
        ),
    )

    def direct(v):
        with opener.open(
            request.Request(
                "https://127.0.0.1:8081/v1/command",
                json.dumps(v).encode(),
                {"Content-Type": "application/json"},
            ),
            timeout=5,
        ) as res:
            return json.load(res)

    direct(signed)
    check(rejected(lambda: direct(signed), 409), "exact signed request replay rejected")
    check(
        rejected(lambda: direct(signed | {"signature": "00" * 64}), 401),
        "invalid institutional signature rejected",
    )

    def get_proof():
        p = audit.cmd("proof", id=first)
        return p if not p.get("pending") else None

    proof = wait(get_proof)
    cp = json.loads(proof["checkpoint"])
    epoch = cp["epoch"]

    def observed(d):
        w = d.call("/api/checkpoint?epoch=" + str(epoch))
        return w if not w.get("pending") and (not chain or w["chain_root"]) else None

    observed1 = wait(lambda: observed(audit))
    observed2 = wait(lambda: observed(clinic))
    check(
        observed1["root"] == observed2["root"] == cp["root"],
        "both Go nodes independently recorded the signed checkpoint",
    )
    if chain:
        check(
            observed2["chain_root"] == cp["root"],
            "Go chain index agrees with Solidity anchor",
        )
    pin = (state / "gateway.pub").read_text()
    w = (epoch, observed2["root"], observed2["size"])
    check(
        verify(proof, pin, w) == first, "offline verifier accepts the committed receipt"
    )
    tampered = copy.deepcopy(proof)
    tampered["body"] = tampered["body"].replace("PERMIT", "ALTERED")
    try:
        verify(tampered, pin, w)
    except InvalidSignature:
        pass
    else:
        raise AssertionError("modified receipt passed")
    print("PASS edited receipt rejected")
    tampered = proof | {"salt": "00" * 32}
    try:
        verify(tampered, pin, w)
    except ValueError:
        pass
    else:
        raise AssertionError("modified salt passed")
    print("PASS modified Merkle opening rejected")
    with sqlite3.connect(state / "state.db") as db:
        check(
            db.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 1,
            "exactly one durable payment",
        )
    live = authorize(op)
    assert live["decision"] == "PERMIT"
    issuer_update(state, False, 0)
    check(
        authorize(op)["reason"] == "credential_invalid",
        "issuer suspension blocks a routine request",
    )
    check(
        op.cmd("consume", capability=live["capability"])["reason"]
        == "credential_invalid",
        "issuer suspension blocks an outstanding capability",
    )
    check(
        rejected(lambda: issuer_update(state, True, 0), 409),
        "stale issuer status cannot overwrite suspension",
    )
    issuer_update(state, True, 1)
    check(
        op.cmd("consume", capability=live["capability"])["reason"]
        == "credential_epoch_changed",
        "reactivation does not revive a capability from a prior credential epoch",
    )
    if chain:
        test_contract(state)


def test_contract(state):
    addr = (state / "contract.address").read_text()
    accounts = rpc("eth_accounts", [])
    # Use a fresh contract so tests do not change the gateway's real checkpoint sequence.
    tx = rpc(
        "eth_sendTransaction",
        [
            {
                "from": accounts[0],
                "data": "0x" + (ROOT / "contracts/AuditAnchor.bin").read_text().strip(),
                "gas": "0x300000",
            }
        ],
    )
    test = wait(lambda: rpc("eth_getTransactionReceipt", [tx]))["contractAddress"]
    assert test != addr
    selector = rpc(
        "web3_sha3", ["0x" + b"anchor(uint256,bytes32,bytes32,uint32)".hex()]
    )[:10]

    def write(actor, epoch, root, prev, size):
        data = selector + "".join(f"{x:064x}" for x in (epoch, root, prev, size))
        try:
            tx = rpc(
                "eth_sendTransaction",
                [{"from": actor, "to": test, "data": data, "gas": "0x30000"}],
            )
        except ValueError as exc:
            if "revert" in str(exc).lower():
                return False
            raise
        return wait(lambda: rpc("eth_getTransactionReceipt", [tx]))["status"] == "0x1"

    check(
        not write(accounts[1], 1, 123, 0, 1), "contract rejects unauthorized publisher"
    )
    check(write(accounts[0], 1, 123, 0, 1), "contract accepts valid publisher batch")
    check(not write(accounts[0], 1, 123, 0, 1), "contract rejects duplicate epoch")
    check(
        not write(accounts[0], 2, 456, 0, 1), "contract rejects incorrect predecessor"
    )
    check(not write(accounts[0], 2, 456, 123, 0), "contract rejects empty batch")
    check(write(accounts[0], 2, 456, 123, 3), "contract accepts linked successor")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--witness-only", action="store_true")
    parser.add_argument("--cortex-checkpoint")
    parser.add_argument("--cortex-digest")
    parser.add_argument(
        "--cortex-expect-unavailable",
        action="store_true",
    )

    args = parser.parse_args()

    if bool(args.cortex_checkpoint) != bool(args.cortex_digest):
        parser.error("Configure both CORTEX arguments")

    if args.cortex_expect_unavailable and not args.cortex_checkpoint:
        parser.error("Shadow failure test requires CORTEX configuration")
    with tempfile.TemporaryDirectory(prefix="sentinel-test-") as td:
        state = Path(td) / "state"
        with (Path(td) / "run.log").open("w") as log:
            cmd = [
                sys.executable,
                str(ROOT / "scripts/run.py"),
                "--state",
                str(state),
            ] + (["--witness-only"] if args.witness_only else [])
            if args.cortex_checkpoint:
                cmd += [
                    "--cortex-checkpoint",
                    args.cortex_checkpoint,
                    "--cortex-digest",
                    args.cortex_digest,
                ]

            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:

                def ready():
                    if proc.poll() is not None:
                        raise RuntimeError(
                            "Test federation could not start. Stop any running demo and check local dependencies."
                        )
                    if "Ctrl-C stops" not in (Path(td) / "run.log").read_text():
                        return False
                    with request.urlopen(
                        "http://127.0.0.1:8082/health", timeout=0.2
                    ) as res:
                        return res.status == 200

                wait(ready)
                if args.cortex_checkpoint:
                    cortex_log = state / "cortex.log"

                    expected_startup = (
                        "Checkpoint digest mismatch"
                        if args.cortex_expect_unavailable
                        else "shadow service ready"
                    )

                    wait(
                        lambda: expected_startup in cortex_log.read_text()
                    )

                scenarios(state, not args.witness_only)

                if args.cortex_checkpoint:
                    expected = (
                        "cortex shadow unavailable"
                        if args.cortex_expect_unavailable
                        else "cortex shadow accepted"
                    )

                    gateway_log = state / "gateway.log"

                    wait(
                        lambda: expected in gateway_log.read_text()
                    )

                    check(
                        True,
                        "CORTEX shadow runtime isolation verified",
                    )

                    def durable_state():
                        with sqlite3.connect(
                            state / "state.db"
                        ) as db:
                            total, delivered = db.execute(
                                """SELECT COUNT(*),
                                   COUNT(response)
                                   FROM cortex_outbox"""
                            ).fetchone()

                        if args.cortex_expect_unavailable:
                            return total > 0 and delivered == 0

                        return total > 0 and delivered == total

                    wait(durable_state)

                    check(
                        True,
                        "CORTEX durable outbox verified",
                    )
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                proc.wait(timeout=35)
