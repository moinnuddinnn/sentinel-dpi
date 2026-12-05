"""A service outage, restart with durable state, and two permits competing for the last allowance."""

import os, signal, subprocess, sys, tempfile, time
from contextlib import contextmanager
from pathlib import Path
from acceptance import ROOT, Desk, authorize, check, terms, wait


@contextmanager
def federation(state, isolated_risk):
    env = dict(os.environ)
    if isolated_risk:
        env["RISK_URL"] = "http://127.0.0.1:59099"
    log = state.parent / "start.log"
    with log.open("w") as out:
        p = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts/run.py"), "--state", str(state)],
            env=env,
            stdout=out,
            stderr=out,
        )
        try:

            def ready():
                if p.poll() is not None:
                    raise RuntimeError("Federation failed to start")
                return "Ctrl-C stops" in log.read_text()

            wait(ready)
            conf = dict(
                line.split("=", 1)
                for line in (state / "local.env").read_text().splitlines()
            )
            yield [
                Desk("http://127.0.0.1:8080", r, conf[r.upper() + "_PASSWORD"])
                for r in ("operator", "wallet", "auditor")
            ]
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
            p.wait(timeout=35)


def observed(audit, receipt):
    proof = audit.cmd("proof", id=receipt)
    if proof.get("pending"):
        return None
    import json

    epoch = json.loads(proof["checkpoint"])["epoch"]
    w = audit.call("/api/checkpoint?epoch=" + str(epoch))
    return w if w.get("chain_root") else None


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="sentinel-recovery-") as d:
        state = Path(d) / "state"
        with federation(state, True) as (op, wallet, audit):
            held = authorize(op)
            check(
                held["decision"] == "HOLD" and held["reason"] == "risk_unavailable",
                "unreachable risk service gives HOLD",
            )
            rid = held["receipt"]["id"]
            wallet.cmd("revoke", expected=1)
            check(
                authorize(op)["decision"] == "DENY",
                "known invalidity still takes precedence during an outage",
            )
            checkpoint = wait(lambda: observed(audit, rid))
        with federation(state, False) as (op, wallet, audit):
            check(
                wait(lambda: observed(audit, rid))["chain_root"] == checkpoint["root"],
                "checkpoint and EVM state survive a full restart",
            )
            check(
                authorize(op)["decision"] == "DENY",
                "revocation survives a full restart",
            )
            limit = terms(int(time.time())) | {"total": 1250, "per_use": 1250}
            wallet.cmd("grant", expected=2, terms=limit)
            a, b = authorize(op), authorize(op)
            check(
                a["decision"] == b["decision"] == "PERMIT",
                "both authorizations see the remaining allowance",
            )
            check(
                op.cmd("consume", capability=a["capability"])["decision"] == "APPLIED",
                "one capability consumes the allowance",
            )
            time.sleep(2.1)
            result = op.cmd("consume", capability=b["capability"])
            check(
                result["decision"] == "DENY" and result["reason"] == "mandate_limit",
                "second capability cannot overdraw the mandate",
            )
