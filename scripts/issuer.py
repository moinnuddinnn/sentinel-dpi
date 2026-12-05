"""Fixture issuer console. A signed compare-and-set update suspends or reactivates one credential."""

import argparse, json, secrets, ssl, time
from pathlib import Path
from urllib import request
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def update(state, active, expected):
    key = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex((state / "issuer.key").read_text())
    )
    body = json.dumps(
        dict(
            actor="issuer",
            kind="credential_status",
            aud="sentinel-local-v1",
            at=int(time.time()),
            nonce=secrets.token_hex(16),
            data=dict(holder="pair-17", active=active, expected=expected),
        ),
        separators=(",", ":"),
    )
    raw = json.dumps(
        {"payload": body, "signature": key.sign(body.encode()).hex()}
    ).encode()
    tls = ssl.create_default_context(cafile=str(state / "ca.pem"))
    opener = request.build_opener(
        request.ProxyHandler({}), request.HTTPSHandler(context=tls)
    )
    req = request.Request(
        "https://127.0.0.1:8081/v1/command", raw, {"Content-Type": "application/json"}
    )
    with opener.open(req, timeout=5) as response:
        return json.load(response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["suspend", "reactivate"])
    parser.add_argument("--expected-epoch", type=int, required=True)
    parser.add_argument("--state", type=Path, default=Path(".state"))
    a = parser.parse_args()
    result = update(a.state, a.action == "reactivate", a.expected_epoch)
    print(
        "Credential epoch",
        result["epoch"],
        "active",
        result["active"],
        "receipt",
        result["receipt"]["id"],
    )
