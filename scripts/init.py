"""Provision a new, private, local synthetic federation. Refuse to overwrite identity or state."""

import argparse, json, os, secrets, sqlite3, time
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[1]


def encode(item):
    return json.dumps(item, separators=(",", ":"), sort_keys=True)


def terms(now):
    return dict(
        holder="pair-17",
        recipient="treasury",
        resource="benefit",
        operation="disburse",
        purpose="student-support",
        jurisdiction="demo",
        currency="INR",
        per_use=2500,
        total=10000,
        uses=8,
        interval=2,
        until=now + 86400,
    )


def main(directory):
    os.umask(0o077)
    directory.mkdir(parents=True, exist_ok=False)
    keys = {
        name: Ed25519PrivateKey.generate()
        for name in ["issuer", "pair-17", "treasury", "clinic", "auditor", "gateway"]
    }
    now = int(time.time())
    db = sqlite3.connect(directory / "state.db")
    db.executescript((ROOT / "gateway/schema.sql").read_text())
    for name, key in keys.items():
        public = key.public_key().public_bytes_raw().hex()
        (directory / (name + ".pub")).write_text(public)
        (directory / (name + ".key")).write_text(key.private_bytes_raw().hex())
        role = {
            "pair-17": "holder",
            "issuer": "issuer",
            "auditor": "auditor",
            "gateway": "gateway",
        }.get(name, "institution")
        db.execute("INSERT INTO principals VALUES (?,?,?,1)", (name, role, public))
    credential = encode(
        dict(
            issuer="issuer",
            holder="pair-17",
            eligible=True,
            until=now + 86400,
            holder_key=keys["pair-17"].public_key().public_bytes_raw().hex(),
        )
    )
    db.execute(
        "INSERT INTO credentials(subject,payload,signature,active) VALUES (?,?,?,1)",
        ("pair-17", credential, keys["issuer"].sign(credential.encode()).hex()),
    )
    command = encode(
        dict(
            actor="pair-17",
            kind="grant",
            aud="sentinel-local-v1",
            nonce=secrets.token_hex(16),
            at=now,
            data={"expected": 0, "terms": terms(now)},
        )
    )
    db.execute(
        "INSERT INTO mandates(id,holder,epoch,active,signed_terms,signature) VALUES ('benefit-17','pair-17',1,1,?,?)",
        (command, keys["pair-17"].sign(command.encode()).hex()),
    )
    for org in ("treasury", "clinic"):
        for profile, failures, age, observed in [
            ("routine", 0, 260, now),
            ("step-up", 8, 1, now),
            ("stale", 0, 260, now - 90000),
        ]:
            device = org + "-" + profile
            db.execute(
                "INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    device,
                    org,
                    "pair-17",
                    device,
                    failures,
                    age,
                    2,
                    now + 86400,
                    observed,
                ),
            )
            db.executemany(
                "INSERT INTO edges VALUES (?,?,?,?)",
                [(org, device, now - j, failures / 8) for j in range(1, 13)],
            )
    db.commit()
    db.close()
    env = {"INTERNAL_TOKEN": secrets.token_hex(32), "NATS_TOKEN": secrets.token_hex(32)}
    for role in ("wallet", "operator", "auditor", "clinic_operator"):
        env[role.upper() + "_PASSWORD"] = secrets.token_urlsafe(14)
    (directory / "local.env").write_text("".join(f"{k}={v}\n" for k, v in env.items()))
    print("Provisioned treasury, clinic, one wallet and an auditor in", directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    main(p.parse_args().directory)
