"""Offline proof verification against a provisioned pin and an independent node's checkpoint."""

import argparse, hashlib, json, sqlite3
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(proof, pin, witness):
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pin))
    body = proof["body"].encode()
    key.verify(bytes.fromhex(proof["signature"]), body)
    key.verify(
        bytes.fromhex(proof["checkpoint_signature"]), proof["checkpoint"].encode()
    )
    c = json.loads(proof["checkpoint"])
    require(c["type"] == "sentinel.checkpoint.v1", "wrong checkpoint type")
    require(
        (c["epoch"], c["root"], c["size"]) == witness, "checkpoint differs from witness"
    )
    index, size = proof["index"], c["size"]
    require(type(index) is int and 0 <= index < size <= 64, "invalid position")
    sides = []
    while size > 1:
        split = 1 << ((size - 1).bit_length() - 1)
        if index < split:
            sides.append("right")
            size = split
        else:
            sides.append("left")
            index -= split
            size -= split
    require([side for side, _ in proof["path"]] == sides[::-1], "invalid tree shape")
    salt = bytes.fromhex(proof["salt"])
    require(len(salt) == 32, "invalid salt")
    h = hashlib.sha256(
        b"\0"
        + len(body).to_bytes(4, "big")
        + body
        + proof["signature"].encode("ascii")
        + salt
    ).digest()
    for side, s in proof["path"]:
        v = bytes.fromhex(s)
        require(len(v) == 32, "invalid sibling")
        h = hashlib.sha256(b"\1" + (v + h if side == "left" else h + v)).digest()
    require(h.hex() == c["root"], "inclusion failed")
    return json.loads(body)["id"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("proof", type=Path)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--witness-db", type=Path, required=True)
    a = p.parse_args()
    proof = json.loads(a.proof.read_text())
    epoch = json.loads(proof["checkpoint"])["epoch"]
    db = sqlite3.connect(a.witness_db.resolve().as_uri() + "?mode=ro", uri=True)
    pin = db.execute(
        "SELECT epoch,root,size FROM checkpoints WHERE epoch=?", (epoch,)
    ).fetchone()
    print("Verified receipt", verify(proof, a.key.read_text().strip(), pin))
