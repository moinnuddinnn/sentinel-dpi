"""Run the local federation under one supervisor. Ctrl-C preserves evidence and stops its children."""

import argparse, fcntl, json, os, secrets, shutil, signal, socket, subprocess, sys, time, urllib.request
from pathlib import Path
from init import main as provision
from tls import create

ROOT = Path(__file__).resolve().parents[1]


def rpc(method, params):
    req = urllib.request.Request(
        "http://127.0.0.1:8545",
        json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params)).encode(),
        {"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=3) as res:
        body = json.load(res)
    if "error" in body:
        raise ValueError(body["error"]["message"])
    return body["result"]


def wait(check):
    last = None
    for _ in range(100):
        try:
            value = check()
            if value:
                return value
        except (OSError, ValueError) as exc:
            last = exc
        time.sleep(0.12)
    raise RuntimeError("Service startup timed out") from last


def find(name):
    path = ROOT / "bin" / name
    if path.is_file():
        return str(path)
    result = shutil.which(name)
    if not result:
        raise SystemExit("Missing " + name + ". See README for the build command.")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--witness-only", action="store_true")
    p.add_argument("--state", type=Path, default=ROOT / ".state")
    p.add_argument("--cortex-checkpoint", type=Path)
    p.add_argument("--cortex-digest")
    opts = p.parse_args()

    if bool(opts.cortex_checkpoint) != bool(opts.cortex_digest):
        p.error("Configure both CORTEX checkpoint and digest")

    if opts.cortex_digest:
        if (
            len(opts.cortex_digest) != 64
            or any(
                c not in "0123456789abcdef"
                for c in opts.cortex_digest
            )
        ):
            p.error("Invalid CORTEX SHA-256 digest")

        if not opts.cortex_checkpoint.is_file():
            p.error("CORTEX checkpoint does not exist")

        if not (ROOT / ".venv-cortex/bin/python").is_file():
            p.error("CORTEX environment unavailable")
    os.umask(0o077)
    state = opts.state.resolve()
    if not state.exists():
        provision(state)
    lock = (state / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This federation is already running.")
    if not (state / "gateway.pem").exists():
        create(state)
    env = dict(
        os.environ,
        SENTINEL_STATE=str(state),
        STUDIO_DIR=str(ROOT / "studio/public"),
        OPENBLAS_NUM_THREADS="1",
        GATEWAY_URL="https://127.0.0.1:8081",
        GATEWAY_CA=str(state / "ca.pem"),
        TLS_CERT=str(state / "gateway.pem"),
        TLS_KEY=str(state / "tls.key"),
    )
    env.update(
        line.split("=", 1) for line in (state / "local.env").read_text().splitlines()
    )
    env.pop("ANCHOR_ADDRESS", None)
    env.pop("EVM_RPC", None)

    # Shadow mode must be explicitly enabled.
    env.pop("CORTEX_SHADOW_TOKEN", None)
    env.pop("CORTEX_SHADOW_DIGEST", None)

    cortex_env = {}

    if opts.cortex_checkpoint:
        cortex_env = {
            "CORTEX_SHADOW_TOKEN": secrets.token_hex(32),
            "CORTEX_SHADOW_DIGEST": opts.cortex_digest,
        }
    ports = [4222, 50051, 50052, 8081, 8080, 8082] + (
        [] if opts.witness_only else [8545]
    )
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise SystemExit(f"Local port {port} is occupied.") from exc
    jobs = []
    commands = {}

    def start(name, args, extra=None):
        f = (state / (name + ".log")).open("ab", buffering=0)
        try:
            proc = subprocess.Popen(
                args,
                cwd=ROOT,
                start_new_session=(name == "cortex"),
                env=env | (extra or {}),
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        finally:
            f.close()
        commands[name] = (args, extra)
        jobs.append((name, proc))
        return proc

    def cleanup():
        for name, proc in reversed(jobs):
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        for _, proc in jobs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        if not opts.witness_only:
            anvil = find("anvil")
            start(
                "anvil",
                [
                    anvil,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8545",
                    "--chain-id",
                    "31337",
                    "--state",
                    str(state / "anvil.json"),
                    "--state-interval",
                    "2",
                    "--silent",
                ],
            )
            accounts = wait(lambda: rpc("eth_accounts", []))
            address_file = state / "contract.address"
            if address_file.exists():
                address = address_file.read_text().strip()
                if rpc("eth_getCode", [address, "latest"]) == "0x":
                    raise RuntimeError(
                        "Saved anchor missing on this chain. Check the Anvil state."
                    )
            else:
                code = (ROOT / "contracts/AuditAnchor.bin").read_text().strip()
                tx = rpc(
                    "eth_sendTransaction",
                    [{"from": accounts[0], "data": "0x" + code, "gas": "0x300000"}],
                )
                receipt = wait(lambda: rpc("eth_getTransactionReceipt", [tx]))
                if receipt["status"] != "0x1":
                    raise RuntimeError("Anchor deployment failed")
                address = receipt["contractAddress"]
                address_file.write_text(address)
            env.update(ANCHOR_ADDRESS=address, EVM_RPC="http://127.0.0.1:8545")
        nats_conf = state / "nats.conf"
        nats_conf.write_text(
            'listen: "127.0.0.1:4222"\nauthorization {token: "'
            + env["NATS_TOKEN"]
            + '"}\njetstream {store_dir: '
            + json.dumps(str(state / "stream"))
            + "}\n"
        )
        start("nats", [find("nats-server"), "-c", str(nats_conf)])
        start("risk", [sys.executable, "risk/service.py"])
        if opts.cortex_checkpoint:
            start(
                "cortex",
                [
                    str(ROOT / ".venv-cortex/bin/python"),
                    "-m",
                    "risk.cortex.runtime.service",
                    "--checkpoint",
                    str(opts.cortex_checkpoint.resolve()),
                    "--journal",
                    str(state / "cortex-journal.sqlite3"),
                ],
                cortex_env,
            )

        start(
            "gateway",
            [find("sentinel-gateway")],
            cortex_env,
        )
        for name, port in [("treasury", 8080), ("clinic", 8082)]:
            start(
                name,
                [find("sentinel-node")],
                {"INSTITUTION": name, "NODE_LISTEN": f"127.0.0.1:{port}"},
            )
        for port in ports:

            def available():
                for name, proc in jobs:
                    if name == "cortex":
                        continue

                    if proc.poll() is not None:
                        raise RuntimeError(f"{name} exited. See {state}/{name}.log")
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return True

            wait(available)
        print(
            "\nTreasury studio   http://127.0.0.1:8080\nClinic studio     http://127.0.0.1:8082\n",
            flush=True,
        )
        for role in ["operator", "wallet", "auditor", "clinic_operator"]:
            print(f"{role:9} {env[role.upper() + '_PASSWORD']}", flush=True)
        print(
            "\nCtrl-C stops all services. Each role uses a separate browser session.",
            flush=True,
        )
        retry_at = {}
        while True:
            for name, proc in jobs.copy():
                if proc.poll() is None:
                    continue
                if name not in retry_at:
                    print(
                        f"{name} stopped; retrying in two seconds. Log: {state}/{name}.log",
                        flush=True,
                    )
                    retry_at[name] = time.monotonic() + 2
                elif time.monotonic() >= retry_at[name]:
                    jobs.remove((name, proc))
                    start(name, *commands[name])
                    del retry_at[name]
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()


if __name__ == "__main__":
    main()
