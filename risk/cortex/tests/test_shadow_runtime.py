import hashlib

import grpc
import pytest
import torch

from risk.cortex.models.multitask import MultiTaskChronos

from risk.cortex.runtime import cortex_shadow_pb2 as pb
from risk.cortex.runtime import cortex_shadow_pb2_grpc as rpc

from risk.cortex.runtime.engine import (
    ShadowEngine,
    decode_event,
    load_engine,
)

from risk.cortex.runtime.service import build_server


torch.set_num_threads(2)

TOKEN = "a" * 64
DIGEST = "b" * 64


def observation(index):
    return pb.ShadowEvent(
        event_id=f"{index + 100:064x}",
        timestamp_ms=1000 + index * 1000,
        citizen_id="1" * 64,
        device_id="2" * 64,
        institution_id="3" * 64,
        issuer_id="4" * 64,
        credential_id="5" * 64,
        session_id="6" * 64,
        consent_id="7" * 64,
        resource_id="8" * 64,
        amount_minor=1250,
        failed_attempts=0,
        strong_session_proxy=True,
    )


def checkpoint(model):
    return {
        "model_name": "multitask_chronos",
        "hidden_dim": 8,
        "history_window": 4,
        "state_dict": model.state_dict(),
        "class_weight": 0.5,
        "link_weight": 0.2,
        "calibration": {
            "scale": 1.0,
            "bias": 0.0,
        },
        "review_threshold": 0.5,
        "uncertainty_threshold": 0.8,
    }


def engine(reset_after=512):
    model = MultiTaskChronos(hidden_dim=8)
    model.eval()

    return ShadowEngine(
        model,
        checkpoint(model),
        DIGEST,
        reset_after=reset_after,
    )


def test_duplicate_observation():
    runtime = engine()

    first = runtime.observe(observation(0))
    second = runtime.observe(observation(0))

    assert first == second
    assert runtime.observations == 1
    assert first.advisory_only
    assert 0 <= first.risk_probability <= 1


def test_conflicting_and_late_observations():
    runtime = engine()

    runtime.observe(observation(2))

    changed = observation(2)
    changed.amount_minor = 999

    with pytest.raises(ValueError):
        runtime.observe(changed)

    with pytest.raises(ValueError):
        runtime.observe(observation(1))

    assert runtime.observations == 1


def test_bounded_memory_reset():
    runtime = engine(reset_after=2)

    runtime.observe(observation(0))
    runtime.observe(observation(1))

    response = runtime.observe(observation(2))

    assert response.memory_epoch == 1
    assert response.observations == 1
    assert len(runtime.history) == 1


def test_checkpoint_digest(tmp_path):
    model = MultiTaskChronos(hidden_dim=8)

    path = tmp_path / "model.pt"

    torch.save(checkpoint(model), path)

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    runtime = load_engine(path, digest)

    assert runtime.digest == digest

    with pytest.raises(
        ValueError, match="digest mismatch"
    ):
        load_engine(path, "0" * 64)


def test_grpc_authentication():
    server = build_server(engine(), TOKEN)

    port = server.add_insecure_port(
        "127.0.0.1:0"
    )

    server.start()

    try:
        with grpc.insecure_channel(
            f"127.0.0.1:{port}"
        ) as channel:

            stub = rpc.CortexShadowStub(channel)

            with pytest.raises(grpc.RpcError) as error:
                stub.Observe(
                    observation(0),
                    timeout=5,
                )

            assert error.value.code() == (
                grpc.StatusCode.UNAUTHENTICATED
            )

            response = stub.Observe(
                observation(0),
                timeout=5,
                metadata=(
                    ("authorization", TOKEN),
                ),
            )

            assert response.advisory_only
            assert response.model_sha256 == DIGEST

    finally:
        server.stop(0).wait()


def test_invalid_input():
    request = observation(0)
    request.citizen_id = "raw-citizen-id"

    with pytest.raises(ValueError):
        decode_event(request)
