"""Bounded experimental CORTEX runtime inference."""

import hashlib
import hmac
import io
import math
import re
import threading

from collections import OrderedDict
from pathlib import Path

from risk.cortex.data.events import DPIEvent

from risk.cortex.inference.multitask import (
    assess_event,
    load_multitask_checkpoint,
)

from risk.cortex.explainability.history import replay_frame

from risk.cortex.runtime import cortex_shadow_pb2 as pb


DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
MAX_OBSERVATIONS = 512


def valid_digest(value):
    return (
        isinstance(value, str)
        and DIGEST_PATTERN.fullmatch(value) is not None
    )


def decode_event(request):
    identifiers = {
        name: getattr(request, name)
        for name in (
            "event_id",
            "citizen_id",
            "device_id",
            "institution_id",
            "issuer_id",
            "credential_id",
            "session_id",
            "consent_id",
            "resource_id",
        )
    }

    if not all(
        valid_digest(value)
        for value in identifiers.values()
    ):
        raise ValueError("Invalid observation identifiers")

    if request.timestamp_ms == 0:
        raise ValueError("Invalid timestamp")

    if request.amount_minor > 1_000_000_000:
        raise ValueError("Observation amount exceeds bounds")

    if request.failed_attempts > 1_000_000:
        raise ValueError("Observation failures exceed bounds")

    return DPIEvent(
        **identifiers,
        timestamp_ms=request.timestamp_ms,
        amount_minor=request.amount_minor,
        failed_attempts=request.failed_attempts,
        mfa_verified=request.strong_session_proxy,
    )


class ShadowEngine:

    def __init__(
        self,
        model,
        checkpoint,
        digest,
        reset_after=MAX_OBSERVATIONS,
    ):
        if model.training:
            raise ValueError("Evaluation model required")

        if not valid_digest(digest):
            raise ValueError("Invalid model digest")

        window = checkpoint["history_window"]

        if type(window) is not int or not 1 <= window <= 64:
            raise ValueError("Unsupported history window")

        if not 1 <= reset_after <= MAX_OBSERVATIONS:
            raise ValueError("Invalid memory reset limit")

        calibration = checkpoint["calibration"]

        if (
            not math.isfinite(calibration["scale"])
            or calibration["scale"] <= 0
            or not math.isfinite(calibration["bias"])
        ):
            raise ValueError("Invalid calibration")

        for key in (
            "review_threshold",
            "uncertainty_threshold",
        ):
            if not 0 <= checkpoint[key] <= 1:
                raise ValueError("Invalid advisory threshold")

        self.model = model
        self.checkpoint = checkpoint
        self.digest = digest

        self.window = window
        self.reset_after = reset_after

        self.history = ()
        self.memory = {}
        self.seen = OrderedDict()

        self.last_timestamp = -1
        self.observations = 0
        self.memory_epoch = 0

        self.lock = threading.Lock()

    def observe(self, request):
        event = decode_event(request)

        serialized = request.SerializeToString(
            deterministic=True
        )

        with self.lock:
            cached = self.seen.get(event.event_id)

            if cached is not None:
                original, response = cached

                if original != serialized:
                    raise ValueError(
                        "Conflicting duplicate observation"
                    )

                return pb.ShadowAssessment.FromString(
                    response
                )

            if event.timestamp_ms < self.last_timestamp:
                raise ValueError("Out-of-order observation")

            reset = (
                self.observations >= self.reset_after
            )

            history = () if reset else self.history

            pending_memory = (
                {} if reset else dict(self.memory)
            )

            history = (
                history + (event,)
            )[-self.window:]

            frame = replay_frame(
                history,
                len(history) - 1,
                self.window,
            )

            prediction = assess_event(
                self.model,
                self.checkpoint,
                frame,
                pending_memory,
            )

            count = (
                1 if reset else self.observations + 1
            )

            epoch = self.memory_epoch + int(reset)

            response = pb.ShadowAssessment(
                event_id=event.event_id,
                model_sha256=self.digest,
                risk_probability=prediction[
                    "risk_probability"
                ],
                predictive_uncertainty=prediction[
                    "predictive_uncertainty"
                ],
                risk_review_flag=prediction[
                    "risk_review_flag"
                ],
                uncertainty_flag=prediction[
                    "uncertainty_flag"
                ],
                predicted_threat=(
                    prediction["predicted_threat"] or ""
                ),
                advisory_only=True,
                observations=count,
                memory_epoch=epoch,
            )

            # Commit neural state only after successful inference.
            self.history = history
            self.memory = pending_memory
            self.last_timestamp = event.timestamp_ms
            self.observations = count
            self.memory_epoch = epoch

            self.seen[event.event_id] = (
                serialized,
                response.SerializeToString(),
            )

            while len(self.seen) > MAX_OBSERVATIONS:
                self.seen.popitem(last=False)

            return response


def load_engine(path, expected_digest):
    if not valid_digest(expected_digest):
        raise ValueError("Invalid expected checkpoint digest")

    with Path(path).open("rb") as handle:
        raw = handle.read(MAX_CHECKPOINT_BYTES + 1)

    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError("Checkpoint exceeds size limit")

    actual = hashlib.sha256(raw).hexdigest()

    if not hmac.compare_digest(actual, expected_digest):
        raise ValueError("Checkpoint digest mismatch")

    # Load exactly the bytes that were verified.
    model, checkpoint = load_multitask_checkpoint(
        io.BytesIO(raw)
    )

    return ShadowEngine(
        model,
        checkpoint,
        actual,
    )
