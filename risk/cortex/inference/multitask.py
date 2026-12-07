"""Restore and execute trusted local multi-task models."""

import math

import torch

from risk.cortex.models.multitask import MultiTaskChronos
from risk.cortex.evaluation.multitask import predictive_entropy
from risk.cortex.evaluation.calibration import calibrate


THREAT_NAMES = (
    "benign",
    "coordinated_fraud",
    "credential_misuse",
    "institutional_collusion",
)


def load_multitask_checkpoint(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["model_name"] != "multitask_chronos":
        raise ValueError("Unsupported checkpoint")

    model = MultiTaskChronos(
        hidden_dim=checkpoint["hidden_dim"]
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


@torch.no_grad()
def assess_event(model, checkpoint, frame, memory):
    if model.training:
        raise ValueError("Evaluation mode required")

    # Work on a temporary memory mapping so failed
    # predictions do not commit new recurrent state.
    pending_memory = dict(memory)

    output = model.step_multitask(
        frame, pending_memory
    )

    if not torch.isfinite(output.risk_logit):
        raise ValueError("Invalid risk output")

    probability = float(
        calibrate(
            output.risk_logit.item(),
            checkpoint["calibration"],
        )
    )

    if not math.isfinite(probability):
        raise ValueError("Invalid calibrated probability")

    uncertainty = float(
        predictive_entropy(probability)
    )

    threat = None
    distribution = None

    if checkpoint["class_weight"] > 0:
        if not torch.isfinite(output.threat_logits).all():
            raise ValueError("Invalid threat output")

        probabilities = torch.softmax(
            output.threat_logits,
            dim=0,
        )

        threat = THREAT_NAMES[
            probabilities.argmax().item()
        ]

        distribution = {
            name: float(value)
            for name, value in zip(
                THREAT_NAMES,
                probabilities.tolist(),
            )
        }

    surprise = None

    if (
        checkpoint["link_weight"] > 0
        and output.link_logits is not None
    ):
        log_probabilities = torch.log_softmax(
            output.link_logits, dim=0
        )

        surprise = float(
            -log_probabilities[
                output.link_target
            ].item()
        )

        if not math.isfinite(surprise):
            raise ValueError("Invalid relational surprise")

    risk_flag = (
        probability > checkpoint["review_threshold"]
    )

    uncertainty_flag = (
        uncertainty > checkpoint["uncertainty_threshold"]
    )

    result = {
        "event_id": frame.event_id,
        "risk_probability": probability,
        "predicted_threat": threat,
        "threat_distribution": distribution,
        "relational_surprise": surprise,
        "predictive_uncertainty": uncertainty,
        "risk_review_flag": risk_flag,
        "uncertainty_flag": uncertainty_flag,
        "advisory_only": True,
    }

    memory.update(pending_memory)

    return result
