"""Multi-objective temporal heterogeneous graph intelligence."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from risk.cortex.models.chronos import ChronosHGT


@dataclass
class MultiTaskOutput:
    risk_logit: torch.Tensor
    threat_logits: torch.Tensor
    link_logits: torch.Tensor | None
    link_target: int | None


class MultiTaskChronos(ChronosHGT):

    def __init__(self, hidden_dim=32, dropout=0.15):
        super().__init__(
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.threat_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )

        self.citizen_projection = nn.Linear(
            hidden_dim, hidden_dim
        )

        self.device_projection = nn.Linear(
            hidden_dim, hidden_dim
        )

    def predict_link(self, frame, memory):
        citizen = next(
            entity for entity in frame.entities
            if entity.node_type == "citizen"
        )

        device = next(
            entity for entity in frame.entities
            if entity.node_type == "device"
        )

        candidates = sorted(
            key for key in memory
            if key[0] == "device"
        )

        if (
            citizen.key not in memory
            or device.key not in candidates
            or len(candidates) < 2
        ):
            return None, None

        citizen_memory = memory[citizen.key][0]

        device_memories = torch.stack([
            memory[key][0]
            for key in candidates
        ])

        query = self.citizen_projection(
            citizen_memory
        )

        keys = self.device_projection(
            device_memories
        )

        logits = (
            keys @ query
        ) / math.sqrt(self.hidden_dim)

        target = candidates.index(device.key)

        return logits, target

    def step_multitask(self, frame, memory):
        # Predict the observed relationship using prior state.
        link_logits, link_target = self.predict_link(
            frame, memory
        )

        # Only now incorporate the current observation.
        representation = self.encode_step(
            frame, memory
        )

        risk_logit = self.encoder.risk_head(
            representation
        ).squeeze(-1)

        threat_logits = self.threat_head(
            representation
        )

        return MultiTaskOutput(
            risk_logit=risk_logit,
            threat_logits=threat_logits,
            link_logits=link_logits,
            link_target=link_target,
        )
