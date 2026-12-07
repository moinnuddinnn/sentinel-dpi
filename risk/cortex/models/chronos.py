"""Temporal heterogeneous graph learning with entity memory."""

import math

import torch
from torch import nn

from risk.cortex.models.hgt import SentinelHGT
from risk.cortex.data.temporal import ENTITY_ROLES


def detach_memory(memory):
    """Truncate gradient history without losing memory values."""

    for key, (hidden, timestamp) in memory.items():
        memory[key] = hidden.detach(), timestamp


class ChronosHGT(nn.Module):

    def __init__(self, hidden_dim=32, dropout=0.15):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.encoder = SentinelHGT(
            hidden_dim=hidden_dim,
            heads=4,
            layers=2,
            dropout=dropout,
        )

        self.memory_cell = nn.GRUCell(
            hidden_dim + 2,
            hidden_dim,
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                hidden_dim * (1 + len(ENTITY_ROLES)),
                hidden_dim,
            ),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def encode_step(self, frame, memory, use_memory=True):
        embeddings = self.encoder.encode(frame.graph)

        request = embeddings["request"][
            frame.target_index
        ]

        # Update each typed entity only once per event,
        # even if it appears in more than one role.
        references = {
            entity.key: entity
            for entity in frame.entities
        }

        keys = tuple(references)

        observations = []
        previous_states = []
        temporal_features = []

        for key in keys:
            entity = references[key]

            observation = embeddings[
                entity.node_type
            ][entity.node_index]

            previous = (
                memory.get(key)
                if use_memory
                else None
            )

            if previous is None:
                hidden = torch.zeros_like(request)
                elapsed = 0.0
                seen = 0.0

            else:
                hidden, last_timestamp = previous

                delta = (
                    frame.timestamp_ms - last_timestamp
                )

                if delta < 0:
                    raise ValueError(
                        "Temporal memory received an older event"
                    )

                elapsed = math.log1p(
                    delta / 1000.0
                ) / 10.0

                seen = 1.0

            observations.append(observation)
            previous_states.append(hidden)
            temporal_features.append([elapsed, seen])

        inputs = torch.cat(
            (
                torch.stack(observations),
                request.new_tensor(temporal_features),
            ),
            dim=1,
        )

        updated = self.memory_cell(
            inputs,
            torch.stack(previous_states),
        )

        states = {
            key: updated[index]
            for index, key in enumerate(keys)
        }

        if use_memory:
            for key, hidden in states.items():
                memory[key] = (
                    hidden,
                    frame.timestamp_ms,
                )

        fused = torch.cat(
            [
                request,
                *[
                    states[entity.key]
                    for entity in frame.entities
                ],
            ],
            dim=0,
        )

        representation = self.fusion(fused)

        return representation

    def step(self, frame, memory, use_memory=True):
        representation = self.encode_step(
            frame, memory, use_memory=use_memory
        )

        return self.encoder.risk_head(
            representation
        ).squeeze(-1)
