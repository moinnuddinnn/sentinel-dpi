"""Configuration for reproducible DPI simulations."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    seed: int = 42
    citizen_count: int = 48
    institution_count: int = 6
    event_count: int = 240
    attack_campaigns: int = 12

    def __post_init__(self):
        for name in (
            "seed",
            "citizen_count",
            "institution_count",
            "event_count",
            "attack_campaigns",
        ):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")

        if self.seed < 0:
            raise ValueError("seed must be nonnegative")

        if self.citizen_count < 6:
            raise ValueError("At least six citizens required")

        if self.institution_count < 3:
            raise ValueError("At least three institutions required")

        if self.event_count < 6:
            raise ValueError("At least six events required")

        if not 0 <= self.attack_campaigns <= self.event_count // 6:
            raise ValueError("Invalid number of attack campaigns")

    @property
    def malicious_event_count(self):
        return self.attack_campaigns * 3

    @property
    def attack_prevalence(self):
        return self.malicious_event_count / self.event_count
