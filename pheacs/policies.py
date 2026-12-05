"""Severity scores and queue priorities. Higher priority is served first."""
import hashlib
import random
from dataclasses import dataclass

POLICIES = ("fifo", "severity", "aging")
SCORE_SOURCES = ("predicted", "reference", "perturbed")
SEVERITY_SCALE = 1e9
TIE_BREAK = 1e-9


@dataclass(frozen=True)
class Policy:
    name: str = "fifo"
    score_source: str = "predicted"
    perturb_sigma: float = 0.2
    aging_horizon: float = 30.0
    aging_cap: float = 60.0

    def __post_init__(self):
        if self.name not in POLICIES:
            raise ValueError(f"unknown policy {self.name!r}")
        if self.score_source not in SCORE_SOURCES:
            raise ValueError(f"unknown score source {self.score_source!r}")

    @property
    def time_varying(self) -> bool:
        return self.name == "aging"

    @classmethod
    def from_settings(cls, s) -> "Policy":
        return cls(s.policy, s.score_source, s.perturb_sigma, s.aging_horizon, s.aging_cap)


def severity(policy: Policy, request_id: str, predicted: float | None, reference: int | None) -> float:
    """predicted: model output. reference: ground-truth label. perturbed: label plus seeded
    Gaussian noise, a predictor whose error is controlled by perturb_sigma."""
    if policy.score_source == "predicted":
        return 0.5 if predicted is None else predicted
    if reference is None:
        raise ValueError(f"{policy.score_source} score source requires reference_label")
    if policy.score_source == "reference":
        return float(reference)
    seed = int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:8], "big")
    return min(1.0, max(0.0, reference + random.Random(seed).gauss(0, policy.perturb_sigma)))


def priority(policy: Policy, score: float, arrived_at: float, now: float) -> float:
    if policy.name == "fifo":
        return -arrived_at
    if policy.name == "severity":
        return score * SEVERITY_SCALE - arrived_at
    wait = min(max(0.0, now - arrived_at), policy.aging_cap)
    return score + wait / policy.aging_horizon - arrived_at * TIE_BREAK
