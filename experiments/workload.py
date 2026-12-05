"""Seeded escalation workloads built from held-out TAU-USI conversations.

The same seed yields the same arrivals, prefixes and service times, so every policy
(in the simulator or on the live system) is compared on identical traffic."""
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from ml.train import CHECKPOINTS, load
from pheacs.risk import prefix


@dataclass
class Arrival:
    request_id: str
    offset: float
    conversation_id: str
    messages: list[dict]
    reference_label: int
    service_seconds: float
    escalation_requested: bool

    def payload(self, run_id: str, time_scale: float = 1.0) -> dict:
        body = asdict(self)
        body.pop("offset")
        body["service_seconds"] = self.service_seconds * time_scale
        return {**body, "run_id": run_id}


@dataclass(frozen=True)
class Load:
    rho: float
    workers: int
    service_mean: float = 60.0
    burst_factor: float = 1.0
    burst_window: tuple[float, float] = (0.3, 0.5)

    @property
    def rate(self) -> float:
        return self.rho * self.workers / self.service_mean


def held_out(data: str, split: str) -> list[dict]:
    test_ids = set(json.loads(Path(split).read_text())["test"])
    return [c for c in load(data) if c["id"] in test_ids]


def generate(convs: list[dict], n: int, load: Load, seed: int, eligible_frac: float = 1.0) -> list[Arrival]:
    rng = random.Random(seed)
    duration = n / load.rate
    lo, hi = (w * duration for w in load.burst_window)
    t, out = 0.0, []
    while len(out) < n:
        rate = load.rate * (load.burst_factor if lo <= t < hi else 1.0)
        t += rng.expovariate(rate)
        conv = rng.choice(convs)
        k = rng.choice([k for k in CHECKPOINTS if prefix(conv["messages"], k)])
        out.append(Arrival(
            request_id=f"s{seed}-{len(out):05d}",
            offset=t,
            conversation_id=conv["id"],
            messages=[{"role": m["role"], "content": m["content"]} for m in prefix(conv["messages"], k)],
            reference_label=conv["label"],
            service_seconds=rng.lognormvariate(0, 0.5) * load.service_mean / 1.1331,
            escalation_requested=rng.random() < eligible_frac,
        ))
    return out
