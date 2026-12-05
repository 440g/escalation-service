"""Scheduling metrics shared by the simulator and the live-system load generator."""
import numpy as np


def _pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


def summarize(records: list[dict]) -> dict:
    """records need arrived_at, first_claimed_at, completed_at, reference_label (eligible requests only)."""
    rec = [r for r in records if r.get("first_claimed_at") is not None]
    wait = np.array([r["first_claimed_at"] - r["arrived_at"] for r in rec])
    urgent = np.array([r["reference_label"] == 1 for r in rec], dtype=bool)
    start = min(r["arrived_at"] for r in records)
    end = max((r["completed_at"] or r["first_claimed_at"]) for r in rec) if rec else start
    out = {"n": len(records), "served": len(rec), "throughput_per_s": len(rec) / max(end - start, 1e-9), "max_wait": float(wait.max()) if len(rec) else float("nan")}
    for name, mask in (("all", np.ones_like(urgent)), ("urgent", urgent), ("non_urgent", ~urgent)):
        out[f"p50_{name}"] = _pct(wait[mask], 50)
        out[f"p95_{name}"] = _pct(wait[mask], 95)
    return out


def backlog(records: list[dict], t: np.ndarray) -> np.ndarray:
    """Number of requests waiting for a human at each time in t."""
    arr = np.array([r["arrived_at"] for r in records])
    clm = np.array([r["first_claimed_at"] if r["first_claimed_at"] is not None else np.inf for r in records])
    return np.array([((arr <= x) & (clm > x)).sum() for x in t])
