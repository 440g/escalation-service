"""Drive the live Compose deployment.

replay: plays a seeded workload in compressed real time and reports scheduling
        metrics in simulated seconds, directly comparable with simulate.py.
stress: submits requests as fast as a concurrency limit allows to find the intake
        and worker-coordination bottlenecks."""
import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

import httpx
import numpy as np

from experiments.analyze import summarize
from experiments.workload import Load, generate, held_out

RETRIES = 3


async def submit_all(client, payloads, concurrency, offsets=None):
    sem, t0, results = asyncio.Semaphore(concurrency), time.perf_counter(), []

    async def one(i, body):
        if offsets is not None:
            await asyncio.sleep(max(0.0, t0 + offsets[i] - time.perf_counter()))
        async with sem:
            start = time.perf_counter()
            for attempt in range(RETRIES):
                try:
                    r = await client.post("/requests", json=body)
                    break
                except httpx.TransportError:
                    if attempt == RETRIES - 1:
                        raise
            r.raise_for_status()
            results.append({"latency_ms": (time.perf_counter() - start) * 1000, "retries": attempt, **r.json()["timings"]})

    await asyncio.gather(*(one(i, b) for i, b in enumerate(payloads)))
    return results, time.perf_counter() - t0


async def wait_drained(client, run_id, expected, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = (await client.get(f"/runs/{run_id}")).json()
        done = [r for r in data["records"] if r["status"] == "done"]
        if len(done) >= expected:
            return data
        await asyncio.sleep(0.5)
    raise TimeoutError(f"{run_id}: only {len(done)}/{expected} done")


def latency_summary(results, elapsed):
    lat = np.array([r["latency_ms"] for r in results])
    return {
        "requests": len(results),
        "client_retries": int(sum(r["retries"] for r in results)),
        "rps": len(results) / elapsed,
        **{f"latency_p{q}_ms": float(np.percentile(lat, q)) for q in (50, 95, 99)},
        **{f"server_{k}_mean": float(np.mean([r[k] for r in results])) for k in ("score_ms", "db_ms", "queue_ms")},
    }


async def replay(args):
    convs = held_out(args.data, args.split)
    arrivals = generate(convs, args.requests, Load(args.rho, args.workers, args.service_mean, args.burst), args.seed)
    run_id = f"{args.label}-{uuid.uuid4().hex[:6]}"
    async with httpx.AsyncClient(base_url=args.url, timeout=30) as client:
        payloads = [a.payload(run_id, args.time_scale) for a in arrivals]
        for p in payloads:
            p["request_id"] = f"{run_id}-{p['request_id']}"
        results, elapsed = await submit_all(client, payloads, 64, [a.offset * args.time_scale for a in arrivals])
        data = await wait_drained(client, run_id, len(arrivals), args.timeout)
    scale = 1 / args.time_scale
    records = [{**r, **{k: r[k] * scale for k in ("arrived_at", "first_claimed_at", "completed_at")}} for r in data["records"]]
    return {"run_id": run_id, "args": vars(args), "schedule": summarize(records), "intake": latency_summary(results, elapsed), "events": data["events"]}


async def stress(args):
    convs = held_out(args.data, args.split)
    arrivals = generate(convs, args.requests, Load(1.0, 1), args.seed)
    run_id = f"{args.label}-{uuid.uuid4().hex[:6]}"
    async with httpx.AsyncClient(base_url=args.url, timeout=60, limits=httpx.Limits(max_connections=args.concurrency)) as client:
        payloads = [{**a.payload(run_id), "request_id": f"{run_id}-{a.request_id}", "service_seconds": args.service_seconds} for a in arrivals]
        t0 = time.time()
        results, elapsed = await submit_all(client, payloads, args.concurrency)
        data = await wait_drained(client, run_id, len(payloads), args.timeout)
    done = [r["completed_at"] for r in data["records"]]
    return {
        "run_id": run_id,
        "args": vars(args),
        "intake": latency_summary(results, elapsed),
        "drain_seconds": max(done) - t0,
        "completions_per_s": len(done) / (max(done) - t0),
        "events": data["events"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["replay", "stress"])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--data", default="data/tau_bench_tasks_unified.json")
    ap.add_argument("--split", default="models/split.json")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="results/live")
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=2, help="worker count the workload is sized for")
    ap.add_argument("--service-mean", type=float, default=60.0)
    ap.add_argument("--burst", type=float, default=1.0)
    ap.add_argument("--time-scale", type=float, default=0.02)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--service-seconds", type=float, default=0.0)
    args = ap.parse_args()

    result = asyncio.run(replay(args) if args.mode == "replay" else stress(args))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{result['run_id']}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
