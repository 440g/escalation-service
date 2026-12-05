"""Failure injection on the live Compose deployment.

Submits a batch (each request also sent twice), then kills a worker that holds a
claim, restarts Redis (losing the whole queue) and restarts PostgreSQL (dropping every
open connection while requests are being handled). The run passes when every request
finishes exactly once in PostgreSQL. Start the stack with a short lease, e.g.
LEASE_SECONDS=5 docker compose up -d."""
import argparse
import json
import subprocess
import time
import uuid

import httpx


def compose(*args):
    return subprocess.run(["docker", "compose", *args], check=True, capture_output=True, text=True).stdout


def submit(client, body, attempts=10):
    for _ in range(attempts - 1):
        try:
            return client.post("/requests", json=body).raise_for_status()
        except httpx.TransportError:
            time.sleep(1)
    return client.post("/requests", json=body).raise_for_status()


def records(client, run_id):
    return client.get(f"/runs/{run_id}").json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--service-seconds", type=float, default=1.0)
    ap.add_argument("--timeout", type=float, default=180)
    args = ap.parse_args()
    run_id = f"chaos-{uuid.uuid4().hex[:6]}"
    client = httpx.Client(base_url=args.url, timeout=10)

    for i in range(args.requests):
        body = {"request_id": f"{run_id}-{i}", "conversation_id": "chaos", "run_id": run_id, "service_seconds": args.service_seconds,
                "messages": [{"role": "user", "content": "I need a human, this is the third time it failed"}]}
        submit(client, body)
        submit(client, body)
    time.sleep(args.service_seconds / 2)

    claimed = [r for r in records(client, run_id)["records"] if r["status"] == "claimed"]
    victim = next(c for c in compose("ps", "-q", "worker").split() if claimed and c.startswith(claimed[0]["worker_id"].split("-")[0]))
    subprocess.run(["docker", "kill", victim], check=True, capture_output=True)
    print(f"killed worker container {victim[:12]} holding {claimed[0]['request_id']}")
    compose("restart", "redis")
    print("restarted redis (queue contents lost)")
    time.sleep(args.service_seconds)
    compose("restart", "postgres")
    print("restarted postgres (all connections dropped)")

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        try:
            data = records(client, run_id)
        except (httpx.HTTPError, ValueError):
            time.sleep(1)
            continue
        done = sum(r["status"] == "done" for r in data["records"])
        if done == args.requests:
            break
        time.sleep(1)
    compose("up", "-d", "--no-build", "worker")
    report = {
        "run_id": run_id,
        "submitted_unique": args.requests,
        "rows": len(data["records"]),
        "done": done,
        "retried": sum(r["attempts"] > 1 for r in data["records"]),
        "events": data["events"],
        "passed": done == args.requests == len(data["records"]),
    }
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
