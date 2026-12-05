"""Bottleneck sweep on the live deployment: reconfigures Compose between runs.

intake : API processes x client concurrency, workers idle-fast (service 0 s)
workers: worker replicas, fixed service time, to see where scaling stops"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def deploy(**env):
    subprocess.run(["docker", "compose", "up", "-d", "--no-build", "--wait"], check=True, capture_output=True,
                   env={**os.environ, **{k.upper(): str(v) for k, v in env.items()}})
    for _ in range(60):
        try:
            if httpx.get("http://localhost:8000/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("api did not come up")


def stress(label, requests, concurrency, service_seconds):
    out = subprocess.run([sys.executable, "-m", "experiments.loadgen", "stress", "--label", label, "--requests", str(requests),
                          "--concurrency", str(concurrency), "--service-seconds", str(service_seconds)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def plot(rows, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for p in sorted({r["api_processes"] for r in rows if r["sweep"] == "intake"}):
        sel = [r for r in rows if r["sweep"] == "intake" and r["api_processes"] == p]
        a.plot([r["concurrency"] for r in sel], [r["rps"] for r in sel], marker="o", label=f"{p} API process(es)")
    a.set(xlabel="client concurrency", ylabel="accepted requests / s", title="Intake throughput", xscale="log")
    a.legend()
    for s in sorted({r["service_seconds"] for r in rows if r["sweep"] == "workers"}):
        sel = [r for r in rows if r["sweep"] == "workers" and r["service_seconds"] == s]
        b.plot([r["workers"] for r in sel], [r["completions_per_s"] for r in sel], marker="o", label=f"service {s}s")
    b.set(xlabel="worker replicas", ylabel="completions / s", title="Worker scaling", xscale="log")
    b.legend()
    fig.tight_layout()
    fig.savefig(out / "bench.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--requests", type=int, default=2000)
    args = ap.parse_args()
    rows = []
    for procs in (1, 2, 4):
        deploy(api_processes=procs, workers=8)
        for conc in (1, 8, 32, 128):
            r = stress(f"intake-p{procs}-c{conc}", args.requests, conc, 0)
            rows.append({"sweep": "intake", "api_processes": procs, "workers": 8, "concurrency": conc, "service_seconds": 0, **r["intake"], "completions_per_s": r["completions_per_s"]})
            print(rows[-1], flush=True)
    for service in (0.0, 0.2):
        for workers in (1, 2, 4, 8, 16, 32):
            deploy(api_processes=4, workers=workers)
            n = args.requests if service == 0 else min(args.requests, int(workers / service * 15))
            r = stress(f"workers-w{workers}-s{service}", n, 64, service)
            rows.append({"sweep": "workers", "api_processes": 4, "workers": workers, "concurrency": 64, "service_seconds": service, **r["intake"], "completions_per_s": r["completions_per_s"]})
            print(rows[-1], flush=True)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    with open(out / "bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, out)
    deploy(api_processes=2, workers=2)


if __name__ == "__main__":
    main()
