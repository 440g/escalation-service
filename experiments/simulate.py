"""Discrete-event simulation of the scheduler using the service's own policy code.

Sweeps policies x worker counts x load levels on identical seeded workloads and writes
results/simulation.csv plus figures. Priorities are refreshed at every dispatch, which
is the ideal the live maintainer approximates with periodic rescoring."""
import argparse
import csv
import heapq
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from sklearn.metrics import roc_auc_score

from experiments.analyze import backlog, summarize
from experiments.workload import Load, generate, held_out
from pheacs.policies import Policy, priority, severity
from pheacs.risk import RiskModel

POLICIES = {
    "A_fifo": Policy("fifo"),
    "B_severity_reference": Policy("severity", "reference"),
    "C_severity_predicted": Policy("severity", "predicted"),
    "C_severity_perturbed": Policy("severity", "perturbed", perturb_sigma=0.5),
    "D_aging_predicted": Policy("aging", "predicted", aging_horizon=60, aging_cap=600),
    "D_aging_reference": Policy("aging", "reference", aging_horizon=60, aging_cap=600),
}
SIGMAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
LOADS = {"low": dict(rho=0.5), "medium": dict(rho=0.8), "overload": dict(rho=1.2), "burst": dict(rho=0.7, burst_factor=2.0)}


def simulate(arrivals, predicted: dict[str, float], policy: Policy, workers: int) -> list[dict]:
    scores = {a.request_id: severity(policy, a.request_id, predicted[a.request_id], a.reference_label) for a in arrivals}
    free = [0.0] * workers
    waiting, i, out = [], 0, []
    pending = sorted(arrivals, key=lambda a: a.offset)
    while i < len(pending) or waiting:
        now = heapq.heappop(free)
        if not waiting and pending[i].offset > now:
            now = pending[i].offset
        while i < len(pending) and pending[i].offset <= now:
            a = pending[i]
            if policy.time_varying:
                waiting.append(a)
            else:
                heapq.heappush(waiting, (-priority(policy, scores[a.request_id], a.offset, now), i, a))
            i += 1
        if policy.time_varying:
            best = max(waiting, key=lambda a: priority(policy, scores[a.request_id], a.offset, now))
            waiting.remove(best)
        else:
            best = heapq.heappop(waiting)[2]
        out.append({"arrived_at": best.offset, "first_claimed_at": now, "completed_at": now + best.service_seconds, "reference_label": best.reference_label})
        heapq.heappush(free, now + best.service_seconds)
    return out


def plot(rows: list[dict], out: Path):
    for metric, title in (("p95_urgent", "p95 time-to-human, urgent (s)"), ("p95_all", "p95 time-to-human, all (s)"), ("max_wait", "Longest wait (s)")):
        fig, axes = plt.subplots(1, len(LOADS), figsize=(4 * len(LOADS), 3.4), sharey=False)
        for ax, load in zip(axes, LOADS):
            for name in POLICIES:
                sel = sorted((r for r in rows if r["load"] == load and r["policy"] == name), key=lambda r: r["workers"])
                ws = sorted({r["workers"] for r in sel})
                ax.plot(ws, [np.mean([r[metric] for r in sel if r["workers"] == w]) for w in ws], marker="o", label=name)
            ax.set(title=load, xlabel="workers", xscale="log", yscale="log", xticks=ws, xticklabels=ws)
            ax.xaxis.set_minor_formatter(NullFormatter())
        axes[0].set_ylabel(title)
        axes[-1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"sim_{metric}.png", dpi=150)
        plt.close(fig)


def plot_backlog(convs, model, n, out: Path, workers: int = 2, seed: int = 0):
    """Total and urgent backlog over time for one burst workload."""
    arrivals = generate(convs, n, Load(workers=workers, **LOADS["burst"]), seed)
    predicted = {a.request_id: model.predict(a.messages) for a in arrivals}
    end = max(a.offset for a in arrivals) * 1.15
    t = np.linspace(0, end, 400)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for name in ("A_fifo", "B_severity_reference", "C_severity_predicted", "D_aging_reference"):
        rec = simulate(arrivals, predicted, POLICIES[name], workers)
        axes[0].plot(t / 60, backlog(rec, t), label=name)
        axes[1].plot(t / 60, backlog([r for r in rec if r["reference_label"] == 1], t), label=name)
    axes[0].set(title=f"Waiting requests (burst, {workers} workers)", xlabel="time (min)", ylabel="requests")
    axes[1].set(title="Waiting urgent requests", xlabel="time (min)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "sim_backlog.png", dpi=150)
    plt.close(fig)


def error_sweep(convs, model, n, seeds, workers, out: Path) -> list[dict]:
    """How accurate must the predictor be? Severity scheduling with label + N(0, sigma) noise."""
    rows = []
    for load_name in ("medium", "overload"):
        for seed in range(seeds):
            arrivals = generate(convs, n, Load(workers=workers, **LOADS[load_name]), seed)
            predicted = {a.request_id: model.predict(a.messages) for a in arrivals}
            labels = [a.reference_label for a in arrivals]
            runs = [("A_fifo", POLICIES["A_fifo"]), ("C_severity_predicted", POLICIES["C_severity_predicted"])]
            runs += [(f"sigma={s}", Policy("severity", "perturbed", perturb_sigma=s)) for s in SIGMAS]
            for name, policy in runs:
                scores = [severity(policy, a.request_id, predicted[a.request_id], a.reference_label) for a in arrivals]
                auc = roc_auc_score(labels, scores) if len(set(scores)) > 1 else 0.5
                rows.append({"load": load_name, "seed": seed, "policy": name, "auc": auc, **summarize(simulate(arrivals, predicted, policy, workers))})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, load_name in zip(axes, ("medium", "overload")):
        sel = [r for r in rows if r["load"] == load_name]
        mean = lambda name, m: np.mean([r[m] for r in sel if r["policy"] == name])
        aucs = [mean(f"sigma={s}", "auc") for s in SIGMAS]
        for metric, style in (("p95_urgent", "o-"), ("p95_non_urgent", "s--")):
            ax.plot(aucs, [mean(f"sigma={s}", metric) for s in SIGMAS], style, label=f"noisy labels {metric}")
            ax.axhline(mean("A_fifo", metric), color="gray", ls=":" if metric == "p95_urgent" else "-.", label=f"FIFO {metric}")
        ax.scatter([mean("C_severity_predicted", "auc")], [mean("C_severity_predicted", "p95_urgent")], color="red", zorder=5, label="trained model, urgent")
        ax.set(title=f"{load_name}, {workers} workers", xlabel="ROC-AUC of severity score", ylabel="p95 time-to-human (s)", yscale="log")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "sim_error_sweep.png", dpi=150)
    plt.close(fig)
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tau_bench_tasks_unified.json")
    ap.add_argument("--split", default="models/split.json")
    ap.add_argument("--model", default="models/risk.joblib")
    ap.add_argument("--out", default="results")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    args = ap.parse_args()

    convs, model = held_out(args.data, args.split), RiskModel(args.model)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    rows = []
    for load_name, load_kw in LOADS.items():
        for workers in args.workers:
            for seed in range(args.seeds):
                arrivals = generate(convs, args.requests, Load(workers=workers, **load_kw), seed)
                predicted = {a.request_id: model.predict(a.messages) for a in arrivals}
                for name, policy in POLICIES.items():
                    summary = summarize(simulate(arrivals, predicted, policy, workers))
                    rows.append({"load": load_name, "workers": workers, "seed": seed, "policy": name, **summary})
    write_csv(rows, out / "simulation.csv")
    plot(rows, out)
    plot_backlog(convs, model, args.requests, out)
    sweep = error_sweep(convs, model, args.requests, args.seeds, 2, out)
    write_csv(sweep, out / "error_sweep.csv")
    for load_name in LOADS:
        print(f"\n== {load_name}, 2 workers (mean over seeds) ==")
        for name in POLICIES:
            sel = [r for r in rows if r["load"] == load_name and r["policy"] == name and r["workers"] == 2]
            print(f"{name:24s} " + "  ".join(f"{m}={np.mean([r[m] for r in sel]):8.1f}" for m in ("p50_urgent", "p95_urgent", "p95_non_urgent", "max_wait")))
    for load_name in ("medium", "overload"):
        print(f"\n== error sweep, {load_name}, 2 workers ==")
        for name in dict.fromkeys(r["policy"] for r in sweep):
            sel = [r for r in sweep if r["load"] == load_name and r["policy"] == name]
            print(f"{name:24s} " + "  ".join(f"{m}={np.mean([r[m] for r in sel]):8.2f}" for m in ("auc", "p95_urgent", "p95_non_urgent", "max_wait")))


if __name__ == "__main__":
    main()
