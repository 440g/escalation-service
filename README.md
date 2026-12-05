# PHEACS: Prioritizing Human Escalation in AI Customer Support

CSCI 5253 Datacenter Scale Computing, final project.

**Team:** Minseo Kim

AI support agents handle routine requests, but some conversations need a human. When
human agents are scarce, the service has to decide which escalation goes next. PHEACS
is a containerized escalation service that accepts conversations over an HTTP API,
scores their failure risk with a lightweight classifier trained on TAU-USI, and
schedules them to capacity-limited simulated human workers under configurable policies.
The project asks **when severity-aware scheduling actually beats FIFO, and when
prediction error, bursts or starvation erase the gain.**

## Datacenter components

| Component | Technology | Role |
|---|---|---|
| RPC / API interface | FastAPI + uvicorn | intake, ticket status, queue and run inspection |
| Message marshalling | Pydantic + JSON | validated request/response schemas shared by client and server |
| Database | PostgreSQL 16 | source of truth: request state machine, leases, event log |
| Key-value store | Redis 7 sorted sets + Lua | priority queue with atomic pop-to-inflight |
| Containers | Docker Compose | api, N workers, maintainer, redis, postgres on one host |

Supporting software: scikit-learn (TF-IDF + logistic regression), a discrete-event
simulator and an async load generator. Hardware: one CPU-only machine; no GPU.

![Architecture](docs/architecture.png)


```
client ──HTTP/JSON──▶ api ──INSERT──▶ postgres ◀──claim/complete── workers ×N
                       └───ZADD────▶ redis ◀──Lua ZPOPMAX────────┘
                                       ▲  maintainer: reconcile + rescore
```

## Repository layout

```
pheacs/        service: api, worker, maintainer, db, queue, policies, risk, schemas, config
ml/train.py    grouped train/test split, prefix features, model + metrics
experiments/   workload, simulate, loadgen, bench, chaos, analyze
tests/         unit tests and PostgreSQL/Redis integration + failure-injection tests
docs/          architecture and report
```

## Deploy and run

Requirements: Docker with Compose v2, and Python 3.12+ for training, tests and
experiments (macOS ships Python 3.9, which is too old; `uv` installs 3.12 without
touching the system Python).

1. **Data.** TAU-USI may not be redistributed, so it is not in this repo. Place the
   unified export at `data/tau_bench_tasks_unified.json`.
2. **Train the risk model** (writes `models/risk.joblib`, `metrics.json`, `split.json`):
   ```bash
   uv venv -p 3.12 .venv && source .venv/bin/activate   # or: python3.12 -m venv .venv
   uv pip install -r requirements-dev.txt
   python -m ml.train
   ```
3. **Start the service:**
   ```bash
   cp .env.example .env          # policy, score source, lease, replica counts
   docker compose up -d --build
   curl localhost:8000/health
   ```
4. **Submit a request:**
   ```bash
   curl -X POST localhost:8000/requests -H 'content-type: application/json' -d '{
     "request_id": "demo-1", "conversation_id": "demo", "service_seconds": 2,
     "messages": [{"role": "user", "content": "I was charged twice and the bot keeps failing"}]}'
   curl localhost:8000/requests/demo-1
   curl localhost:8000/queue
   ```
5. **Scale or change policy:**
   ```bash
   docker compose up -d --scale worker=8
   POLICY=severity SCORE_SOURCE=predicted docker compose up -d api maintainer
   ```

Interactive API docs are at http://localhost:8000/docs.

The service runs without a model file (all predictions become 0.5, `/health` reports
`model_loaded: false`), which is enough for the API and FIFO policy.

**Cloud deployment (optional).** The same Compose file runs unchanged on a cloud VM,
for example a GCP `e2-standard-4` with Docker installed: copy the repo and `models/`
to the VM, open port 8000 in the firewall, and run step 3.

## Testing

```bash
docker compose up -d postgres redis
pytest -q                                   # unit + integration (separate test DB and Redis db 15)
LEASE_SECONDS=5 docker compose up -d
python -m experiments.chaos                 # kill a worker, restart Redis and PostgreSQL mid-run
```

## Experiments

```bash
python -m experiments.simulate              # policies × workers × load, results/sim_*.png
python -m experiments.loadgen replay --rho 0.8 --workers 2   # same workload on the live system
python -m experiments.bench                 # intake and worker-scaling bottlenecks, results/bench.png
```

Policies compared on identical seeded workloads: (A) FIFO, (B) severity with reference
labels, (C) severity with predicted or perturbed scores, (D) predicted severity with aging.

## Results

Full write-up in [docs/report.tex](docs/report.tex). Highlights (4-core host):

- **Intake:** ~160 req/s at 6 ms median from one client; up to ~400 req/s with 4 API
  processes. Throughput falls past ~32 concurrent connections (HTTP/CPU contention).
- **Workers:** completions scale linearly with worker replicas (0.2 s service: 4.8 → 141/s
  from 1 to 32 workers).
- **Recovery:** with every request sent twice, a worker killed mid-claim, and Redis and
  PostgreSQL restarted, all requests finished exactly once.
- **Scheduling (simulator, 2 workers, p95 time-to-human for failed conversations):**

  | Policy | Medium load | Overload |
  |---|---:|---:|
  | FIFO | 295 s | 10,285 s |
  | Severity, reference labels | 79 s | 123 s |
  | Severity, trained model (AUC 0.53) | 376 s | 36,685 s |

  Severity-first pays off only with an accurate score (AUC ≳ 0.7 at medium load,
  ≳ 0.85 under overload); with the weak model it is worse than FIFO for everyone.

## Limitations

- Task failure in TAU-USI is a proxy for urgency, not a measure of benefit from a human.
- The classifier is weak (holdout ROC-AUC 0.53); that is part of the question studied.
- Single-host deployment: client, databases and workers share one CPU budget.
- Delivery is at-least-once; duplicated handling after a lease expiry is detected, not prevented.
