# Architecture

![Architecture](architecture.png)

The same diagram as Mermaid source:

```mermaid
flowchart LR
    C[Client / load generator] -- "HTTP + JSON (Pydantic)" --> API

    subgraph Compose["Docker Compose host"]
        API["api<br/>FastAPI + uvicorn<br/>risk model (TF-IDF + LR)"]
        R[("redis<br/>pheacs:pending ZSET<br/>pheacs:inflight ZSET")]
        P[("postgres<br/>requests, events")]
        W1["worker 1"]
        W2["worker ... N"]
        M["maintainer<br/>reconcile + rescore"]
    end

    API -- "1. INSERT ... ON CONFLICT DO NOTHING" --> P
    API -- "2. ZADD priority" --> R
    W1 & W2 -- "3. Lua: ZPOPMAX pending → ZADD inflight" --> R
    W1 & W2 -- "4. UPDATE status=claimed (lease) / done" --> P
    M -- "expired leases, lost ids, aging rescoring" --> R
    M -- "requeue expired claims, read queued rows" --> P
```

## Request lifecycle

```
recorded   (escalation not requested: stored, never queued)
queued  ──claim──▶ claimed ──complete──▶ done
   ▲                  │
   └── lease expired ─┘   (maintainer)
```

Every transition is an `UPDATE ... WHERE status = <expected>`, so a duplicated
message, a stale Redis entry or a late completion cannot move a request twice.

## Why two stores

| Concern | PostgreSQL | Redis |
|---|---|---|
| Role | source of truth, audit log | scheduling index |
| Operation | durable state transitions | O(log n) priority pop |
| Failure | data survives restart | contents may be lost; rebuilt from PostgreSQL |

They share no transaction. The maintainer closes every gap left by a crash:

| Crash point | Left behind | Repair |
|---|---|---|
| API after INSERT, before ZADD | queued row not in Redis | re-ZADD missing queued rows |
| Worker after pop, before claim | id stuck in `inflight` | drop expired inflight id, re-ZADD |
| Worker after claim, before done | `claimed` row with lease | lease expiry → `queued`, re-ZADD |
| Redis restart | empty queue | re-ZADD every queued row |
| Slow worker finishes after lease | second worker already claimed | `complete` guarded by worker_id, logged as `lost_lease` |

Delivery is therefore at-least-once: a request can be *handled* twice (counted
by `lost_lease` events) but reaches `done` exactly once.

## Scheduling policies

| Policy | Priority (higher first) | Needs rescoring |
|---|---|---|
| fifo | `-arrived_at` | no |
| severity | `score * 1e9 - arrived_at` | no |
| aging | `score + min(wait, cap) / horizon` | yes |

Uncapped linear aging adds the same amount to every waiting request, so it never
changes their relative order (it is equivalent to a static key). The cap is what
makes the order time-varying, which is why the maintainer periodically rewrites
the Redis scores (`ZADD XX`).
