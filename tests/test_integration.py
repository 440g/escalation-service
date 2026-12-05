"""Pipeline and failure-injection tests against real PostgreSQL and Redis.

Run with the Compose stack up (`docker compose up -d postgres redis`). Uses a
separate database and Redis db so a running deployment is not touched."""
import os
import threading
import time

import psycopg
import pytest
import redis

from pheacs.db import Database
from pheacs.maintainer import reconcile
from pheacs.policies import Policy, priority
from pheacs.queue import PriorityQueue
from pheacs.worker import step

PG_ADMIN = os.environ.get("TEST_PG_ADMIN", "postgresql://pheacs:pheacs@localhost:5432/pheacs")
PG_TEST = PG_ADMIN.rsplit("/", 1)[0] + "/pheacs_test"
REDIS_TEST = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")
FIFO = Policy("fifo")


def _available():
    try:
        psycopg.connect(PG_ADMIN, connect_timeout=2).close()
        return redis.Redis.from_url(REDIS_TEST, socket_connect_timeout=2).ping()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _available(), reason="PostgreSQL/Redis not reachable")


@pytest.fixture
def env():
    with psycopg.connect(PG_ADMIN, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = 'pheacs_test'").fetchone():
            conn.execute("CREATE DATABASE pheacs_test")
    db, q = Database(PG_TEST), PriorityQueue(REDIS_TEST)
    db.init()
    with db.pool.connection() as conn:
        conn.execute("TRUNCATE requests, events")
    q.r.flushdb()
    yield db, q
    db.close()


def submit(db, q, rid, score=0.5, service=0.0, policy=FIFO):
    now = time.time()
    row, created = db.insert({
        "request_id": rid, "conversation_id": "c", "run_id": "t", "status": "queued", "eligible": True,
        "policy": policy.name, "score": score, "service_seconds": service, "arrived_at": now,
    })
    if created:
        q.push(rid, priority(policy, score, now, now))
    return row, created


def test_end_to_end_claim_and_complete(env):
    db, q = env
    submit(db, q, "a")
    assert step(db, q, "w1", lease=5, sleep=lambda s: None) == "a"
    row = db.get("a")
    assert row["status"] == "done" and row["attempts"] == 1 and row["first_claimed_at"] is not None
    assert q.depth() == (0, 0)


def test_duplicate_submission_is_idempotent(env):
    db, q = env
    assert submit(db, q, "dup")[1] is True
    assert submit(db, q, "dup")[1] is False
    assert q.depth() == (1, 0)
    assert db.event_counts("t") == {"submitted": 1, "duplicate_submit": 1}


def test_worker_dies_between_pop_and_claim(env):
    db, q = env
    submit(db, q, "lost")
    assert q.pop(lease_seconds=0.05) == "lost"
    time.sleep(0.1)
    stats = reconcile(db, q, FIFO)
    assert stats["inflight_dropped"] == 1 and stats["restored"] == 1
    assert step(db, q, "w2", lease=5, sleep=lambda s: None) == "lost"
    assert db.get("lost")["status"] == "done"


def test_worker_dies_after_claim_lease_expires(env):
    db, q = env
    submit(db, q, "crash")
    q.pop(lease_seconds=0.05)
    first = db.claim("crash", "w1", lease_seconds=0.05)
    time.sleep(0.1)
    assert reconcile(db, q, FIFO)["lease_expired"] == 1
    step(db, q, "w2", lease=5, sleep=lambda s: None)
    row = db.get("crash")
    assert row["status"] == "done" and row["attempts"] == 2 and row["worker_id"] == "w2"
    assert first is not None and db.complete("crash", "w1") is False


def test_redis_data_loss_is_rebuilt_from_postgres(env):
    db, q = env
    for i in range(5):
        submit(db, q, f"r{i}")
    q.r.flushdb()
    assert reconcile(db, q, FIFO)["restored"] == 5
    assert [rid for rid, _ in q.top(5)] == [f"r{i}" for i in range(5)]


def test_concurrent_workers_claim_each_request_once(env):
    db, q = env
    for i in range(60):
        submit(db, q, f"c{i}")
    handled = []

    def run(wid):
        while (rid := step(db, q, wid, lease=5, sleep=lambda s: None)) is not None:
            handled.append(rid)

    threads = [threading.Thread(target=run, args=(f"w{i}",)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(handled) == sorted(f"c{i}" for i in range(60))
    assert db.event_counts("t").get("claimed") == 60


def test_aging_rescore_promotes_long_waiting_request(env):
    db, q = env
    aging = Policy("aging", aging_horizon=1.0, aging_cap=60)
    submit(db, q, "old_low", score=0.0, policy=aging)
    time.sleep(1.0)
    submit(db, q, "new_high", score=0.5, policy=aging)
    assert q.top(1)[0][0] == "new_high"
    assert reconcile(db, q, aging)["rescored"] == 2
    assert q.top(1)[0][0] == "old_low"


def test_api_eligibility_idempotency_and_validation(env, monkeypatch):
    from fastapi.testclient import TestClient

    import pheacs.api as api
    from pheacs.config import Settings

    monkeypatch.setenv("DATABASE_URL", PG_TEST)
    monkeypatch.setenv("REDIS_URL", REDIS_TEST)
    monkeypatch.setenv("MODEL_PATH", "missing.joblib")
    monkeypatch.setattr(api, "settings", Settings())
    db, q = env
    body = {"request_id": "e1", "conversation_id": "c", "run_id": "t", "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(api.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/requests", json={**body, "escalation_requested": False}).json()["ticket"]["status"] == "recorded"
        assert client.post("/requests", json={**body, "request_id": "e2"}).json()["ticket"]["status"] == "queued"
        assert client.post("/requests", json={**body, "request_id": "e2"}).json()["duplicate"] is True
        assert client.post("/requests", json={**body, "messages": []}).status_code == 422
    assert q.depth() == (1, 0) and q.top(1)[0][0] == "e2"
