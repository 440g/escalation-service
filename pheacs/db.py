"""PostgreSQL is the source of truth for request state. Every transition is guarded by
the expected current state, so retries and duplicate deliveries are no-ops."""
import json
import time

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    request_id       TEXT PRIMARY KEY,
    conversation_id  TEXT NOT NULL,
    run_id           TEXT NOT NULL,
    status           TEXT NOT NULL,
    eligible         BOOLEAN NOT NULL,
    policy           TEXT NOT NULL,
    score            DOUBLE PRECISION NOT NULL,
    predicted        DOUBLE PRECISION,
    reference_label  SMALLINT,
    service_seconds  DOUBLE PRECISION NOT NULL,
    attempts         INT NOT NULL DEFAULT 0,
    worker_id        TEXT,
    arrived_at       DOUBLE PRECISION NOT NULL,
    first_claimed_at DOUBLE PRECISION,
    claimed_at       DOUBLE PRECISION,
    lease_expires_at DOUBLE PRECISION,
    completed_at     DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS requests_status ON requests (status);
CREATE INDEX IF NOT EXISTS requests_run ON requests (run_id);
CREATE TABLE IF NOT EXISTS events (
    id         BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    kind       TEXT NOT NULL,
    worker_id  TEXT,
    at         DOUBLE PRECISION NOT NULL,
    detail     JSONB
);
"""
TICKET_COLUMNS = (
    "request_id, conversation_id, run_id, status, eligible, policy, score, predicted, reference_label, "
    "attempts, worker_id, arrived_at, first_claimed_at, completed_at"
)
SCHEMA_LOCK = 5253


class Database:
    def __init__(self, url: str, max_size: int = 10):
        self.pool = ConnectionPool(
            url, min_size=1, max_size=max_size, kwargs={"row_factory": dict_row},
            check=ConnectionPool.check_connection, open=True,
        )

    def init(self):
        with self.pool.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (SCHEMA_LOCK,))
            conn.execute(SCHEMA)

    def close(self):
        self.pool.close()

    def _event(self, conn, request_id, kind, worker_id=None, **detail):
        conn.execute(
            "INSERT INTO events (request_id, kind, worker_id, at, detail) VALUES (%s, %s, %s, %s, %s)",
            (request_id, kind, worker_id, time.time(), json.dumps(detail) if detail else None),
        )

    def insert(self, row: dict) -> tuple[dict, bool]:
        """Insert a request; returns (ticket, created). An existing request_id is returned unchanged."""
        cols = ", ".join(row)
        with self.pool.connection() as conn:
            created = conn.execute(
                f"INSERT INTO requests ({cols}) VALUES ({', '.join(['%s'] * len(row))}) "
                f"ON CONFLICT (request_id) DO NOTHING RETURNING {TICKET_COLUMNS}",
                tuple(row.values()),
            ).fetchone()
            if created:
                self._event(conn, row["request_id"], "submitted", status=row["status"])
                return created, True
            self._event(conn, row["request_id"], "duplicate_submit")
            return self.get(row["request_id"], conn), False

    def get(self, request_id: str, conn=None) -> dict | None:
        if conn is None:
            with self.pool.connection() as conn:
                return self.get(request_id, conn)
        return conn.execute(f"SELECT {TICKET_COLUMNS} FROM requests WHERE request_id = %s", (request_id,)).fetchone()

    def claim(self, request_id: str, worker_id: str, lease_seconds: float) -> dict | None:
        now = time.time()
        with self.pool.connection() as conn:
            row = conn.execute(
                "UPDATE requests SET status = 'claimed', worker_id = %s, claimed_at = %s, "
                "first_claimed_at = COALESCE(first_claimed_at, %s), lease_expires_at = %s, attempts = attempts + 1 "
                "WHERE request_id = %s AND status = 'queued' RETURNING request_id, service_seconds, attempts",
                (worker_id, now, now, now + lease_seconds, request_id),
            ).fetchone()
            self._event(conn, request_id, "claimed" if row else "stale_claim", worker_id)
            return row

    def complete(self, request_id: str, worker_id: str) -> bool:
        with self.pool.connection() as conn:
            done = conn.execute(
                "UPDATE requests SET status = 'done', completed_at = %s, lease_expires_at = NULL "
                "WHERE request_id = %s AND status = 'claimed' AND worker_id = %s RETURNING 1",
                (time.time(), request_id, worker_id),
            ).fetchone()
            self._event(conn, request_id, "completed" if done else "lost_lease", worker_id)
            return bool(done)

    def requeue_expired(self) -> list[dict]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "UPDATE requests SET status = 'queued', worker_id = NULL, lease_expires_at = NULL "
                "WHERE status = 'claimed' AND lease_expires_at < %s RETURNING request_id, score, arrived_at",
                (time.time(),),
            ).fetchall()
            for r in rows:
                self._event(conn, r["request_id"], "lease_expired")
            return rows

    def queued(self) -> list[dict]:
        with self.pool.connection() as conn:
            return conn.execute("SELECT request_id, score, arrived_at FROM requests WHERE status = 'queued'").fetchall()

    def statuses(self, request_ids: list[str]) -> dict[str, str]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT request_id, status FROM requests WHERE request_id = ANY(%s)", (request_ids,)
            ).fetchall()
        return {r["request_id"]: r["status"] for r in rows}

    def run_records(self, run_id: str) -> list[dict]:
        with self.pool.connection() as conn:
            return conn.execute(
                f"SELECT {TICKET_COLUMNS}, service_seconds FROM requests WHERE run_id = %s ORDER BY arrived_at",
                (run_id,),
            ).fetchall()

    def event_counts(self, run_id: str) -> dict[str, int]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT e.kind, count(*) AS n FROM events e JOIN requests r USING (request_id) "
                "WHERE r.run_id = %s GROUP BY e.kind",
                (run_id,),
            ).fetchall()
        return {r["kind"]: r["n"] for r in rows}
