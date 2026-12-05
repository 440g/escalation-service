"""Reconciles Redis with PostgreSQL and refreshes time-varying priorities.

Redis and PostgreSQL share no transaction, so each pass repairs every gap:
expired DB leases, ids popped by a worker that died before claiming, queued rows
missing from Redis (e.g. after a Redis restart), and aging priorities."""
import logging
import time

from .config import settings, setup_logging
from .db import Database
from .policies import Policy, priority
from .queue import PriorityQueue

log = logging.getLogger("pheacs.maintainer")


def reconcile(db: Database, queue: PriorityQueue, policy: Policy) -> dict[str, int]:
    now = time.time()
    expired = db.requeue_expired()
    queue.push_many({r["request_id"]: priority(policy, r["score"], r["arrived_at"], now) for r in expired})

    stuck = queue.expired_inflight()
    statuses = db.statuses(stuck) if stuck else {}
    for request_id in stuck:
        if statuses.get(request_id) != "claimed":
            queue.ack(request_id)

    queued = db.queued()
    present = queue.members()
    missing = {r["request_id"]: priority(policy, r["score"], r["arrived_at"], now) for r in queued if r["request_id"] not in present}
    queue.push_many(missing)

    rescored = 0
    if policy.time_varying:
        current = {r["request_id"]: priority(policy, r["score"], r["arrived_at"], now) for r in queued if r["request_id"] in present}
        queue.push_many(current, only_existing=True)
        rescored = len(current)

    stats = {"lease_expired": len(expired), "inflight_dropped": len(stuck), "restored": len(missing), "rescored": rescored}
    if expired or stuck or missing:
        log.info("reconciled", extra={"fields": stats})
    return stats


def main():
    setup_logging()
    db, queue, policy = Database(settings.database_url, max_size=2), PriorityQueue(settings.redis_url), Policy.from_settings(settings)
    db.init()
    while True:
        try:
            reconcile(db, queue, policy)
        except Exception:
            log.exception("reconcile failed")
        time.sleep(settings.maintain_interval)


if __name__ == "__main__":
    main()
