"""Simulated human agent: claims the highest-priority ticket, handles it, completes it."""
import logging
import os
import socket
import time

from .config import settings, setup_logging
from .db import Database
from .queue import PriorityQueue

log = logging.getLogger("pheacs.worker")
IDLE_SLEEP = 0.05


def step(db: Database, queue: PriorityQueue, worker_id: str, lease: float, sleep=time.sleep) -> str | None:
    request_id = queue.pop(lease)
    if request_id is None:
        return None
    claim = db.claim(request_id, worker_id, lease)
    if claim is None:
        queue.ack(request_id)
        log.info("stale claim skipped", extra={"fields": {"request_id": request_id, "worker": worker_id}})
        return request_id
    sleep(min(claim["service_seconds"], lease * 0.9))
    completed = db.complete(request_id, worker_id)
    queue.ack(request_id)
    log.info("handled", extra={"fields": {"request_id": request_id, "worker": worker_id, "completed": completed, "attempt": claim["attempts"]}})
    return request_id


def main():
    setup_logging()
    worker_id = f"{socket.gethostname()}-{os.getpid()}"
    db, queue = Database(settings.database_url, max_size=2), PriorityQueue(settings.redis_url)
    db.init()
    log.info("worker started", extra={"fields": {"worker": worker_id}})
    while True:
        try:
            if step(db, queue, worker_id, settings.lease_seconds) is None:
                time.sleep(IDLE_SLEEP)
        except Exception:
            log.exception("worker step failed")
            time.sleep(1)


if __name__ == "__main__":
    main()
