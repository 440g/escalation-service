"""Redis priority queue. `pending` is ordered by priority; `inflight` holds popped ids
scored by their lease deadline so a worker crash before the DB claim is recoverable."""
import time

import redis

PENDING = "pheacs:pending"
INFLIGHT = "pheacs:inflight"

POP_TO_INFLIGHT = """
local item = redis.call('ZPOPMAX', KEYS[1])
if #item == 0 then return nil end
redis.call('ZADD', KEYS[2], ARGV[1], item[1])
return item[1]
"""


class PriorityQueue:
    def __init__(self, url: str):
        self.r = redis.Redis.from_url(url, decode_responses=True)
        self._pop = self.r.register_script(POP_TO_INFLIGHT)

    def push(self, request_id: str, priority: float):
        self.r.zadd(PENDING, {request_id: priority})

    def push_many(self, items: dict[str, float], only_existing: bool = False):
        if items:
            self.r.zadd(PENDING, items, xx=only_existing)

    def pop(self, lease_seconds: float) -> str | None:
        return self._pop(keys=[PENDING, INFLIGHT], args=[time.time() + lease_seconds])

    def ack(self, request_id: str):
        self.r.zrem(INFLIGHT, request_id)

    def expired_inflight(self) -> list[str]:
        return self.r.zrangebyscore(INFLIGHT, "-inf", time.time())

    def members(self) -> set[str]:
        pipe = self.r.pipeline(transaction=True)
        pipe.zrange(PENDING, 0, -1)
        pipe.zrange(INFLIGHT, 0, -1)
        pending, inflight = pipe.execute()
        return set(pending) | set(inflight)

    def depth(self) -> tuple[int, int]:
        return self.r.zcard(PENDING), self.r.zcard(INFLIGHT)

    def top(self, n: int = 10) -> list[tuple[str, float]]:
        return self.r.zrevrange(PENDING, 0, n - 1, withscores=True)

    def ping(self) -> bool:
        return self.r.ping()
