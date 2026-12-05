import logging
import time
from contextlib import asynccontextmanager

import psycopg
import redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .config import settings, setup_logging
from .db import Database
from .policies import Policy, priority, severity
from .queue import PriorityQueue
from .risk import RiskModel
from .schemas import EscalationRequest, QueueState, SubmitResponse, Ticket, Timings

log = logging.getLogger("pheacs.api")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    state["db"] = Database(settings.database_url)
    state["db"].init()
    state["queue"] = PriorityQueue(settings.redis_url)
    state["model"] = RiskModel(settings.model_path)
    state["policy"] = Policy.from_settings(settings)
    yield
    state["db"].close()


app = FastAPI(title="PHEACS escalation service", lifespan=lifespan)


@app.exception_handler(psycopg.OperationalError)
@app.exception_handler(redis.ConnectionError)
async def backend_unavailable(request: Request, exc: Exception):
    log.warning("backend unavailable", extra={"fields": {"path": request.url.path, "error": type(exc).__name__}})
    return JSONResponse({"detail": "backend unavailable, retry"}, status_code=503)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


@app.get("/health")
def health():
    return {
        "redis": state["queue"].ping(),
        "model_loaded": state["model"].loaded,
        "policy": state["policy"].name,
        "score_source": state["policy"].score_source,
    }


@app.post("/requests", response_model=SubmitResponse)
def submit(req: EscalationRequest):
    policy, now = state["policy"], time.time()
    t = time.perf_counter()
    predicted = state["model"].predict([m.model_dump() for m in req.messages])
    try:
        score = severity(policy, req.request_id, predicted, req.reference_label)
    except ValueError as e:
        raise HTTPException(422, str(e))
    score_ms = _ms(t)

    t = time.perf_counter()
    ticket, created = state["db"].insert({
        "request_id": req.request_id,
        "conversation_id": req.conversation_id,
        "run_id": req.run_id,
        "status": "queued" if req.escalation_requested else "recorded",
        "eligible": req.escalation_requested,
        "policy": policy.name,
        "score": score,
        "predicted": predicted,
        "reference_label": req.reference_label,
        "service_seconds": req.service_seconds if req.service_seconds is not None else settings.default_service_seconds,
        "arrived_at": now,
    })
    db_ms = _ms(t)

    t = time.perf_counter()
    if created and ticket["eligible"]:
        state["queue"].push(req.request_id, priority(policy, score, now, now))
    queue_ms = _ms(t)

    log.info("submitted", extra={"fields": {"request_id": req.request_id, "created": created, "score": score}})
    return SubmitResponse(ticket=Ticket(**ticket), duplicate=not created, timings=Timings(score_ms=score_ms, db_ms=db_ms, queue_ms=queue_ms))


@app.get("/requests/{request_id}", response_model=Ticket)
def get_request(request_id: str):
    row = state["db"].get(request_id)
    if row is None:
        raise HTTPException(404, "unknown request")
    return Ticket(**row)


@app.get("/queue", response_model=QueueState)
def queue_state(top: int = 10):
    pending, inflight = state["queue"].depth()
    return QueueState(pending=pending, inflight=inflight, top=state["queue"].top(top))


@app.get("/runs/{run_id}")
def run_records(run_id: str):
    return {"records": state["db"].run_records(run_id), "events": state["db"].event_counts(run_id)}
