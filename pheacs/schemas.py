from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["recorded", "queued", "claimed", "done"]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class EscalationRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    conversation_id: str
    messages: list[Message] = Field(min_length=1)
    escalation_requested: bool = True
    run_id: str = "default"
    reference_label: int | None = Field(default=None, ge=0, le=1)
    service_seconds: float | None = Field(default=None, ge=0)


class Timings(BaseModel):
    score_ms: float
    db_ms: float
    queue_ms: float


class Ticket(BaseModel):
    request_id: str
    conversation_id: str
    run_id: str
    status: Status
    eligible: bool
    policy: str
    score: float
    predicted: float | None
    reference_label: int | None
    attempts: int
    worker_id: str | None
    arrived_at: float
    first_claimed_at: float | None
    completed_at: float | None


class SubmitResponse(BaseModel):
    ticket: Ticket
    duplicate: bool
    timings: Timings


class QueueState(BaseModel):
    pending: int
    inflight: int
    top: list[tuple[str, float]]
