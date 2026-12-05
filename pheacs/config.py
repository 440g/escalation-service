import json
import logging
import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "postgresql://pheacs:pheacs@localhost:5432/pheacs"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    model_path: str = field(default_factory=lambda: _env("MODEL_PATH", "models/risk.joblib"))
    policy: str = field(default_factory=lambda: _env("POLICY", "fifo"))
    score_source: str = field(default_factory=lambda: _env("SCORE_SOURCE", "predicted"))
    perturb_sigma: float = field(default_factory=lambda: float(_env("PERTURB_SIGMA", "0.2")))
    aging_horizon: float = field(default_factory=lambda: float(_env("AGING_HORIZON", "30")))
    aging_cap: float = field(default_factory=lambda: float(_env("AGING_CAP", "60")))
    lease_seconds: float = field(default_factory=lambda: float(_env("LEASE_SECONDS", "30")))
    maintain_interval: float = field(default_factory=lambda: float(_env("MAINTAIN_INTERVAL", "1")))
    default_service_seconds: float = field(default_factory=lambda: float(_env("DEFAULT_SERVICE_SECONDS", "2")))


settings = Settings()


class JsonFormatter(logging.Formatter):
    def format(self, record):
        entry = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        entry.update(getattr(record, "fields", {}))
        return json.dumps(entry)


def setup_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), handlers=[handler], force=True)
