"""Failure-risk features and model inference shared by training and serving."""
import logging
import re
from pathlib import Path

import joblib

log = logging.getLogger(__name__)
META_PREFIXES = ("\\tau task_index", "<|canvas|>")
TOOL_OUTPUT = re.compile(r"<\|tool\|>.*?(?=<function=|<\|think\|>|$)", re.S)
THINKING = re.compile(r"<\|think\|>.*?<\|/think\|>", re.S)
TOOL_CALL = re.compile(r"<function=([a-z_]+)>.*?</function>", re.S)


def visible_turns(messages: list[dict]) -> list[dict]:
    return [m for m in messages if not m["content"].startswith(META_PREFIXES)]


def prefix(messages: list[dict], checkpoint: int) -> list[dict] | None:
    """Turns up to and including the checkpoint-th user message, or None if too short."""
    turns, seen = visible_turns(messages), 0
    for i, m in enumerate(turns):
        if m["role"] == "user":
            seen += 1
            if seen == checkpoint:
                return turns[: i + 1]
    return None


def _clean(m: dict) -> str:
    """Agent turns keep their visible reply and the names of tools called; raw tool
    output and hidden reasoning are dropped as noise."""
    text = m["content"]
    if m["role"] == "assistant":
        text = TOOL_CALL.sub(lambda c: f" CALL_{c.group(1)} ", THINKING.sub(" ", TOOL_OUTPUT.sub(" ", text)))
    return f"[{m['role']}] {text}"


def featurize(messages: list[dict]) -> str:
    return "\n".join(_clean(m) for m in visible_turns(messages))


class RiskModel:
    def __init__(self, path: str):
        self.pipeline = None
        if Path(path).exists():
            self.pipeline = joblib.load(path)
            log.info("loaded risk model from %s", path)
        else:
            log.warning("risk model %s not found; predictions are neutral (0.5)", path)

    @property
    def loaded(self) -> bool:
        return self.pipeline is not None

    def predict(self, messages: list[dict]) -> float | None:
        if self.pipeline is None:
            return None
        return float(self.pipeline.predict_proba([featurize(messages)])[0, 1])
