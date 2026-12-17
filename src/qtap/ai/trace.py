"""Execution traces: an auditable record of every step an agent run took."""

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger("qtap.ai")


@dataclass
class TraceStep:
    kind: str                     # tool | llm | approval | note
    name: str
    agent: str | None = None
    status: str = "ok"            # ok | error | approval_required | skipped
    arguments: dict | None = None
    summary: str | None = None
    error: str | None = None
    duration_ms: float = 0.0
    output: dict | None = None    # full tool output, kept so reports and grounding can cite it


@dataclass
class ExecutionTrace:
    mode: str
    request: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    steps: list[TraceStep] = field(default_factory=list)

    def add(self, step: TraceStep) -> TraceStep:
        self.steps.append(step)
        logger.info("run=%s step=%d kind=%s name=%s agent=%s status=%s %.0fms%s",
                    self.run_id[:8], len(self.steps), step.kind, step.name, step.agent, step.status,
                    step.duration_ms, f" error={step.error}" if step.error else "")
        return step

    def note(self, text: str, agent: str | None = None):
        return self.add(TraceStep(kind="note", name="note", agent=agent, summary=text))

    def tool_outputs(self) -> list[dict]:
        return [s.output for s in self.steps if s.kind == "tool" and s.status == "ok" and s.output]

    def to_dict(self, include_outputs=True) -> dict:
        steps = []
        for s in self.steps:
            d = asdict(s)
            if not include_outputs:
                d.pop("output")
            steps.append(d)
        return {"run_id": self.run_id, "mode": self.mode, "request": self.request,
                "started_at": self.started_at, "steps": steps}


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000
        return False


def compact(obj, limit=300) -> str:
    text = json.dumps(obj, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."
