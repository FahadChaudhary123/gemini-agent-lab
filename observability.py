"""
observability.py — Stage 7: see (and limit) what your agent does.

In production you can't watch the terminal. You need a RECORD of every request:
which model was called, how many tokens it cost, which tools ran with which
arguments, how long each step took, and what failed. That record is a TRACE.

    trace 3f2a...  "How many heads does my paper..."
      ├─ llm   gemini-3.5-flash   1.9s   1,204 in /  38 out
      ├─ tool  search_documents   0.9s   ok
      ├─ llm   gemini-3.5-flash   2.4s   3,410 in / 120 out
      └─ done  ok  5.3s  4,772 tokens

How it works: a ContextVar holds "the trace of the request being handled right
now". asyncio copies context into every task (gather) and thread (to_thread),
so _generate() and execute_tool_async() — deep inside the agent — can find
the right trace without passing it through every function. Parallel tools and
even Stage 6 specialists all add events to the same trace.

Production rules applied here:
  • TOKEN BUDGET — a request that has used MAX tokens is stopped. A looping
    agent can't burn your money (or your free quota) forever.
  • REDACTION — secrets never reach a log file. Logs get copied, shared and
    uploaded; your API key must not be in them.
  • COST — tokens × price. Prices come from .env (free tier = 0), because
    prices change and guessing them in code would make wrong numbers look right.
"""

import contextvars
import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from paths import DATA_DIR

TRACES_DIR = DATA_DIR / "traces"
MAX_FIELD_CHARS = 500  # long arguments/results are cut in the trace

# Optional: USD per 1 million tokens, e.g. PRICE_INPUT_PER_M=0.30 in .env.
PRICE_INPUT_PER_M = float(os.getenv("PRICE_INPUT_PER_M", "0"))
PRICE_OUTPUT_PER_M = float(os.getenv("PRICE_OUTPUT_PER_M", "0"))

_SECRET_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{30,}")  # shape of Google API keys


def redact(value) -> str:
    """Remove secrets from anything before it is logged."""
    text = str(value)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        secret = os.getenv(name)
        if secret and len(secret) > 8:
            text = text.replace(secret, "[REDACTED]")
    text = _SECRET_PATTERN.sub("[REDACTED]", text)
    return text if len(text) <= MAX_FIELD_CHARS else text[:MAX_FIELD_CHARS] + "…"


class BudgetExceeded(RuntimeError):
    """Raised when a request has used up its token budget."""


@dataclass
class Trace:
    request: str
    max_tokens: int | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.perf_counter)
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    events: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0   # includes "thinking" tokens: they are billed as output
    llm_calls: int = 0
    tool_calls: int = 0
    status: str = "running"
    on_event: Callable[[dict], None] | None = None  # live listener, e.g. a web page (server.py)

    def event(self, kind: str, **data):
        e = {"t": round(time.perf_counter() - self.started, 3), "kind": kind,
             **{k: v if isinstance(v, (int, float, bool)) or v is None else redact(v)
                for k, v in data.items()}}
        self.events.append(e)
        if self.on_event:
            try:
                self.on_event(e)
            except Exception:
                pass  # a broken listener must never break the agent

    def check_budget(self):
        if self.max_tokens and self.total_tokens >= self.max_tokens:
            raise BudgetExceeded(f"token budget used up ({self.total_tokens:,} of {self.max_tokens:,})")

    def record_llm(self, agent: str, model: str, usage, seconds: float):
        inp = getattr(usage, "prompt_token_count", None) or 0
        out = (getattr(usage, "candidates_token_count", None) or 0) + (getattr(usage, "thoughts_token_count", None) or 0)
        self.llm_calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.event("llm", agent=agent, model=model, seconds=round(seconds, 2), input_tokens=inp, output_tokens=out)

    def record_tool(self, agent: str, name: str, args: dict, result: str, seconds: float):
        self.tool_calls += 1
        ok = not result.startswith(("Error", "FAILED"))
        self.event("tool", agent=agent, name=name, args=json.dumps(args, ensure_ascii=False),
                   seconds=round(seconds, 2), ok=ok, result=result)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.started

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * PRICE_INPUT_PER_M + self.output_tokens * PRICE_OUTPUT_PER_M) / 1e6

    def tools_used(self) -> list[str]:
        return [e["name"] for e in self.events if e["kind"] == "tool"]

    def models_used(self) -> dict[str, int]:
        """Which models actually answered, and how often. With hedging and fallbacks this is
        not always the configured model, and an eval score depends on it."""
        counts: dict[str, int] = {}
        for e in self.events:
            if e["kind"] == "llm":
                counts[e["model"]] = counts.get(e["model"], 0) + 1
        return counts

    def finish(self, status: str, **data):
        self.status = status
        self.event("done", status=status, **data)

    def summary(self) -> dict:
        return {"id": self.id, "created": self.created, "request": redact(self.request),
                "status": self.status, "seconds": round(self.seconds, 2), "llm_calls": self.llm_calls,
                "tool_calls": self.tool_calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 6)}

    def save(self) -> Path:
        """One JSON object per line (JSONL): easy to append, grep and load."""
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACES_DIR / f"{datetime.now():%Y%m%d}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**self.summary(), "events": self.events}, ensure_ascii=False) + "\n")
        return path

    def one_line(self) -> str:
        cost = f" · ${self.cost_usd:.5f}" if self.cost_usd else ""
        return (f"{self.llm_calls} LLM calls · {self.total_tokens:,} tokens · "
                f"{self.tool_calls} tools · {self.seconds:.1f}s{cost}")


_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("trace", default=None)


def current_trace() -> Trace | None:
    return _current.get()


@contextmanager
def start_trace(request: str, max_tokens: int | None = None, on_event=None):
    trace = Trace(request=request, max_tokens=max_tokens, on_event=on_event)
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)
