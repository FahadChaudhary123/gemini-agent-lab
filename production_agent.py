"""
production_agent.py — Stage 7: the Stage 5 memory agent, made production-ready.

What "production" adds on top of a working agent:

  1. TRACING      every request leaves a record in data/traces/YYYYMMDD.jsonl
                  (LLM calls, tokens, tools + args, timings, errors) — redacted.
  2. LIMITS       a token budget and a wall-clock timeout per request.
                  An agent in a loop must hit a wall, not your bill.
  3. HUMAN-IN-THE-LOOP  tools with side effects (here: save_note, which writes
                  to disk) need a "yes" from a human first. Read-only tools don't.
                  Rule of thumb: approve anything that writes, sends, buys or deletes.
  4. EVALS        see evals.py — a fixed test set that scores the agent, so you
                  KNOW a prompt/model change made things better, not just "seemed fine".

Inspect traces any time:
    .venv\\Scripts\\python production_agent.py --traces
"""

import asyncio
import json
import sys
from datetime import datetime, timezone

from agent import MODEL
from async_tools import close_http
from memory_agent import MemoryAgent
from observability import TRACES_DIR, Trace, start_trace
from rag import get_store

MAX_TOKENS_PER_REQUEST = 60_000
MAX_SECONDS_PER_REQUEST = 180
RISKY_TOOLS = {"save_note"}  # tools with side effects → need human approval


class ProductionAgent(MemoryAgent):
    def __init__(self, approver=None):
        super().__init__()
        self.name = "agent"
        self.approve = approver
        self.last_trace: Trace | None = None
        self.session: list[dict] = []  # summaries of every request this session
        self.on_event = None           # optional live listener for trace events (server.py)
        self.base_prompt = self.config.system_instruction

    def tell_the_date(self):
        """Without this the model believes it is still its training year: it answers
        "the latest version is…" from memory and never thinks of searching."""
        today = datetime.now(timezone.utc).strftime("%A, %d %B %Y")
        self.config.system_instruction = (f"{self.base_prompt}\n- Today is {today} (UTC). Anything you "
                                          "remember may have changed since your training.")

    async def run(self, user_message: str, files=None) -> str:
        self.tell_the_date()
        with start_trace(user_message, MAX_TOKENS_PER_REQUEST, self.on_event) as trace:
            self.last_trace = trace
            try:
                async with asyncio.timeout(MAX_SECONDS_PER_REQUEST):
                    answer = await super().run(user_message, files)
                trace.finish("ok", answer=answer)
                return answer
            except TimeoutError:
                trace.finish("timeout")
                raise TimeoutError(f"request took longer than {MAX_SECONDS_PER_REQUEST}s") from None
            except BaseException as e:
                trace.finish(type(e).__name__, error=str(e))
                raise
            finally:
                trace.save()
                self.session.append(trace.summary())


# ---------------------------------------------------------------------------
# Approvers — a function decides; the agent doesn't care which one you plug in.
# ---------------------------------------------------------------------------

_ask_lock = asyncio.Lock()  # parallel tool calls must not ask two questions at once


async def ask_human(name: str, args: dict) -> bool:
    if name not in RISKY_TOOLS:
        return True
    async with _ask_lock:
        print(f"\n  ✋ The agent wants to run {name}({json.dumps(args, ensure_ascii=False)})")
        reply = await asyncio.to_thread(input, "     Allow? [y/N] ")
        return reply.strip().lower() in {"y", "yes"}


async def deny_risky(name: str, args: dict) -> bool:
    """For unattended runs (evals, servers): side effects are never allowed."""
    return name not in RISKY_TOOLS


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def show_traces(limit: int = 10):
    files = sorted(TRACES_DIR.glob("*.jsonl"))
    if not files:
        print("No traces yet.")
        return
    lines = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines()]
    for t in lines[-limit:]:
        print(f"{t['created']}  {t['status']:<8} {t['seconds']:6.1f}s  {t['llm_calls']} llm  "
              f"{t['input_tokens'] + t['output_tokens']:>7,} tok  {t['request'][:50]}")
        for e in t["events"]:
            if e["kind"] == "llm":
                print(f"      {e['t']:6.1f}s llm  {e['model']:<24} {e['input_tokens']:>6,} in {e['output_tokens']:>5,} out")
            elif e["kind"] in {"tool", "denied", "llm_error"}:
                what = e.get("name") or e.get("model")
                extra = "" if e.get("ok", True) else "  ❌"
                print(f"      {e['t']:6.1f}s {e['kind']:<4} {what}{extra}")


async def main():
    agent = ProductionAgent(approver=ask_human)
    print("📚 Checking document index...")
    print("   " + await (await get_store()).update())
    print(f"🏭 Production agent ready (model: {MODEL}). Budget: {MAX_TOKENS_PER_REQUEST:,} tokens / "
          f"{MAX_SECONDS_PER_REQUEST}s per request. Approval needed for: {', '.join(sorted(RISKY_TOOLS))}")
    print("   Commands: 'stats' = session totals, 'reset', 'exit'\n")
    try:
        while True:
            try:
                user = (await asyncio.to_thread(input, "You: ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user:
                continue
            if user.lower() in {"exit", "quit"}:
                break
            if user.lower() == "reset":
                agent.reset()
                print("🧹 Memory cleared.\n")
                continue
            if user.lower() == "stats":
                s = agent.session
                print(f"📈 {len(s)} requests · {sum(t['llm_calls'] for t in s)} LLM calls · "
                      f"{sum(t['input_tokens'] + t['output_tokens'] for t in s):,} tokens · "
                      f"{sum(t['seconds'] for t in s):.1f}s\n")
                continue
            try:
                answer = await agent.run(user)
                print(f"Agent: {answer}")
            except Exception as e:
                print(f"⚠️  Error: {type(e).__name__}: {e}")
            if agent.last_trace:
                print(f"📊 {agent.last_trace.one_line()} · trace {agent.last_trace.id}\n")
    finally:
        await close_http()


if __name__ == "__main__":
    if "--traces" in sys.argv:
        show_traces()
    else:
        try:
            asyncio.run(main())
        except KeyboardInterrupt:
            pass
