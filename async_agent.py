"""
async_agent.py — Stage 2: the same agent loop, but async.

Compare with agent.py. The loop is IDENTICAL in shape (think → act → observe),
with three real differences:

  1. Gemini is called with `await client.aio.models.generate_content(...)`
  2. All tool calls from one model turn run IN PARALLEL via asyncio.gather
  3. Every wait uses `await asyncio.sleep(...)`, never time.sleep(...)
     (time.sleep blocks the ENTIRE program — the #1 async bug)
"""

import asyncio
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from google import genai
from google.genai import errors, types

from paths import DATA_DIR

# Reuse all settings from Stage 1 — one source of truth.
from agent import (
    BASE_DELAY_SECONDS, FALLBACK_MODELS, MAX_STEPS, MODEL, REQUEST_TIMEOUT_MS,
    RETRYABLE_CODES, SYSTEM_PROMPT,
)
from async_tools import TOOL_DECLARATIONS, TOOL_FUNCTIONS, close_http, execute_tool_async
from observability import current_trace

# RATE LIMITING: at most this many Gemini requests in flight at once, across ALL
# agents in the program. Without it, parallel workers all hit the API together,
# get 429 "too many requests", retry together, and get 429 again (we measured a
# 4-worker plan take 205s that way). A Semaphore is a counter of "free slots":
# `async with` takes a slot (or waits for one) and gives it back when done.
# One counter PER MODEL: free-tier quotas are per model, and a hedge (below) must
# be able to start on another model even while the slow one holds its slots.
MAX_CONCURRENT_LLM_CALLS = int(os.getenv("MAX_CONCURRENT_LLM_CALLS", "2"))
_slots: dict[str, asyncio.Semaphore] = {}


def _model_slots(model: str) -> asyncio.Semaphore:
    if model not in _slots:
        _slots[model] = asyncio.Semaphore(MAX_CONCURRENT_LLM_CALLS)
    return _slots[model]

# CIRCUIT BREAKER: shared health info for every model, used by ALL agents.
# When a model fails (429 quota / 503 overloaded / 504 timeout) it goes on a
# "cooldown" and calls switch to the next model at once, instead of retrying a
# sick model over and over (we measured 504s costing ~60s EACH that way).
# Free-tier quotas are per model, so another model often works immediately.
MAX_ATTEMPTS = 6               # total tries per request, across all models
DEFAULT_COOLDOWN_SECONDS = 30  # used when the error doesn't say how long to wait
MAX_COOLDOWN_SECONDS = 300
NOT_FOUND_SECONDS = 24 * 3600  # a 404 model: don't try again for a day
# All times are WALL-CLOCK (time.time()), because they are shared between processes
# (time.monotonic() means something different in every process).
_cooldown_until: dict[str, float] = {}  # model -> when it may be used again
_strikes: dict[str, int] = {}           # failures in a row → each cooldown is twice as long
_unavailable: dict[str, float] = {}     # model -> until when it is out (404 / daily quota)

# SHARED HEALTH: every program (terminal agents, chat server, dev server) used to
# start knowing nothing, so its FIRST request waited ~30s on the sick models again.
# Now each change is written to one small file, and every process reads what the
# others learned. It's a hint, not a database: a lost update just costs one hedge.
HEALTH_FILE = DATA_DIR / "model_health.json"
SYNC_EVERY_SECONDS = 5
_last_sync = 0.0
_seen: dict[str, float] = {}  # model -> 'updated' time of the newest entry we adopted


def _next_quota_reset() -> float:
    """Gemini's daily free quota resets at midnight Pacific time."""
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    return (now + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0).timestamp()


def _read_health() -> dict:
    try:
        return json.loads(HEALTH_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _sync(force: bool = False):
    """Adopt what OTHER processes learned since we last looked."""
    global _last_sync
    if not force and time.time() - _last_sync < SYNC_EVERY_SECONDS:
        return
    _last_sync = time.time()
    for model, e in _read_health().items():
        if e.get("updated", 0) <= _seen.get(model, 0):
            continue  # nothing new (or it's our own write)
        _seen[model] = e["updated"]
        _cooldown_until[model] = e.get("cooldown_until", 0)
        _strikes[model] = e.get("strikes", 0)
        if e.get("unavailable_until", 0) > time.time():
            _unavailable[model] = e["unavailable_until"]
        else:
            _unavailable.pop(model, None)


def _save(model: str):
    """Write OUR view of one model into the shared file (atomic replace)."""
    now = time.time()
    data = _read_health()
    data[model] = {"cooldown_until": _cooldown_until.get(model, 0), "strikes": _strikes.get(model, 0),
                   "unavailable_until": _unavailable.get(model, 0), "updated": now}
    _seen[model] = now
    try:
        HEALTH_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = HEALTH_FILE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, HEALTH_FILE)  # readers see the old OR the new file, never half of one
    except OSError:
        pass  # e.g. another process has it open on Windows: skip, it's only a hint


def _is_unavailable(model: str) -> bool:
    until = _unavailable.get(model)
    if until and until <= time.time():
        del _unavailable[model]  # quota reset / time to try again
        return False
    return until is not None


def _set_unavailable(model: str, until: float):
    _unavailable[model] = until
    _save(model)


def _mark_healthy(model: str):
    if _strikes.get(model) or _cooldown_until.get(model, 0) > time.time():
        _strikes.pop(model, None)
        _cooldown_until.pop(model, None)
        _save(model)  # tell the other processes it works again

# HEDGED REQUESTS: if the model hasn't answered after this many seconds, ALSO ask
# the next healthy model and take whichever answers first (the other is cancelled).
# Why: an overloaded model doesn't fail fast — we measured 503 after 23s and 504
# after 58s, while a lite model answered in 0.8s. Without hedging, "hi" in the web
# app waited ~80s and the user gave up. Cost: sometimes 2 calls for 1 answer.
HEDGE_AFTER_SECONDS = float(os.getenv("HEDGE_AFTER_SECONDS", "12"))
MAX_RACING_MODELS = 3  # 2nd test: the backup was sick too → keep adding models, up to 3


def _pick_model(exclude: frozenset[str] = frozenset()) -> str | None:
    """First model (in preference order) that isn't cooling down. If ALL are
    cooling down, the one that recovers soonest (the caller waits for it)."""
    _sync()
    candidates = [m for m in [MODEL, *FALLBACK_MODELS] if not _is_unavailable(m) and m not in exclude]
    if not candidates:
        return None
    now = time.time()
    for m in candidates:
        if _cooldown_until.get(m, 0) <= now:
            return m
    return min(candidates, key=lambda m: _cooldown_until[m])


def _healthy(model: str | None) -> bool:
    return model is not None and _cooldown_until.get(model, 0) <= time.time()


def _mark_sick(model: str, suggested: float | None = None) -> float:
    """Cooldown that doubles with every failure in a row: 30s, 60s, 120s... (max 5 min)."""
    strikes = _strikes.get(model, 0)
    _strikes[model] = strikes + 1
    cooldown = min(suggested or DEFAULT_COOLDOWN_SECONDS * 2 ** strikes, MAX_COOLDOWN_SECONDS)
    _cooldown_until[model] = time.time() + cooldown
    _save(model)
    return cooldown


class _GiveUp(Exception):
    """Wraps an error that retrying won't fix (400 bad request, 403 bad key)."""


def _suggested_delay(error: errors.APIError) -> float | None:
    """A 429 from Gemini usually says how long to wait, e.g. "retryDelay": "23s"."""
    match = re.search(r"retryDelay\W+(\d+(?:\.\d+)?)s", str(error.details))
    return float(match.group(1)) if match else None


# Encourage the model to ask for independent tools in ONE turn, so we can parallelise.
ASYNC_SYSTEM_PROMPT = SYSTEM_PROMPT + """
- When you need several independent pieces of information (e.g. weather for
  several cities), request ALL those tool calls at once in a single turn."""


def make_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found. Put it in the .env file.")
    # SDK's hidden retries OFF (attempts=1) — we do our own in _generate().
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


class AsyncAgent:
    def __init__(
        self,
        system_prompt: str = ASYNC_SYSTEM_PROMPT,
        client: genai.Client | None = None,
        tools: list[dict] | None = None,
        functions: dict | None = None,
        name: str = "",
        tool_timeout: float | None = None,
        max_steps: int = MAX_STEPS,
    ):
        # All parameters are optional, so Stage 3 can create many small
        # "worker" agents that share ONE client but have their own instructions.
        # Stage 6: `tools` (declarations the model SEES) + `functions` (what the
        # code will actually RUN) give each agent its own, smaller toolset.
        # None = every tool in async_tools.
        self.client = client or make_client()
        self.history: list[types.Content] = []
        self.functions = functions
        self.name = name
        self.tool_timeout = tool_timeout
        self.max_steps = max_steps  # a coding agent needs more steps than a chat agent
        # Stage 7: optional `async approve(tool_name, args) -> bool`, asked before
        # every tool call. None = run tools without asking (earlier stages).
        self.approve = None
        declarations = TOOL_DECLARATIONS if tools is None else tools
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    async def _generate(
        self,
        contents: list[types.Content] | None = None,
        config: types.GenerateContentConfig | None = None,
    ) -> types.GenerateContentResponse:
        """Call Gemini reliably: circuit breaker + model fallback, non-blocking.
        By default it uses this agent's history and config; Stage 3 passes its
        own (e.g. a JSON-schema config for structured output)."""
        last_error = None
        trace = current_trace()  # Stage 7: None unless a trace is running
        contents = self.history if contents is None else contents
        config = config or self.config
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if trace:
                trace.check_budget()  # raises BudgetExceeded — deliberately NOT retried
            model = _pick_model()
            if model is None:
                break  # every model returned 404
            wait = _cooldown_until.get(model, 0) - time.time()
            if wait > 0:
                print(f"  ⏳ all models cooling down — waiting {wait:.0f}s for {model}")
                await asyncio.sleep(wait)  # NOT time.sleep!

            tried = {model}
            order: list[tuple[asyncio.Task, str]] = []  # (task, model) in the order started
            tasks = {self._start(model, contents, config, order)}
            try:
                while tasks:
                    # Wait until a call finishes OR the hedge timer runs out.
                    done, tasks = await asyncio.wait(tasks, timeout=HEDGE_AFTER_SECONDS,
                                                     return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        if task.exception() is None:
                            # Models started BEFORE the winner and still running were
                            # beaten → treat as sick, so the NEXT call skips them instead
                            # of waiting 12s again (live test: every call paid that wait).
                            for t, m in order:
                                if t is task:
                                    break
                                if not t.done():
                                    cooldown = _mark_sick(m)
                                    print(f"  🐢 {m} too slow — skipping it for {cooldown:.0f}s")
                            return task.result()  # first good answer wins
                        last_error = task.exception()
                        if isinstance(last_error, _GiveUp):
                            raise last_error.__cause__  # e.g. 400 / 403: retrying won't help
                    # Still no answer (slow, or a racer failed) → add the next healthy model.
                    nxt = _pick_model(exclude=frozenset(tried))
                    if _healthy(nxt) and len(tasks) < MAX_RACING_MODELS:
                        if tasks:  # others are still running → this is a hedge
                            print(f"  🏁 no answer after {HEDGE_AFTER_SECONDS:.0f}s — also asking {nxt}")
                            if trace:
                                trace.event("hedge", agent=self.name or "agent", model=nxt)
                        tried.add(nxt)
                        tasks.add(self._start(nxt, contents, config, order))
            finally:
                for task in tasks:
                    task.cancel()  # the loser of the race (or leftovers after an error)
        raise RuntimeError(f"All models failed. Last error: {last_error}")

    def _start(self, model: str, contents, config, order: list) -> asyncio.Task:
        task = asyncio.create_task(self._try_model(model, contents, config))
        order.append((task, model))
        return task

    async def _try_model(self, model: str, contents, config) -> types.GenerateContentResponse:
        """ONE call to ONE model. Updates the shared model health on failure, then
        raises, so _generate can try (or race) another model."""
        trace = current_trace()
        try:
            async with _model_slots(model):  # wait for a free slot (NOT held while sleeping)
                t0 = time.perf_counter()
                # .aio = the async version of the same client
                response = await self.client.aio.models.generate_content(
                    model=model, contents=contents, config=config)
            if trace:
                trace.record_llm(self.name or "agent", model, response.usage_metadata,
                                 time.perf_counter() - t0)
            _mark_healthy(model)
            return response
        except errors.APIError as e:
            if trace:
                trace.event("llm_error", agent=self.name or "agent", model=model, code=e.code)
            if e.code == 404:
                print(f"  ⚠️  {model} not available — not trying it again for a day")
                _set_unavailable(model, time.time() + NOT_FOUND_SECONDS)
            elif e.code not in RETRYABLE_CODES:
                raise _GiveUp() from e
            elif e.code == 429 and "PerDay" in str(e.details):
                # A DAILY quota won't come back in 60s — stop using this model today.
                print(f"  🚫 {model} daily free quota used up — skipping it until the quota resets")
                _set_unavailable(model, _next_quota_reset())
            else:
                cooldown = _mark_sick(model, _suggested_delay(e))
                print(f"  ↪️  {model} failed ({e.code}) — cooling down {cooldown:.0f}s, switching model")
            raise
        except asyncio.CancelledError:
            raise  # we lost the hedge race (or the user cancelled) — not the model's fault
        except Exception as e:  # network error / timeout
            if trace:
                trace.event("llm_error", agent=self.name or "agent", model=model, code=type(e).__name__)
            cooldown = _mark_sick(model)
            print(f"  ↪️  {model} network issue ({type(e).__name__}) — cooling down {cooldown:.0f}s")
            raise

    async def run(self, user_message: str, files: list[types.Part] | None = None) -> str:
        checkpoint = len(self.history)
        try:
            return await self._run_turn(user_message, files)
        except BaseException:  # includes Ctrl+C / task cancellation
            del self.history[checkpoint:]
            raise

    async def _run_turn(self, user_message: str, files: list[types.Part] | None = None) -> str:
        # Attached pictures/documents (attachments.py) go BEFORE the question: models answer
        # better about a file they have "seen" before reading what to do with it.
        self.history.append(types.Content(role="user", parts=[*(files or []),
                                                              types.Part.from_text(text=user_message)]))

        for step in range(1, self.max_steps + 1):
            # 1. THINK
            response = await self._generate()
            if not response.candidates or response.candidates[0].content is None:
                return "(The model returned no content — it may have been blocked.)"
            self.history.append(response.candidates[0].content)

            # 2. DECIDE
            calls = response.function_calls
            if not calls:
                return response.text or ""

            # 3. ACT — the big change: start ALL tools at once, wait for ALL.
            who = f"[{self.name}] " if self.name else ""
            print(f"  ── {who}turn {step}: running {len(calls)} tool(s) in parallel ──")
            t0 = time.perf_counter()
            results = await asyncio.gather(*(self._call_tool(c, t0, who) for c in calls))
            # gather returns results in the SAME ORDER as the calls, even if
            # they finished in a different order — so zip() pairs them correctly.
            print(f"  ── all done in {time.perf_counter() - t0:.2f}s ──")

            # 4. OBSERVE — include each call's id so the model can match
            # every result to the exact request it made.
            result_parts = [
                types.Part(function_response=types.FunctionResponse(
                    id=c.id, name=c.name, response={"result": r},
                ))
                for c, r in zip(calls, results)
            ]
            self.history.append(types.Content(role="user", parts=result_parts))

        return f"(Stopped after {self.max_steps} steps without a final answer.)"

    async def _call_tool(self, call, t0: float, who: str) -> str:
        """One tool call, after asking for approval if this agent has an approver.
        Approval happens OUTSIDE the tool timeout: a human may take a while."""
        args = dict(call.args or {})
        # An approver returns True (allowed), False (denied) or a string: denied, and
        # this is the user's reason — so the agent can try again the way they want.
        decision = await self.approve(call.name, args) if self.approve else True
        if decision is not True:
            reason = decision.strip() if isinstance(decision, str) else ""
            if trace := current_trace():
                trace.event("denied", agent=self.name or "agent", name=call.name, args=str(args), reason=reason)
            if reason:
                return (f"The user REJECTED this {call.name} call and said: \"{reason}\". "
                        "Do not repeat the same change. Follow their instruction, or ask if it is unclear.")
            return (f"The user DENIED permission to run {call.name}. Do not retry it; "
                    "tell the user it was not done.")
        return await execute_tool_async(call.name, args, t0, self.functions, self.tool_timeout, who)

    def reset(self):
        self.history.clear()

    def remove_tools(self, names: set[str]):
        """Take tools away AFTER construction (the online server removes the document
        tools so strangers can't read your files). Removed from what the model SEES
        and from what the code will RUN — both, as in Stage 6."""
        tools = self.config.tools[0].function_declarations if self.config.tools else []
        keep = [d for d in tools if d.name not in names]
        self.config.tools = [types.Tool(function_declarations=keep)] if keep else None
        base = TOOL_FUNCTIONS if self.functions is None else self.functions
        self.functions = {k: v for k, v in base.items() if k not in names}


async def main():
    agent = AsyncAgent()
    print(f"⚡ Async agent ready (model: {MODEL}). Type 'exit' to quit, 'reset' to clear memory.\n")
    try:
        await chat_loop(agent)
    finally:
        await close_http()  # always clean up, even after an error or Ctrl+C


async def chat_loop(agent: AsyncAgent):
    while True:
        try:
            # input() blocks. Running it in a thread keeps the event loop free —
            # important once the agent does background work (later stages).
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
        try:
            print(f"Agent: {await agent.run(user)}\n")
        except Exception as e:
            print(f"⚠️  Error: {type(e).__name__}: {e}\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())  # starts the event loop
    except KeyboardInterrupt:
        pass
