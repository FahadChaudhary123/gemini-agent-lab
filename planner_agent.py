"""
planner_agent.py — Stage 3: Plan-and-Execute agent with structured output.

Stage 1–2 agents "think on their feet": they pick one tool at a time.
For bigger tasks, real agents first make a PLAN, then execute it:

    user task
       │
       ▼
  ┌─────────┐   Plan (validated JSON / Pydantic)
  │ PLANNER │ ─────────────────────────────────────┐
  └─────────┘                                      ▼
                       ┌──────────────── wave 1 ─────────────────┐
                       │ worker: step 1  worker: step 2  ...     │  ← parallel (Stage 2!)
                       └─────────────────────────────────────────┘
                       ┌──────────────── wave 2 ─────────────────┐
                       │ worker: step 3 (needs 1 and 2)          │
                       └─────────────────────────────────────────┘
                                           │ all results
                                           ▼
                                    ┌─────────────┐
                                    │ SYNTHESIZER │ → FinalReport (validated JSON)
                                    └─────────────┘

New concepts:
  • STRUCTURED OUTPUT — the model must reply with JSON matching a schema.
    Your code gets real Python objects instead of free text it has to guess at.
  • VALIDATE + RETRY  — never trust LLM output. Pydantic checks it; if it's
    wrong, we send the error BACK to the model and ask it to fix it.
  • DEPENDENCY GRAPH  — steps say which other steps they need, so independent
    steps run in parallel and dependent ones wait.
  • WORKER AGENTS     — each step is done by a fresh small agent with its own
    focused instructions and history (the first taste of multi-agent, Stage 6).
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from agent import MODEL
from async_agent import AsyncAgent, make_client
from async_tools import TOOL_DECLARATIONS, close_http

MAX_PLAN_STEPS = 8
STRUCTURED_RETRIES = 2  # how many times we let the model fix invalid JSON
PLAN_FILE = Path(__file__).parent / "data" / "last_plan.json"


# ---------------------------------------------------------------------------
# 1. SCHEMAS — the "contract" the model's output must follow.
#    Field descriptions are sent to the model, so they double as instructions.
# ---------------------------------------------------------------------------

class Step(BaseModel):
    id: int = Field(description="Step number, starting at 1")
    task: str = Field(description="One concrete, self-contained action, e.g. 'Get the current weather in Lahore'")
    depends_on: list[int] = Field(
        default_factory=list,
        description="ids of earlier steps whose RESULTS this step needs. Empty if independent.",
    )


class Plan(BaseModel):
    goal: str = Field(description="The user's goal in one sentence")
    steps: list[Step] = Field(description=f"1 to {MAX_PLAN_STEPS} steps. Keep it minimal.")


class FinalReport(BaseModel):
    answer: str = Field(description="Direct, complete answer to the user's task")
    key_facts: list[str] = Field(description="The important facts/numbers the answer is based on")
    confidence: Literal["high", "medium", "low"] = Field(
        description="high = all steps succeeded with real data; low = steps failed or data was guessed"
    )


def check_plan(plan: Plan) -> None:
    """Rules Pydantic can't express in the schema. Raises ValueError if broken."""
    if not 1 <= len(plan.steps) <= MAX_PLAN_STEPS:
        raise ValueError(f"plan must have 1..{MAX_PLAN_STEPS} steps, got {len(plan.steps)}")
    ids = [s.id for s in plan.steps]
    if len(ids) != len(set(ids)):
        raise ValueError(f"step ids must be unique, got {ids}")
    for s in plan.steps:
        for d in s.depends_on:
            if d not in ids:
                raise ValueError(f"step {s.id} depends on step {d}, which doesn't exist")
            if d >= s.id:
                # Only allowing dependencies on EARLIER steps makes cycles impossible
                # (1 needs 2, 2 needs 1 → would deadlock forever).
                raise ValueError(f"step {s.id} may only depend on earlier steps, not step {d}")


# ---------------------------------------------------------------------------
# 2. STRUCTURED OUTPUT with validate-and-retry
# ---------------------------------------------------------------------------

async def ask_structured[T: BaseModel](
    llm: AsyncAgent, prompt: str, schema: type[T], system: str, extra_check=None
) -> T:
    """Ask the model for JSON matching `schema`, validate it, and let the model
    fix its own mistakes up to STRUCTURED_RETRIES times."""
    config = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",       # "reply with JSON only"
        response_json_schema=schema.model_json_schema(),  # "...in exactly this shape"
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

    for attempt in range(STRUCTURED_RETRIES + 1):
        response = await llm._generate(contents=contents, config=config)
        raw = response.text or ""
        try:
            result = schema.model_validate_json(raw)  # str → typed Python object (or error)
            if extra_check:
                extra_check(result)
            return result
        except (ValidationError, ValueError) as e:
            if attempt == STRUCTURED_RETRIES:
                raise RuntimeError(f"Model kept returning invalid {schema.__name__}: {e}") from e
            print(f"  🔁 invalid {schema.__name__}, asking the model to fix it: {str(e)[:120]}")
            # Show the model its own answer + the error. LLMs are good at fixing this.
            contents += [
                types.Content(role="model", parts=[types.Part.from_text(text=raw)]),
                types.Content(role="user", parts=[types.Part.from_text(
                    text=f"That JSON is invalid: {e}\nReturn the corrected JSON only.")]),
            ]


# ---------------------------------------------------------------------------
# 3. THE PLAN-AND-EXECUTE AGENT
# ---------------------------------------------------------------------------

TOOL_LIST = "\n".join(f"- {t['name']}: {t['description']}" for t in TOOL_DECLARATIONS)

PLANNER_PROMPT = f"""You are a planning module of an AI agent. Break the user's task into
the minimal set of concrete steps. Each step is done by a worker that can use ONLY these tools:
{TOOL_LIST}

Rules:
- Make steps independent whenever possible (they then run in parallel).
- Use depends_on only when a step truly needs an earlier step's result.
- Do not add a final 'summarize/answer' step; that happens automatically."""

WORKER_PROMPT = """You are a worker agent executing ONE step of a larger plan.
- Do only your step, using tools for facts and math. Never invent data.
- Reply with the concrete result (numbers, facts) in 1-3 sentences.
- If you cannot complete the step, say exactly what failed."""

SYNTH_PROMPT = """You write the final answer for the user from the results of a completed plan.
Use only the step results given. If a step failed, say so and lower your confidence."""


class PlannerAgent:
    # Class attributes = easy to override in a subclass (Stage 4's ResearchAgent does).
    planner_prompt = PLANNER_PROMPT
    worker_prompt = WORKER_PROMPT
    synth_prompt = SYNTH_PROMPT
    report_schema: type[BaseModel] = FinalReport

    def __init__(self):
        self.client = make_client()                 # one client shared by every agent below
        self.llm = AsyncAgent(client=self.client)   # used for raw planner/synth calls

    async def make_plan(self, task: str) -> Plan:
        return await ask_structured(
            self.llm, f"Task: {task}", Plan, self.planner_prompt, extra_check=check_plan
        )

    async def run_step(self, step: Step, plan: Plan, results: dict[int, str]) -> str:
        """Each step gets a FRESH worker agent: clean history, focused instructions,
        and only the results it depends on (less noise → better, cheaper answers)."""
        worker = AsyncAgent(system_prompt=self.worker_prompt, client=self.client)
        context = "\n".join(f"- Result of step {d}: {results[d]}" for d in step.depends_on)
        prompt = (f"Overall goal: {plan.goal}\nYour step: {step.task}\n"
                  + (f"Results you need from earlier steps:\n{context}" if context else ""))
        try:
            return await worker.run(prompt)
        except Exception as e:
            # One failed step must not crash the whole plan; the synthesizer will see it.
            return f"STEP FAILED: {type(e).__name__}: {e}"

    async def execute(self, plan: Plan) -> dict[int, str]:
        """Run steps in 'waves': every step whose dependencies are done runs in parallel."""
        results: dict[int, str] = {}
        pending = {s.id: s for s in plan.steps}
        wave = 0
        while pending:
            ready = [s for s in pending.values() if all(d in results for d in s.depends_on)]
            wave += 1
            print(f"\n⚡ wave {wave}: running step(s) {[s.id for s in ready]} in parallel")
            t0 = time.perf_counter()
            outputs = await asyncio.gather(*(self.run_step(s, plan, results) for s in ready))
            for s, out in zip(ready, outputs):
                results[s.id] = out
                del pending[s.id]
                print(f"  ✅ step {s.id}: {out.strip()[:150]}")
            print(f"  ── wave {wave} done in {time.perf_counter() - t0:.2f}s ──")
        return results

    async def synthesize(self, task: str, plan: Plan, results: dict[int, str]) -> BaseModel:
        lines = "\n".join(f"Step {s.id} ({s.task}): {results[s.id]}" for s in plan.steps)
        return await ask_structured(
            self.llm, f"User task: {task}\n\nStep results:\n{lines}",
            self.report_schema, self.synth_prompt, extra_check=self.check_report(results),
        )

    def check_report(self, results: dict[int, str]):
        """Hook for extra report validation. Subclasses can return a checker function."""
        return None

    async def run(self, task: str) -> BaseModel:
        print("🧠 planning...")
        plan = await self.make_plan(task)
        print_plan(plan)
        save_plan(task, plan)

        results = await self.execute(plan)

        print("\n📝 writing final report...")
        return await self.synthesize(task, plan, results)


# ---------------------------------------------------------------------------
# 4. Display helpers + CLI
# ---------------------------------------------------------------------------

def print_plan(plan: Plan):
    print(f"\n📋 PLAN — {plan.goal}")
    for s in plan.steps:
        needs = f"  (needs {', '.join(map(str, s.depends_on))})" if s.depends_on else ""
        print(f"   {s.id}. {s.task}{needs}")


def save_plan(task: str, plan: Plan):
    """Structured output is just data — easy to save, log, inspect or test."""
    PLAN_FILE.parent.mkdir(exist_ok=True)
    PLAN_FILE.write_text(
        json.dumps({"task": task, "plan": plan.model_dump()}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def print_report(report: FinalReport):
    icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}[report.confidence]
    print(f"\n{'=' * 60}\n{report.answer}\n")
    print("Key facts:")
    for fact in report.key_facts:
        print(f"  • {fact}")
    print(f"Confidence: {icon} {report.confidence}\n{'=' * 60}\n")


async def main():
    agent = PlannerAgent()
    print(f"🗺️  Planner agent ready (model: {MODEL}). Give it a multi-step task. 'exit' to quit.\n")
    try:
        while True:
            try:
                task = (await asyncio.to_thread(input, "Task: ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not task:
                continue
            if task.lower() in {"exit", "quit"}:
                break
            try:
                print_report(await agent.run(task))
            except Exception as e:
                print(f"⚠️  Error: {type(e).__name__}: {e}\n")
    finally:
        await close_http()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
