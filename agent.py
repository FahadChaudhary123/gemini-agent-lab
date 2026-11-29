"""
agent.py — the agent's "brain loop".

An agent = LLM + tools + a loop + memory.

    ┌─────────────────────────────────────────────────────────┐
    │ user message                                            │
    │      │                                                  │
    │      ▼                                                  │
    │  ┌────────┐  wants a tool?   ┌──────────────┐           │
    │  │  LLM   │ ───── yes ─────▶ │ run the tool │           │
    │  │(Gemini)│ ◀── result ───── │ (our Python) │           │
    │  └────────┘                  └──────────────┘           │
    │      │ no (plain text)                                  │
    │      ▼                                                  │
    │ final answer                                            │
    └─────────────────────────────────────────────────────────┘

The model may loop several times: e.g. "check weather" -> "calculate" ->
"save a note" -> answer. WE control the loop, so we also set a step limit.
"""

import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from tools import TOOL_DECLARATIONS, execute_tool

load_dotenv()  # reads GEMINI_API_KEY (and optional GEMINI_MODEL) from .env

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# Backup models, tried in order if the main one is down. Comma-separated in .env.
FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.7-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",")
    if m.strip() and m.strip() != MODEL
]
MAX_STEPS = 10  # safety: stop runaway loops (and runaway API bills)

# --- Reliability settings ---
RETRIES_PER_MODEL = 3        # attempts on each model before moving to the next
BASE_DELAY_SECONDS = 2       # wait 2s, then 4s, then 8s... ("exponential backoff")
REQUEST_TIMEOUT_MS = 60_000  # give up on a single request after 60s
# Errors worth retrying: rate limit, server error, overloaded, gateway timeout.
RETRYABLE_CODES = {429, 500, 503, 504}

SYSTEM_PROMPT = """You are a helpful personal assistant agent.
- Use tools whenever they give a more accurate answer than guessing.
- For any math, use the calculate tool.
- If a tool returns an error, read it and try to fix your call.
- Keep final answers short and clear."""


class Agent:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("GEMINI_API_KEY not found. Put it in the .env file.")

        # We switch OFF the SDK's own hidden retries (attempts=1) and write our
        # own below, so you can see exactly what happens when things fail.
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

        # SHORT-TERM MEMORY: the whole conversation. The model is stateless —
        # it remembers nothing between calls. We resend this history every time.
        self.history: list[types.Content] = []
        self.unavailable_models: set[str] = set()  # models that returned 404 this session

        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
            # The SDK can run tools for you automatically. We turn that OFF so
            # you can see (and control) every step of the loop yourself.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def _generate(self) -> types.GenerateContentResponse:
        """Call Gemini reliably: retry with backoff, then fall back to backup models.

        Real-world APIs fail all the time (overloaded, rate limits, network blips).
        A production agent must survive that instead of crashing mid-task.
        """
        last_error = None
        for model in [MODEL, *FALLBACK_MODELS]:
            if model in self.unavailable_models:
                continue
            for attempt in range(1, RETRIES_PER_MODEL + 1):
                try:
                    return self.client.models.generate_content(
                        model=model, contents=self.history, config=self.config
                    )
                except errors.APIError as e:
                    last_error = e
                    if e.code == 404:
                        print(f"  ⚠️  {model} not available — switching model")
                        self.unavailable_models.add(model)  # don't waste calls on it again
                        break  # retrying won't help; try the next model
                    if e.code not in RETRYABLE_CODES:
                        raise  # e.g. 400 bad request / 403 bad key: our fault, don't retry
                    if attempt < RETRIES_PER_MODEL:
                        delay = BASE_DELAY_SECONDS * 2 ** (attempt - 1)
                        print(f"  ⏳ {model} busy ({e.code}), retry {attempt}/{RETRIES_PER_MODEL - 1} in {delay}s")
                        time.sleep(delay)
                except Exception as e:  # network failure / timeout
                    last_error = e
                    if attempt < RETRIES_PER_MODEL:
                        delay = BASE_DELAY_SECONDS * 2 ** (attempt - 1)
                        print(f"  ⏳ {model} network issue ({type(e).__name__}), retrying in {delay}s")
                        time.sleep(delay)
            else:
                print(f"  ↪️  {model} still failing — trying backup model")
        raise RuntimeError(f"All models failed. Last error: {last_error}")

    def run(self, user_message: str) -> str:
        checkpoint = len(self.history)
        try:
            return self._run_turn(user_message)
        except Exception:
            # Undo this half-finished turn so the history stays clean for the next one.
            del self.history[checkpoint:]
            raise

    def _run_turn(self, user_message: str) -> str:
        self.history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

        for step in range(1, MAX_STEPS + 1):
            # 1. THINK: send the full history to the model
            response = self._generate()
            if not response.candidates or response.candidates[0].content is None:
                return "(The model returned no content — it may have been blocked.)"

            # Save the model's reply in history (including any tool requests).
            # Keep the whole Content object: newer Gemini models attach hidden
            # "thought signatures" that must be sent back unchanged.
            self.history.append(response.candidates[0].content)

            # 2. DECIDE: did the model ask for tools?
            calls = response.function_calls
            if not calls:
                return response.text or ""  # no tools -> this is the final answer

            # 3. ACT: run every requested tool and collect results
            result_parts = []
            for call in calls:
                args = dict(call.args or {})
                print(f"  🔧 step {step}: {call.name}({json.dumps(args, ensure_ascii=False)})")
                result = execute_tool(call.name, args)
                print(f"     ↳ {result[:200]}")
                result_parts.append(
                    types.Part.from_function_response(name=call.name, response={"result": result})
                )

            # 4. OBSERVE: give the results back to the model, then loop again
            self.history.append(types.Content(role="user", parts=result_parts))

        return f"(Stopped after {MAX_STEPS} steps without a final answer.)"

    def reset(self):
        self.history.clear()


def main():
    agent = Agent()
    print(f"🤖 Agent ready (model: {MODEL}). Type 'exit' to quit, 'reset' to clear memory.\n")
    while True:
        try:
            user = input("You: ").strip()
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
            print(f"Agent: {agent.run(user)}\n")
        except Exception as e:
            # Network errors, invalid key, quota limits... show them, don't crash.
            print(f"⚠️  Error: {type(e).__name__}: {e}\n")


if __name__ == "__main__":
    main()
