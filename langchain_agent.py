"""
langchain_agent.py — Stage 8 (preview): the SAME agent, built with LangChain.

You wrote every piece of an agent by hand in Stages 1-6. LangChain packages
those pieces. Here is the mapping — the point of this file:

    YOUR CODE (Stages 1-6)                    LANGCHAIN 1.x
    ─────────────────────────────────────     ───────────────────────────────────
    while loop: think → tool → observe        create_agent(model, tools)  (a LangGraph graph)
    TOOL_DECLARATIONS + execute_tool_async    StructuredTool (wraps the SAME functions)
    _generate(): retries with backoff         ModelRetryMiddleware
    FALLBACK_MODELS chain                     ModelFallbackMiddleware
    MAX_STEPS = 10                            ModelCallLimitMiddleware(run_limit=10)
    MemoryAgent.maybe_compact()               SummarizationMiddleware
    self.history (one chat)                   checkpointer + thread_id (many chats)
    print("🔧 start ...")                     agent.astream(stream_mode="updates")

What you GAIN: far less code, many ready-made pieces (human approval, PII
filters, tracing with LangSmith), and many model providers behind one API.
What you LOSE: control and visibility. Your circuit breaker (shared cooldowns,
"daily quota used up → skip model") has no direct equivalent here; when
something goes wrong you debug a framework, not 20 lines you wrote.
Because you built it by hand first, you know what every line below does.
"""

import asyncio
import os
import time
import uuid

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware, ModelFallbackMiddleware, ModelRetryMiddleware,
    SummarizationMiddleware,
)
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

from agent import FALLBACK_MODELS, MAX_STEPS, MODEL  # noqa: E402  (after load_dotenv)
from async_tools import TOOL_DECLARATIONS, close_http, execute_tool_async  # noqa: E402
from memory_agent import MEMORY_SYSTEM_PROMPT  # noqa: E402
from rag import get_store  # noqa: E402


# ---------------------------------------------------------------------------
# 1. TOOLS — an adapter, not a rewrite. LangChain needs name + description +
#    argument schema + a function: exactly what TOOL_DECLARATIONS already has.
#    We still call execute_tool_async, so you keep your timeouts, sync→thread
#    handling and "errors are returned as text" rule.
# ---------------------------------------------------------------------------

def to_langchain_tool(decl: dict) -> StructuredTool:
    name = decl["name"]

    async def run(**kwargs) -> str:
        return await execute_tool_async(name, kwargs, time.perf_counter())

    return StructuredTool.from_function(
        coroutine=run,
        name=name,
        description=decl["description"],
        args_schema=decl["parameters_json_schema"],  # a JSON schema dict works directly
    )


TOOLS = [to_langchain_tool(d) for d in TOOL_DECLARATIONS]


# ---------------------------------------------------------------------------
# 2. THE AGENT — the whole Stage 1-5 loop in one call.
# ---------------------------------------------------------------------------

def gemini(model: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=os.getenv("GEMINI_API_KEY"),
        max_retries=0,   # retries are done by ModelRetryMiddleware (one place, like your _generate)
        timeout=60,
    )


def build_agent():
    cheap_model = gemini(FALLBACK_MODELS[-1]) if FALLBACK_MODELS else gemini(MODEL)
    return create_agent(
        model=gemini(MODEL),
        tools=TOOLS,
        system_prompt=MEMORY_SYSTEM_PROMPT,
        middleware=[
            # Middleware = hooks around every model call. Order: outer → inner.
            ModelCallLimitMiddleware(run_limit=MAX_STEPS),          # your MAX_STEPS
            ModelFallbackMiddleware(*(gemini(m) for m in FALLBACK_MODELS)),  # your fallback chain
            ModelRetryMiddleware(max_retries=2, initial_delay=2.0),  # your exponential backoff
            SummarizationMiddleware(                                 # your maybe_compact()
                model=cheap_model,
                trigger=("tokens", 6_000),   # summarise when history is bigger than this...
                keep=("messages", 12),       # ...keeping the last 12 messages word-for-word
            ),
        ],
        checkpointer=InMemorySaver(),  # saves the conversation after every step, per thread_id
    )


# ---------------------------------------------------------------------------
# 3. RUNNING IT — stream the steps so you can SEE the loop LangChain runs.
# ---------------------------------------------------------------------------

async def ask(agent, question: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}  # which conversation to continue
    answer = ""
    async for update in agent.astream(
        {"messages": [{"role": "user", "content": question}]}, config, stream_mode="updates"
    ):
        for node, data in update.items():  # node = which part of the graph just ran
            for msg in (data or {}).get("messages", []) if isinstance(data, dict) else []:
                calls = getattr(msg, "tool_calls", None)
                if calls:
                    print(f"  🧠 {node}: wants {', '.join(c['name'] for c in calls)}")
                elif msg.type == "ai":
                    answer = msg.text  # joins the text parts of the reply (a property in langchain-core 1.x)
    return answer


async def main():
    print("📚 Checking document index...")
    print("   " + await (await get_store()).update())
    agent = build_agent()
    thread_id = str(uuid.uuid4())
    print(f"🦜 LangChain agent ready (model: {MODEL}, {len(TOOLS)} tools). "
          "'new' = new conversation, 'exit' = quit\n")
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
            if user.lower() == "new":
                thread_id = str(uuid.uuid4())  # old thread is still saved, just not used
                print("🧹 New conversation.\n")
                continue
            try:
                print(f"Agent: {await ask(agent, user, thread_id)}\n")
            except Exception as e:
                print(f"⚠️  Error: {type(e).__name__}: {e}\n")
    finally:
        await close_http()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
