"""
async_tools.py — Stage 2: tools that can run AT THE SAME TIME.

Key idea: a network call spends ~99% of its time WAITING for a reply.
With async, Python uses that waiting time to start other calls.

We reuse everything from tools.py (declarations, calculator, notes) and only
rewrite what benefits from async: the network-bound get_weather.
Stage 4 adds the web tools (web_tools.py) to the same registry.
"""

import asyncio
import inspect
import time

from http_client import close_http, get_client  # close_http re-exported for older imports
from observability import current_trace
from tools import TOOL_DECLARATIONS as SYNC_TOOL_DECLARATIONS
from tools import TOOL_FUNCTIONS as SYNC_TOOL_FUNCTIONS
from file_tools import FILE_TOOL_DECLARATIONS, FILE_TOOL_FUNCTIONS
from rag import RAG_TOOL_DECLARATIONS, RAG_TOOL_FUNCTIONS
from web_tools import WEB_TOOL_DECLARATIONS, WEB_TOOL_FUNCTIONS

TOOL_TIMEOUT_SECONDS = 30  # one slow tool must never freeze the whole agent


async def get_weather(city: str) -> str:
    """Async version: `await` hands control back to the event loop while waiting
    for the network, so other tools can run in the meantime."""
    client = get_client()
    geo = (await client.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
    )).json()
    if not geo.get("results"):
        return f"City '{city}' not found."
    place = geo["results"][0]

    weather = (await client.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
        },
    )).json()["current"]

    return (
        f"{place['name']}, {place.get('country', '')}: "
        f"{weather['temperature_2m']}°C, humidity {weather['relative_humidity_2m']}%, "
        f"wind {weather['wind_speed_10m']} km/h (weather code {weather['weather_code']})"
    )


# Start from the sync tools, replace the ones we made async, add the web tools.
# Tools can be a MIX of sync and async — execute_tool_async handles both.
TOOL_FUNCTIONS = {**SYNC_TOOL_FUNCTIONS, "get_weather": get_weather,
                  **WEB_TOOL_FUNCTIONS, **FILE_TOOL_FUNCTIONS, **RAG_TOOL_FUNCTIONS}
TOOL_DECLARATIONS = (SYNC_TOOL_DECLARATIONS + WEB_TOOL_DECLARATIONS
                     + FILE_TOOL_DECLARATIONS + RAG_TOOL_DECLARATIONS)  # what async agents show the model


async def execute_tool_async(
    name: str, args: dict, t0: float,
    functions: dict | None = None, timeout: float | None = None, who: str = "",
) -> str:
    """Run one tool, async or sync, with a timeout. Never raises — errors are
    returned as text so the model can react (same rule as Stage 1).

    t0 = the moment this batch of tools started, so we can print timings
    and SEE that tools overlap.
    functions = the tools THIS agent may run (Stage 6). A tool outside it is
    refused even if the model asks for it — permissions enforced in code.
    """
    func = (TOOL_FUNCTIONS if functions is None else functions).get(name)
    if func is None:
        return f"Error: unknown or not-allowed tool '{name}'"
    timeout = timeout or TOOL_TIMEOUT_SECONDS

    label = f"{name}({', '.join(f'{v}' for v in args.values())})".replace("\n", " ")
    label = label if len(label) <= 100 else label[:97] + "..."
    print(f"  🔧 {who}[{time.perf_counter() - t0:5.2f}s] start {label}")
    started = time.perf_counter()
    try:
        if inspect.iscoroutinefunction(func):
            coro = func(**args)                       # async tool: just await it
        else:
            # A normal (blocking) function would freeze the event loop and stop
            # every other tool. asyncio.to_thread runs it in a background thread.
            coro = asyncio.to_thread(func, **args)
        result = await asyncio.wait_for(coro, timeout=timeout)
    except TimeoutError:
        result = f"Error: {name} timed out after {timeout}s"
    except Exception as e:
        result = f"Error running {name}: {type(e).__name__}: {e}"

    if trace := current_trace():  # Stage 7: record it (redacted) in the request's trace
        trace.record_tool(who.strip(" []") or "agent", name, args, result, time.perf_counter() - started)
    preview = result[:80].replace("\n", " ")
    print(f"     ↳ {who}[{time.perf_counter() - t0:5.2f}s] done  {label} → {preview}")
    return result
