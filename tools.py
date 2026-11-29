"""
tools.py — the agent's "hands".

An LLM on its own can only produce text. Tools let it ACT on the world.
Each tool has two parts:

  1. A plain Python function        -> what actually runs on YOUR machine
  2. A declaration (JSON schema)    -> what the MODEL sees: name, description, parameters

The model never runs your code. It only *asks* you to run a tool by
returning a "function call" (name + arguments). Your code runs it and
sends the result back. That request/response cycle is the heart of an agent.

TIP: The `description` fields matter a lot. The model decides WHEN and HOW
to use a tool based purely on these descriptions — write them like
documentation for a smart colleague.
"""

import ast
import operator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

NOTES_FILE = Path(__file__).parent / "data" / "notes.md"  # the single-user default

# MULTI-USER: with several users, one shared notes file would let user A read user
# B's notes. The web server sets the CURRENT user's file per request; a ContextVar
# keeps concurrent requests apart (and asyncio.to_thread copies it into the thread).
_notes_file: ContextVar[Path] = ContextVar("notes_file", default=NOTES_FILE)


def notes_path() -> Path:
    return _notes_file.get()


@contextmanager
def notes_for(path: Path):
    """with notes_for(data/notes/alice.md): save_note/read_notes use that file."""
    token = _notes_file.set(path)
    try:
        yield
    finally:
        _notes_file.reset(token)


# ---------------------------------------------------------------------------
# 1. The actual Python functions
# ---------------------------------------------------------------------------

def get_current_time(timezone: str = "UTC") -> str:
    """Return the current date and time in an IANA timezone like 'Asia/Karachi'."""
    now = datetime.now(ZoneInfo(timezone))
    return now.strftime("%A, %d %B %Y, %H:%M:%S %Z")


# A safe calculator: we parse the expression into a syntax tree and only allow
# arithmetic. NEVER use eval() on text produced by an LLM — that would let the
# model (or a prompt-injection attack) run arbitrary code on your computer.
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
}

def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Only numbers and + - * / ** % // are allowed")

def calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression like '(12.5 * 4) / 3'."""
    tree = ast.parse(expression, mode="eval")
    return str(_eval_node(tree.body))


def get_weather(city: str) -> str:
    """Get the current weather for a city using the free Open-Meteo API (no key needed)."""
    # Step 1: city name -> coordinates
    geo = httpx.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1}, timeout=10,
    ).json()
    if not geo.get("results"):
        return f"City '{city}' not found."
    place = geo["results"][0]

    # Step 2: coordinates -> weather
    weather = httpx.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
        },
        timeout=10,
    ).json()["current"]
    return (
        f"{place['name']}, {place.get('country', '')}: "
        f"{weather['temperature_2m']}°C, humidity {weather['relative_humidity_2m']}%, "
        f"wind {weather['wind_speed_10m']} km/h (weather code {weather['weather_code']})"
    )


def save_note(text: str) -> str:
    """Append a note to the notes file, so it survives restarts (long-term memory)."""
    path = notes_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with path.open("a", encoding="utf-8") as f:
        f.write(f"- [{stamp}] {text}\n")
    return "Note saved."


def read_notes() -> str:
    """Read all saved notes."""
    path = notes_path()
    if not path.exists():
        return "No notes yet."
    return path.read_text(encoding="utf-8") or "No notes yet."


# ---------------------------------------------------------------------------
# 2. The declarations — this is ALL the model knows about your tools
# ---------------------------------------------------------------------------

TOOL_DECLARATIONS = [
    {
        "name": "get_current_time",
        "description": "Get the current date and time. Use this whenever the user asks about "
                       "today's date, the time, or anything relative like 'tomorrow'.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone name, e.g. 'Asia/Karachi', 'Europe/London'. Default 'UTC'.",
                }
            },
        },
    },
    {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression exactly. ALWAYS use this for math "
                       "instead of computing in your head.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "e.g. '(250 * 0.18) + 40'"}
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_weather",
        "description": "Get the current live weather for a city.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. 'Lahore'"}},
            "required": ["city"],
        },
    },
    {
        "name": "save_note",
        "description": "Save a note to persistent storage. Use when the user asks you to "
                       "remember something or save information for later.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The note content."}},
            "required": ["text"],
        },
    },
    {
        "name": "read_notes",
        "description": "Read all previously saved notes.",
        "parameters_json_schema": {"type": "object", "properties": {}},
    },
]

# Maps the name the model uses -> the Python function we run
TOOL_FUNCTIONS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "get_weather": get_weather,
    "save_note": save_note,
    "read_notes": read_notes,
}


def execute_tool(name: str, args: dict) -> str:
    """Run a tool by name. Errors are RETURNED (not raised) so the model can see
    what went wrong and try again — this is how agents self-correct."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Error: unknown tool '{name}'"
    try:
        return func(**args)
    except Exception as e:
        return f"Error running {name}: {type(e).__name__}: {e}"
