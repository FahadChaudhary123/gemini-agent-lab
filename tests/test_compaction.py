"""dev_agent.CompactingAgent: old tool output is trimmed before every model call."""

from google.genai import types

import dev_agent as d


def agent():
    a = d.CompactingAgent.__new__(d.CompactingAgent)  # no API client needed
    a.history, a.saved_chars = [], 0
    return a


def call(a, name, result):
    a.history.append(types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args={}))]))
    a.history.append(types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
        name=name, response={"result": result}))]))


def results(a):
    return [p.function_response.response["result"] for c in a.history for p in c.parts if p.function_response]


def pytest_log(failed, passed):
    body = "\n".join(f"E   assert {i} == {i + 1}   {'x' * 60}" for i in range(80))
    return f"$ pytest\nexit code: 1\n{body}\nFAILED test_a.py::test_{failed}\n{failed} failed, {passed} passed in 0.2s"


def test_old_test_runs_keep_only_their_summary():
    a = agent()
    call(a, "run_command", pytest_log(4, 2))
    call(a, "read_file", "shop.py — lines 1-1 of 1:\n   1 | x = 1")
    call(a, "run_command", pytest_log(1, 5))
    a.compact()
    old, read, newest = results(a)
    assert old.startswith(d.COMPACTED) and "4 failed, 2 passed" in old and len(old) < 300
    assert read.startswith("shop.py")             # small and recent: untouched
    assert newest == pytest_log(1, 5)             # the newest run is never trimmed


def test_compacting_twice_changes_nothing():
    a = agent()
    call(a, "run_command", pytest_log(4, 2))
    call(a, "run_command", pytest_log(1, 5))
    a.compact()
    saved = a.saved_chars
    a.compact()
    assert a.saved_chars == saved


def test_over_budget_the_oldest_reads_go_first_but_never_the_latest_turns():
    a = agent()
    for i in range(8):
        call(a, "read_file", f"big{i}.py — lines 1-400 of 900:\n" + "    code line\n" * 600)
    a.compact()
    r = results(a)
    shrunk = [i for i, x in enumerate(r) if x.startswith(d.COMPACTED)]
    assert shrunk == list(range(len(shrunk)))      # oldest first, in order
    assert 6 not in shrunk and 7 not in shrunk     # the last 2 turns stay complete
    assert sum(map(len, r)) <= d.MAX_TOOL_RESULT_CHARS
    assert "big0.py — lines 1-400 of 900" in r[0]  # the note says what was there
