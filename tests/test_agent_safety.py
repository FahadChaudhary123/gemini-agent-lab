"""Small safety rules shared by the agents: per-user notes, approvals with a reason,
removing tools, and the safe calculator."""

import asyncio
from types import SimpleNamespace

import pytest

import async_agent as aa
from tools import calculate, notes_for, read_notes, save_note


def test_concurrent_users_never_see_each_others_notes(tmp_path):
    async def as_user(name, text):
        with notes_for(tmp_path / f"{name}.md"):
            await asyncio.to_thread(save_note, text)   # tools run in threads, like in the agent
            await asyncio.sleep(0.01)
            return await asyncio.to_thread(read_notes)

    async def both():
        return await asyncio.gather(as_user("alice", "locker code 4711"), as_user("bob", "likes tea"))

    alice, bob = asyncio.run(both())
    assert "4711" in alice and "tea" not in alice
    assert "tea" in bob and "4711" not in bob


def agent_with(approve):
    agent = aa.AsyncAgent(client=SimpleNamespace(), tools=None)
    ran = []
    agent.functions = {"save_note": lambda text: ran.append(text) or "Note saved."}
    agent.approve = approve
    return agent, ran


def call_tool(agent):
    return asyncio.run(agent._call_tool(SimpleNamespace(name="save_note", args={"text": "x"}, id="1"), 0.0, ""))


def test_rejection_with_a_reason_reaches_the_model_and_nothing_runs():
    async def approve(name, args):
        return "use Intl.NumberFormat instead"
    agent, ran = agent_with(approve)
    message = call_tool(agent)
    assert "use Intl.NumberFormat instead" in message and ran == []


def test_plain_denial_and_approval():
    async def deny(name, args):
        return False

    async def allow(name, args):
        return True
    agent, ran = agent_with(deny)
    assert "DENIED" in call_tool(agent) and ran == []
    agent, ran = agent_with(allow)
    assert call_tool(agent) == "Note saved." and ran == ["x"]


def test_removed_tools_are_neither_seen_nor_run():
    agent = aa.AsyncAgent(client=SimpleNamespace())
    agent.remove_tools({"search_documents", "read_file", "list_documents"})
    seen = {d.name for d in agent.config.tools[0].function_declarations}
    assert not seen & {"search_documents", "read_file", "list_documents"}
    assert "read_file" not in agent.functions and "calculate" in agent.functions


@pytest.mark.parametrize("expression", ["__import__('os').system('dir')", "open('x')", "1 if True else 2"])
def test_calculator_refuses_code(expression):
    with pytest.raises((ValueError, SyntaxError)):
        calculate(expression)


def test_calculator_does_math():
    assert calculate("17.5/100*2480") == "434.0"
