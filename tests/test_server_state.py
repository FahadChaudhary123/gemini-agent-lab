"""server.py as a STATELESS server (Vercel): everything a later request needs is in the store.
A fake agent replaces Gemini; TestClient runs requests without starting the startup hook."""

import importlib
import json

import pytest
from fastapi.testclient import TestClient
from google.genai import types

import server
from store import MemoryStore


class FakeAgent:
    """Stands in for ProductionAgent: remembers how much history it was given."""
    instances = []

    def __init__(self, approver=None):
        self.history, self.summary, self.last_trace, self.on_event = [], "", None, None
        FakeAgent.instances.append(self)

    def remove_tools(self, names):
        pass

    async def run(self, message):
        seen = len(self.history)
        self.history += [types.Content(role="user", parts=[types.Part.from_text(text=message)]),
                         types.Content(role="model", parts=[types.Part.from_text(text="ok")])]
        return f"I had {seen} earlier messages"


@pytest.fixture
def client(monkeypatch):
    FakeAgent.instances = []
    monkeypatch.setattr(server, "store", MemoryStore())
    monkeypatch.setattr(server, "ProductionAgent", FakeAgent)
    return TestClient(server.app)


def chat(client, text, sid="chat-12345"):
    r = client.post("/api/chat", json={"session_id": sid, "message": text})
    events = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]
    return r.status_code, events


def answer(events):
    return next(e["text"] for e in events if e["type"] in {"answer", "error"})


def test_a_chat_remembers_across_requests_without_server_memory(client):
    assert answer(chat(client, "hello")[1]) == "I had 0 earlier messages"
    # Every request builds a NEW agent (as a fresh Vercel instance would)…
    assert answer(chat(client, "again")[1]) == "I had 2 earlier messages"
    assert len(FakeAgent.instances) == 2
    # …and another chat id is another conversation.
    assert answer(chat(client, "hi", sid="other-chat-1")[1]) == "I had 0 earlier messages"


def test_one_message_at_a_time_across_instances(client):
    server.store.set(server.chat_key("busy", "local", "chat-12345"), "1", ttl=60)  # another instance is busy
    assert chat(client, "hello")[0] == 409


def test_the_busy_lock_is_released_after_an_answer(client):
    chat(client, "hello")
    assert server.store.get(server.chat_key("busy", "local", "chat-12345")) is None


def test_reset_forgets_the_chat(client):
    chat(client, "hello")
    client.post("/api/reset", json={"session_id": "chat-12345"})
    assert answer(chat(client, "again")[1]) == "I had 0 earlier messages"


def test_approval_decisions_go_through_the_store(client):
    sid, aid = "chat-12345", "a" * 32
    assert client.post("/api/approve", json={"session_id": sid, "id": aid, "allow": True}).status_code == 404
    server.store.set(server.chat_key("pending", "local", sid) + ":" + aid, "1", ttl=60)
    assert client.post("/api/approve", json={"session_id": sid, "id": aid, "allow": True}).status_code == 200
    assert server.store.get(server.chat_key("decision", "local", sid) + ":" + aid) == "1"


def test_the_page_sees_tools_but_not_model_fallbacks(client):
    shown = []
    session = server.Session("local", "chat-12345")
    session.emit = shown.append
    for kind in ("tool", "denied", "llm_error", "hedge", "llm"):
        session.on_trace_event({"kind": kind, "name": "x", "model": "gemini-x"})
    assert [e["kind"] for e in shown] == ["tool", "denied"]


def test_saved_history_never_starts_with_half_a_tool_call(client):
    key = server.chat_key("chat", "local", "chat-12345")
    orphan = types.Content(role="user", parts=[types.Part.from_function_response(name="x", response={"r": 1})])
    real = types.Content(role="user", parts=[types.Part.from_text(text="hi")])
    server.store.set(key, json.dumps({"summary": "", "history": [orphan.model_dump_json(), real.model_dump_json()]}))
    agent = FakeAgent()
    server.load_state(agent, key)
    assert agent.history[0].parts[0].text == "hi"


def test_on_vercel_login_is_required_and_a_shared_store_is_demanded(monkeypatch):
    """Vercel sets no HOST: without the check the app would think it is local, login OFF."""
    for var in ("HOST", "REQUIRE_LOGIN", "KV_REST_API_URL", "KV_REST_API_TOKEN",
                "UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("APP_USERS", json.dumps({"alice": {"salt": "00", "hash": "00"}}))
    import paths
    try:
        importlib.reload(paths)
        fresh = importlib.reload(server)
        assert fresh.LOCAL is False and fresh.LOGIN_REQUIRED and fresh.COOKIE_SECURE
        assert "Upstash" in fresh.STARTUP_PROBLEM
        r = TestClient(fresh.app).get("/api/me")
        assert r.status_code == 503 and "not configured safely" in r.json()["detail"]
    finally:
        monkeypatch.undo()
        importlib.reload(paths)
        importlib.reload(server)
