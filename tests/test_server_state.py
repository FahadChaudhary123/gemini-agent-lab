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

    async def run(self, message, files=None):
        seen = len(self.history)
        self.files = files or []
        self.history += [types.Content(role="user", parts=[*self.files, types.Part.from_text(text=message)]),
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


def history(client, sid="chat-12345"):
    return client.get("/api/history", params={"session_id": sid}).json()["messages"]


def test_the_conversation_can_be_shown_again(client):
    chat(client, "hello")
    chat(client, "again")
    shown = history(client)
    assert [(m["role"], m["text"]) for m in shown] == [
        ("user", "hello"), ("bot", "I had 0 earlier messages"),
        ("user", "again"), ("bot", "I had 2 earlier messages")]
    assert history(client, "other-chat-1") == []


def test_the_transcript_is_per_user(client):
    chat(client, "my secret")
    assert server.load_transcript("bob", "chat-12345") == []    # same chat id, other user: nothing


def test_new_chat_clears_the_transcript_too(client):
    chat(client, "hello")
    client.post("/api/reset", json={"session_id": "chat-12345"})
    assert history(client) == []


def test_the_transcript_keeps_only_the_newest_messages(client):
    for i in range(server.MAX_TRANSCRIPT_MESSAGES // 2 + 5):
        server.add_to_transcript("local", "chat-12345", {"role": "user", "text": str(i)}, {"role": "bot", "text": "ok"})
    shown = history(client)
    assert len(shown) == server.MAX_TRANSCRIPT_MESSAGES and shown[-2]["text"] == str(server.MAX_TRANSCRIPT_MESSAGES // 2 + 4)


def test_an_error_is_shown_again_too(client, monkeypatch):
    async def broken(self, message):
        raise RuntimeError("model unavailable")
    monkeypatch.setattr(FakeAgent, "run", broken)
    chat(client, "hello")
    assert [m["role"] for m in history(client)] == ["user", "error"]


def test_history_needs_a_valid_chat_id(client):
    assert client.get("/api/history", params={"session_id": "../../etc"}).status_code == 422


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


# ── the chat list (sidebar) ──────────────────────────────────────────────

def test_every_chat_is_listed_newest_first(client):
    chat(client, "plan my   trip to Oslo", sid="chat-aaaaa1")
    chat(client, "fix my code", sid="chat-bbbbb2")
    chat(client, "and the hotel?", sid="chat-aaaaa1")          # back to the first chat
    chats = client.get("/api/chats").json()["chats"]
    assert [(c["id"], c["title"]) for c in chats] == [("chat-aaaaa1", "plan my trip to Oslo"),
                                                       ("chat-bbbbb2", "fix my code")]
    # a "new chat" doesn't delete anything: the old one can still be opened
    log = client.get("/api/history", params={"session_id": "chat-bbbbb2"}).json()["messages"]
    assert log[0]["text"] == "fix my code"


def test_deleting_a_chat_removes_it_from_the_list(client):
    chat(client, "one", sid="chat-aaaaa1")
    chat(client, "two", sid="chat-bbbbb2")
    client.post("/api/reset", json={"session_id": "chat-aaaaa1"})
    assert [c["id"] for c in client.get("/api/chats").json()["chats"]] == ["chat-bbbbb2"]
    assert client.get("/api/history", params={"session_id": "chat-aaaaa1"}).json()["messages"] == []


def test_a_chat_from_before_the_list_existed_is_added_when_opened(client):
    server.add_to_transcript("local", "chat-old0001", {"role": "user", "text": "old question"},
                             {"role": "bot", "text": "old answer"})
    assert client.get("/api/chats").json()["chats"] == []
    client.get("/api/history", params={"session_id": "chat-old0001"})
    assert client.get("/api/chats").json()["chats"][0]["title"] == "old question"


def test_chats_older_than_the_keep_time_drop_off_the_list(client, monkeypatch):
    chat(client, "ancient", sid="chat-aaaaa1")
    later = server.time.time() + server.CHAT_KEEP_SECONDS + 1
    monkeypatch.setattr(server.time, "time", lambda: later)
    assert client.get("/api/chats").json()["chats"] == []
