"""Pictures and documents added to a chat (attachments.py + /api/upload), without Gemini."""

import json

import pytest
from fastapi.testclient import TestClient
from google.genai import types

import attachments
import server
from store import MemoryStore
from test_server_state import FakeAgent, answer, chat

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
PDF = b"%PDF-1.7\n..."


@pytest.mark.parametrize("data, mime, ok", [
    (PNG, "image/png", True),
    (PDF, "application/pdf", True),
    ("héllo".encode(), "text/markdown", True),
    (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp", True),
    (b"RIFF\x00\x00\x00\x00WAVEfmt ", "image/webp", False),     # a sound file pretending
    (PNG, "application/pdf", False),                           # content doesn't match the type
    (b"MZ\x90\x00", "application/x-msdownload", False),        # a program
    (b"\xff\xfe\x00bad", "text/plain", False),                 # not UTF-8
    (b"", "image/png", False),
    (b"\x89PNG\r\n\x1a\n" + b"0" * attachments.MAX_BYTES, "image/png", False),
])
def test_what_can_be_uploaded(data, mime, ok):
    assert (attachments.problem_with(data, mime) is None) == ok


def test_names_are_cleaned():
    assert attachments.clean_name("C:\\fakepath\\My photo.jpg") == "My photo.jpg"
    assert attachments.clean_name("../../etc/passwd") == "passwd"
    assert attachments.clean_name("a\x00b\nc") == "abc"
    assert attachments.clean_name("/") == "file"


def test_expired_files_become_a_note():
    history = [types.Content(role="user", parts=[
        types.Part.from_uri(file_uri="https://g/files/old", mime_type="image/png"),
        types.Part.from_uri(file_uri="https://g/files/new", mime_type="image/png"),
        types.Part.from_text(text="what is this?")])]
    assert attachments.drop_expired(history, lambda uri: uri.endswith("new")) == 1
    parts = history[0].parts
    assert "no longer available" in parts[0].text and parts[1].file_data.file_uri.endswith("new")


@pytest.fixture
def client(monkeypatch):
    FakeAgent.instances = []
    uploads = []

    async def fake_upload(data, mime, name):
        uploads.append((data, mime, name))
        return f"https://gemini/files/{len(uploads)}"
    monkeypatch.setattr(server, "store", MemoryStore())
    monkeypatch.setattr(server, "ProductionAgent", FakeAgent)
    monkeypatch.setattr(server, "upload_to_gemini", fake_upload)
    c = TestClient(server.app)
    c.uploads = uploads
    return c


def upload(c, data=PNG, mime="image/png", name="cat.png"):
    return c.post("/api/upload", params={"name": name}, content=data, headers={"Content-Type": mime})


def test_upload_then_ask_about_it(client):
    r = upload(client)
    assert r.status_code == 200 and r.json()["name"] == "cat.png"
    assert "gemini" not in r.text                      # the browser never sees the file's URI
    sid = "chat-12345"
    resp = client.post("/api/chat", json={"session_id": sid, "message": "what is it?", "files": [r.json()["id"]]})
    assert resp.status_code == 200
    parts = FakeAgent.instances[-1].files
    assert "cat.png" in parts[0].text and parts[1].file_data.file_uri == "https://gemini/files/1"
    log = client.get("/api/history", params={"session_id": sid}).json()["messages"]
    assert log[0] == {"role": "user", "text": "what is it?", "files": ["cat.png"]}


def test_a_later_message_still_has_the_file_until_it_expires(client):
    fid = upload(client).json()["id"]
    client.post("/api/chat", json={"session_id": "chat-12345", "message": "look", "files": [fid]})
    chat(client, "and now?")
    first_turn = FakeAgent.instances[-1].history[0]
    assert first_turn.parts[1].file_data                  # still sent: Gemini still has it
    server.store.delete("fileuri:https://gemini/files/1")  # 46 hours later…
    chat(client, "and now?")
    assert "no longer available" in FakeAgent.instances[-1].history[0].parts[1].text


def test_someone_elses_or_unknown_file_is_refused(client):
    fid = upload(client).json()["id"]
    record = server.store.get(f"file:local:{fid}")
    server.store.delete(f"file:local:{fid}")
    server.store.set(f"file:bob:{fid}", record)            # it's Bob's file, not ours
    r = client.post("/api/chat", json={"session_id": "chat-12345", "message": "hi", "files": [fid]})
    assert r.status_code == 400
    r = client.post("/api/chat", json={"session_id": "chat-12345", "message": "hi", "files": ["../x"]})
    assert r.status_code == 400


def test_bad_uploads_never_reach_gemini(client):
    assert upload(client, b"MZ\x90", "application/x-msdownload", "virus.exe").status_code == 415
    assert upload(client, PNG, "application/pdf", "fake.pdf").status_code == 415
    big = b"\x89PNG\r\n\x1a\n" + b"0" * attachments.MAX_BYTES
    assert upload(client, big).status_code == 413
    assert client.uploads == []


def test_daily_upload_limit(client, monkeypatch):
    monkeypatch.setattr(attachments, "MAX_UPLOADS_PER_DAY", 2)
    assert [upload(client).status_code for _ in range(3)] == [200, 200, 429]


def test_old_chats_without_files_still_work(client):
    assert answer(chat(client, "hello")[1]) == "I had 0 earlier messages"
    assert json.loads(server.store.get(server.chat_key("log", "local", "chat-12345")))[0] == \
        {"role": "user", "text": "hello"}
