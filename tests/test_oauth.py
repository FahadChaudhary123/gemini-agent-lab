"""Google sign-in through Appwrite, without a network: a fake Appwrite behind httpx.MockTransport."""

import asyncio
import json
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

import server
from oauth import AppwriteOAuth, OAuthError, username_for
from store import MemoryStore

ENDPOINT = "https://fra.cloud.appwrite.io/v1"


def fake_appwrite(user=None, token_status=201):
    user = user or {"$id": "6650abc123def456", "email": "alice@gmail.com", "name": "Alice", "status": True}
    calls = []

    def handle(request: httpx.Request):
        calls.append((request.method, request.url.path, request.headers.get("x-appwrite-key")))
        if request.url.path.endswith("/account/sessions/token"):
            body = json.loads(request.content)
            if body["secret"] != "good-secret":
                return httpx.Response(401, json={"message": "Invalid token"})
            return httpx.Response(token_status, json={"$id": "sess1", "userId": body["userId"]})
        if request.method == "GET" and "/users/" in request.url.path:
            return httpx.Response(200, json=user)
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(404)
    return httpx.MockTransport(handle), calls


def client_for(transport):
    return AppwriteOAuth(ENDPOINT, "proj1", "server-key", transport=transport)


def test_login_url_has_no_secret():
    url = client_for(None).login_url("google", "https://app/cb?state=s1", "https://app/?login=failed")
    q = parse_qs(urlparse(url).query)
    assert url.startswith(f"{ENDPOINT}/account/tokens/oauth2/google?")
    assert q["project"] == ["proj1"] and q["success"] == ["https://app/cb?state=s1"]
    assert "server-key" not in url


def test_finish_returns_the_verified_user_and_deletes_the_appwrite_session():
    transport, calls = fake_appwrite()
    user = asyncio.run(client_for(transport).finish("6650abc123def456", "good-secret"))
    assert user == {"id": "6650abc123def456", "email": "alice@gmail.com", "name": "Alice"}
    assert ("DELETE", "/v1/users/6650abc123def456/sessions/sess1", "server-key") in calls
    assert all(key == "server-key" for _, _, key in calls)       # the API key is only sent to Appwrite


@pytest.mark.parametrize("user_id, secret, user", [
    ("6650abc", "wrong-secret", None),                                    # code rejected
    ("../../admin", "good-secret", None),                                 # malformed id
    ("6650abc", "good-secret", {"$id": "6650abc", "email": "x@y.z", "status": False}),   # blocked
    ("6650abc", "good-secret", {"$id": "6650abc", "email": "", "status": True}),         # no email
])
def test_finish_refuses(user_id, secret, user):
    transport, _ = fake_appwrite(user)
    with pytest.raises(OAuthError):
        asyncio.run(client_for(transport).finish(user_id, secret))


def test_usernames_are_safe_file_names():
    assert username_for("6650ABC123def456") == "g-6650abc123def456"
    assert username_for("../x") == "g-x"
    assert len(username_for("a" * 64)) <= 32


# ── the server routes ───────────────────────────────────────────────────

@pytest.fixture
def app_client(monkeypatch):
    transport, _ = fake_appwrite()
    monkeypatch.setattr(server, "store", MemoryStore())
    for name, cls in (("guard", server.LoginGuard), ("logins", server.Sessions)):
        monkeypatch.setattr(server, name, cls(server.store))
    monkeypatch.setattr(server, "limits", server.Limits(store=server.store))
    monkeypatch.setattr(server, "oauth", client_for(transport))
    monkeypatch.setattr(server, "OAUTH_PROVIDERS", ["google"])
    monkeypatch.setattr(server, "LOGIN_REQUIRED", True)
    return TestClient(server.app, follow_redirects=False)


def start(c):
    r = c.get("/api/oauth/start/google")
    state = parse_qs(urlparse(parse_qs(urlparse(r.headers["location"]).query)["success"][0]).query)["state"][0]
    return r, state


def test_start_sets_a_state_cookie_and_sends_the_browser_to_appwrite(app_client):
    r, state = start(app_client)
    assert r.status_code == 302 and r.headers["location"].startswith(ENDPOINT)
    assert app_client.cookies.get("oauth_state") == state and len(state) > 20
    assert "samesite=lax" in r.headers["set-cookie"].lower()


def test_a_full_google_login(app_client):
    _, state = start(app_client)
    r = app_client.get("/api/oauth/callback", params={"state": state, "userId": "6650abc123def456",
                                                      "secret": "good-secret"})
    assert r.status_code == 302 and r.headers["location"] == "/"
    assert "agent_session=" in r.headers["set-cookie"]
    me = app_client.get("/api/me").json()
    assert me["user"] == "g-6650abc123def456" and me["name"] == "alice@gmail.com"


def test_login_csrf_a_callback_without_our_state_is_refused(app_client):
    """An attacker's link carries THEIR userId/secret but can't set OUR state cookie."""
    r = app_client.get("/api/oauth/callback", params={"state": "attacker", "userId": "6650abc123def456",
                                                      "secret": "good-secret"})
    assert r.headers["location"] == "/?login=failed" and "agent_session=" not in r.headers.get("set-cookie", "")


def test_bad_callbacks_lock_that_ip_only(app_client):
    for _ in range(5):
        app_client.get("/api/oauth/callback", params={"state": "x"})
    assert server.guard.locked("oauth-testclient", "testclient") > 0
    assert server.guard.locked("oauth-1.2.3.4", "1.2.3.4") == 0          # other people unaffected


def test_unknown_provider(app_client):
    assert app_client.get("/api/oauth/start/facebook").status_code == 404


def test_all_users_share_one_daily_cap():
    limits = server.Limits(store=MemoryStore(), daily_tokens=1_000_000, daily_tokens_all=1_000)
    limits.add_tokens("alice", 600)
    limits.add_tokens("bob", 500)
    assert "budget for today" in limits.check("carol")     # carol used nothing, but everyone together did
