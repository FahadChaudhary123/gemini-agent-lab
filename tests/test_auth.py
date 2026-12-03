"""Tests for auth.py: the code that protects the app when it runs online.
Run:  .venv\\Scripts\\python -m pytest -q"""

import json
import time
from datetime import date

import pytest

import auth
from store import MemoryStore


@pytest.fixture
def users(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.delenv("APP_USERS", raising=False)
    u = auth.Users()
    u.add("alice", "correct horse battery")
    u.save()
    return auth.Users()  # reload from disk


def test_password_is_never_stored(users, tmp_path):
    stored = (tmp_path / "users.json").read_text()
    assert "correct horse" not in stored
    assert set(json.loads(stored)["alice"]) == {"salt", "hash"}


def test_verify(users):
    assert users.verify("alice", "correct horse battery")
    assert not users.verify("alice", "wrong password")
    assert not users.verify("nobody", "correct horse battery")


def test_same_password_gets_different_hashes(users):
    users.add("bob", "correct horse battery")
    assert users.users["bob"]["hash"] != users.users["alice"]["hash"]


@pytest.mark.parametrize("name, password", [
    ("Al", "long enough password"),         # too short, uppercase
    ("../etc", "long enough password"),     # path traversal: names become file names
    ("eve", "short"),                       # password too short
])
def test_bad_accounts_are_rejected(users, name, password):
    with pytest.raises(ValueError):
        users.add(name, password)


class Clock:
    """A fake clock: tests jump forward in time instead of waiting."""
    def __init__(self):
        self.now = time.time()

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(clock):
    return MemoryStore(clock=clock)


def test_lockout_after_five_failures(store):
    guard = auth.LoginGuard(store)
    for _ in range(auth.MAX_FAILURES):
        guard.failed("alice", "1.2.3.4")
    assert guard.locked("alice", "1.2.3.4") > 0
    assert guard.locked("alice", "9.9.9.9") > 0   # the USERNAME is locked from any IP
    assert guard.locked("bob", "5.6.7.8") == 0


def test_a_success_resets_the_failure_count(store):
    guard = auth.LoginGuard(store)
    for _ in range(auth.MAX_FAILURES - 1):
        guard.failed("alice", "1.2.3.4")
    guard.succeeded("alice", "1.2.3.4")
    guard.failed("alice", "1.2.3.4")
    assert guard.locked("alice", "1.2.3.4") == 0


def test_two_server_instances_share_one_lockout(store):
    """On Vercel each request may hit another instance: they must count TOGETHER."""
    instance_a, instance_b = auth.LoginGuard(store), auth.LoginGuard(store)
    for i in range(auth.MAX_FAILURES):
        (instance_a if i % 2 else instance_b).failed("alice", "1.2.3.4")
    assert instance_a.locked("alice", "5.5.5.5") > 0


def test_sessions_expire(store, clock):
    sessions = auth.Sessions(store)
    token = sessions.create("alice")
    assert sessions.user(token) == "alice"
    clock.now += auth.SESSION_HOURS * 3600 + 1
    assert sessions.user(token) is None
    assert sessions.user("a guessed token") is None and sessions.user(None) is None


def test_logout_and_tokens_are_stored_hashed(store):
    sessions = auth.Sessions(store)
    token = sessions.create("alice")
    assert not any(token in k or token in v for k, (v, _) in store._data.items())   # only a hash
    sessions.end(token)
    assert sessions.user(token) is None


def test_rate_limit_per_minute(store, clock):
    limits = auth.Limits(per_minute=2, daily_tokens=10_000, store=store, clock=clock)
    assert limits.check("alice") is None
    assert limits.check("alice") is None
    assert "per minute" in limits.check("alice")
    assert limits.check("bob") is None                  # other users unaffected
    clock.now += 61
    assert limits.check("alice") is None                # a new minute


def test_daily_token_limit_and_reset(store, clock):
    limits = auth.Limits(per_minute=100, daily_tokens=1_000, store=store)
    limits.add_tokens("alice", 1_200)
    assert "Daily limit" in limits.check("alice")
    clock.now += 3 * 86400
    assert store.get(f"tokens:alice:{date.today().isoformat()}") is None   # the old counter expired


def test_reading_usage_does_not_create_entries(store):
    limits = auth.Limits(store=store)
    limits.used_today("carol")
    limits.check("carol")
    assert not any(k.startswith("tokens:carol") for k in store._data)
