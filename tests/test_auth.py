"""Tests for auth.py: the code that protects the app when it runs online.
Run:  .venv\\Scripts\\python -m pytest -q"""

import json
import time
from datetime import date, timedelta

import pytest

import auth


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


def test_lockout_after_five_failures():
    guard = auth.LoginGuard()
    for _ in range(auth.MAX_FAILURES):
        guard.failed("alice", "1.2.3.4")
    assert guard.locked("alice", "1.2.3.4") > 0
    assert guard.locked("alice", "9.9.9.9") > 0   # the USERNAME is locked from any IP
    assert guard.locked("bob", "5.6.7.8") == 0


def test_sessions_expire_and_are_forgotten():
    sessions = auth.Sessions()
    old = sessions.create("alice")
    sessions.tokens[old] = ("alice", time.time() - 1)   # make it expired
    assert sessions.user(old) is None
    sessions.create("bob")
    assert old not in sessions.tokens                   # pruned, not kept forever
    assert sessions.user("a guessed token") is None


def test_rate_limit_per_minute():
    limits = auth.Limits(per_minute=2, daily_tokens=10_000)
    assert limits.check("alice") is None
    assert limits.check("alice") is None
    assert "per minute" in limits.check("alice")
    assert limits.check("bob") is None                  # other users unaffected


def test_daily_token_limit_and_reset():
    limits = auth.Limits(per_minute=100, daily_tokens=1_000)
    limits.add_tokens("alice", 1_200)
    assert "Daily limit" in limits.check("alice")
    yesterday = date.today() - timedelta(days=1)
    limits.tokens[("bob", yesterday)] = 999
    limits.add_tokens("bob", 1)
    assert ("bob", yesterday) not in limits.tokens      # old counters are dropped


def test_reading_usage_does_not_create_entries():
    limits = auth.Limits()
    limits.used_today("carol")
    limits.check("carol")
    assert ("carol", date.today()) not in limits.tokens
