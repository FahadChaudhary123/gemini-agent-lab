"""
auth.py — accounts, login sessions, brute-force lockout and per-user limits for
putting the chat app (server.py) on the internet.

    .venv\\Scripts\\python auth.py add alice      create an account (asks for a password)
    .venv\\Scripts\\python auth.py list
    .venv\\Scripts\\python auth.py remove alice
    .venv\\Scripts\\python auth.py export         one line for the APP_USERS secret of a server

Lessons:
  1. INVITE-ONLY. There is no sign-up page: every account costs YOU Gemini quota,
     so only you create accounts (with this CLI).
  2. NEVER STORE PASSWORDS. We store a random salt + scrypt(password, salt).
     scrypt is deliberately slow and memory-hungry, so a stolen users file can't be
     brute-forced quickly; the salt makes equal passwords hash differently.
  3. CONSTANT-TIME CHECKS. hmac.compare_digest, and unknown usernames still run a
     full scrypt — otherwise response time reveals which usernames exist.
  4. LOCKOUT. 5 wrong passwords for a username (or from one IP) within 15 min →
     locked for 15 min. Without it, a script can try thousands of passwords.
  5. LIMITS PER USER. Requests per minute AND tokens per day. One user (or one
     stolen password) can't spend your whole quota.
  6. SESSIONS. After login the browser gets a random token in an HttpOnly cookie
     (JavaScript can't read it, so an XSS bug can't steal it); the server keeps
     token → user, and forgets it on logout or after SESSION_HOURS.
"""

import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
from collections import defaultdict, deque
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent
USERS_FILE = Path(os.getenv("USERS_FILE", ROOT / "data" / "users.json"))
USERNAME = re.compile(r"^[a-z0-9_-]{3,32}$")  # also used as a FILE NAME (notes) → strict
MIN_PASSWORD_CHARS = 10
SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}   # ~50 ms and 16 MB per check

MAX_FAILURES = 5
FAILURE_WINDOW_SECONDS = 15 * 60
LOCKOUT_SECONDS = 15 * 60
SESSION_HOURS = float(os.getenv("SESSION_HOURS", "12"))
REQUESTS_PER_MINUTE = int(os.getenv("REQUESTS_PER_MINUTE", "10"))
DAILY_TOKENS_PER_USER = int(os.getenv("DAILY_TOKENS_PER_USER", "200000"))


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **SCRYPT)


# ── accounts ──────────────────────────────────────────────────────────────

class Users:
    def __init__(self):
        self.users: dict[str, dict] = {}
        if env := os.getenv("APP_USERS"):      # on a server: a secret variable
            self.users = json.loads(env)
        elif USERS_FILE.exists():              # on your computer: data/users.json
            self.users = json.loads(USERS_FILE.read_text(encoding="utf-8"))
        self._dummy_salt = secrets.token_bytes(16)

    def save(self):
        USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        USERS_FILE.write_text(json.dumps(self.users, indent=1), encoding="utf-8")

    def add(self, name: str, password: str):
        if not USERNAME.match(name):
            raise ValueError("username: 3-32 characters, lowercase letters, digits, - and _")
        if len(password) < MIN_PASSWORD_CHARS:
            raise ValueError(f"password: at least {MIN_PASSWORD_CHARS} characters")
        salt = secrets.token_bytes(16)
        self.users[name] = {"salt": salt.hex(), "hash": _hash(password, salt).hex()}

    def verify(self, name: str, password: str) -> bool:
        user = self.users.get(name)
        if user is None:
            _hash(password, self._dummy_salt)  # same work as a real check: no timing leak
            return False
        expected = bytes.fromhex(user["hash"])
        return hmac.compare_digest(_hash(password, bytes.fromhex(user["salt"])), expected)

    def __bool__(self):
        return bool(self.users)


# ── brute-force protection ────────────────────────────────────────────────

class LoginGuard:
    def __init__(self):
        self.failures: dict[str, deque] = defaultdict(deque)   # key → failure times
        self.locked_until: dict[str, float] = {}

    def _keys(self, name: str, ip: str) -> list[str]:
        return [f"user:{name}", f"ip:{ip}"]

    def locked(self, name: str, ip: str) -> float:
        """Seconds until a login may be tried again (0 = not locked)."""
        now = time.time()
        return max([self.locked_until.get(k, 0) - now for k in self._keys(name, ip)] + [0])

    def failed(self, name: str, ip: str):
        now = time.time()
        # Drop finished lockouts, so random usernames from an attacker don't pile up.
        self.locked_until = {k: t for k, t in self.locked_until.items() if t > now}
        for k in self._keys(name, ip):
            q = self.failures[k]
            q.append(now)
            while q and q[0] < now - FAILURE_WINDOW_SECONDS:
                q.popleft()
            if len(q) >= MAX_FAILURES:
                self.locked_until[k] = now + LOCKOUT_SECONDS
                q.clear()

    def succeeded(self, name: str, ip: str):
        for k in self._keys(name, ip):
            self.failures.pop(k, None)


# ── login sessions ────────────────────────────────────────────────────────

class Sessions:
    def __init__(self):
        self.tokens: dict[str, tuple[str, float]] = {}  # token → (user, expires)

    def create(self, user: str) -> str:
        now = time.time()
        # Forget expired logins here; otherwise a long-running server keeps every
        # token it ever issued in memory.
        self.tokens = {t: v for t, v in self.tokens.items() if v[1] > now}
        token = secrets.token_urlsafe(32)  # 256 random bits: unguessable
        self.tokens[token] = (user, now + SESSION_HOURS * 3600)
        return token

    def user(self, token: str | None) -> str | None:
        entry = self.tokens.get(token or "")
        if not entry:
            return None
        user, expires = entry
        if expires < time.time():
            del self.tokens[token]
            return None
        return user

    def end(self, token: str | None):
        self.tokens.pop(token or "", None)


# ── usage limits ──────────────────────────────────────────────────────────

class Limits:
    def __init__(self, per_minute: int = REQUESTS_PER_MINUTE, daily_tokens: int = DAILY_TOKENS_PER_USER):
        self.per_minute, self.daily_tokens = per_minute, daily_tokens
        self.recent: dict[str, deque] = defaultdict(deque)
        self.tokens: dict[tuple[str, date], int] = defaultdict(int)

    def check(self, user: str) -> str | None:
        """None = allowed (and counted); otherwise the reason it is not."""
        now = time.time()
        q = self.recent[user]
        while q and q[0] < now - 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return f"Too many messages: the limit is {self.per_minute} per minute. Try again in a moment."
        used = self.used_today(user)
        if used >= self.daily_tokens:
            return f"Daily limit reached ({used:,} of {self.daily_tokens:,} tokens). It resets tomorrow."
        q.append(now)
        return None

    def add_tokens(self, user: str, n: int):
        today = date.today()
        for key in [k for k in self.tokens if k[1] != today]:
            del self.tokens[key]  # yesterday's counters are no longer needed
        self.tokens[(user, today)] += n

    def used_today(self, user: str) -> int:
        # .get, not [..]: READING a defaultdict with [..] silently ADDS an entry.
        return self.tokens.get((user, date.today()), 0)


# ── CLI ───────────────────────────────────────────────────────────────────

def main(argv: list[str]):
    users = Users()
    cmd, *rest = argv or ["help"]
    if cmd == "add" and rest:
        p1 = getpass.getpass(f"Password for {rest[0]}: ")
        if p1 != getpass.getpass("Again: "):
            raise SystemExit("Passwords don't match.")
        users.add(rest[0], p1)
        users.save()
        print(f"✅ {rest[0]} added to {USERS_FILE}")
    elif cmd == "remove" and rest:
        users.users.pop(rest[0], None)
        users.save()
        print(f"🗑️  {rest[0]} removed")
    elif cmd == "list":
        print("\n".join(users.users) or "(no users)")
    elif cmd == "export":
        # Only salts + hashes, never passwords. Still: treat it as a secret.
        print(json.dumps(users.users, separators=(",", ":")))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
