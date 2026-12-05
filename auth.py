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
     hash(token) → user, and forgets it on logout or after SESSION_HOURS.
  7. SHARED STATE. Logins, lockouts and counters live in a Store (store.py), so on
     Vercel, where every request may hit a different instance, they still hold.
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
from datetime import date
from pathlib import Path

from paths import DATA_DIR
from store import Store, make_store

ROOT = Path(__file__).parent
USERS_FILE = Path(os.getenv("USERS_FILE", DATA_DIR / "users.json"))
USERNAME = re.compile(r"^[a-z0-9_-]{3,32}$")  # also used as a FILE NAME (notes) → strict
MIN_PASSWORD_CHARS = 10
SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}   # ~50 ms and 16 MB per check

MAX_FAILURES = 5
FAILURE_WINDOW_SECONDS = 15 * 60
LOCKOUT_SECONDS = 15 * 60
SESSION_HOURS = float(os.getenv("SESSION_HOURS", "12"))
REQUESTS_PER_MINUTE = int(os.getenv("REQUESTS_PER_MINUTE", "10"))
DAILY_TOKENS_PER_USER = int(os.getenv("DAILY_TOKENS_PER_USER", "200000"))
# With open sign-up (Google login) many users share ONE Gemini key: a cap for ALL of them.
DAILY_TOKENS_ALL_USERS = int(os.getenv("DAILY_TOKENS_ALL_USERS", "1000000"))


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

# All three below keep their state in a Store (store.py): memory on your computer, Redis
# online, so every server instance sees the same logins, lockouts and counters. Every key
# has an expiry, which is also the cleanup: nothing piles up.

class LoginGuard:
    def __init__(self, store: Store | None = None):
        self.store = store or make_store()

    def _keys(self, name: str, ip: str) -> list[str]:
        return [f"user:{name}", f"ip:{ip}"]

    def locked(self, name: str, ip: str) -> float:
        """Seconds until a login may be tried again (0 = not locked)."""
        now = time.time()
        until = [float(self.store.get(f"lock:{k}") or 0) for k in self._keys(name, ip)]
        return max([t - now for t in until] + [0])

    def failed(self, name: str, ip: str):
        for k in self._keys(name, ip):
            # The counter lives FAILURE_WINDOW_SECONDS from the first failure, then expires.
            if self.store.incr(f"fails:{k}", 1, ttl=FAILURE_WINDOW_SECONDS) >= MAX_FAILURES:
                self.store.set(f"lock:{k}", str(time.time() + LOCKOUT_SECONDS), ttl=LOCKOUT_SECONDS)
                self.store.delete(f"fails:{k}")

    def succeeded(self, name: str, ip: str):
        self.store.delete(*(f"fails:{k}" for k in self._keys(name, ip)))


# ── login sessions ────────────────────────────────────────────────────────

def _token_key(token: str) -> str:
    # Store a HASH of the token, not the token: a leaked copy of the store has no live logins.
    return "login:" + hashlib.sha256(token.encode()).hexdigest()


class Sessions:
    def __init__(self, store: Store | None = None):
        self.store = store or make_store()

    def create(self, user: str) -> str:
        token = secrets.token_urlsafe(32)  # 256 random bits: unguessable
        self.store.set(_token_key(token), user, ttl=int(SESSION_HOURS * 3600))  # expiry = logout
        return token

    def user(self, token: str | None) -> str | None:
        return self.store.get(_token_key(token)) if token else None

    def end(self, token: str | None):
        if token:
            self.store.delete(_token_key(token))


# ── usage limits ──────────────────────────────────────────────────────────

class Limits:
    def __init__(self, per_minute: int = REQUESTS_PER_MINUTE, daily_tokens: int = DAILY_TOKENS_PER_USER,
                 store: Store | None = None, clock=time.time, daily_tokens_all: int = DAILY_TOKENS_ALL_USERS):
        self.per_minute, self.daily_tokens, self.daily_tokens_all = per_minute, daily_tokens, daily_tokens_all
        self.store = store or make_store()
        self.clock = clock

    def check(self, user: str) -> str | None:
        """None = allowed (and counted); otherwise the reason it is not."""
        if self.used_today("*") >= self.daily_tokens_all:          # "*" = everyone together
            return "The app has used its token budget for today. Please come back tomorrow."
        used = self.used_today(user)
        if used >= self.daily_tokens:
            return f"Daily limit reached ({used:,} of {self.daily_tokens:,} tokens). It resets tomorrow."
        # One counter per user per clock minute; Redis counts atomically across instances.
        if self.store.incr(f"rpm:{user}:{int(self.clock() // 60)}", 1, ttl=120) > self.per_minute:
            return f"Too many messages: the limit is {self.per_minute} per minute. Try again in a moment."
        return None

    def add_tokens(self, user: str, n: int):
        for who in (user, "*"):
            self.store.incr(f"tokens:{who}:{date.today().isoformat()}", n, ttl=2 * 86400)

    def used_today(self, user: str) -> int:
        return int(self.store.get(f"tokens:{user}:{date.today().isoformat()}") or 0)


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
