"""
store.py — shared state for the chat server: memory on your computer, Redis online.

    make_store() → UpstashStore  if UPSTASH_REDIS_REST_URL/_TOKEN (or Vercel's KV_REST_API_URL/_TOKEN) are set
                 → MemoryStore   otherwise (one process: your computer, or one container)

Why: on Vercel every request may run in a DIFFERENT short-lived instance. A login kept in
one instance's memory is unknown to the next one, so you'd be logged out on every click,
and a lockout counter per instance barely counts. State that must survive a request lives
in one shared place every instance can reach: here, Redis.

Lessons:
  1. EXPIRY IS THE CLEANUP. Every key gets a TTL (seconds to live) where it makes sense:
     a login lives SESSION_HOURS, a failure counter 15 minutes, a token counter 2 days.
     The hand-written "forget old entries" code from auth.py becomes one TTL.
  2. ATOMIC COUNTERS. Two instances counting "requests this minute" at the same time must
     not both read 9 and both write 10. INCR is done by Redis itself, in one step.
  3. A LOCK THAT CAN'T GET STUCK. "One message at a time per chat" is SET key NX EX 300:
     only one instance can create the key, and if that instance dies, the key expires.
  4. THE CONTRACT IS SMALL. Six operations. Both backends pass the same tests, so the
     server code never knows (or cares) which one it has.
"""

import os
import threading
import time

import httpx

PREFIX = "agent:"   # namespace, in case the Redis database is shared with something else


class StoreError(RuntimeError):
    pass


class Store:
    shared = False   # True = every instance sees the same data

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str, ttl: int | None = None): ...
    def set_nx(self, key: str, value: str, ttl: int) -> bool: ...   # only if it doesn't exist yet
    def delete(self, *keys: str): ...
    def incr(self, key: str, by: int = 1, ttl: int | None = None) -> int: ...   # TTL set when created
    def append(self, key: str, text: str, ttl: int | None = None): ...


class MemoryStore(Store):
    """One process only. Thread-safe: the agent's tools run in worker threads."""

    def __init__(self, clock=time.time):
        self._data: dict[str, tuple[str, float | None]] = {}
        self._lock = threading.Lock()
        self._clock = clock            # tests pass a fake clock to check expiry without waiting

    def _alive(self, key: str) -> tuple[str, float | None] | None:
        entry = self._data.get(key)
        if entry and entry[1] is not None and entry[1] <= self._clock():
            del self._data[key]
            return None
        return entry

    def _sweep(self):
        now = self._clock()
        if len(self._data) > 10_000:   # forget expired keys before memory grows
            self._data = {k: v for k, v in self._data.items() if v[1] is None or v[1] > now}

    def _expiry(self, ttl):
        return self._clock() + ttl if ttl else None

    def get(self, key):
        with self._lock:
            entry = self._alive(key)
            return entry[0] if entry else None

    def set(self, key, value, ttl=None):
        with self._lock:
            self._sweep()
            self._data[key] = (str(value), self._expiry(ttl))

    def set_nx(self, key, value, ttl):
        with self._lock:
            if self._alive(key):
                return False
            self._data[key] = (str(value), self._expiry(ttl))
            return True

    def delete(self, *keys):
        with self._lock:
            for k in keys:
                self._data.pop(k, None)

    def incr(self, key, by=1, ttl=None):
        with self._lock:
            entry = self._alive(key)
            value = int(entry[0]) + by if entry else by
            self._data[key] = (str(value), entry[1] if entry else self._expiry(ttl))
            return value

    def append(self, key, text, ttl=None):
        with self._lock:
            entry = self._alive(key)
            self._data[key] = ((entry[0] if entry else "") + text, entry[1] if entry else self._expiry(ttl))


class UpstashStore(Store):
    """Redis over HTTPS (Upstash REST API): works from serverless functions, which can't
    keep a normal Redis connection open between requests."""
    shared = True

    def __init__(self, url: str, token: str, transport: httpx.BaseTransport | None = None):
        self._http = httpx.Client(base_url=url.rstrip("/"), timeout=5, transport=transport,
                                  headers={"Authorization": f"Bearer {token}"})

    def _call(self, *command):
        r = self._http.post("/", json=[str(c) for c in command])
        body = r.json() if r.content else {}
        if r.status_code != 200 or "error" in body:
            raise StoreError(f"Redis {command[0]} failed: {body.get('error', r.status_code)}")
        return body.get("result")

    def _pipeline(self, *commands):
        r = self._http.post("/pipeline", json=[[str(c) for c in cmd] for cmd in commands])
        results = r.json() if r.content else []
        if r.status_code != 200 or any("error" in x for x in results):
            raise StoreError(f"Redis pipeline failed: {results or r.status_code}")
        return [x.get("result") for x in results]

    def get(self, key):
        return self._call("GET", PREFIX + key)

    def set(self, key, value, ttl=None):
        self._call("SET", PREFIX + key, value, *(["EX", int(ttl)] if ttl else []))

    def set_nx(self, key, value, ttl):
        return self._call("SET", PREFIX + key, value, "NX", "EX", int(ttl)) == "OK"

    def delete(self, *keys):
        if keys:
            self._call("DEL", *(PREFIX + k for k in keys))

    def incr(self, key, by=1, ttl=None):
        if not ttl:
            return int(self._call("INCRBY", PREFIX + key, by))
        value, _ = self._pipeline(["INCRBY", PREFIX + key, by], ["EXPIRE", PREFIX + key, int(ttl), "NX"])
        return int(value)

    def append(self, key, text, ttl=None):
        if ttl:
            self._pipeline(["APPEND", PREFIX + key, text], ["EXPIRE", PREFIX + key, int(ttl), "NX"])
        else:
            self._call("APPEND", PREFIX + key, text)


def make_store() -> Store:
    url = os.getenv("UPSTASH_REDIS_REST_URL") or os.getenv("KV_REST_API_URL")
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN") or os.getenv("KV_REST_API_TOKEN")
    return UpstashStore(url, token) if url and token else MemoryStore()
