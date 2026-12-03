"""store.py: BOTH backends must behave the same. Upstash is tested against a tiny fake Redis
behind httpx.MockTransport, so the real request format is checked without network or account."""

import json
import time

import httpx
import pytest

from store import PREFIX, MemoryStore, StoreError, UpstashStore, make_store


class Clock:
    def __init__(self):
        self.now = time.time()

    def __call__(self):
        return self.now


class FakeRedis:
    """Just enough Redis for store.py: GET SET(EX/NX) DEL INCRBY EXPIRE(NX) APPEND, + /pipeline."""

    def __init__(self, clock):
        self.data, self.expires, self.clock, self.seen_auth = {}, {}, clock, set()

    def _alive(self, k):
        if k in self.expires and self.expires[k] <= self.clock():
            self.data.pop(k, None)
            self.expires.pop(k, None)
        return k in self.data

    def run(self, cmd):
        op, *a = cmd
        op = op.upper()
        if op == "GET":
            return self.data[a[0]] if self._alive(a[0]) else None
        if op == "SET":
            k, v, opts = a[0], a[1], [x.upper() for x in a[2:]]
            if "NX" in opts and self._alive(k):
                return None
            self.data[k] = v
            self.expires.pop(k, None)
            if "EX" in opts:
                self.expires[k] = self.clock() + int(a[2 + opts.index("EX") + 1])
            return "OK"
        if op == "DEL":
            n = sum(self._alive(k) for k in a)
            for k in a:
                self.data.pop(k, None)
                self.expires.pop(k, None)
            return n
        if op == "INCRBY":
            value = int(self.data[a[0]]) + int(a[1]) if self._alive(a[0]) else int(a[1])
            self.data[a[0]] = str(value)
            return value
        if op == "EXPIRE":
            if not self._alive(a[0]) or (len(a) > 2 and a[2].upper() == "NX" and a[0] in self.expires):
                return 0
            self.expires[a[0]] = self.clock() + int(a[1])
            return 1
        if op == "APPEND":
            self.data[a[0]] = (self.data[a[0]] if self._alive(a[0]) else "") + a[1]
            return len(self.data[a[0]])
        return {"error": f"unknown command {op}"}

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.seen_auth.add(request.headers.get("authorization"))
        body = json.loads(request.content)
        if request.url.path.endswith("/pipeline"):
            return httpx.Response(200, json=[{"result": self.run(c)} for c in body])
        return httpx.Response(200, json={"result": self.run(body)})


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture(params=["memory", "upstash"])
def store(request, clock):
    if request.param == "memory":
        return MemoryStore(clock=clock)
    fake = FakeRedis(clock)
    s = UpstashStore("https://example.upstash.io", "secret-token", transport=httpx.MockTransport(fake.handle))
    s.fake = fake
    return s


def test_get_set_delete(store):
    assert store.get("a") is None
    store.set("a", "1")
    assert store.get("a") == "1"
    store.delete("a", "missing")
    assert store.get("a") is None


def test_ttl_expires(store, clock):
    store.set("login", "alice", ttl=60)
    clock.now += 59
    assert store.get("login") == "alice"
    clock.now += 2
    assert store.get("login") is None


def test_set_nx_is_a_lock_that_expires(store, clock):
    assert store.set_nx("busy", "1", ttl=300) is True
    assert store.set_nx("busy", "1", ttl=300) is False      # second instance can't take it
    clock.now += 301                                         # the holder crashed: it frees itself
    assert store.set_nx("busy", "1", ttl=300) is True


def test_incr_sets_expiry_only_once(store, clock):
    assert store.incr("fails", 1, ttl=100) == 1
    clock.now += 60
    assert store.incr("fails", 1, ttl=100) == 2             # NOT extended to 160
    clock.now += 41
    assert store.get("fails") is None                       # the window from the FIRST failure ended


def test_append(store):
    store.append("notes", "- one\n", ttl=1000)
    store.append("notes", "- two\n", ttl=1000)
    assert store.get("notes") == "- one\n- two\n"


def test_upstash_sends_the_token_and_a_prefix(clock):
    fake = FakeRedis(clock)
    s = UpstashStore("https://example.upstash.io/", "secret-token", transport=httpx.MockTransport(fake.handle))
    s.set("x", "1")
    assert fake.seen_auth == {"Bearer secret-token"} and PREFIX + "x" in fake.data


def test_upstash_errors_are_raised():
    def broken(request):
        return httpx.Response(401, json={"error": "WRONGPASS invalid token"})
    s = UpstashStore("https://example.upstash.io", "bad", transport=httpx.MockTransport(broken))
    with pytest.raises(StoreError, match="WRONGPASS"):
        s.get("x")


def test_make_store_picks_redis_only_when_configured(monkeypatch):
    for var in ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN", "KV_REST_API_URL", "KV_REST_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    assert isinstance(make_store(), MemoryStore)
    monkeypatch.setenv("KV_REST_API_URL", "https://example.upstash.io")     # Vercel's names
    monkeypatch.setenv("KV_REST_API_TOKEN", "t")
    assert isinstance(make_store(), UpstashStore) and make_store().shared
