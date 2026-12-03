"""
server.py — your production agent as a web service with a chat page.

    .venv\\Scripts\\python server.py     → open http://127.0.0.1:8000

    browser ──POST /api/chat──►  FastAPI ──► ProductionAgent (one per browser session)
       ▲                            │
       └──── stream of events ◄─────┘   tool used · approval needed · answer · stats
       └──POST /api/approve──►  resolves the agent's waiting approval (✋ Allow / Deny)

New lessons:
  1. STREAMING (Server-Sent Events). An agent takes seconds to minutes. Instead
     of a silent spinner, the server sends each step as it happens:
     "data: {json}\\n\\n" lines over one long HTTP response.
  2. SESSIONS. Many users → one agent (with its own memory) PER session. A lock
     per session: one request at a time, or two turns would mix up its history.
  3. HUMAN-IN-THE-LOOP OVER THE NETWORK. The agent's approver awaits an
     asyncio.Future; a separate /api/approve request completes it. No answer
     within APPROVAL_TIMEOUT_SECONDS = denied (safe default).
  4. CANCELLATION. If the browser closes, the request's task is cancelled —
     no tokens spent on an answer nobody will read.
  5. XSS. Agent output contains text from web pages. The page treats it as
     TEXT (escapes it), never as raw HTML — see static/index.html.
  6. EXPOSURE. By default it listens on 127.0.0.1 (this computer only), no login.
     On any other address (a server: HOST=0.0.0.0) login is REQUIRED (auth.py):
     invite-only accounts, lockout, per-user limits, per-user notes, your
     documents NOT shared, HttpOnly+Secure cookies and security headers.
     It refuses to start online without accounts.
  7. STATELESS SERVER (for Vercel). Nothing a later request needs is kept in this
     process: logins, limits, each chat's history, its "busy" lock and pending
     approvals live in the store (store.py: memory locally, Redis online). Any
     instance can serve any request, and an instance can vanish between two clicks.
"""

import asyncio
import json
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from google.genai import types

from agent import MODEL
from async_tools import close_http
from auth import SESSION_HOURS, USERNAME, Limits, LoginGuard, Sessions, Users
from paths import DATA_DIR, ON_VERCEL
from production_agent import RISKY_TOOLS, ProductionAgent
from rag import get_store as get_document_store
from store import make_store
from tools import NOTES_FILE, StoreNotes, notes_for

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))          # hosting platforms set PORT
# Vercel sets no HOST, so without the ON_VERCEL check the app would think it runs on
# YOUR computer and switch login OFF, on the public internet.
LOCAL = HOST in {"127.0.0.1", "localhost", "::1"} and not ON_VERCEL
LOGIN_REQUIRED = os.getenv("REQUIRE_LOGIN", "0" if LOCAL else "1") == "1"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "0" if LOCAL else "1") == "1"   # HTTPS-only cookie
TRUST_PROXY = os.getenv("TRUST_PROXY", "0" if LOCAL else "1") == "1"       # real IP from X-Forwarded-For
# Your documents/ are YOURS: online they are not searchable unless you decide so.
SHARE_DOCUMENTS = os.getenv("SHARE_DOCUMENTS", "0" if LOGIN_REQUIRED else "1") == "1"
DOCUMENT_TOOLS = {"search_documents", "list_documents", "read_file"}
NOTES_DIR = Path(os.getenv("NOTES_DIR", DATA_DIR / "notes"))
COOKIE = "agent_session"
SESSION_IDLE_SECONDS = 3600     # a chat's saved history expires after this long unused
BUSY_SECONDS = 330              # the "busy" lock expires on its own if an instance dies mid-answer
APPROVAL_TIMEOUT_SECONDS = 120
APPROVAL_POLL_SECONDS = 0.5
MAX_STATE_CHARS = 400_000       # Redis values must stay well under Upstash's 1 MB request limit
MAX_MESSAGE_CHARS = 4000
STATIC = Path(__file__).parent / "static"


# ---------------------------------------------------------------------------
# State: everything a later request needs lives in the store, keyed by user + chat
# ---------------------------------------------------------------------------

store = make_store()
users, guard, logins, limits = Users(), LoginGuard(store), Sessions(store), Limits(store=store)


def notes_target(user: str):
    if store.shared:                       # online, several instances: notes in Redis
        return StoreNotes(store, f"notes:{user}")
    # USERNAME is ^[a-z0-9_-]{3,32}$, so it can't contain ../ — safe as a file name.
    return NOTES_DIR / f"{user}.md" if LOGIN_REQUIRED else NOTES_FILE


def chat_key(kind: str, user: str, session_id: str) -> str:
    return f"{kind}:{user}:{session_id}"   # the user is part of every key: only your OWN chats


def save_state(agent: ProductionAgent, key: str):
    """The agent's memory (history + summary) as JSON. Gemini's binary thought signatures
    survive model_dump_json/model_validate_json exactly (checked before relying on it)."""
    history = [c.model_dump_json(exclude_none=True) for c in agent.history]
    while history and sum(map(len, history)) > MAX_STATE_CHARS:
        history.pop(0)                     # too big: forget the oldest turns first
    store.set(key, json.dumps({"summary": agent.summary, "history": history}), ttl=SESSION_IDLE_SECONDS)


def load_state(agent: ProductionAgent, key: str):
    if raw := store.get(key):
        state = json.loads(raw)
        agent.summary = state.get("summary", "")
        agent.history = [types.Content.model_validate_json(c) for c in state.get("history", [])]
        # After trimming, the history must start with the user's own words, not with half
        # of a tool call: the model API rejects a function response without its call.
        while agent.history and not (agent.history[0].role == "user"
                                     and any(p.text for p in agent.history[0].parts or [])):
            agent.history.pop(0)


class Session:
    """Lives for ONE request. Its memory is loaded from and saved to the store."""

    def __init__(self, user: str, session_id: str):
        self.user, self.session_id = user, session_id
        self.agent = ProductionAgent(approver=self.approve)
        if not SHARE_DOCUMENTS:
            self.agent.remove_tools(DOCUMENT_TOOLS)
        self.agent.on_event = self.on_trace_event
        self.emit = None                     # set while a request is streaming

    def on_trace_event(self, e: dict):
        # Only what the USER asked about: tools used and approvals denied. Model failures and
        # fallbacks are our plumbing; they stay in the trace (data/traces), not on the page.
        if self.emit and e["kind"] in {"tool", "denied"}:
            self.emit({"type": "step", **{k: e.get(k) for k in ("kind", "name", "model", "seconds", "ok", "args")}})

    async def approve(self, name: str, args: dict) -> bool:
        """The click on Allow/Deny arrives as ANOTHER request, maybe on ANOTHER instance.
        So we don't wait on an in-memory Future: we wait for the decision to appear in
        the store, where /api/approve writes it."""
        if name not in RISKY_TOOLS:
            return True
        if not self.emit:
            return False  # nobody is watching → never allow side effects
        approval_id = uuid.uuid4().hex
        pending = chat_key("pending", self.user, self.session_id) + ":" + approval_id
        decision = chat_key("decision", self.user, self.session_id) + ":" + approval_id
        store.set(pending, "1", ttl=APPROVAL_TIMEOUT_SECONDS + 30)
        self.emit({"type": "approval", "id": approval_id, "tool": name, "args": args})
        try:
            deadline = time.monotonic() + APPROVAL_TIMEOUT_SECONDS
            while time.monotonic() < deadline:
                if (value := await asyncio.to_thread(store.get, decision)) is not None:
                    return value == "1"
                await asyncio.sleep(APPROVAL_POLL_SECONDS)
            return False                                     # no answer in time = denied
        finally:
            store.delete(pending, decision)


def current_user(request: Request) -> str:
    """FastAPI dependency: who is calling? 401 if login is required and they aren't."""
    if not LOGIN_REQUIRED:
        return "local"
    user = logins.user(request.cookies.get(COOKIE))
    if not user:
        raise HTTPException(401, "Please log in.")
    return user


def client_ip(request: Request) -> str:
    if TRUST_PROXY and (fwd := request.headers.get("x-forwarded-for")):
        return fwd.split(",")[0].strip()  # set by the hosting platform's proxy
    return request.client.host if request.client else "?"


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def unsafe_start_reason() -> str | None:
    if not LOCAL and not LOGIN_REQUIRED:
        return f"Refusing to listen on {HOST} without login: anyone could use your API key."
    if LOGIN_REQUIRED and not users:
        return "Login is required but there are no accounts. Create one: python auth.py add <name>"
    if ON_VERCEL and not store.shared:
        return ("On Vercel every request may run in another instance, so logins and limits need a "
                "shared store: connect Upstash Redis (it sets KV_REST_API_URL and KV_REST_API_TOKEN).")
    return None


# Checked ONCE at import and enforced on every request below: serverless platforms may
# never run the startup hook, so a refusal there alone would not protect anything.
STARTUP_PROBLEM = unsafe_start_reason()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if STARTUP_PROBLEM:
        if not ON_VERCEL:   # a normal server refuses to start (also under `uvicorn server:app`)…
            raise SystemExit(STARTUP_PROBLEM)
        # …but on Vercel a dead process is a bare "500". Stay up: the middleware answers every
        # /api/ request with a 503 that says what is missing. Nothing unsafe is served either way.
        print(f"⛔ {STARTUP_PROBLEM}")
    print(f"🔐 login {'required' if LOGIN_REQUIRED else 'off (this computer only)'} · "
          f"documents {'shared' if SHARE_DOCUMENTS else 'NOT shared'} · {len(users.users)} account(s) · "
          f"state in {'Redis (shared)' if store.shared else 'memory (this process)'}")
    if SHARE_DOCUMENTS:
        print("📚 " + await (await get_document_store()).update())   # startup
    yield
    await close_http()                                      # shutdown


app = FastAPI(title="Learning Agent", lifespan=lifespan,
              docs_url=None if LOGIN_REQUIRED else "/docs", redoc_url=None, openapi_url=None if LOGIN_REQUIRED else "/openapi.json")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Browser-side defences. CSP: the page may only load and talk to THIS server,
    so an injected <script src=evil> or a fetch to another site is blocked."""
    if STARTUP_PROBLEM and request.url.path.startswith("/api/"):
        response = Response(json.dumps({"detail": "Server is not configured safely: " + STARTUP_PROBLEM}),
                            status_code=503, media_type="application/json")
    else:
        response = await call_next(request)
    h = response.headers
    h.setdefault("X-Content-Type-Options", "nosniff")
    h.setdefault("X-Frame-Options", "DENY")              # no embedding (clickjacking)
    h.setdefault("Referrer-Policy", "no-referrer")
    h.setdefault("Content-Security-Policy",
                 "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                 "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
    if COOKIE_SECURE:
        h.setdefault("Strict-Transport-Security", "max-age=31536000")  # HTTPS only from now on
    return response

SessionId = Field(pattern=r"^[A-Za-z0-9-]{8,64}$")


class ChatRequest(BaseModel):
    session_id: str = SessionId
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ApproveRequest(BaseModel):
    session_id: str = SessionId
    id: str
    allow: bool


class ResetRequest(BaseModel):
    session_id: str = SessionId


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)


@app.post("/api/login")
async def login(req: LoginRequest, request: Request, response: Response):
    ip, name = client_ip(request), req.username.strip().lower()
    if wait := guard.locked(name, ip):
        raise HTTPException(429, f"Too many failed logins. Try again in {math.ceil(wait / 60)} minute(s).")
    # scrypt takes ~50 ms of CPU: run it in a thread so other users aren't blocked.
    ok = USERNAME.match(name) is not None and await asyncio.to_thread(users.verify, name, req.password)
    if not ok:
        guard.failed(name, ip)
        raise HTTPException(401, "Wrong username or password.")  # same message for both: no hints
    guard.succeeded(name, ip)
    response.set_cookie(COOKIE, logins.create(name), httponly=True, samesite="strict",
                        secure=COOKIE_SECURE, max_age=int(SESSION_HOURS * 3600), path="/")
    return {"user": name}


@app.post("/api/logout")
async def logout(request: Request, response: Response):
    logins.end(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@app.get("/api/me")
async def me(request: Request):
    user = logins.user(request.cookies.get(COOKIE)) if LOGIN_REQUIRED else "local"
    return {"login_required": LOGIN_REQUIRED, "user": user,
            "tokens_today": limits.used_today(user) if user else 0, "daily_limit": limits.daily_tokens}


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
async def health():
    return {"ok": True, "model": MODEL, "state": "shared" if store.shared else "memory"}


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def chat(req: ChatRequest, user: str = Depends(current_user)):
    busy, state = chat_key("busy", user, req.session_id), chat_key("chat", user, req.session_id)
    if LOGIN_REQUIRED and (why := limits.check(user)):
        raise HTTPException(429, why)
    # One message at a time per chat, across ALL instances: only one can create this key.
    if not store.set_nx(busy, "1", ttl=BUSY_SECONDS):
        raise HTTPException(409, "still working on your previous message")
    session = Session(user, req.session_id)
    queue: asyncio.Queue = asyncio.Queue()

    async def work():
        session.emit = queue.put_nowait
        try:
            load_state(session.agent, state)
            with notes_for(notes_target(user)):  # save_note/read_notes → THIS user's notes
                answer = await session.agent.run(req.message)
            save_state(session.agent, state)
            queue.put_nowait({"type": "answer", "text": answer})
        except Exception as e:
            queue.put_nowait({"type": "error", "text": f"{type(e).__name__}: {e}"})
        finally:
            if t := session.agent.last_trace:
                limits.add_tokens(user, t.total_tokens)
                queue.put_nowait({"type": "stats", "text": t.one_line(), "trace": t.id})
            session.emit = None
            store.delete(busy)
            queue.put_nowait(None)  # end of stream

    task = asyncio.create_task(work())

    async def stream():
        try:
            yield sse({"type": "start"})
            while (item := await queue.get()) is not None:
                yield sse(item)
        finally:
            if not task.done():  # browser went away → stop spending tokens
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/approve")
async def approve(req: ApproveRequest, user: str = Depends(current_user)):
    # Only a decision for an approval that is really waiting, in THIS user's chat.
    suffix = ":" + req.id
    if not store.get(chat_key("pending", user, req.session_id) + suffix):
        raise HTTPException(404, "no such pending approval (expired?)")
    store.set(chat_key("decision", user, req.session_id) + suffix, "1" if req.allow else "0",
              ttl=APPROVAL_TIMEOUT_SECONDS + 30)
    return {"ok": True}


@app.post("/api/reset")
async def reset(req: ResetRequest, user: str = Depends(current_user)):
    if not store.get(chat_key("busy", user, req.session_id)):
        store.delete(chat_key("chat", user, req.session_id))
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    if STARTUP_PROBLEM:
        raise SystemExit(f"⛔ {STARTUP_PROBLEM}")
    print(f"🌐 Open http://{'127.0.0.1' if HOST == '0.0.0.0' else HOST}:{PORT} in your browser (Ctrl+C to stop)")
    uvicorn.run(app, host=HOST, port=PORT)
