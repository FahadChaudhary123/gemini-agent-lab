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

from agent import MODEL
from async_tools import close_http
from auth import SESSION_HOURS, USERNAME, Limits, LoginGuard, Sessions, Users
from production_agent import RISKY_TOOLS, ProductionAgent
from rag import get_store
from tools import NOTES_FILE, notes_for

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))          # hosting platforms set PORT
LOCAL = HOST in {"127.0.0.1", "localhost", "::1"}
LOGIN_REQUIRED = os.getenv("REQUIRE_LOGIN", "0" if LOCAL else "1") == "1"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "0" if LOCAL else "1") == "1"   # HTTPS-only cookie
TRUST_PROXY = os.getenv("TRUST_PROXY", "0" if LOCAL else "1") == "1"       # real IP from X-Forwarded-For
# Your documents/ are YOURS: online they are not searchable unless you decide so.
SHARE_DOCUMENTS = os.getenv("SHARE_DOCUMENTS", "0" if LOGIN_REQUIRED else "1") == "1"
DOCUMENT_TOOLS = {"search_documents", "list_documents", "read_file"}
NOTES_DIR = Path(os.getenv("NOTES_DIR", Path(__file__).parent / "data" / "notes"))
COOKIE = "agent_session"
MAX_SESSIONS = 50
SESSION_IDLE_SECONDS = 3600     # forget sessions idle longer than this
APPROVAL_TIMEOUT_SECONDS = 120
MAX_MESSAGE_CHARS = 4000
STATIC = Path(__file__).parent / "static"


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

users, guard, logins, limits = Users(), LoginGuard(), Sessions(), Limits()


def notes_file(user: str) -> Path:
    # USERNAME is ^[a-z0-9_-]{3,32}$, so it can't contain ../ — safe as a file name.
    return NOTES_DIR / f"{user}.md" if LOGIN_REQUIRED else NOTES_FILE


class Session:
    def __init__(self, user: str = "local"):
        self.user = user
        self.agent = ProductionAgent(approver=self.approve)
        if not SHARE_DOCUMENTS:
            self.agent.remove_tools(DOCUMENT_TOOLS)
        self.agent.on_event = self.on_trace_event
        self.lock = asyncio.Lock()
        self.emit = None                     # set while a request is streaming
        self.pending: dict[str, asyncio.Future] = {}
        self.last_used = time.monotonic()

    def on_trace_event(self, e: dict):
        if self.emit and e["kind"] in {"tool", "llm_error", "denied", "hedge"}:
            self.emit({"type": "step", **{k: e.get(k) for k in ("kind", "name", "model", "seconds", "ok", "args")}})

    async def approve(self, name: str, args: dict) -> bool:
        if name not in RISKY_TOOLS:
            return True
        if not self.emit:
            return False  # nobody is watching → never allow side effects
        approval_id = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.pending[approval_id] = future
        self.emit({"type": "approval", "id": approval_id, "tool": name, "args": args})
        try:
            return await asyncio.wait_for(future, APPROVAL_TIMEOUT_SECONDS)
        except TimeoutError:
            return False
        finally:
            self.pending.pop(approval_id, None)


sessions: dict[str, Session] = {}


def get_session(session_id: str, user: str, create: bool = True) -> Session:
    now = time.monotonic()
    for sid in [s for s, v in sessions.items() if now - v.last_used > SESSION_IDLE_SECONDS and not v.lock.locked()]:
        del sessions[sid]
    key = f"{user}:{session_id}"  # a user can only ever reach their OWN chats
    if key not in sessions:
        if not create:
            raise HTTPException(404, "unknown session")
        if len(sessions) >= MAX_SESSIONS:
            raise HTTPException(503, "too many active sessions, try again later")
        sessions[key] = Session(user)
    s = sessions[key]
    s.last_used = now
    return s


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
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    if why := unsafe_start_reason():  # also when started by another runner (uvicorn server:app)
        raise SystemExit(why)
    print(f"🔐 login {'required' if LOGIN_REQUIRED else 'off (this computer only)'} · "
          f"documents {'shared' if SHARE_DOCUMENTS else 'NOT shared'} · {len(users.users)} account(s)")
    if SHARE_DOCUMENTS:
        print("📚 " + await (await get_store()).update())   # startup
    yield
    await close_http()                                      # shutdown


app = FastAPI(title="Learning Agent", lifespan=lifespan,
              docs_url=None if LOGIN_REQUIRED else "/docs", redoc_url=None, openapi_url=None if LOGIN_REQUIRED else "/openapi.json")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Browser-side defences. CSP: the page may only load and talk to THIS server,
    so an injected <script src=evil> or a fetch to another site is blocked."""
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
    return {"ok": True, "model": MODEL, "sessions": len(sessions) if not LOGIN_REQUIRED else None}


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def chat(req: ChatRequest, user: str = Depends(current_user)):
    session = get_session(req.session_id, user)
    if session.lock.locked():
        raise HTTPException(409, "still working on your previous message")
    if LOGIN_REQUIRED and (why := limits.check(user)):
        raise HTTPException(429, why)
    queue: asyncio.Queue = asyncio.Queue()

    async def work():
        async with session.lock:
            session.emit = queue.put_nowait
            try:
                with notes_for(notes_file(user)):  # save_note/read_notes → THIS user's file
                    answer = await session.agent.run(req.message)
                queue.put_nowait({"type": "answer", "text": answer})
            except Exception as e:
                queue.put_nowait({"type": "error", "text": f"{type(e).__name__}: {e}"})
            finally:
                if t := session.agent.last_trace:
                    limits.add_tokens(user, t.total_tokens)
                    queue.put_nowait({"type": "stats", "text": t.one_line(), "trace": t.id})
                session.emit = None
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
    future = get_session(req.session_id, user, create=False).pending.get(req.id)
    if not future or future.done():
        raise HTTPException(404, "no such pending approval (expired?)")
    future.set_result(req.allow)
    return {"ok": True}


@app.post("/api/reset")
async def reset(req: ResetRequest, user: str = Depends(current_user)):
    session = sessions.get(f"{user}:{req.session_id}")
    if session and not session.lock.locked():
        session.agent.reset()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    if why := unsafe_start_reason():
        raise SystemExit(f"⛔ {why}")
    print(f"🌐 Open http://{'127.0.0.1' if HOST == '0.0.0.0' else HOST}:{PORT} in your browser (Ctrl+C to stop)")
    uvicorn.run(app, host=HOST, port=PORT)
