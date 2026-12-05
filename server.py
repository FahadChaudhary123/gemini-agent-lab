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
import hmac
import io
import json
import math
import os
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

import httpx
from google.genai import types

import attachments
from agent import MODEL
from async_agent import make_client
from async_tools import close_http
from auth import SESSION_HOURS, USERNAME, Limits, LoginGuard, Sessions, Users
from oauth import AppwriteOAuth, OAuthError, username_for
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
CHAT_KEEP_SECONDS = int(os.getenv("CHAT_KEEP_DAYS", "30")) * 86400   # a chat is forgotten after this long unused
MAX_TRANSCRIPT_MESSAGES = 200   # what the page shows when you come back (newest kept)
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
oauth = AppwriteOAuth()                      # "Continue with Google" when APPWRITE_* are set
OAUTH_PROVIDERS = ["google"] if oauth.configured else []
OAUTH_STATE_COOKIE = "oauth_state"
PROFILE_SECONDS = 90 * 86400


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
    store.set(key, json.dumps({"summary": agent.summary, "history": history}), ttl=CHAT_KEEP_SECONDS)


# The TRANSCRIPT is what the user saw, kept apart from the agent's memory: the memory
# gets compacted into a summary to save tokens, so it can't show old messages again.
def load_transcript(user: str, session_id: str) -> list[dict]:
    raw = store.get(chat_key("log", user, session_id))
    return json.loads(raw) if raw else []


def add_to_transcript(user: str, session_id: str, *messages: dict):
    # Safe read-modify-write: the chat's "busy" lock means one message at a time per chat.
    log = (load_transcript(user, session_id) + list(messages))[-MAX_TRANSCRIPT_MESSAGES:]
    store.set(chat_key("log", user, session_id), json.dumps(log, ensure_ascii=False), ttl=CHAT_KEEP_SECONDS)


MAX_CHATS = 50                  # how many conversations the sidebar keeps per user


def list_chats(user: str) -> list[dict]:
    """This user's conversations, newest first: [{id, title, updated}]."""
    chats = json.loads(store.get(f"chats:{user}") or "[]")
    oldest = time.time() - CHAT_KEEP_SECONDS
    return [c for c in chats if c["updated"] > oldest]     # their messages are gone by now


def touch_chat(user: str, session_id: str, first_message: str):
    """Move this chat to the top of the list (and give a new one its title)."""
    chats = list_chats(user)
    old = next((c for c in chats if c["id"] == session_id), None)
    title = old["title"] if old else " ".join(first_message.split())[:60]
    chats = [{"id": session_id, "title": title, "updated": time.time()}] + \
            [c for c in chats if c["id"] != session_id]
    store.set(f"chats:{user}", json.dumps(chats[:MAX_CHATS], ensure_ascii=False), ttl=CHAT_KEEP_SECONDS)


def forget_chat(user: str, session_id: str):
    chats = [c for c in list_chats(user) if c["id"] != session_id]
    store.set(f"chats:{user}", json.dumps(chats, ensure_ascii=False), ttl=CHAT_KEEP_SECONDS)


def load_state(agent: ProductionAgent, key: str):
    if raw := store.get(key):
        state = json.loads(raw)
        agent.summary = state.get("summary", "")
        agent.history = [types.Content.model_validate_json(c) for c in state.get("history", [])]
        # Gemini deletes uploaded files after 48 h; a reference to one would fail the whole call.
        attachments.drop_expired(agent.history, lambda uri: store.get(f"fileuri:{uri}") is not None)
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
    if LOGIN_REQUIRED and not users and not OAUTH_PROVIDERS:
        return ("Login is required but nobody can log in: create an account (python auth.py add <name>) "
                "or set up Google sign-in (APPWRITE_ENDPOINT, APPWRITE_PROJECT_ID, APPWRITE_API_KEY).")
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
    files: list[str] = Field(default_factory=list, max_length=attachments.MAX_FILES_PER_MESSAGE)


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
    profile = json.loads(store.get(f"profile:{user}") or "{}") if user else {}
    return {"login_required": LOGIN_REQUIRED, "user": user, "name": profile.get("email") or user,
            "providers": OAUTH_PROVIDERS, "password_login": bool(users), "documents": SHARE_DOCUMENTS,
            "tokens_today": limits.used_today(user) if user else 0, "daily_limit": limits.daily_tokens}


def public_url(request: Request) -> str:
    """This app's address as the browser sees it (behind Vercel's proxy: https + the real host)."""
    if url := os.getenv("PUBLIC_URL"):
        return url.rstrip("/")
    proto = request.headers.get("x-forwarded-proto") if TRUST_PROXY else None
    host = request.headers.get("x-forwarded-host") if TRUST_PROXY else None
    base = str(request.base_url).rstrip("/")
    if proto or host:
        scheme, rest = base.split("://", 1)
        base = f"{proto or scheme}://{host or rest}"
    return base


@app.get("/api/oauth/start/{provider}")
async def oauth_start(provider: str, request: Request):
    if provider not in OAUTH_PROVIDERS:
        raise HTTPException(404, "this sign-in method is not set up")
    state = secrets.token_urlsafe(24)
    base = public_url(request)
    target = oauth.login_url(provider, success=f"{base}/api/oauth/callback?state={state}",
                             failure=f"{base}/?login=failed")
    response = RedirectResponse(target, status_code=302)
    # SameSite=Lax, not Strict: the browser comes BACK from another site (Appwrite/Google),
    # and a Strict cookie would not be sent on that return trip.
    response.set_cookie(OAUTH_STATE_COOKIE, state, max_age=600, httponly=True, samesite="lax",
                        secure=COOKIE_SECURE, path="/api/oauth")
    return response


@app.get("/api/oauth/callback")
async def oauth_callback(request: Request, state: str = "", userId: str = "", secret: str = ""):
    ip = client_ip(request)
    # Lock per IP only: a shared name like "oauth" would let ANYONE lock Google sign-in for everyone.
    name = f"oauth-{ip}"
    expected = request.cookies.get(OAUTH_STATE_COOKIE, "")
    failed = RedirectResponse("/?login=failed", status_code=302)
    failed.delete_cookie(OAUTH_STATE_COOKIE, path="/api/oauth")
    if guard.locked(name, ip):
        return failed
    if not (state and expected and hmac.compare_digest(state, expected)):   # login-CSRF check
        guard.failed(name, ip)
        return failed
    try:
        account = await oauth.finish(userId, secret)
    except (OAuthError, httpx.HTTPError):
        guard.failed(name, ip)
        return failed
    user = username_for(account["id"])
    store.set(f"profile:{user}", json.dumps({"email": account["email"], "name": account["name"]}),
              ttl=PROFILE_SECONDS)
    done = RedirectResponse("/", status_code=302)
    done.delete_cookie(OAUTH_STATE_COOKIE, path="/api/oauth")
    done.set_cookie(COOKIE, logins.create(user), httponly=True, samesite="strict",
                    secure=COOKIE_SECURE, max_age=int(SESSION_HOURS * 3600), path="/")
    return done


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
async def health():
    return {"ok": True, "model": MODEL, "state": "shared" if store.shared else "memory"}


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def upload_to_gemini(data: bytes, mime: str, name: str) -> str:
    """Store the file with Gemini (kept 48 h) and return its URI. Tests replace this."""
    client = make_client()
    f = await client.aio.files.upload(file=io.BytesIO(data),
                                      config=types.UploadFileConfig(mime_type=mime, display_name=name))
    for _ in range(30):                     # PDFs are processed for a moment before they can be used
        state = str(getattr(f.state, "value", f.state) or "")
        if state != "PROCESSING":
            break
        await asyncio.sleep(1)
        f = await client.aio.files.get(name=f.name)
    if state in {"PROCESSING", "FAILED"}:
        raise HTTPException(422, "Gemini could not read this file.")
    return f.uri


def my_file(user: str, file_id: str) -> dict | None:
    raw = store.get(f"file:{user}:{file_id}") if re.match(attachments.FILE_ID, file_id) else None
    return json.loads(raw) if raw else None


@app.post("/api/upload")
async def upload(request: Request, name: str = Query(min_length=1, max_length=300),
                 user: str = Depends(current_user)):
    """The body IS the file (no multipart form: one less library on Vercel)."""
    if LOGIN_REQUIRED and (why := limits.check(user)):
        raise HTTPException(429, why)
    mime = request.headers.get("content-type", "").split(";")[0].strip().lower()
    data = bytearray()
    async for chunk in request.stream():   # stop reading as soon as it's too big
        data += chunk
        if len(data) > attachments.MAX_BYTES:
            raise HTTPException(413, f"The file is too big (max {attachments.MAX_BYTES // 1_000_000} MB).")
    if why := attachments.problem_with(bytes(data), mime):
        raise HTTPException(415, why)
    day = time.strftime("%Y%m%d", time.gmtime())
    if store.incr(f"uploads:{user}:{day}", ttl=86400) > attachments.MAX_UPLOADS_PER_DAY:
        raise HTTPException(429, f"You can add {attachments.MAX_UPLOADS_PER_DAY} files per day.")
    name = attachments.clean_name(name)
    uri = await upload_to_gemini(bytes(data), mime, name)
    file_id = uuid.uuid4().hex             # the browser only ever sees this, never the URI
    store.set(f"file:{user}:{file_id}", json.dumps({"uri": uri, "mime": mime, "name": name}),
              ttl=attachments.FILE_SECONDS)
    store.set(f"fileuri:{uri}", "1", ttl=attachments.FILE_SECONDS)
    return {"id": file_id, "name": name, "mime": mime}


@app.post("/api/chat")
async def chat(req: ChatRequest, user: str = Depends(current_user)):
    busy, state = chat_key("busy", user, req.session_id), chat_key("chat", user, req.session_id)
    if LOGIN_REQUIRED and (why := limits.check(user)):
        raise HTTPException(429, why)
    files = [my_file(user, fid) for fid in dict.fromkeys(req.files)]   # only YOUR uploads
    if None in files:
        raise HTTPException(400, "An attached file has expired or doesn't exist. Please add it again.")
    # One message at a time per chat, across ALL instances: only one can create this key.
    if not store.set_nx(busy, "1", ttl=BUSY_SECONDS):
        raise HTTPException(409, "still working on your previous message")
    session = Session(user, req.session_id)
    queue: asyncio.Queue = asyncio.Queue()

    async def work():
        session.emit = queue.put_nowait
        reply = None
        try:
            load_state(session.agent, state)
            with notes_for(notes_target(user)):  # save_note/read_notes → THIS user's notes
                answer = await session.agent.run(req.message, files=attachments.parts_for(files))
            save_state(session.agent, state)
            reply = {"role": "bot", "text": answer}
            queue.put_nowait({"type": "answer", "text": answer})
        except asyncio.CancelledError:
            raise                                # tab closed: nothing was shown, nothing to save
        except Exception as e:
            reply = {"role": "error", "text": f"{type(e).__name__}: {e}"}
            queue.put_nowait({"type": "error", "text": reply["text"]})
        finally:
            if t := session.agent.last_trace:
                limits.add_tokens(user, t.total_tokens)
                queue.put_nowait({"type": "stats", "text": t.one_line(), "trace": t.id})
                if reply:
                    reply["stats"] = t.one_line()
            if reply:
                said = {"role": "user", "text": req.message}
                if files:
                    said["files"] = [f["name"] for f in files]
                add_to_transcript(user, req.session_id, said, reply)
                touch_chat(user, req.session_id, req.message)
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


@app.get("/api/history")
async def history(session_id: str = Query(pattern=r"^[A-Za-z0-9-]{8,64}$"), user: str = Depends(current_user)):
    """The messages of THIS user's chat, to show again after a reload or a new login."""
    messages = load_transcript(user, session_id)
    if messages and not any(c["id"] == session_id for c in list_chats(user)):
        # a chat from before the sidebar existed: give it its place in the list
        first = next((m["text"] for m in messages if m["role"] == "user"), "Earlier chat")
        touch_chat(user, session_id, first)
    return {"messages": messages}


@app.get("/api/chats")
async def chats(user: str = Depends(current_user)):
    """The sidebar: this user's earlier conversations, newest first."""
    return {"chats": list_chats(user)}


@app.post("/api/reset")
async def reset(req: ResetRequest, user: str = Depends(current_user)):
    """Delete one conversation (its memory, its messages and its place in the list)."""
    if store.get(chat_key("busy", user, req.session_id)):
        raise HTTPException(409, "This chat is still answering; try again in a moment.")
    store.delete(chat_key("chat", user, req.session_id), chat_key("log", user, req.session_id))
    forget_chat(user, req.session_id)
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    if STARTUP_PROBLEM:
        raise SystemExit(f"⛔ {STARTUP_PROBLEM}")
    print(f"🌐 Open http://{'127.0.0.1' if HOST == '0.0.0.0' else HOST}:{PORT} in your browser (Ctrl+C to stop)")
    uvicorn.run(app, host=HOST, port=PORT)
