"""
dev_server.py — the coding agent (dev_agent.py) in your browser.

    .venv\\Scripts\\python dev_server.py     → open http://127.0.0.1:8001

    browser ──POST /api/task──►  FastAPI ──► DevAgent (same agent as the terminal)
       ▲                             │
       └── STRUCTURED events ◄───────┘  tool_start · tool_done · tests · edit (diff) ·
                                        edit_result · changes · answer · stats
       └──POST /api/approve──► resolves the agent's waiting edit (Approve / Reject)

New lessons (on top of server.py's streaming, approvals and cancellation):
  1. STRUCTURED EVENTS, NOT TEXT. The page gets {"type": "tests", "passed": 6,
     "failed": 0} instead of a log line it would have to parse. The server knows
     what happened; it says so in data, and the UI decides how to show it.
  2. CODE IS TEXT, NEVER HTML. Diffs and file contents come from the repository
     (and from the model). The page puts them on screen with textContent only, so
     a file containing <script> shows up as text instead of running.
  3. ONE REPO, ONE AGENT. Edits from two agents in the same folder would fight,
     so there is one session and a lock: one task at a time (409 when busy).
  4. STILL LOCAL ONLY. This server can edit files and run tests on your machine.
     It listens on 127.0.0.1 and must never be exposed to the internet.
"""

import asyncio
import inspect
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent import MODEL
from async_tools import close_http
from dev_agent import DEMOS, DevAgent, fresh_playground, git_warning
from dev_tools import TEST_FILES, Workspace, _matches
from review_agent import NothingToReview, build_demo_repo, review_changes

HOST, PORT = "127.0.0.1", 8001
APPROVAL_TIMEOUT_SECONDS = 600   # reviewing a diff can take a while; then: rejected
MAX_MESSAGE_CHARS = 4000
STATIC = Path(__file__).parent / "static"


def test_counts(result: str) -> dict | None:
    """pytest: '4 failed, 2 passed in 0.16s'   node --test: '# pass 1' / '# fail 5'."""
    exit_match = re.search(r"exit code: (-?\d+)", result)
    passed = re.search(r"(\d+) passed|^# pass (\d+)", result, re.M)
    failed = re.search(r"(\d+) failed|^# fail (\d+)", result, re.M)
    if not exit_match or not (passed or failed):
        return None  # not a test run (e.g. git status)
    num = lambda m: int(next(g for g in m.groups() if g)) if m else 0
    return {"exit_code": int(exit_match.group(1)), "passed": num(passed), "failed": num(failed)}


def label_for(name: str, args: dict) -> str:
    """Short human label for a tool call: the argument a person cares about."""
    for key in ("command", "path", "pattern"):
        if args.get(key):
            return str(args[key])[:120]
    return ""


class DevSession:
    def __init__(self, root: Path, demo: str | None = None):
        self.ws = Workspace(root)
        self.dev = DevAgent(self.ws)
        self.dev.agent.approve = self.approve
        self.dev.on_event = self.on_trace_event
        self.demo = demo
        self.lock = asyncio.Lock()
        self.emit = None
        self.pending: dict[str, asyncio.Future] = {}
        self._ids = 0
        functions = self.dev.agent.functions
        for name, fn in list(functions.items()):
            functions[name] = self._announce(name, fn)

    def _announce(self, name: str, fn, who: str = "dev"):
        """Wrap a tool so the page sees it START and FINISH (with its result)."""
        async def wrapper(**args):
            self._ids += 1
            step_id = self._ids
            self._send({"type": "tool_start", "id": step_id, "name": name, "label": label_for(name, args),
                        "who": who})
            t0 = time.perf_counter()
            ok, result = False, ""
            try:
                result = await fn(**args) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, **args)
                ok = not str(result).startswith("Error")
                return result
            except Exception as e:
                result = f"{type(e).__name__}: {e}"
                raise  # execute_tool_async turns it into an error message for the model
            finally:
                self._send({"type": "tool_done", "id": step_id, "name": name, "ok": ok,
                            "seconds": round(time.perf_counter() - t0, 2), "preview": str(result)[:300]})
                if name == "run_command" and ok and (counts := test_counts(result)):
                    self._send({"type": "tests", "command": args.get("command", ""), **counts})
                if name in {"edit_file", "create_file"} and ok:
                    self._send({"type": "changes", "files": self.changed_files()})
        return wrapper

    def _send(self, event: dict):
        if self.emit:
            self.emit(event)

    def on_trace_event(self, e: dict):
        if e["kind"] in {"llm_error", "hedge"}:
            self._send({"type": "model", "kind": e["kind"], "model": e.get("model")})

    def changed_files(self) -> list[str]:
        return sorted({self.ws.rel(p) for p, _ in self.ws.changes})

    async def approve(self, name: str, args: dict) -> bool:
        if name not in {"edit_file", "create_file"}:
            return True  # reads are safe; commands are checked by the allowlist
        try:
            if name == "edit_file":
                p, before, after = self.ws.plan_edit(args.get("path", ""), args.get("old_text", ""),
                                                     args.get("new_text", ""))
            else:
                p, before, after = self.ws.plan_create(args.get("path", ""), args.get("content", ""))
        except Exception:
            return True  # the edit will fail anyway; the tool returns the reason to the model
        if not self.emit:
            return False  # nobody is watching → never change files
        approval_id = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.pending[approval_id] = future
        self._send({"type": "edit", "id": approval_id, "tool": name, "path": self.ws.rel(p),
                    "diff": self.ws.diff(p, before, after), "new_file": name == "create_file"})
        try:
            decision = await asyncio.wait_for(future, APPROVAL_TIMEOUT_SECONDS)  # True / False / reason
        except TimeoutError:
            decision = False
        finally:
            self.pending.pop(approval_id, None)
        self._send({"type": "edit_result", "id": approval_id, "allow": decision is True,
                    "reason": decision if isinstance(decision, str) else ""})
        return decision

    def info(self) -> dict:
        return {"open": True, "repo": str(self.ws.root), "name": self.ws.root.name, "demo": self.demo,
                "stack": self.ws.stack_summary(), "commands": self.ws.allowed_summary(),
                "git": git_warning(self.ws.root), "changed": self.changed_files(),
                "has_git": (self.ws.root / ".git").exists(), "busy": self.lock.locked()}


state: dict[str, DevSession | None] = {"session": None}


def current() -> DevSession:
    if state["session"] is None:
        raise HTTPException(400, "open a repository first")
    return state["session"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await close_http()


app = FastAPI(title="Dev Agent", lifespan=lifespan)


class OpenRequest(BaseModel):
    demo: str | None = Field(default=None, pattern=r"^(python|js|review)$")
    path: str | None = Field(default=None, max_length=500)


class TaskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ApproveRequest(BaseModel):
    id: str = Field(pattern=r"^[0-9a-f]{32}$")
    allow: bool
    reason: str = Field(default="", max_length=1000)  # only used when allow is false


@app.get("/")
async def index():
    return FileResponse(STATIC / "dev.html")


@app.get("/api/state")
async def get_state():
    s = state["session"]
    return {"model": MODEL, "demos": list(DEMOS), **(s.info() if s else {"open": False})}


@app.post("/api/open")
async def open_repo(req: OpenRequest):
    if (s := state["session"]) and s.lock.locked():
        raise HTTPException(409, "the agent is still working; wait for it to finish")
    if req.demo == "review":
        root, demo = build_demo_repo(), "review"  # a git repo with an uncommitted "PR"
    elif req.demo:
        root, demo = fresh_playground(req.demo), req.demo
    elif req.path:
        root, demo = Path(req.path.strip().strip('"')).expanduser(), None
        if not root.is_dir():
            raise HTTPException(400, f"folder not found: {root}")
    else:
        raise HTTPException(400, "give a demo name or a folder path")
    state["session"] = DevSession(root.resolve(), demo)
    return state["session"].info()


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/task")
async def run_task(req: TaskRequest):
    session = current()
    if session.lock.locked():
        raise HTTPException(409, "the agent is still working on the previous task")
    queue: asyncio.Queue = asyncio.Queue()

    async def work():
        async with session.lock:
            session.emit = queue.put_nowait
            try:
                answer = await session.dev.run(req.message)
                queue.put_nowait({"type": "answer", "text": answer})
            except Exception as e:
                queue.put_nowait({"type": "error", "text": f"{type(e).__name__}: {e}"})
            finally:
                if t := session.dev.last_trace:
                    queue.put_nowait({"type": "stats", "text": session.dev.stats(), "trace": t.id})
                queue.put_nowait({"type": "changes", "files": session.changed_files()})
                session.emit = None
                queue.put_nowait(None)

    return stream_work(work, queue)


def stream_work(work, queue: asyncio.Queue) -> StreamingResponse:
    """Run `work` as a task and stream its queue; cancel it if the tab closes."""
    task = asyncio.create_task(work())

    async def stream():
        try:
            yield sse({"type": "start"})
            while (item := await queue.get()) is not None:
                yield sse(item)
        finally:
            if not task.done():  # tab closed → stop the agent (and its token spend)
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/review")
async def run_review():
    """The reviewer (review_agent.py) on the current changes: 3 read-only specialists in
    parallel. Its findings come back as data, each with a fix the page can hand to the dev agent."""
    session = current()
    if session.lock.locked():
        raise HTTPException(409, "the agent is still working; review when it has finished")
    queue: asyncio.Queue = asyncio.Queue()

    async def work():
        async with session.lock:
            session.emit = queue.put_nowait
            try:
                review, dropped, diff, trace = await review_changes(
                    session.ws, "HEAD",
                    wrap=lambda who, name, fn: session._announce(name, fn, who),
                    on_event=session.on_trace_event)
                queue.put_nowait(review_event(review, dropped))
                queue.put_nowait({"type": "stats", "text": f"{trace.one_line()} · {len(diff):,} chars of diff"})
            except NothingToReview as e:
                queue.put_nowait(nothing_event(e))
            except Exception as e:
                queue.put_nowait({"type": "error", "text": f"{type(e).__name__}: {e}"})
            finally:
                session.emit = None
                queue.put_nowait(None)

    return stream_work(work, queue)


def review_event(review, dropped) -> dict:
    return {"type": "review", "verdict": review.verdict, "summary": review.summary,
            "findings": [f.model_dump() for f in review.findings],
            "dropped": [{**f.model_dump(), "why": why} for f, why in dropped]}


def nothing_event(e: Exception) -> dict:
    return {"type": "review", "verdict": "nothing", "summary": str(e), "findings": [], "dropped": []}


MAX_FIX_ROUNDS = 3
BLOCKING = {"critical", "major"}


def fix_prompt(findings) -> str:
    items = "\n".join(f"{i}. {f.file} around line {f.line} [{f.severity}] {f.title}\n"
                      f"   Problem: {f.explanation}\n   Suggested fix: {f.suggestion}"
                      for i, f in enumerate(findings, 1))
    return ("A code review found these problems in the current changes. Fix each one with the "
            "smallest correct change, then run the tests. If one cannot be fixed without editing "
            f"tests or without more information, say so instead of guessing.\n\n{items}")


@app.post("/api/fix-all")
async def fix_all():
    """review → dev agent fixes every blocking finding (you approve each edit) → review again.
    A loop between two agents needs STOP RULES in code, or it can run (and bill) forever:
    approved · only test-file findings left · no edits made · no fewer findings · round limit."""
    session = current()
    if session.lock.locked():
        raise HTTPException(409, "the agent is still working")
    queue: asyncio.Queue = asyncio.Queue()

    def phase(text: str):
        queue.put_nowait({"type": "phase", "text": text})

    async def work():
        async with session.lock:
            session.emit = queue.put_nowait
            try:
                previous = None
                for round_no in range(1, MAX_FIX_ROUNDS + 2):  # the last pass only reviews
                    phase(f"Round {round_no}: reviewing the changes")
                    try:
                        review, dropped, diff, trace = await review_changes(
                            session.ws, "HEAD", wrap=lambda who, name, fn: session._announce(name, fn, who),
                            on_event=session.on_trace_event)
                    except NothingToReview as e:
                        queue.put_nowait(nothing_event(e))
                        break
                    queue.put_nowait(review_event(review, dropped))
                    queue.put_nowait({"type": "stats", "text": f"review: {trace.one_line()}"})
                    blocking = [f for f in review.findings if f.severity in BLOCKING]
                    fixable = [f for f in blocking
                               if session.ws.allow_test_edits or not _matches(Path(f.file).name, TEST_FILES)]
                    if not blocking:
                        phase("No critical or major findings left. Done.")
                        break
                    if not fixable:
                        phase(f"{len(blocking)} finding(s) left, all in test files, which the agent may not "
                              "edit. They need you.")
                        break
                    if previous is not None and len(blocking) >= previous:
                        phase(f"No progress: {len(blocking)} blocking finding(s), {previous} before. "
                              "Stopping instead of looping.")
                        break
                    if round_no > MAX_FIX_ROUNDS:
                        phase(f"Round limit ({MAX_FIX_ROUNDS}) reached with {len(blocking)} blocking finding(s) left.")
                        break
                    previous = len(blocking)
                    edits_before = len(session.ws.changes)
                    phase(f"Round {round_no}: asking the agent to fix {len(fixable)} finding(s)")
                    answer = await session.dev.run(fix_prompt(fixable))
                    queue.put_nowait({"type": "answer", "text": answer})
                    queue.put_nowait({"type": "stats", "text": f"fix: {session.dev.stats()}"})
                    if len(session.ws.changes) == edits_before:
                        phase("The agent made no changes this round (rejected or not possible). Stopping.")
                        break
            except Exception as e:
                queue.put_nowait({"type": "error", "text": f"{type(e).__name__}: {e}"})
            finally:
                queue.put_nowait({"type": "changes", "files": session.changed_files()})
                session.emit = None
                queue.put_nowait(None)

    return stream_work(work, queue)


@app.post("/api/approve")
async def approve(req: ApproveRequest):
    future = current().pending.get(req.id)
    if not future or future.done():
        raise HTTPException(404, "this change is no longer waiting (expired or already answered)")
    reason = req.reason.strip()
    future.set_result(True if req.allow else (reason or False))
    return {"ok": True}


@app.get("/api/diff")
async def full_diff():
    return {"diff": current().ws.changed_files_diff()}


@app.post("/api/undo")
async def undo():
    session = current()
    if session.lock.locked():
        raise HTTPException(409, "wait until the agent has finished")
    return {"reverted": session.ws.undo_all()}


@app.post("/api/reset")
async def reset():
    session = current()
    if session.lock.locked():
        raise HTTPException(409, "wait until the agent has finished")
    session.dev.agent.reset()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    print(f"🛠️  Open http://{HOST}:{PORT} in your browser (Ctrl+C to stop)")
    uvicorn.run(app, host=HOST, port=PORT)
