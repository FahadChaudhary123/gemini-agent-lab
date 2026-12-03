"""
dev_tools.py — the coding agent's hands, locked to ONE repository folder.

    list_files   grep_code   read_file        ← look (safe)
    edit_file    create_file                  ← change (shows a diff, asks you)
    run_command                               ← run tests / git (allowlist only)

Lessons:
  1. NEVER GIVE A MODEL A REAL SHELL. `run_command` is not a shell: no pipes,
     no `&&`, no `rm`. The command is split into arguments and checked against
     an allowlist BEFORE anything runs (create_subprocess_exec, not shell=True).
  2. EXACT-STRING EDITS. edit_file replaces text that must appear EXACTLY ONCE.
     If the model misremembers the file, the edit fails loudly instead of
     silently corrupting code — and the error tells it to re-read the file.
     (Line-number edits break as soon as an earlier edit shifts the lines.)
  3. TESTS ARE THE SPEC. By default the agent may NOT edit test files. Otherwise
     the easiest way to "make the tests pass" is to change the tests — a real
     failure mode called reward hacking.
  4. RUNNING TESTS = RUNNING THE REPO'S CODE. pytest executes conftest.py and
     every test. The allowlist stops the MODEL from running arbitrary commands,
     but the repo's own code can do anything. Only use it on code you trust;
     the professional fix is a container/VM. We also strip secrets (API keys)
     from the environment the commands get, so a test can't print them.
"""

import asyncio
import difflib
import fnmatch
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from lessons import LESSONS_DIR

MAX_LIST = 300               # files listed per call
MAX_MATCHES = 60             # grep matches per call
MAX_READ_LINES = 400         # lines per read_file call
MAX_FILE_BYTES = 1_000_000   # skip bigger files (generated/minified/data)
COMMAND_TIMEOUT_SECONDS = 120
OUTPUT_HEAD_CHARS = 2_000    # command output: keep the start...
OUTPUT_TAIL_CHARS = 6_000    # ...and the end (pytest prints failures + summary last)

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".pytest_cache",
             ".mypy_cache", ".ruff_cache", "dist", "build", ".idea", ".vscode",
             "coverage", ".next", ".nuxt", ".turbo", ".svelte-kit"}
SECRET_FILES = (".env", ".env.*", "*.pem", "*.key", "id_rsa*", "*.pfx", "credentials*", "secrets*", ".npmrc")
TEST_FILES = ("test_*.py", "*_test.py", "conftest.py",                          # Python
              "*.test.js", "*.test.mjs", "*.test.cjs", "*.test.jsx",            # JavaScript
              "*.test.ts", "*.test.tsx", "*.spec.js", "*.spec.ts", "*.spec.tsx")  # TypeScript
SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.I)
# Not a shell: refuse shell syntax. % and ^ matter on Windows, where npm/npx are
# .cmd files that cmd.exe re-reads (it expands %VAR% and treats ^ as an escape).
FORBIDDEN_CHARS = re.compile(r"[|&;<>`$%^\r\n]")

# Which commands may run, and which subcommands. Everything else is refused.
GIT_READ_ONLY = {"status", "diff", "log", "show", "blame"}
PYTHON_MODULES = {"pytest", "ruff", "mypy", "pyflakes"}
NPX_TOOLS = {"tsc", "eslint", "vitest", "jest", "prettier"}  # only if installed IN the project
# `node --test` runs the project's tests; these flags would let node run ANY code instead.
NODE_BLOCKED_FLAGS = {"-e", "--eval", "-p", "--print", "-r", "--require", "--import",
                      "--loader", "--experimental-loader", "-i", "--interactive", "--inspect"}


def _matches(name: str, patterns) -> bool:
    return any(fnmatch.fnmatch(name.lower(), p) for p in patterns)


class Workspace:
    def __init__(self, root: str | Path, allow_test_edits: bool = False):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise SystemExit(f"Not a folder: {self.root}")
        self.allow_test_edits = allow_test_edits
        self.changes: list[tuple[Path, str | None]] = []  # (file, content before) for undo
        self.python = self._find_python()
        self._lock = threading.Lock()
        # Only advertise commands that WORK here. In the first live test the agent
        # wasted 3 turns on ruff/mypy (not installed) and git (not a git repo),
        # because the tool description promised them.
        self.modules = self._installed_modules()
        self.has_git = (self.root / ".git").exists() and shutil.which("git") is not None
        self.node, self.npm, self.npx = (shutil.which(x) for x in ("node", "npm", "npx"))
        self.node_projects = self._find_node_projects()

    def _find_node_projects(self) -> dict[str, dict]:
        """package.json in the root or one folder down (e.g. frontend/ and backend/)."""
        found = {}
        for pj in [self.root / "package.json", *sorted(self.root.glob("*/package.json"))]:
            if not pj.is_file() or pj.parent.name in SKIP_DIRS:
                continue
            try:
                scripts = json.loads(pj.read_text(encoding="utf-8")).get("scripts") or {}
            except (ValueError, OSError):
                scripts = {}
            bin_dir = pj.parent / "node_modules" / ".bin"
            local = sorted(t for t in NPX_TOOLS
                           if (bin_dir / t).exists() or (bin_dir / f"{t}.cmd").exists())
            folder = "." if pj.parent == self.root else pj.parent.relative_to(self.root).as_posix()
            found[folder] = {"scripts": sorted(scripts), "local_tools": local}
        return found

    def stack_summary(self) -> str:
        """One line for the system prompt: what kind of project is this?"""
        stacks = []
        if self.has_python():
            stacks.append("Python" + (" (pytest)" if "pytest" in self.modules else ""))
        for folder, info in self.node_projects.items():
            ts = (self.root / folder / "tsconfig.json").exists()
            stacks.append(f"{'TypeScript' if ts else 'JavaScript'}/Node in '{folder}'")
        return ", ".join(stacks) or "unknown"

    def _installed_modules(self) -> set[str]:
        code = ("import importlib.util as u; print(' '.join(m for m in "
                f"{sorted(PYTHON_MODULES)!r} if u.find_spec(m)))")
        try:
            out = subprocess.run([self.python, "-c", code], capture_output=True, text=True,
                                 timeout=30, cwd=self.root).stdout
            return set(out.split())
        except Exception:
            return set()

    def has_python(self) -> bool:
        return ((self.root / "pyproject.toml").exists() or any(self.root.glob("*.py"))
                or any(self.root.glob("*/*.py")))

    def allowed_summary(self) -> str:
        # Python tools only for a Python project: listing pytest for a JS repo misleads the model.
        parts = [f"'python -m {m} ...'" for m in sorted(self.modules)] if self.has_python() else []
        if parts and "pytest" in self.modules:
            parts[0] += " (or just 'pytest ...')"
        if self.has_git:
            parts.append(f"'git {'|'.join(sorted(GIT_READ_ONLY))} ...'")
        for folder, info in self.node_projects.items():
            cmds = ["'node --test [files]'"] if self.node else []
            if self.npm and info["scripts"]:
                cmds.append(f"'npm run {'|'.join(info['scripts'])}'")
            if self.npx and info["local_tools"]:
                cmds.append(f"'npx {'|'.join(info['local_tools'])} ...'")
            if cmds:
                parts.append(" / ".join(cmds) + ("" if folder == "." else f" with folder='{folder}'"))
        return ", ".join(parts) or "nothing (no test runner found)"

    # ── safety: every path goes through here ─────────────────────────────
    def resolve(self, path: str) -> Path:
        p = (self.root / path.replace("\\", "/").lstrip("/")).resolve()
        if not p.is_relative_to(self.root):  # catches ../ and absolute paths
            raise PermissionError(f"'{path}' is outside the repository")
        rel = p.relative_to(self.root)
        if any(part in SKIP_DIRS for part in rel.parts[:-1]) or _matches(p.name, SECRET_FILES):
            raise PermissionError(f"'{path}' is a protected file or folder")
        return p

    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def _walk(self):
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            for f in sorted(filenames):
                if not _matches(f, SECRET_FILES):
                    yield Path(dirpath) / f

    # ── look ─────────────────────────────────────────────────────────────
    def list_files(self, pattern: str = "*") -> str:
        files = [self.rel(p) for p in self._walk()
                 if fnmatch.fnmatch(self.rel(p), pattern) or fnmatch.fnmatch(p.name, pattern)]
        if not files:
            return f"No files match '{pattern}'."
        more = f"\n... and {len(files) - MAX_LIST} more (use a narrower pattern)" if len(files) > MAX_LIST else ""
        return f"{len(files)} file(s):\n" + "\n".join(files[:MAX_LIST]) + more

    def grep_code(self, pattern: str, file_pattern: str = "*") -> str:
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))  # not valid regex → search literally
        hits = []
        for p in self._walk():
            if not fnmatch.fnmatch(p.name, file_pattern) or p.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                lines = p.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                continue  # binary file
            for n, line in enumerate(lines, 1):
                if regex.search(line):
                    hits.append(f"{self.rel(p)}:{n}: {line.strip()[:200]}")
                    if len(hits) >= MAX_MATCHES:
                        return "\n".join(hits) + f"\n(stopped at {MAX_MATCHES} matches — narrow the search)"
        return "\n".join(hits) or f"No matches for '{pattern}'."

    def read_file(self, path: str, start_line: int = 1, end_line: int = 0) -> str:
        p = self.resolve(path)
        if not p.is_file():
            return f"Error: '{path}' does not exist. Use list_files to see what exists."
        if p.stat().st_size > MAX_FILE_BYTES:
            return f"Error: '{path}' is too big to read."
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(start_line))
        end = min(len(lines), int(end_line) if end_line else start + MAX_READ_LINES - 1,
                  start + MAX_READ_LINES - 1)
        body = "\n".join(f"{n:4} | {lines[n - 1]}" for n in range(start, end + 1))
        more = f"\n(more below — call again with start_line={end + 1})" if end < len(lines) else ""
        return f"{self.rel(p)} — lines {start}-{end} of {len(lines)}:\n{body}{more}"

    # ── change ───────────────────────────────────────────────────────────
    def _check_writable(self, p: Path):
        if p.resolve().is_relative_to(LESSONS_DIR.resolve()):
            raise PermissionError("that is the agent's memory. It is written by the program from review "
                                  "findings, never by the agent itself.")
        if not self.allow_test_edits and _matches(p.name, TEST_FILES):
            raise PermissionError(
                f"'{p.name}' is a test file. Tests are the specification: fix the CODE, not the "
                "tests. If you really believe a test is wrong, explain why to the user instead.")

    def plan_edit(self, path: str, old_text: str, new_text: str) -> tuple[Path, str, str]:
        """Work out the new file content WITHOUT writing it (used for the diff preview)."""
        p = self.resolve(path)
        self._check_writable(p)
        if not p.is_file():
            raise FileNotFoundError(f"'{path}' does not exist (use create_file for new files)")
        before = p.read_text(encoding="utf-8")
        count = before.count(old_text) if old_text else 0
        if count != 1:
            hint = ("it was not found — read_file again and copy the text exactly, without the "
                    "line-number prefix" if count == 0 else
                    f"it appears {count} times — include more surrounding lines to make it unique")
            raise ValueError(f"old_text must appear exactly once in {path}, but {hint}")
        return p, before, before.replace(old_text, new_text, 1)

    def plan_create(self, path: str, content: str) -> tuple[Path, str, str]:
        p = self.resolve(path)
        self._check_writable(p)
        if p.exists():
            raise FileExistsError(f"'{path}' already exists — use edit_file to change it")
        return p, "", content

    def diff(self, p: Path, before: str, after: str) -> str:
        name = self.rel(p)
        return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                            f"a/{name}", f"b/{name}", n=2))

    def _write(self, p: Path, before: str | None, after: str) -> str:
        self.changes.append((p, before))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(after, encoding="utf-8", newline="")
        added = sum(1 for l in self.diff(p, before or "", after).splitlines()
                    if l.startswith("+") and not l.startswith("+++"))
        return f"OK: {self.rel(p)} saved (+{added} line(s)). Run the tests to check it."

    # Tools from one model turn run IN PARALLEL (Stage 2), in threads. Two edits of
    # the same file would both read the old content and the 2nd write would erase
    # the 1st. The lock makes read-check-write one step: edits take turns.
    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        with self._lock:
            p, before, after = self.plan_edit(path, old_text, new_text)
            return self._write(p, before, after)

    def create_file(self, path: str, content: str) -> str:
        with self._lock:
            p, _, after = self.plan_create(path, content)
            return self._write(p, None, after)

    def changed_files_diff(self) -> str:
        """Diff of every changed file: its ORIGINAL content vs now."""
        originals: dict[Path, str | None] = {}
        for p, before in self.changes:
            originals.setdefault(p, before)  # first 'before' = the original
        parts = []
        for p, original in originals.items():
            now = p.read_text(encoding="utf-8") if p.exists() else ""
            parts.append(self.diff(p, original or "", now))
        return "".join(parts)

    def undo_all(self) -> list[str]:
        """Put every file this session changed back the way it was."""
        undone = []
        for p, before in reversed(self.changes):
            if before is None:
                p.unlink(missing_ok=True)
            else:
                p.write_text(before, encoding="utf-8", newline="")
            undone.append(self.rel(p))
        self.changes.clear()
        return sorted(set(undone))

    # ── run ──────────────────────────────────────────────────────────────
    def _find_python(self) -> str:
        """Prefer the repo's own virtualenv, so tests see the repo's packages."""
        for candidate in (".venv/Scripts/python.exe", "venv/Scripts/python.exe",
                          ".venv/bin/python", "venv/bin/python"):
            if (self.root / candidate).is_file():
                return str(self.root / candidate)
        return sys.executable

    def check_command(self, command: str, cwd: Path | None = None) -> list[str]:
        """Turn the command into an argument list, or raise if it's not allowed."""
        cwd = cwd or self.root
        if FORBIDDEN_CHARS.search(command):
            raise PermissionError("pipes, redirects, ; && $ % ^ are not allowed — this is not a shell")
        argv = shlex.split(command)
        if not argv:
            raise ValueError("empty command")
        prog, rest = argv[0].lower().removesuffix(".exe"), argv[1:]
        if prog in {"python", "python3", "py"} and rest[:1] == ["-m"] and rest[1:2]:
            prog, rest = rest[1], rest[2:]
        if prog in PYTHON_MODULES:
            if prog not in self.modules:
                raise PermissionError(f"{prog} is not installed in this project. Available: {self.allowed_summary()}")
            return [self.python, "-m", prog, *rest]
        if prog == "git" and rest[:1] and rest[0] in GIT_READ_ONLY:
            if not self.has_git:
                raise PermissionError("this folder is not a git repository")
            if any(a.startswith(("--output", "--ext-diff", "-c")) for a in rest):
                raise PermissionError("that git option is not allowed")
            return ["git", "--no-pager", rest[0], *(["--no-ext-diff"] if rest[0] in {"diff", "show"} else []), *rest[1:]]
        if prog == "node" and self.node:
            if rest[:1] != ["--test"]:
                raise PermissionError("only 'node --test [test files]' is allowed — plain 'node' could run any code")
            if any(a.split("=")[0] in NODE_BLOCKED_FLAGS for a in rest):
                raise PermissionError("that node option is not allowed (it can load or run arbitrary code)")
            return [self.node, *rest]
        if prog in {"npm", "npx"} and (self.npm if prog == "npm" else self.npx):
            return self._check_node_package_command(prog, rest, cwd)
        raise PermissionError(f"'{command}' is not allowed. Allowed here: {self.allowed_summary()}")

    def _check_node_package_command(self, prog: str, rest: list[str], cwd: Path) -> list[str]:
        folder = "." if cwd == self.root else self.rel(cwd)
        info = self.node_projects.get(folder)
        if info is None:
            raise PermissionError(f"no package.json in folder '{folder}'. "
                                  f"Node projects: {', '.join(self.node_projects) or 'none'}")
        if prog == "npm":
            if rest[:1] == ["test"]:
                script, extra = "test", rest[1:]
            elif rest[:1] == ["run"] and len(rest) > 1:
                script, extra = rest[1], rest[2:]
            else:
                # npm install = download code from the internet AND run its install
                # scripts: a classic supply-chain attack path. The human does that.
                raise PermissionError("only 'npm test' and 'npm run <script>' are allowed. Installing "
                                      "packages is not — ask the user to install what's needed.")
            if script not in info["scripts"]:
                raise PermissionError(f"package.json has no script '{script}'. Scripts: {', '.join(info['scripts']) or 'none'}")
            argv = [self.npm, "run", script, *extra]
        else:
            tool = rest[0] if rest else ""
            if tool not in info["local_tools"]:
                # Without a local copy, npx DOWNLOADS the package and runs it.
                raise PermissionError(f"'{tool}' is not installed in this project, and npx would download "
                                      f"and run it from the internet. Local tools: {', '.join(info['local_tools']) or 'none'}")
            argv = [self.npx, "--no-install", *rest]
        if any('"' in a or "!" in a for a in argv[1:]):  # cmd.exe re-parses .cmd arguments
            raise PermissionError('quotes (") and ! are not allowed in npm/npx arguments')
        return argv

    async def run_command(self, command: str, folder: str = ".") -> str:
        cwd = self.root if folder in ("", ".", "./") else self.resolve(folder)
        if not cwd.is_dir():
            return f"Error: folder '{folder}' does not exist"
        argv = self.check_command(command, cwd)
        env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}  # no API keys
        env.update(GIT_PAGER="cat", PAGER="cat", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                   CI="1",                         # test runners: run once, never "watch mode"
                   NO_COLOR="1", FORCE_COLOR="0")  # no colour codes wasting tokens
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL)
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), COMMAND_TIMEOUT_SECONDS)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return f"$ {command}\nError: timed out after {COMMAND_TIMEOUT_SECONDS}s (killed)"
        text = out.decode("utf-8", errors="replace")
        if len(text) > OUTPUT_HEAD_CHARS + OUTPUT_TAIL_CHARS:
            cut = len(text) - OUTPUT_HEAD_CHARS - OUTPUT_TAIL_CHARS
            text = f"{text[:OUTPUT_HEAD_CHARS]}\n... [{cut} characters cut] ...\n{text[-OUTPUT_TAIL_CHARS:]}"
        return f"$ {command}\nexit code: {proc.returncode}\n{text}"

    # ── what the model sees ──────────────────────────────────────────────
    def tools(self) -> tuple[list[dict], dict]:
        def decl(name, description, props, required):
            return {"name": name, "description": description, "parameters_json_schema":
                    {"type": "object", "properties": props, "required": required}}
        s = {"type": "string"}
        i = {"type": "integer"}
        declarations = [
            decl("list_files", "List files in the repository (paths relative to its root). "
                 "pattern is a glob such as '*.py' or 'src/*'.",
                 {"pattern": {**s, "description": "glob pattern, default '*' (everything)"}}, []),
            decl("grep_code", "Search file contents with a regular expression. Returns path:line: text.",
                 {"pattern": {**s, "description": "regex, e.g. 'def total' or 'import requests'"},
                  "file_pattern": {**s, "description": "only files whose name matches this glob, e.g. '*.py'"}},
                 ["pattern"]),
            decl("read_file", f"Read a file with line numbers (max {MAX_READ_LINES} lines per call).",
                 {"path": s, "start_line": {**i, "description": "first line, default 1"},
                  "end_line": {**i, "description": "last line, default: as many as allowed"}},
                 ["path"]),
            decl("edit_file", "Replace old_text with new_text in a file. old_text must be copied EXACTLY "
                 "from the file (without the 'NNNN | ' line-number prefix) and must appear exactly once. "
                 "The user sees a diff and must approve it.",
                 {"path": s, "old_text": s, "new_text": s}, ["path", "old_text", "new_text"]),
            decl("create_file", "Create a NEW file. The user must approve it.",
                 {"path": s, "content": s}, ["path", "content"]),
            decl("run_command", "Run ONE allowed command and get its output and exit code. "
                 f"Allowed here: {self.allowed_summary()}. "
                 "No shell features (pipes, &&, redirects), no installing packages.",
                 {"command": {**s, "description": "e.g. 'pytest -x -q', 'node --test', 'npm test'"},
                  "folder": {**s, "description": "folder to run in, relative to the repo root (default '.')"}},
                 ["command"]),
        ]
        functions = {"list_files": self.list_files, "grep_code": self.grep_code,
                     "read_file": self.read_file, "edit_file": self.edit_file,
                     "create_file": self.create_file, "run_command": self.run_command}
        return declarations, functions
