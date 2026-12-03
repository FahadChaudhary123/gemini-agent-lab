"""ship_agent.py without a model: refusing to start, branch names, PR links, loop stop rules."""

import asyncio
import shutil
import subprocess
from types import SimpleNamespace

import pytest

import review_agent as ra
import ship_agent as sa

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "app.py").write_text("X = 1\n")
    for args in (["init", "-q", "-b", "main"], ["add", "."],
                 ["-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-q", "-m", "first"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    return root


def test_branch_names_are_safe():
    assert sa.slug("Fix the SQL injection in users.py!") == "fix-the-sql-injection-in-users-py"
    assert sa.slug("../../etc; rm -rf /") == "etc-rm-rf"
    assert sa.slug("!!!") == "task"
    assert len(sa.slug("word " * 50)) <= 40


@pytest.mark.parametrize("task, title", [
    ("Fix the login bug", "Fix the login bug"),
    ("Add a --dry-run flag to ship_agent.py: do everything as usual but do not commit.",
     "Add a --dry-run flag to ship_agent.py"),               # '.py' is not a sentence end
    ("Fix it. Then also tidy the README.", "Fix it"),
    ("word " * 30, ("word " * 14).strip() + "…"),           # cut at a word, <= 72 chars
    ("   ", "Agent change"),
])
def test_commit_titles_are_short(task, title):
    assert sa.commit_title(task) == title
    assert len(sa.commit_title(task)) <= sa.MAX_TITLE_CHARS


def test_refuses_a_dirty_repo(repo):
    (repo / "app.py").write_text("X = 2\n")
    with pytest.raises(SystemExit, match="uncommitted"):
        sa.preflight(repo, "agent/x")


def test_refuses_an_existing_branch(repo):
    subprocess.run(["git", "branch", "agent/x"], cwd=repo, check=True)
    with pytest.raises(SystemExit, match="already exists"):
        sa.preflight(repo, "agent/x")


def test_refuses_a_folder_that_is_not_a_repo(tmp_path):
    with pytest.raises(SystemExit, match="not a git repository"):
        sa.preflight(tmp_path, "agent/x")


def test_clean_repo_returns_the_starting_branch(repo):
    assert sa.preflight(repo, "agent/x") == "main"


@pytest.mark.parametrize("remote, expected", [
    ("https://github.com/alice/shop.git", "https://github.com/alice/shop/compare/main...agent/x?expand=1"),
    ("git@github.com:alice/shop.git", "https://github.com/alice/shop/compare/main...agent/x?expand=1"),
    ("https://gitlab.com/alice/shop.git", ""),
])
def test_pull_request_link(repo, remote, expected):
    subprocess.run(["git", "remote", "add", "origin", remote], cwd=repo, check=True)
    assert sa.compare_url(repo, "agent/x", "main") == expected


# ── the whole ship() run, with a fake dev agent and a fake reviewer (no model) ──

@pytest.fixture
def py_repo(repo):
    (repo / "test_app.py").write_text("from app import X\n\ndef test_x():\n    assert X >= 1\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-q", "-m", "tests"],
                   cwd=repo, check=True)
    return repo


def fake_agents(monkeypatch, tmp_path, edit=("X = 1", "X = 2"), findings=()):
    class FakeDev:
        def __init__(self, ws, auto_approve=False):
            self.ws, self.last_trace = ws, SimpleNamespace(status="done")

        async def run(self, task):
            if edit and not self.ws.changes:      # first call only: later prompts change nothing
                self.ws.edit_file("app.py", *edit)
            return "done"

        def stats(self):
            return ""

    async def fake_review(ws, base="HEAD", wrap=None, on_event=None):
        review = ra.PRReview(summary="s", verdict="approve", findings=list(findings))
        return review, [], "diff", SimpleNamespace(one_line=lambda: "")

    monkeypatch.setattr(sa, "DevAgent", FakeDev)
    monkeypatch.setattr(sa, "review_changes", fake_review)
    monkeypatch.setattr(sa, "SHIP_DIR", tmp_path / "ship")


def head(repo):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout


def test_ship_commits_only_when_every_gate_passes(py_repo, monkeypatch, tmp_path):
    fake_agents(monkeypatch, tmp_path)
    before = head(py_repo)
    assert asyncio.run(sa.ship(py_repo, "bump X", "agent/bump", None)) is True
    assert head(py_repo) != before
    assert sa.git(py_repo, "branch", "--show-current").stdout.strip() == "agent/bump"
    assert sa.git(py_repo, "status", "--porcelain").stdout == ""
    assert (tmp_path / "ship" / "agent-bump.md").exists()


def test_long_task_becomes_short_title_with_the_task_in_the_body(py_repo, monkeypatch, tmp_path):
    fake_agents(monkeypatch, tmp_path)
    task = "Bump X to two: the cart needs it. Keep everything else exactly as it is, please."
    assert asyncio.run(sa.ship(py_repo, task, "agent/bump", None)) is True
    title, body = sa.git(py_repo, "log", "-1", "--format=%s%n%b").stdout.split("\n", 1)
    assert title == "Bump X to two" and f"Task: {task}" in body


def test_a_failing_full_suite_goes_to_a_fresh_fixer_once(py_repo, monkeypatch, tmp_path):
    prompts, agents = [], []

    class BreaksThenFixes:
        def __init__(self, ws, auto_approve=False):
            self.ws, self.last_trace = ws, SimpleNamespace(status="done", total_tokens=10)
            agents.append(self)

        async def run(self, task):
            prompts.append(task)
            if len(prompts) == 1:
                self.ws.edit_file("app.py", "X = 1", "X = 0")      # breaks test_app.py
            elif sa.FULL_SUITE_FIX in task:
                self.ws.edit_file("app.py", "X = 0", "X = 3")      # fixes it
            return "done"

        def stats(self):
            return ""

    fake_agents(monkeypatch, tmp_path)
    monkeypatch.setattr(sa, "DevAgent", BreaksThenFixes)
    assert asyncio.run(sa.ship(py_repo, "change X", "agent/x", None)) is True
    assert len(prompts) == 2 and "Do NOT run the whole test suite" in prompts[0]
    assert len(agents) == 2                                  # the fix ran in a NEW conversation…
    assert prompts[1].startswith(sa.FIX_CONTEXT)             # …that gets the task and the diff instead
    assert "Original task: change X" in prompts[1] and "+X = 0" in prompts[1]
    assert "X = 3" in (py_repo / "app.py").read_text()


def test_dry_run_does_everything_but_commit(py_repo, monkeypatch, tmp_path):
    fake_agents(monkeypatch, tmp_path)
    before = head(py_repo)
    assert asyncio.run(sa.ship(py_repo, "bump X", "agent/bump", None, dry_run=True)) is True
    assert head(py_repo) == before and "app.py" in sa.git(py_repo, "status", "--porcelain").stdout


MISSING_TESTS = ra.Finding(severity="major", category="tests", file="test_app.py", line=1, title="no tests",
                           explanation="e", suggestion="s")


@pytest.mark.parametrize("edit, findings", [
    (("X = 1", "X = 0"), ()),                  # the change breaks the test
    (None, ()),                                # the agent changed nothing
    (("X = 1", "X = 2"), (MISSING_TESTS,)),    # a blocking finding only a human can fix (test file)
], ids=["tests-fail", "no-change", "blocking-finding"])
def test_ship_does_not_commit_when_a_gate_fails(py_repo, monkeypatch, tmp_path, edit, findings):
    fake_agents(monkeypatch, tmp_path, edit=edit, findings=findings)
    before = head(py_repo)
    assert asyncio.run(sa.ship(py_repo, "bump X", "agent/bump", None)) is False
    assert head(py_repo) == before


def finding(severity="major", file="app.py"):
    return ra.Finding(severity=severity, category="bug", file=file, line=1, title="t",
                      explanation="e", suggestion="s")


def test_fix_loop_stop_rules():
    major, test_major = finding(), finding(file="test_app.py")
    assert "Done" in ra.fix_loop_stop([], [], None, 1)
    assert "test files" in ra.fix_loop_stop([test_major], [], None, 1)
    assert "No progress" in ra.fix_loop_stop([major, major], [major, major], 2, 2)
    assert "Round limit" in ra.fix_loop_stop([major], [major], 2, ra.MAX_FIX_ROUNDS + 1)
    assert ra.fix_loop_stop([major], [major], 2, 2) is None   # fewer than before: keep going
