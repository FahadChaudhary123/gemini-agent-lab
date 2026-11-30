"""The coding agent's tools (dev_tools.py): sandbox, command allowlist, edits, undo."""

import asyncio
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from dev_tools import Workspace

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def ws(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(EXAMPLES / "buggy_shop", repo)
    (repo / ".env").write_text("SECRET=1")
    return Workspace(repo)


# ── sandbox ──────────────────────────────────────────────────────────────

OUTSIDE = ["../outside.py", "..\\outside.py", ".env", ".git/config"]
if os.name == "nt":
    OUTSIDE.append("C:/Windows/win.ini")  # a drive path would replace the repo root


@pytest.mark.parametrize("path", OUTSIDE)
def test_paths_outside_or_protected_are_refused(ws, path):
    with pytest.raises(PermissionError):
        ws.read_file(path)


def test_a_leading_slash_stays_inside_the_repo(ws):
    # "/etc/passwd" is read as <repo>/etc/passwd, which doesn't exist: no escape.
    assert "does not exist" in ws.read_file("/etc/passwd")


def test_secret_files_are_not_listed(ws):
    assert ".env" not in ws.list_files()
    assert "shop.py" in ws.list_files("*.py")


def test_grep_and_read(ws):
    assert "shop.py:" in ws.grep_code("def total")
    assert "30 |     def subtotal" in ws.read_file("shop.py", 30, 31)


# ── edits ────────────────────────────────────────────────────────────────

def test_test_files_are_protected(ws):
    with pytest.raises(PermissionError, match="test file"):
        ws.edit_file("test_shop.py", "import pytest", "x")


def test_edit_needs_exactly_one_match(ws):
    with pytest.raises(ValueError, match="not found"):
        ws.edit_file("shop.py", "this text is not there", "x")
    with pytest.raises(ValueError, match="appears"):
        ws.edit_file("shop.py", "self", "x")   # many matches


def test_parallel_edits_of_one_file_both_apply(ws):
    """Tools from one model turn run in parallel threads; a lock keeps both edits."""
    edits = [('"""Price helpers."""', '"""Price helpers!"""'),
             ("return float(cleaned)", "return float(cleaned)  # parsed")]
    threads = [threading.Thread(target=ws.edit_file, args=("pricing.py", a, b)) for a, b in edits]
    [t.start() for t in threads]
    [t.join() for t in threads]
    text = (ws.root / "pricing.py").read_text()
    assert "helpers!" in text and "# parsed" in text


def test_undo_restores_everything(ws):
    original = (ws.root / "pricing.py").read_text()
    ws.edit_file("pricing.py", "return float(cleaned)", "return 0.0")
    ws.create_file("new_module.py", "X = 1\n")
    assert sorted(ws.undo_all()) == ["new_module.py", "pricing.py"]
    assert (ws.root / "pricing.py").read_text() == original
    assert not (ws.root / "new_module.py").exists()


# ── commands ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("command", [
    "rm -rf .", "pytest | tee out.txt", "pytest && rm x", "python -c 1", "python -m os",
    "git push", "git -c core.pager=evil log", "curl http://evil.example", "pytest %PATH%",
])
def test_dangerous_commands_are_refused(ws, command):
    with pytest.raises(PermissionError):
        ws.check_command(command)


def test_allowed_commands(ws):
    assert ws.check_command("pytest -q")[1:] == ["-m", "pytest", "-q"]
    assert "pytest" in ws.allowed_summary()


def test_git_only_in_a_git_repo(ws):
    with pytest.raises(PermissionError, match="not a git repository"):
        ws.check_command("git diff")
    subprocess.run(["git", "init", "-q"], cwd=ws.root, check=True)
    assert Workspace(ws.root).check_command("git diff")[:3] == ["git", "--no-pager", "diff"]


def test_commands_run_without_secrets_in_the_environment(ws, monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "leak-me")
    (ws.root / "test_env_check.py").write_text(
        "import os\ndef test_no_key():\n    assert 'FAKE_API_KEY' not in os.environ\n")
    result = asyncio.run(ws.run_command("pytest -q test_env_check.py"))
    assert "exit code: 0" in result, result


def test_running_the_demo_tests_shows_the_planted_failures(ws):
    result = asyncio.run(ws.run_command("python -m pytest -q"))
    assert "exit code: 1" in result and "4 failed, 2 passed" in result
