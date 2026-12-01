"""ship_agent.py without a model: refusing to start, branch names, PR links, loop stop rules."""

import shutil
import subprocess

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
