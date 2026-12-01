"""review_agent.py without a model: diff collection, verifying findings, policy, scoring."""

import shutil

import pytest

import review_agent as ra
from dev_tools import Workspace

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, "PLAYGROUND", tmp_path / "review_demo")
    root = ra.build_demo_repo()
    root = ra.build_demo_repo()  # rebuilding over an existing .git folder must work (Windows)
    return root


def finding(**kw):
    return ra.Finding(**{"severity": "major", "category": "bug", "title": "t", "explanation": "e",
                         "suggestion": "s", **kw})


def test_diff_hides_secret_files_and_includes_new_files(demo):
    (demo / ".env").write_text("SECRET_TOKEN=do-not-show\n")
    (demo / "new_module.py").write_text("X = 1\n")
    diff = ra.collect_diff(Workspace(demo), "HEAD")
    ranges = ra.changed_ranges(diff)
    assert "do-not-show" not in diff and ".env" not in ranges
    assert {"users.py", "test_users.py", "new_module.py"} <= set(ranges)


def test_findings_must_point_at_changed_lines(demo):
    ranges = ra.changed_ranges(ra.collect_diff(Workspace(demo), "HEAD"))
    review = ra.PRReview(summary="s", verdict="approve", findings=[
        finding(file="users.py", line=21),         # the SQL injection line: valid
        finding(file="./users.py", line=200),      # not near any change
        finding(file="app/settings.py", line=3),   # not part of the change
    ])
    kept, dropped = ra.verify(review, ranges)
    assert [(f.file, f.line) for f in kept.findings] == [("users.py", 21)]
    assert len(dropped) == 2


def test_missing_tests_finding_is_kept_even_though_its_file_did_not_change(demo):
    ranges = ra.changed_ranges(ra.collect_diff(Workspace(demo), "HEAD"))
    review = ra.PRReview(summary="s", verdict="approve", findings=[
        finding(file="tests/test_search.py", line=1, category="tests", severity="critical"),
        finding(file="tests/test_search.py", line=1, category="bug"),   # only 'tests' gets this pass
    ])
    kept, dropped = ra.verify(review, ranges)
    assert [(f.file, f.severity) for f in kept.findings] == [("tests/test_search.py", "major")]  # capped
    assert kept.verdict == "request_changes" and len(dropped) == 1


def test_verdict_follows_the_verified_findings(demo):
    ranges = ra.changed_ranges(ra.collect_diff(Workspace(demo), "HEAD"))
    only_unverifiable = ra.PRReview(summary="s", verdict="request_changes",
                                    findings=[finding(file="users.py", line=500)])
    kept, dropped = ra.verify(only_unverifiable, ranges)
    assert kept.findings == [] and kept.verdict == "approve" and len(dropped) == 1


def test_policy_overrides_an_approve_with_a_major_finding(demo):
    ranges = ra.changed_ranges(ra.collect_diff(Workspace(demo), "HEAD"))
    major = ra.PRReview(summary="s", verdict="approve", findings=[finding(file="users.py", line=21)])
    minor = ra.PRReview(summary="s", verdict="approve", findings=[finding(file="users.py", line=21, severity="minor")])
    assert ra.verify(major, ranges)[0].verdict == "request_changes"
    assert ra.verify(minor, ranges)[0].verdict == "approve"


def test_duplicates_from_two_reviewers_are_merged(demo):
    ranges = ra.changed_ranges(ra.collect_diff(Workspace(demo), "HEAD"))
    review = ra.PRReview(summary="s", verdict="request_changes", findings=[
        finding(file="users.py", line=21, severity="major"),
        finding(file="users.py", line=22, severity="critical"),
    ])
    kept = ra.verify(review, ranges)[0].findings
    assert len(kept) == 1 and kept[0].severity == "critical"


def test_scorer_counts_each_finding_once(demo):
    perfect = ra.PRReview(summary="s", verdict="request_changes", findings=[
        finding(file=f, line=next(i for i, l in enumerate((demo / f).read_text().splitlines(), 1) if t in l))
        for _, f, t in ra.PLANTED])
    assert sum(hit for _, hit in ra.score(perfect, demo)) == len(ra.PLANTED)
    only_token = ra.PRReview(summary="s", verdict="request_changes", findings=[finding(file="users.py", line=5)])
    assert [n for n, hit in ra.score(only_token, demo) if hit] == ["hardcoded admin token"]


def test_pr_comment_has_marker_and_cannot_ping_people():
    body = ra.to_pr_comment("Ask @octocat or @team/admins — mail me@example.com\n")
    assert body.startswith(ra.COMMENT_MARKER)
    assert "@octocat" not in body and "@team" not in body and "me@example.com" not in body
    assert "@​octocat" in body


def test_pr_comment_is_cut_to_fit_github():
    body = ra.to_pr_comment("x" * 100_000)
    assert len(body) < 65_536 and body.rstrip().endswith("GitHub comment._")


def test_nothing_to_review_on_a_clean_repo(demo):
    ra.git(demo, "add", ".")
    ra.git(demo, "-c", "user.name=Demo", "-c", "user.email=demo@example.com", "commit", "-q", "-m", "pr")
    assert ra.collect_diff(Workspace(demo), "HEAD") == ""
