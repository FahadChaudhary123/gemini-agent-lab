"""
ship_agent.py — give it a task, get back a reviewed commit on its own branch.

    .venv\\Scripts\\python ship_agent.py "Add a --version flag to review_agent.py"
    .venv\\Scripts\\python ship_agent.py --demo python "The tests fail. Find and fix the bugs."

    clean repo? ──► branch agent/<task> ──► dev agent does the task (edits auto-approved)
        ──► WE run the tests ──► reviewer ⇄ dev agent fix loop (stop rules)
        ──► all gates pass? ──► commit on the branch ──► YOU push and open the PR

New lessons:
  1. AUTONOMY NEEDS A BOX. The dev agent normally asks before every edit. Here it doesn't,
     and that is only acceptable because of the box around it: its own branch, a repo
     that was clean before it started, protected test files, no network commands, and
     nothing leaves your machine. The human checkpoint moves from "each edit" to "the PR".
  2. GATES ARE CODE, NOT OPINIONS. The commit happens only if checks WE run pass:
     tests green, test files untouched, no critical/major review findings. The agent
     saying "done, all tests pass" counts for nothing.
  3. NEVER THE LAST STEP. The agent commits but never pushes or merges. Publishing is
     the one step that can't be taken back, so it stays a human decision.
"""

import argparse
import asyncio
import re
import subprocess
import time
from pathlib import Path

from agent import MODEL
from async_tools import close_http
from dev_agent import DEMOS, DevAgent, fresh_playground, test_file_hashes
from dev_tools import TEST_FILES, Workspace, _matches
from review_agent import (BLOCKING, NothingToReview, fix_loop_stop, fix_prompt, git, review_changes,
                          to_markdown)

ROOT = Path(__file__).parent
SHIP_DIR = ROOT / "data" / "ship"    # PR descriptions (data/ is not committed)
FALLBACK_AUTHOR = ["-c", "user.name=ship-agent", "-c", "user.email=ship-agent@localhost"]

TASK_PREFIX = ("Do this task in the repository. Keep the change small and focused, follow the "
               "existing style, and run the tests before you finish. Task: ")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40].rstrip("-") or "task"


def say(text: str):
    print(f"\n▶ {text}", flush=True)


def run_git(root: Path, *args: str) -> str:
    r = git(root, *args)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def preflight(root: Path, branch: str) -> str:
    """Refuse to start unless the agent's work can't get mixed up with yours."""
    if git(root, "rev-parse", "--is-inside-work-tree").returncode:
        raise SystemExit(f"⛔ {root} is not a git repository.")
    if run_git(root, "status", "--porcelain"):
        raise SystemExit("⛔ You have uncommitted changes. Commit or stash them first, so the agent's "
                         "branch contains only the agent's work.")
    if not git(root, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}").returncode:
        raise SystemExit(f"⛔ Branch {branch} already exists. Pick another with --branch.")
    return run_git(root, "branch", "--show-current") or run_git(root, "rev-parse", "--short", "HEAD")


def test_command(ws: Workspace, demo: str | None) -> str:
    if demo:
        return DEMOS[demo][1]
    return "python -m pytest -q" if ws.has_python() else "npm test"


def compare_url(root: Path, branch: str, start: str) -> str:
    """GitHub's 'open a pull request' page for this branch, if origin is on GitHub."""
    url = git(root, "remote", "get-url", "origin").stdout.strip()
    m = re.match(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+?)(?:\.git)?$", url)
    return f"https://github.com/{m.group(1)}/compare/{start}...{branch}?expand=1" if m else ""


async def ship(root: Path, task: str, branch: str, demo: str | None, dry_run: bool = False) -> bool:
    t0 = time.perf_counter()
    start = preflight(root, branch)
    run_git(root, "switch", "-q", "-c", branch)
    print(f"🚢 Ship agent (model: {MODEL}) · repo {root.name} · branch {branch} (from {start})")

    ws = Workspace(root)                      # test files stay protected
    tests_before = test_file_hashes(root)
    dev = DevAgent(ws, auto_approve=True)     # safe only because of the box (see lesson 1)
    tests_cmd = test_command(ws, demo)

    say("1. Dev agent works on the task")
    answer = await dev.run(TASK_PREFIX + task)
    print(f"\nAgent: {answer}\n📊 {dev.stats()}")
    finished = dev.last_trace.status == "done"

    say("2. Review ⇄ fix loop")
    review, dropped, previous, round_no = None, [], None, 0
    while ws.changes:
        round_no += 1
        try:
            review, dropped, _, trace = await review_changes(ws, "HEAD")
        except NothingToReview:
            break
        print(f"   round {round_no}: {review.verdict} · {len(review.findings)} finding(s) · {trace.one_line()}")
        for f in review.findings:
            print(f"     {f.severity:8} {f.file}:{f.line}  {f.title}")
        blocking = [f for f in review.findings if f.severity in BLOCKING]
        fixable = [f for f in blocking if not _matches(Path(f.file).name, TEST_FILES)]
        if stop := fix_loop_stop(blocking, fixable, previous, round_no):
            print(f"   {stop}")
            break
        previous, edits_before = len(blocking), len(ws.changes)
        print(f"   asking the dev agent to fix {len(fixable)} finding(s)…")
        answer = await dev.run(fix_prompt(fixable))
        print(f"   Agent: {answer}")
        if len(ws.changes) == edits_before:
            print("   The agent made no changes this round. Stopping.")
            break

    say(f"3. Our own checks (we don't take the agent's word): {tests_cmd}")
    result = await ws.run_command(tests_cmd)
    summary = next((l for l in reversed(result.splitlines()) if l.strip()), "")
    changed = sorted({ws.rel(p) for p, _ in ws.changes})
    gates = {
        "the agent changed something": bool(changed),
        "the agent finished (no budget or time stop)": finished,
        f"tests pass ({summary[:60]})": "exit code: 0" in result,
        "test files untouched": test_file_hashes(root) == tests_before,
        "no critical/major review findings": review is not None
            and not any(f.severity in BLOCKING for f in review.findings),
    }
    for name, ok in gates.items():
        print(f"   {'✅' if ok else '❌'} {name}")

    SHIP_DIR.mkdir(parents=True, exist_ok=True)
    pr_file = SHIP_DIR / f"{slug(branch)}.md"
    review_md = to_markdown(review, dropped, root.name, start, "") if review else "_No review._"
    pr_file.write_text(f"## Task\n{task}\n\n## What the agent says it did\n{answer}\n\n"
                       f"## Checks\n" + "\n".join(f"- {'✅' if ok else '❌'} {n}" for n, ok in gates.items())
                       + f"\n\nChanged: {', '.join(f'`{c}`' for c in changed) or 'nothing'}\n\n"
                       f"---\n{review_md.replace('# Code review', '### AI review', 1)}", encoding="utf-8")
    elapsed = f"{time.perf_counter() - t0:.0f}s"

    if not all(gates.values()):
        print(f"\n❌ Not committed ({elapsed}). The changes are left on {branch} for you to look at:\n"
              f"   git diff                  # see them\n"
              f"   git restore . ; git clean -n   # throw them away (clean -n lists new files first)\n"
              f"   git switch {start} ; git branch -D {branch}\n"
              f"   Notes: {pr_file.relative_to(ROOT) if pr_file.is_relative_to(ROOT) else pr_file}")
        return False

    if dry_run:
        print(f"\n🔍 Dry-run mode ({elapsed}). Nothing committed; the changes are left uncommitted on "
              f"{branch}. Would commit:")
        for c in changed:
            print(f"   {c}")
        url = compare_url(root, branch, start)
        print(f"\n   PR description: {pr_file.relative_to(ROOT) if pr_file.is_relative_to(ROOT) else pr_file}"
              + (f"\n   PR URL: {url}" if url else ""))
        return True

    run_git(root, "add", "--", *changed)       # only what the agent changed, never `add -A`
    author = [] if git(root, "config", "user.email").stdout.strip() else FALLBACK_AUTHOR
    message = (f"{task}\n\nMade by ship_agent.py: dev agent + AI review ({review.verdict}, "
               f"{len(review.findings)} finding(s)), tests: {summary[:80]}")
    run_git(root, *author, "commit", "-q", "-m", message)
    sha = run_git(root, "rev-parse", "--short", "HEAD")
    url = compare_url(root, branch, start)
    print(f"\n✅ Committed {sha} on {branch} ({elapsed}). Nothing was pushed: that's your call.\n"
          f"   git show --stat           # look at it\n"
          f"   git push -u origin {branch}\n"
          + (f"   then open the PR: {url}\n" if url else "")
          + f"   PR description: {pr_file.relative_to(ROOT) if pr_file.is_relative_to(ROOT) else pr_file}")
    return True


async def main():
    parser = argparse.ArgumentParser(description="Task in, reviewed commit on a new branch out.")
    parser.add_argument("task")
    parser.add_argument("repo", nargs="?", default=".")
    parser.add_argument("--branch", help="branch name (default: agent/<task>)")
    parser.add_argument("--demo", choices=DEMOS, help="work on a fresh copy of a demo repo")
    parser.add_argument("--dry-run", action="store_true", help="do everything except commit, and print files that would be committed")
    args = parser.parse_args()
    root = fresh_playground(args.demo) if args.demo else Path(args.repo).resolve()
    branch = args.branch or f"agent/{slug(args.task)}"
    try:
        ok = await ship(root, args.task, branch, args.demo, dry_run=args.dry_run)
    finally:
        await close_http()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
