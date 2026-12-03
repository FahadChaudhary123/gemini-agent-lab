"""
scoreboard.py — run the agent evals and keep their results over time.

    .venv\\Scripts\\python scoreboard.py                  # run all suites once, record, show the trend
    .venv\\Scripts\\python scoreboard.py review --repeat 3
    .venv\\Scripts\\python scoreboard.py --show           # just show the history (no model calls)

Suites: dev-python, dev-js (coding agent fixes a broken repo) and review (reviewer finds
6 planted problems). Every run is appended to data/scoreboard.jsonl with the commit, the
models that actually answered, score, tokens and seconds.

New lessons:
  1. AN EVAL YOU DON'T RECORD CAN'T TELL YOU ANYTHING. "Did batching make it cheaper?" and
     "did the new prompt make the reviewer worse?" are questions about CHANGE, so you need
     the before. Each row says which commit and which models produced it.
  2. ONE LLM RUN IS AN ANECDOTE. The reviewer scored 6/6, 6/6, 5/6 on the same code. So a
     regression is flagged only when a score falls BELOW THE WORST of the recent runs, not
     below the last one; use --repeat to see the spread.
  3. AN ERROR IS NOT A SCORE. A quota error (429) says nothing about quality. It is
     recorded as an error and left out of the baselines.
  4. COST IS A METRIC TOO. Tokens are compared like scores: +50% over the recent median is
     flagged, the same way a lower score is.
"""

import argparse
import asyncio
import json
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

from agent import MODEL
from async_tools import close_http

ROOT = Path(__file__).parent
HISTORY = ROOT / "data" / "scoreboard.jsonl"
BASELINE_RUNS = 3          # compare against the last N good runs of the same suite
COST_ALARM = 1.5           # tokens above 1.5 x the recent median = flagged


async def _dev(demo: str) -> dict:
    from dev_agent import run_eval
    return await run_eval(demo)


async def _review() -> dict:
    from review_agent import run_review_eval
    return await run_review_eval()


SUITES = {"dev-python": lambda: _dev("python"), "dev-js": lambda: _dev("js"), "review": _review}


def git_version() -> str:
    """Short commit id, plus '+dirty' when the working tree has changes the commit doesn't."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha = run("rev-parse", "--short", "HEAD") or "no-git"
    return sha + ("+dirty" if run("status", "--porcelain") else "")


def load(path: Path | None = None) -> list[dict]:
    path = path or HISTORY     # looked up at CALL time (a default of HISTORY would be frozen at import)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def record(row: dict, path: Path | None = None):
    path = path or HISTORY
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def warnings_for(row: dict, history: list[dict]) -> list[str]:
    """Compare a new run with the last BASELINE_RUNS good runs of the same suite."""
    if row.get("error"):
        return [f"error, not a score: {row['error']}"]
    past = [r for r in history if r["suite"] == row["suite"] and not r.get("error")][-BASELINE_RUNS:]
    out = []
    if not row["ok"]:
        out.append("FAILED its checks: " + ", ".join(k for k, v in row["details"].items() if not v))
    if past:
        worst = min(r["score"] for r in past)
        if row["score"] < worst:
            out.append(f"score {row['score']:.2f} is below the worst of the last {len(past)} runs ({worst:.2f})")
        median = statistics.median(r["tokens"] for r in past)
        if median and row["tokens"] > COST_ALARM * median:
            out.append(f"tokens {row['tokens']:,} vs recent median {median:,.0f} (+{row['tokens'] / median - 1:.0%})")
    return out


def table(history: list[dict], per_suite: int = 8) -> str:
    lines = []
    for suite in SUITES:
        rows = [r for r in history if r["suite"] == suite][-per_suite:]
        if not rows:
            continue
        lines.append(f"\n{suite}")
        lines.append(f"  {'when':16} {'commit':14} {'score':>5}  {'tokens':>8} {'calls':>5} {'secs':>5}  models")
        for r in rows:
            if r.get("error"):
                lines.append(f"  {r['when']:16} {r['commit']:14} {'ERR':>5}  {r['error'][:60]}")
                continue
            models = ", ".join(f"{m}×{n}" for m, n in sorted(r.get("models", {}).items()))
            mark = "✅" if r["ok"] else "❌"
            lines.append(f"  {r['when']:16} {r['commit']:14} {r['score']:5.2f}  {r['tokens']:8,} "
                         f"{r.get('llm_calls', 0):5} {r['seconds']:5.0f}  {mark} {models}")
        good = [r for r in rows if not r.get("error")]
        if len(good) > 1:
            scores = [r["score"] for r in good]
            lines.append(f"  spread: score {min(scores):.2f}–{max(scores):.2f}, "
                         f"tokens median {statistics.median(r['tokens'] for r in good):,.0f}")
    return "\n".join(lines) or "No runs recorded yet."


async def run_suites(names: list[str], repeat: int) -> list[str]:
    alarms = []
    for name in names:
        for i in range(repeat):
            print(f"\n━━ {name} (run {i + 1}/{repeat}) ━━", flush=True)
            base = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": git_version(),
                    "configured_model": MODEL, "suite": name}
            try:
                row = {**base, **await SUITES[name]()}
            except Exception as e:                       # quota, network...: not a quality signal
                row = {**base, "error": f"{type(e).__name__}: {str(e)[:150]}"}
            history = load()
            found = warnings_for(row, history)
            record(row)
            for w in found:
                print(f"⚠️  {name}: {w}")
            alarms += [f"{name}: {w}" for w in found]
    return alarms


async def main():
    parser = argparse.ArgumentParser(description="Run the agent evals and keep their results over time.")
    parser.add_argument("suites", nargs="*", help=f"any of: {', '.join(SUITES)} (default: all)")
    parser.add_argument("--repeat", type=int, default=1, help="runs per suite (LLM results vary)")
    parser.add_argument("--show", action="store_true", help="only show the recorded history")
    args = parser.parse_args()
    if unknown := [s for s in args.suites if s not in SUITES]:
        parser.error(f"unknown suite(s) {', '.join(unknown)}; choose from {', '.join(SUITES)}")
    if args.show:
        print(table(load()))
        return
    try:
        alarms = await run_suites(args.suites or list(SUITES), max(1, args.repeat))
    finally:
        await close_http()
    print("\n━━ SCOREBOARD ━━" + table(load()))
    print("\n" + ("\n".join(f"⚠️  {a}" for a in alarms) if alarms else "✅ No regressions."))
    raise SystemExit(1 if alarms else 0)


if __name__ == "__main__":
    asyncio.run(main())
