"""scoreboard.py without a model: recording, regression rules, errors, the table."""

import asyncio

import scoreboard as sb


def run(score=1.0, tokens=30_000, ok=True, suite="review", **kw):
    return {"when": "2026-12-02 10:00", "commit": "abc1234", "suite": suite, "ok": ok, "score": score,
            "tokens": tokens, "llm_calls": 8, "seconds": 20.0, "details": {"found it": ok},
            "models": {"gemini-x": 8}, **kw}


def test_first_run_has_nothing_to_compare_with():
    assert sb.warnings_for(run(), []) == []


def test_noise_within_recent_range_is_not_a_regression():
    history = [run(1.0), run(0.83), run(1.0)]                   # the reviewer's real 6/6, 5/6, 6/6
    assert sb.warnings_for(run(0.83), history) == []


def test_a_score_below_the_worst_recent_run_is_flagged():
    history = [run(1.0), run(0.83), run(1.0)]
    [warning] = sb.warnings_for(run(0.67), history)
    assert "below the worst" in warning


def test_only_the_same_suite_counts():
    history = [run(1.0, suite="dev-js")] * 3
    assert sb.warnings_for(run(0.5, suite="review"), history) == []


def test_cost_increase_is_flagged():
    history = [run(tokens=30_000), run(tokens=28_000), run(tokens=32_000)]
    [warning] = sb.warnings_for(run(tokens=60_000), history)
    assert "tokens" in warning and "+100%" in warning


def test_errors_are_not_scores():
    error = {**run(), "error": "ClientError: 429 quota"}
    assert sb.warnings_for(error, [])[0].startswith("error, not a score")
    # …and they don't drag the baseline down for the next real run
    history = [run(1.0), error, run(1.0), run(1.0)]
    assert sb.warnings_for(run(1.0), history) == []


def test_failed_checks_are_named():
    bad = run(0.75, ok=False, details={"all tests pass": False, "tests not modified": True})
    assert sb.warnings_for(bad, [])[0] == "FAILED its checks: all tests pass"


def test_record_load_and_table(tmp_path):
    path = tmp_path / "scoreboard.jsonl"
    sb.record(run(1.0), path)
    sb.record(run(0.83, tokens=40_000), path)
    sb.record({**run(), "error": "TimeoutError: slow"}, path)
    rows = sb.load(path)
    assert len(rows) == 3
    text = sb.table(rows)
    assert "review" in text and "ERR" in text and "spread: score 0.83–1.00" in text


def test_a_crashing_suite_is_recorded_as_an_error(tmp_path, monkeypatch):
    async def boom():
        raise RuntimeError("429 RESOURCE_EXHAUSTED")
    monkeypatch.setattr(sb, "HISTORY", tmp_path / "h.jsonl")
    monkeypatch.setitem(sb.SUITES, "review", boom)
    alarms = asyncio.run(sb.run_suites(["review"], repeat=1))
    [row] = sb.load(tmp_path / "h.jsonl")
    assert "429" in row["error"] and alarms and "error, not a score" in alarms[0]
