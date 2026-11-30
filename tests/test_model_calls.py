"""How async_agent.py calls models: hedged requests, fallback, cooldowns, shared health.
Uses a FAKE Gemini client, so no API calls and no quota are needed."""

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

import async_agent as aa

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def clean_model_state(monkeypatch, tmp_path):
    """Three fake models, fresh health state, and a health file that isn't the real one."""
    monkeypatch.setattr(aa, "MODEL", "big")
    monkeypatch.setattr(aa, "FALLBACK_MODELS", ["medium", "lite"])
    monkeypatch.setattr(aa, "HEDGE_AFTER_SECONDS", 0.3)
    monkeypatch.setattr(aa, "HEALTH_FILE", tmp_path / "model_health.json")
    for name in ("_cooldown_until", "_strikes", "_unavailable", "_seen", "_slots"):
        monkeypatch.setattr(aa, name, {})
    monkeypatch.setattr(aa, "_last_sync", 0.0)


class FakeModels:
    """behaviour: model -> ("ok" | HTTP error code, seconds before answering)"""
    def __init__(self, behaviour):
        self.behaviour, self.calls, self.cancelled = behaviour, [], []

    async def generate_content(self, model, contents, config):
        self.calls.append(model)
        kind, delay = self.behaviour[model]
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            self.cancelled.append(model)
            raise
        if kind == "ok":
            return SimpleNamespace(text=f"answer from {model}", usage_metadata=None)
        raise errors.APIError(kind, {"error": {"code": kind, "message": "fake", "status": "X"}})


def make_agent(behaviour):
    models = FakeModels(behaviour)
    agent = aa.AsyncAgent(client=SimpleNamespace(aio=SimpleNamespace(models=models)), tools=[])
    return agent, models


def generate(agent):
    async def run():
        response = await agent._generate(contents=[])
        await asyncio.sleep(0.02)  # cancel() is a request: let the losing calls stop
        return response
    return asyncio.run(run())


def test_slow_model_is_hedged_and_loses_the_race():
    agent, models = make_agent({"big": ("ok", 5), "medium": ("ok", 0.05), "lite": ("ok", 0.05)})
    t0 = time.perf_counter()
    assert generate(agent).text == "answer from medium"
    assert time.perf_counter() - t0 < 1.5
    assert models.cancelled == ["big"]


def test_two_slow_models_cascade_to_the_third():
    agent, models = make_agent({"big": ("ok", 5), "medium": ("ok", 5), "lite": ("ok", 0.05)})
    assert generate(agent).text == "answer from lite"
    assert sorted(models.cancelled) == ["big", "medium"]


def test_a_beaten_model_is_skipped_next_time():
    agent, models = make_agent({"big": ("ok", 5), "medium": ("ok", 0.05), "lite": ("ok", 0.05)})
    generate(agent)
    models.calls.clear()
    generate(agent)
    assert models.calls == ["medium"]


def test_failing_model_falls_back_and_cools_down():
    agent, models = make_agent({"big": (503, 0.01), "medium": ("ok", 0.01), "lite": ("ok", 0.01)})
    assert generate(agent).text == "answer from medium"
    assert aa._strikes == {"big": 1}


def test_cooldown_doubles_with_each_strike():
    assert [round(aa._mark_sick("x")) for _ in range(6)] == [30, 60, 120, 240, 300, 300]


def test_bad_request_is_not_retried():
    agent, models = make_agent({"big": (400, 0.01), "medium": ("ok", 0.01), "lite": ("ok", 0.01)})
    with pytest.raises(errors.APIError):
        generate(agent)
    assert models.calls == ["big"]


def test_cancelling_the_request_cancels_every_model_call():
    agent, models = make_agent({"big": ("ok", 5), "medium": ("ok", 5), "lite": ("ok", 5)})

    async def run():
        task = asyncio.create_task(agent._generate(contents=[]))
        await asyncio.sleep(0.45)   # after the first hedge started
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.02)

    asyncio.run(run())
    assert sorted(models.cancelled) == ["big", "medium"]
    assert aa._strikes == {}        # the user cancelling is not the models' fault


# ── shared health across processes ───────────────────────────────────────

def in_new_process(health_file: Path, code: str) -> str:
    setup = (f"import sys; sys.path.insert(0, r'{ROOT}'); import async_agent as aa; "
             f"aa.HEALTH_FILE = __import__('pathlib').Path(r'{health_file}'); "
             "aa.MODEL, aa.FALLBACK_MODELS = 'big', ['medium', 'lite']; ")
    r = subprocess.run([sys.executable, "-c", setup + code], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_what_one_process_learns_the_next_one_knows(tmp_path):
    health = tmp_path / "model_health.json"
    in_new_process(health, "aa._mark_sick('big')")
    assert json.loads(health.read_text())["big"]["strikes"] == 1
    assert in_new_process(health, "print(aa._pick_model())") == "medium"
    in_new_process(health, "aa._sync(force=True); aa._mark_healthy('big')")
    assert in_new_process(health, "print(aa._pick_model())") == "big"


def test_daily_quota_is_skipped_until_the_reset(tmp_path):
    health = tmp_path / "model_health.json"
    in_new_process(health, "aa._set_unavailable('big', aa._next_quota_reset())")
    hours = (json.loads(health.read_text())["big"]["unavailable_until"] - time.time()) / 3600
    assert 0 < hours <= 24.1
    assert in_new_process(health, "print(aa._pick_model())") == "medium"


def test_a_corrupt_health_file_is_ignored(tmp_path):
    health = tmp_path / "model_health.json"
    health.write_text("{ not json")
    assert in_new_process(health, "print(aa._pick_model())") == "big"
