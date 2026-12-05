"""Up-to-date answers: the agent knows today's date, and web_search can ask for recent results."""

from datetime import datetime, timezone

import web_tools
from production_agent import ProductionAgent


class FakeDDGS:
    calls = []

    def text(self, query, **kw):
        FakeDDGS.calls.append(("text", query, kw))
        return [{"title": "Page", "href": "https://a.example", "body": "snippet"}]

    def news(self, query, **kw):
        FakeDDGS.calls.append(("news", query, kw))
        return [{"title": "Story", "url": "https://n.example", "body": "what happened",
                 "date": "2026-12-04T09:00:00+00:00", "source": "Daily Paper"}]


def test_recent_and_news_searches(monkeypatch):
    monkeypatch.setattr(web_tools, "DDGS", FakeDDGS)
    FakeDDGS.calls = []
    out = web_tools.web_search("election results", recent="week", news=True)
    assert FakeDDGS.calls[-1] == ("news", "election results", {"max_results": 5, "timelimit": "w"})
    assert "Published: 2026-12-04 · Daily Paper" in out and "https://n.example" in out
    web_tools.web_search("python docs", recent="nonsense")
    assert FakeDDGS.calls[-1][2]["timelimit"] is None             # unknown period = no filter


def test_the_agent_is_told_todays_date(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")             # no call is made
    agent = ProductionAgent()
    agent.tell_the_date()
    today = datetime.now(timezone.utc).strftime("%d %B %Y")
    assert today in agent.config.system_instruction
    agent.tell_the_date()                                         # a second run doesn't stack it twice
    assert agent.config.system_instruction.count("Today is") == 1
