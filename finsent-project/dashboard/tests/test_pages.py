"""Render pages headlessly with Streamlit's AppTest, with network-bound pieces replaced by fakes."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from macrodesk import agent_spec, analyst, policy_rates
from macrodesk.analyst import MessageText, Notice, TextDelta, ToolActivity, TurnEnd

VIEWS = Path(__file__).resolve().parents[1] / "views"


def app(name):
    return AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=120)


def no_exceptions(at):
    assert not at.exception, [e.value for e in at.exception]


def test_research_page_renders_from_local_results():
    at = app("research")
    at.run()
    no_exceptions(at)
    assert len(at.metric) == 4
    assert at.metric[0].label == "FinBERT, 200 labels"


# --------------------------------------------------------------------------- AI analyst page

def test_analyst_page_explains_how_to_add_a_key(monkeypatch):
    monkeypatch.setattr(analyst, "has_credentials", lambda: False)
    at = app("analyst")
    at.run()
    no_exceptions(at)
    assert "API key" in at.warning[0].value


def test_analyst_page_offers_setup_when_not_configured(monkeypatch):
    monkeypatch.setattr(analyst, "has_credentials", lambda: True)
    monkeypatch.setattr(analyst, "load_config", lambda: None)
    at = app("analyst")
    at.run()
    no_exceptions(at)
    assert any(b.label == "Set up the analyst" for b in at.button)


def test_analyst_chat_streams_an_answer(monkeypatch, tmp_path):
    cfg = analyst.AgentConfig(agent_id="agent_1", environment_id="env_1", agent_version=3,
                              spec_hash=agent_spec.spec_hash())
    asked = []

    def fake_ask(self, session_id, text):
        asked.append((session_id, text))
        yield TextDelta("m1", "The Fed is")
        yield ToolActivity("t1", "get_policy_rates", "Checking central bank policy rates", "FED")
        yield ToolActivity("t1", "get_policy_rates", "Checking central bank policy rates", "FED", "done")
        yield MessageText("m1", "The Fed is at **3.875%** (mid-point), costing $0 to check.")
        yield Notice("info", "Just so you know.")
        yield TurnEnd("end_turn")

    monkeypatch.setattr(analyst, "has_credentials", lambda: True)
    monkeypatch.setattr(analyst, "load_config", lambda: cfg)
    monkeypatch.setattr(analyst, "make_client", lambda: object())
    monkeypatch.setattr(analyst, "SESSIONS_PATH", tmp_path / "sessions.json")
    monkeypatch.setattr(analyst.Analyst, "ask", fake_ask)
    monkeypatch.setattr(analyst.Analyst, "new_session", lambda self, **kw: "sesn_42")
    monkeypatch.setattr(analyst.Analyst, "session_info",
                        lambda self, sid: {"status": "idle", "title": "", "cost_usd": 0.12, "budget_usd": 2.0})

    at = app("analyst")
    at.run()
    no_exceptions(at)
    assert len(at.button) >= len(["suggestions"])                 # suggestion buttons on an empty chat
    at.chat_input[0].set_value("Where is the Fed?").run()
    no_exceptions(at)
    assert asked == [("sesn_42", "Where is the Fed?")]
    roles = [m.name for m in at.chat_message]
    assert roles == ["user", "assistant"]
    answer = at.chat_message[1].markdown[-1].value
    assert "3.875%" in answer and "\\$0" in answer                # '$' escaped so it isn't read as LaTeX
    assert at.info[0].value == "Just so you know."
    assert analyst.recent_sessions()[0]["id"] == "sesn_42"
    assert at.session_state["chat_turns"][1]["tools"] == [
        {"label": "Checking central bank policy rates", "detail": "FED"}]


# --------------------------------------------------------------------------- central bank tracker (offline)

@pytest.fixture
def synthetic_rates(monkeypatch):
    idx = pd.date_range("2023-01-01", "2026-12-01", freq="D")
    us = pd.Series(5.375, index=idx)
    us[idx >= "2024-09-19"] = 4.875
    us[idx >= "2026-09-17"] = 5.125
    xm = pd.Series(3.0, index=idx)
    xm[idx >= "2026-06-17"] = 2.75
    rates = pd.DataFrame({"US": us, "XM": xm, "JP": 0.5})
    monkeypatch.setattr(policy_rates, "daily_rates", lambda *a, **k: rates.copy())
    return rates


def test_policy_board_and_stance_lab_render(synthetic_rates):
    at = app("central_banks")
    at.run()
    no_exceptions(at)
    assert at.metric[0].label == "Hikes, last 90 days" and at.metric[0].value == "1"
    assert len(at.dataframe) == 1

    at.segmented_control[0].set_value("Rate paths").run()
    no_exceptions(at)

    at.segmented_control[0].set_value("Stance lab").run()
    at.text_area[0].set_value("The Committee decided to raise the target range by 25 basis points.").run()
    no_exceptions(at)
    assert at.metric[0].value == "+1.00" and at.metric[1].value == "Hike"
    at.text_area[1].set_value("The Committee decided to maintain the target range. Inflation remains elevated.")
    at.text_area[2].set_value("The Committee decided to lower the target range. Downside risks have risen.").run()
    no_exceptions(at)
    assert at.metric[-1].delta == "towards dovish"


# --------------------------------------------------------------------------- AI analyst page on Gemini

def test_gemini_page_asks_for_a_key(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "gemini")
    at = app("analyst")
    at.run()
    no_exceptions(at)
    assert "Gemini API key" in at.warning[0].value


def test_gemini_chat_streams_an_answer(monkeypatch, tmp_path):
    from macrodesk import gemini_analyst

    monkeypatch.setenv("CHAT_PROVIDER", "gemini")
    monkeypatch.setenv("CHAT_MODEL", "gemini-3.7-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini_analyst, "make_client", lambda key: object())
    monkeypatch.setattr(analyst, "SESSIONS_PATH", tmp_path / "sessions.json")
    created = []

    def fake_new_session(self, title="", effort=None, budget_usd=None):
        created.append((title, effort, budget_usd))
        return "gem_0123456789abcdef"

    def fake_ask(self, session_id, text):
        yield ToolActivity("c1", "get_market_snapshot", "Checking market prices", "Rates")
        yield ToolActivity("c1", "get_market_snapshot", "Checking market prices", "Rates", "done")
        yield MessageText("m1", "The 10Y is at 5.02%.")
        yield TurnEnd("end_turn", {"tokens": {"input_tokens": 900, "output_tokens": 50}})

    monkeypatch.setattr(gemini_analyst.GeminiAnalyst, "new_session", fake_new_session)
    monkeypatch.setattr(gemini_analyst.GeminiAnalyst, "ask", fake_ask)
    monkeypatch.setattr(gemini_analyst.GeminiAnalyst, "session_info",
                        lambda self, sid: {"tokens": {"input_tokens": 900, "output_tokens": 50}})

    at = app("analyst")
    at.run()
    no_exceptions(at)
    assert any("gemini-3.7-flash" in str(h.proto.body) for h in at.get("html"))   # in the page header
    assert not any("Spending cap" in n.label for n in at.number_input)     # no budget control for Gemini
    at.chat_input[0].set_value("Where are yields?").run()
    no_exceptions(at)
    assert created == [("Where are yields?", "medium", None)]    # Balanced is the default depth
    assert at.chat_message[1].markdown[-1].value == "The 10Y is at 5.02%."
    assert analyst.recent_sessions("gemini")[0]["id"] == "gem_0123456789abcdef"
    assert analyst.recent_sessions("anthropic") == []
