"""The analyst's tool registry and agent definition (no network, no API calls)."""
import json
import re
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from macrodesk import agent_spec, tools


def test_every_tool_has_a_valid_definition():
    defs = tools.definitions()
    assert len(defs) == len(tools.TOOLS) >= 10
    for d in defs:
        assert d["type"] == "custom"
        assert re.fullmatch(r"[a-z][a-z0-9_]{2,63}", d["name"])
        assert not d["name"].startswith(("mcp__", "ant__"))
        assert d["name"] not in {"bash", "read", "write", "edit", "glob", "grep", "web_fetch", "web_search"}
        assert len(d["description"]) > 80
        schema = d["input_schema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert set(schema["required"]) <= set(schema["properties"])


def test_tool_parameters_match_function_signatures():
    import inspect
    for t in tools.all_tools().values():
        params = inspect.signature(t.fn).parameters
        assert set(t.input_schema["properties"]) == set(params), t.name
        for name in t.input_schema["required"]:
            assert params[name].default is inspect.Parameter.empty, (t.name, name)


def test_run_reports_bad_input_as_error_without_raising():
    text, is_error = tools.run("nope", {})
    assert is_error and "Unknown tool" in text
    text, is_error = tools.run("get_rate_decisions", {"bank": "XYZ"})
    assert is_error and "Unknown central bank" in json.loads(text)["error"]
    text, is_error = tools.run("get_policy_rates", {"bogus": 1})
    assert is_error and "Unexpected argument" in text
    text, is_error = tools.run("score_policy_stance", {"text": "   "})
    assert is_error


def test_run_returns_compact_json_for_a_local_tool():
    text, is_error = tools.run("score_policy_stance", {"text": "The Bank decided to raise Bank Rate by 25 basis points."})
    assert not is_error
    result = json.loads(text)
    assert result["decision"] == "hike" and result["label"] == "Hawkish"
    assert "sentences" not in result


def test_clean_makes_values_json_friendly():
    raw = {"a": np.float64(1.234567), "b": np.int64(3), "c": float("nan"), "d": pd.Timestamp("2026-12-05"),
           "e": datetime(2026, 12, 5, 14, 30), "f": date(2026, 1, 2), "g": [np.bool_(True)]}
    assert tools._clean(raw) == {"a": 1.2346, "b": 3, "c": None, "d": "2026-12-05", "e": "2026-12-05T14:30",
                                 "f": "2026-01-02", "g": [True]}


def test_web_domain_list_respects_api_rules():
    domains = agent_spec.WEB_DOMAINS
    assert 1 <= len(domains) <= 64
    assert len(set(domains)) == len(domains)
    for d in domains:
        assert re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+", d), d
        assert not d.startswith("www.")


def test_agent_params_shape():
    p = agent_spec.agent_params()
    assert p["model"] == {"id": "claude-opus-5-5", "effort": "high"}
    toolset = p["tools"][0]
    assert toolset["type"] == "agent_toolset_20260401"
    assert toolset["default_config"]["enabled"] is False
    assert [c["name"] for c in toolset["configs"]] == ["web_search", "web_fetch"]
    custom = [t["name"] for t in p["tools"][1:]]
    assert custom == list(tools.TOOLS)
    hosts = agent_spec.environment_params()["config"]["networking"]["allowed_hosts"]
    assert "federalreserve.gov" in hosts and "*.federalreserve.gov" in hosts


def test_spec_hash_is_stable_and_tracks_definition_changes(monkeypatch):
    base = agent_spec.spec_hash()
    assert base == agent_spec.spec_hash()
    monkeypatch.setattr(agent_spec, "SYSTEM_PROMPT", agent_spec.SYSTEM_PROMPT + "x")
    assert agent_spec.spec_hash() != base


def test_web_tools_are_only_for_providers_without_their_own():
    assert "read_web_page" in tools.all_tools() and "read_web_page" not in tools.TOOLS
    assert "read_web_page" not in [d["name"] for d in tools.definitions()]      # Claude uses web_fetch instead
    t = tools.get("read_web_page")
    assert t.input_schema["required"] == ["url"] and len(t.description) > 80


class FakePage:
    def __init__(self, url, html, kind="text/html; charset=utf-8"):
        self.url, self.text, self.headers = url, html, {"content-type": kind}


def test_read_web_page_extracts_text_from_trusted_sites(monkeypatch):
    html = ("<html><head><title>Federal Reserve issues FOMC statement</title><style>p{}</style></head><body>"
            "<nav>Menu Home</nav><h1>Statement</h1><p>The Committee decided to maintain the target range.</p>"
            "<script>track()</script><p>Inflation remains elevated.</p></body></html>")
    url = "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm"
    monkeypatch.setattr(tools.http, "get", lambda u, **kw: FakePage(u, html))
    text, is_error = tools.run("read_web_page", {"url": url})
    result = json.loads(text)
    assert not is_error
    assert result["title"] == "Federal Reserve issues FOMC statement"
    assert "maintain the target range" in result["text"] and "Inflation remains elevated" in result["text"]
    assert "track()" not in result["text"] and "Menu Home" not in result["text"]


@pytest.mark.parametrize("url, final, kind, message", [
    ("https://evil.example.com/x", None, "text/html", "trusted sites"),
    ("file:///etc/passwd", None, "text/html", "trusted sites"),
    ("https://www.ecb.europa.eu/a", "https://tracker.example.net/a", "text/html", "redirected"),
    ("https://www.mas.gov.sg/statement.pdf", None, "application/pdf", "PDF"),
])
def test_read_web_page_refuses_other_sites_redirects_and_pdfs(monkeypatch, url, final, kind, message):
    monkeypatch.setattr(tools.http, "get", lambda u, **kw: FakePage(final or u, "<p>x</p>", kind))
    text, is_error = tools.run("read_web_page", {"url": url})
    assert is_error and message in json.loads(text)["error"]


def test_allowed_site_matches_domains_and_subdomains_only():
    assert tools.allowed_site("www.federalreserve.gov") and tools.allowed_site("federalreserve.gov")
    assert not tools.allowed_site("federalreserve.gov.evil.com") and not tools.allowed_site("notreuters.com")
