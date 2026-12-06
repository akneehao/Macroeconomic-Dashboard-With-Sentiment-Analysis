"""The Managed Agents client, driven by a fake client that replays event streams.

No API key or network: these check that the dashboard answers custom tool calls,
declines paused web calls, survives a dropped stream, and keeps the setup state.
"""
import json
from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest

from macrodesk import agent_spec, analyst, settings
from macrodesk.analyst import MessageText, Notice, TextDelta, ToolActivity, TurnEnd


# --------------------------------------------------------------------------- fakes

def text_block(text):
    return NS(type="text", text=text)


def delta(event_id, text):
    return NS(type="event_delta", event_id=event_id, delta=NS(index=0, content=NS(type="text", text=text)))


def message(event_id, text):
    return NS(type="agent.message", id=event_id, content=[text_block(text)])


def custom_call(event_id, name, tool_input):
    return NS(type="agent.custom_tool_use", id=event_id, name=name, input=tool_input)


def idle(event_id, reason, event_ids=None):
    return NS(type="session.status_idle", id=event_id, stop_reason=NS(type=reason, event_ids=event_ids or []))


class FakeStream:
    def __init__(self, events, fail_after=None):
        self.events, self.fail_after, self.closed = list(events), fail_after, False

    def __iter__(self):
        for k, ev in enumerate(self.events):
            if self.fail_after is not None and k == self.fail_after:
                raise ConnectionError("stream dropped")
            yield ev

    def close(self):
        self.closed = True


class FakeEvents:
    def __init__(self, streams, history=()):
        self.streams = list(streams)
        self.history = list(history)
        self.sent = []

    def stream(self, session_id, event_deltas=None):
        assert event_deltas == ["agent.message"]
        return self.streams.pop(0)

    def send(self, session_id, events):
        self.sent.append(events)
        return NS(data=[NS(id=f"sevt_sent_{len(self.sent)}", type=events[0]["type"])])

    def list(self, session_id, order="asc"):
        return list(self.history)


class FakeSessions:
    def __init__(self, events, status="idle"):
        self.events, self.status, self.created = events, status, []

    def create(self, **kwargs):
        self.created.append(kwargs)
        return NS(id="sesn_test")

    def retrieve(self, session_id):
        return NS(status=self.status, title="t", usage=NS(list_cost=NS(amount="37", currency="USD")),
                  budget=NS(max_list_cost=NS(amount="200", currency="USD")))


def make(streams, history=(), status="idle", run_tool=None):
    events = FakeEvents(streams, history)
    client = NS(beta=NS(sessions=FakeSessions(events, status)))
    cfg = analyst.AgentConfig(agent_id="agent_1", environment_id="env_1")
    a = analyst.Analyst(client, cfg, run_tool=run_tool or (lambda name, args: (json.dumps({"ok": name}), False)))
    return a, events, client


# --------------------------------------------------------------------------- one turn

def test_streams_text_runs_custom_tools_and_finishes():
    calls = []

    def run_tool(name, args):
        calls.append((name, args))
        return json.dumps({"rate": 3.875}), False

    stream = FakeStream([
        delta("m1", "Let me "), delta("m1", "check."), message("m1", "Let me check."),
        custom_call("t1", "get_policy_rates", {"banks": ["FED"]}),
        custom_call("t2", "get_market_snapshot", {}),
        idle("i1", "requires_action", ["t1", "t2"]),
        message("m2", "The Fed is at 3.875%."),
        idle("i2", "end_turn"),
    ])
    a, events, _ = make([stream], run_tool=run_tool)
    out = list(a.ask("sesn_test", "Where is the Fed?"))

    texts = [e.text for e in out if isinstance(e, TextDelta)]
    assert texts == ["Let me ", "Let me check."]                 # previews accumulate
    assert [e.text for e in out if isinstance(e, MessageText)] == ["Let me check.", "The Fed is at 3.875%."]
    statuses = [(e.call_id, e.status) for e in out if isinstance(e, ToolActivity)]
    assert ("t1", "running") in statuses and ("t1", "done") in statuses and ("t2", "done") in statuses
    assert isinstance(out[-1], TurnEnd) and out[-1].stop_reason == "end_turn"
    assert stream.closed

    user_msg = events.sent[0][0]
    assert user_msg["type"] == "user.message"
    assert user_msg["content"][0]["text"].startswith(analyst.CONTEXT_PREFIX)
    assert user_msg["content"][0]["text"].endswith("Where is the Fed?")
    results = events.sent[1]                                    # both results go back in one request
    assert sorted(r["custom_tool_use_id"] for r in results) == ["t1", "t2"]
    assert all(r["type"] == "user.custom_tool_result" and r["is_error"] is False for r in results)
    assert sorted(c[0] for c in calls) == ["get_market_snapshot", "get_policy_rates"]


def test_failed_tool_is_sent_back_as_error():
    stream = FakeStream([custom_call("t1", "get_fred_series", {"series_id": "NOPE"}),
                         idle("i1", "requires_action", ["t1"]), idle("i2", "end_turn")])
    a, events, _ = make([stream], run_tool=lambda n, args: ('{"error": "no such series"}', True))
    out = list(a.ask("sesn_test", "x"))
    assert events.sent[1][0]["is_error"] is True
    assert any(isinstance(e, ToolActivity) and e.status == "error" for e in out)


def test_paused_web_call_is_declined_with_a_reason():
    ask = NS(type="agent.tool_use", id="w1", name="web_fetch", input={"url": "https://www.ft.com/x"},
             evaluated_permission="ask")
    stream = FakeStream([ask, idle("i1", "requires_action", ["w1"]), message("m1", "Done."), idle("i2", "end_turn")])
    a, events, _ = make([stream])
    out = list(a.ask("sesn_test", "x"))
    reply = events.sent[1][0]
    assert reply == {"type": "user.tool_confirmation", "tool_use_id": "w1", "result": "deny",
                     "deny_message": reply["deny_message"]}
    assert any(isinstance(e, ToolActivity) and e.status == "denied" for e in out)


def test_web_search_activity_is_reported_with_its_query():
    use = NS(type="agent.tool_use", id="w1", name="web_search", input={"query": "MAS October statement"},
             evaluated_permission="allow")
    result = NS(type="agent.tool_result", id="w2", tool_use_id="w1", is_error=False, content=[])
    stream = FakeStream([use, result, idle("i1", "end_turn")])
    a, _, _ = make([stream])
    acts = [e for e in a.ask("sesn_test", "x") if isinstance(e, ToolActivity)]
    assert [(a_.label, a_.detail, a_.status) for a_ in acts] == [
        ("Searching the web", "MAS October statement", "running"),
        ("Searching the web", "MAS October statement", "done")]


@pytest.mark.parametrize("reason, level", [("budget_reached", "warning"), ("refusal", "warning"),
                                           ("retries_exhausted", "error")])
def test_stop_reasons_become_notices(reason, level):
    a, _, _ = make([FakeStream([idle("i1", reason)])])
    out = list(a.ask("sesn_test", "x"))
    assert any(isinstance(e, Notice) and e.level == level for e in out)
    assert out[-1].stop_reason == reason


def test_reconnects_and_replays_missed_events_without_duplicates():
    first = FakeStream([message("m1", "Part one."), message("m2", "Part two.")], fail_after=1)
    second = FakeStream([idle("i9", "end_turn")])
    history = [  # what the server recorded: an older turn, our message, then this turn's events
        NS(type="user.message", id="old", content=[text_block("earlier question")]),
        message("m0", "earlier answer"),
        NS(type="user.message", id="sevt_sent_1", content=[text_block("ignored")]),
        message("m1", "Part one."), message("m2", "Part two."),
    ]
    a, _, _ = make([first, second], history=history)
    out = list(a.ask("sesn_test", "x"))
    assert [e.text for e in out if isinstance(e, MessageText)] == ["Part one.", "Part two."]
    assert out[-1].stop_reason == "end_turn"
    assert first.closed and second.closed


def test_api_error_while_sending_results_reaches_the_caller():
    """An API error in a handler must not be mistaken for a dropped stream (which would hang the turn)."""
    stream = FakeStream([custom_call("t1", "get_policy_rates", {}), idle("i1", "requires_action", ["t1"]),
                         idle("i2", "end_turn")])
    a, fake, _ = make([stream])
    real_send = fake.send

    def send(session_id, events):
        if events[0]["type"] == "user.custom_tool_result":
            raise RuntimeError("400 invalid tool result")
        return real_send(session_id, events)

    fake.send = send
    with pytest.raises(RuntimeError, match="400"):
        list(a.ask("sesn_test", "x"))
    assert stream.closed


def test_unfinished_preview_is_withdrawn_at_request_end():
    stream = FakeStream([delta("m1", "Half a sen"), NS(type="span.model_request_end", id="s1"),
                         message("m2", "Full answer."), idle("i1", "end_turn")])
    a, _, _ = make([stream])
    texts = [(e.message_id, e.text) for e in a.ask("sesn_test", "x") if isinstance(e, MessageText)]
    assert texts == [("m1", ""), ("m2", "Full answer.")]


def test_leftover_tool_call_from_an_interrupted_turn_is_answered_first():
    history = [
        NS(type="user.message", id="u1", content=[text_block("q")]),
        custom_call("t1", "get_policy_rates", {}),
        idle("i1", "requires_action", ["t1"]),
    ]
    a, events, _ = make([FakeStream([idle("i2", "end_turn")])], history=history)
    out = list(a.ask("sesn_test", "next question"))
    assert events.sent[0][0]["type"] == "user.custom_tool_result"      # settled before the new message
    assert events.sent[0][0]["custom_tool_use_id"] == "t1"
    assert events.sent[1][0]["type"] == "user.message"
    assert any(isinstance(e, Notice) and e.level == "info" for e in out)


# --------------------------------------------------------------------------- sessions and transcript

def test_new_session_with_effort_override_and_budget():
    a, _, client = make([])
    a.new_session(title="Hello", effort="low", budget_usd=1.5)
    kwargs = client.beta.sessions.created[0]
    assert kwargs["agent"] == {"type": "agent_with_overrides", "id": "agent_1",
                               "model": {"id": settings.claude_model(), "effort": "low"}}
    assert kwargs["budget"] == {"type": "limit", "max_list_cost": {"amount": "150", "currency": "USD"}}
    a.new_session(effort=agent_spec.DEFAULT_EFFORT)
    assert client.beta.sessions.created[1]["agent"] == {"type": "agent", "id": "agent_1"}
    assert "budget" not in client.beta.sessions.created[1]


def test_session_info_converts_cents():
    a, _, _ = make([])
    assert a.session_info("s") == {"status": "idle", "title": "t", "cost_usd": 0.37, "budget_usd": 2.0}


def test_transcript_rebuilds_turns_and_strips_context():
    history = [
        NS(type="user.message", id="u1", content=[text_block(analyst.with_context("How is the STI?"))]),
        message("m1", "Checking."),
        custom_call("t1", "get_market_snapshot", {"groups": ["Equities"]}),
        NS(type="agent.tool_use", id="w1", name="web_search", input={"query": "STI today"}),
        message("m2", "Up 1%."),
    ]
    a, _, _ = make([], history=history)
    turns = a.transcript("s")
    assert turns[0] == {"role": "user", "text": "How is the STI?", "tools": []}
    assert turns[1]["text"] == "Checking.\n\nUp 1%."
    assert [t["label"] for t in turns[1]["tools"]] == ["Checking market prices", "web search"]


# --------------------------------------------------------------------------- setup

def bad_request(msg):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/agents")
    return anthropic.BadRequestError(msg, response=httpx2.Response(400, request=request), body=None)


def test_sync_agent_creates_then_updates_and_drops_refused_domains(tmp_path):
    path = tmp_path / "agent.json"
    refused = agent_spec.WEB_DOMAINS[3]
    attempts = []

    def create(**params):
        attempts.append(params)
        fetch = params["tools"][0]["configs"][1]["allowed_domains"]
        if refused in fetch:
            raise bad_request(f"tools.0.configs.1.allowed_domains.3: {refused} is not accessible to the crawler")
        return NS(id="agent_new", version=1)

    client = NS(beta=NS(environments=NS(create=lambda **kw: NS(id="env_new"), update=lambda *a, **kw: None),
                        agents=NS(create=create, update=lambda agent_id, **kw: NS(id=agent_id, version=2))))
    cfg = analyst.sync_agent(client, log=lambda *_: None, path=path)
    assert (cfg.agent_id, cfg.environment_id, cfg.agent_version) == ("agent_new", "env_new", 1)
    assert refused not in cfg.fetch_domains and refused in cfg.search_domains
    assert cfg.dropped_domains == [refused] and cfg.up_to_date
    assert len(attempts) == 2

    cfg2 = analyst.sync_agent(client, log=lambda *_: None, path=path)    # second run updates in place
    assert (cfg2.agent_id, cfg2.agent_version) == ("agent_new", 2)
    assert refused not in cfg2.fetch_domains
    assert analyst.load_config(path).agent_version == 2


def test_sync_agent_reraises_other_errors(tmp_path):
    def create(**params):
        raise bad_request("model: unknown model")
    client = NS(beta=NS(environments=NS(create=lambda **kw: NS(id="env"), update=None), agents=NS(create=create)))
    with pytest.raises(anthropic.BadRequestError):
        analyst.sync_agent(client, log=lambda *_: None, path=tmp_path / "a.json")
