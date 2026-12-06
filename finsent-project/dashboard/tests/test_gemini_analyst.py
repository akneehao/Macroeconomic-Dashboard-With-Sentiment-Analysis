"""The Gemini analyst loop, driven by a fake client that streams real google-genai objects."""
import json
from types import SimpleNamespace as NS

import pytest

types = pytest.importorskip("google.genai.types")
errors = pytest.importorskip("google.genai.errors")

from macrodesk import gemini_analyst  # noqa: E402
from macrodesk.analyst import MessageText, Notice, TextDelta, ToolActivity, TurnEnd  # noqa: E402


def chunk(*parts, finish=None, usage=(0, 0)):
    return NS(candidates=[NS(content=types.Content(role="model", parts=list(parts)), finish_reason=finish)],
              usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=usage[0],
                                                                        candidates_token_count=usage[1]),
              prompt_feedback=None)


def text(t):
    return types.Part(text=t)


def call(name, args, call_id, signature=None):
    return types.Part(function_call=types.FunctionCall(name=name, args=args, id=call_id), thought_signature=signature)


class FakeModels:
    def __init__(self, rounds):
        self.rounds, self.requests = list(rounds), []

    def generate_content_stream(self, model, contents, config):
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        step = self.rounds.pop(0)
        if isinstance(step, Exception):
            raise step
        yield from step


def make(rounds, tmp_path, run_tool=None, fallback=None):
    models = FakeModels(rounds)
    agent = gemini_analyst.GeminiAnalyst(NS(models=models), "gemini-test", chats_dir=tmp_path, fallback_model=fallback,
                                         run_tool=run_tool or (lambda name, args: (json.dumps({"ok": name}), False)))
    return agent, models


def test_plain_answer_streams_and_is_saved(tmp_path):
    agent, models = make([[chunk(text("The Fed ")), chunk(text("is on hold."), finish="STOP", usage=(100, 8))]], tmp_path)
    sid = agent.new_session(title="Fed?", effort="low")
    out = list(agent.ask(sid, "Where is the Fed?"))
    assert [e.text for e in out if isinstance(e, TextDelta)] == ["The Fed ", "The Fed is on hold."]
    assert [e.text for e in out if isinstance(e, MessageText)] == ["The Fed is on hold."]
    assert out[-1] == TurnEnd("end_turn", {"tokens": {"input_tokens": 100, "output_tokens": 8}, "model": "gemini-test"})
    from macrodesk.analyst import Waiting
    assert [e.text for e in out if isinstance(e, Waiting)] == ["Wallify is thinking..."]
    cfg = models.requests[0]["config"]
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert "read_web_page" in cfg.system_instruction
    names = {d.name for d in cfg.tools[0].function_declarations}
    assert {"get_policy_rates", "read_web_page", "compute_taylor_rule"} <= names
    assert agent.transcript(sid) == [{"role": "user", "text": "Where is the Fed?", "tools": []},
                                     {"role": "assistant", "text": "The Fed is on hold.", "tools": []}]


def test_tool_calls_run_in_parallel_and_results_go_back_with_ids(tmp_path):
    seen = []

    def run_tool(name, args):
        seen.append((name, args))
        return (json.dumps({"rate": 3.875}), False) if name == "get_policy_rates" else ('{"error": "bad"}', True)

    rounds = [
        [chunk(call("get_policy_rates", {"banks": ["FED"]}, "call_1", b"sig-1"),
               call("get_fred_series", {"series_id": "NOPE"}, "call_2"))],
        [chunk(text("At 3.875%."), finish="STOP")],
    ]
    agent, models = make(rounds, tmp_path, run_tool)
    sid = agent.new_session()
    out = list(agent.ask(sid, "Fed?"))
    acts = [(e.call_id, e.status) for e in out if isinstance(e, ToolActivity)]
    assert ("call_1", "running") in acts and ("call_1", "done") in acts and ("call_2", "error") in acts
    assert sorted(n for n, _ in seen) == ["get_fred_series", "get_policy_rates"]

    second = models.requests[1]["contents"]
    model_turn, results = second[-2], second[-1]
    assert model_turn.role == "model" and model_turn.parts[0].thought_signature == b"sig-1"   # signature kept
    responses = {p.function_response.id: p.function_response for p in results.parts}
    assert responses["call_1"].response == {"result": {"rate": 3.875}}
    assert responses["call_2"].response == {"error": "bad"}
    assert [e.text for e in out if isinstance(e, MessageText)] == ["At 3.875%."]


def test_history_survives_a_restart_with_signatures(tmp_path):
    agent, _ = make([[chunk(call("get_policy_rates", {}, "c1", b"\x00sig"))], [chunk(text("Done."))]], tmp_path)
    sid = agent.new_session()
    list(agent.ask(sid, "first"))
    # A new analyst object (as after a dashboard restart) continues the saved conversation.
    agent2, models2 = make([[chunk(text("Second answer."))]], tmp_path)
    out = list(agent2.ask(sid, "second"))
    history = models2.requests[0]["contents"]
    assert history[1].parts[0].thought_signature == b"\x00sig"
    assert history[-1].parts[0].text.endswith("second")
    turns = agent2.transcript(sid)
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]
    assert turns[1]["tools"][0]["label"] == "Checking central bank policy rates"
    assert isinstance(out[-1], TurnEnd) and out[-1].stop_reason == "end_turn"


def api_error(code):
    body = {"error": {"code": code, "message": "boom", "status": "X"}}
    return errors.ClientError(code, body) if code < 500 else errors.ServerError(code, body)


@pytest.mark.parametrize("code, phrase", [(429, "quota"), (503, "overloaded"), (403, "API key"), (404, "CHAT_MODEL")])
def test_api_errors_become_notices_and_the_turn_is_not_saved(tmp_path, monkeypatch, code, phrase):
    monkeypatch.setattr(gemini_analyst, "RETRY_DELAYS", [])        # no retries: fail straight away
    err = api_error(code)
    agent, _ = make([err], tmp_path)
    sid = agent.new_session()
    out = list(agent.ask(sid, "hello"))
    notice = next(e for e in out if isinstance(e, Notice))
    assert notice.level == "error" and phrase in notice.text
    assert out[-1].stop_reason == "error"
    assert json.loads((tmp_path / f"{sid}.json").read_text())["history"] == []


def test_tools_are_switched_off_after_too_many_rounds(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_analyst, "MAX_TOOL_ROUNDS", 2)
    rounds = [[chunk(call("get_policy_rates", {}, f"c{k}"))] for k in range(2)] + [[chunk(text("Final."))]]
    agent, models = make(rounds, tmp_path)
    out = list(agent.ask(agent.new_session(), "loop"))
    assert models.requests[2]["config"].tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.NONE
    assert [e.text for e in out if isinstance(e, MessageText)] == ["Final."]


def test_thinking_level_rejected_falls_back_without_thinking(tmp_path):
    bad = errors.ClientError(400, {"error": {"code": 400, "message": "thinking_level is not supported", "status": "X"}})
    agent, models = make([bad, [chunk(text("OK."))]], tmp_path)
    out = list(agent.ask(agent.new_session(), "hi"))
    assert [e.text for e in out if isinstance(e, MessageText)] == ["OK."]
    assert models.requests[1]["config"].thinking_config is None and "gemini-test" in agent.no_thinking


def test_blocked_answer_is_reported(tmp_path):
    agent, _ = make([[chunk(finish="SAFETY")]], tmp_path)
    out = list(agent.ask(agent.new_session(), "x"))
    assert any(isinstance(e, Notice) and "declined" in e.text for e in out)
    assert out[-1].stop_reason == "refusal"


def test_session_ids_are_validated(tmp_path):
    agent, _ = make([], tmp_path)
    with pytest.raises(ValueError):
        agent.transcript("../../etc/passwd")


def test_busy_model_is_retried_and_the_wait_is_shown(tmp_path, monkeypatch):
    from macrodesk.analyst import Waiting
    slept = []
    monkeypatch.setattr(gemini_analyst, "RETRY_DELAYS", [4, 8])
    monkeypatch.setattr(gemini_analyst.time, "sleep", slept.append)
    agent, models = make([api_error(503), api_error(429), [chunk(text("Back."))]], tmp_path)
    out = list(agent.ask(agent.new_session(), "hi"))
    waits = [e.text for e in out if isinstance(e, Waiting)]
    assert any("busy (503)" in w and "4s" in w for w in waits) and any("busy (429)" in w for w in waits)
    assert slept == [4, 8] and len(models.requests) == 3
    assert [e.text for e in out if isinstance(e, MessageText)] == ["Back."]


def test_bad_request_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_analyst.time, "sleep", lambda s: pytest.fail("should not retry"))
    agent, models = make([api_error(400)], tmp_path)
    out = list(agent.ask(agent.new_session(), "hi"))
    assert len(models.requests) == 1 and out[-1].stop_reason == "error"


def test_network_errors_count_as_transient():
    assert gemini_analyst.is_transient(TimeoutError()) and gemini_analyst.is_transient(api_error(503))
    assert not gemini_analyst.is_transient(api_error(400)) and not gemini_analyst.is_transient(ValueError())


# --------------------------------------------------------------------------- backup model

def test_quota_error_switches_to_the_backup_model_at_once(tmp_path, monkeypatch):
    from macrodesk.analyst import Waiting
    monkeypatch.setattr(gemini_analyst.time, "sleep", lambda s: pytest.fail("should switch, not wait"))
    agent, models = make([api_error(429), [chunk(text("From the backup."))]], tmp_path, fallback="gemini-backup")
    sid = agent.new_session()
    out = list(agent.ask(sid, "hi"))
    assert [r["model"] for r in models.requests] == ["gemini-test", "gemini-backup"]
    assert any(isinstance(e, Waiting) and "backup model (gemini-backup)" in e.text for e in out)
    assert out[-1].usage["model"] == "gemini-backup"
    saved = json.loads((tmp_path / f"{sid}.json").read_text())
    assert saved["owners"] == ["user", "gemini-backup"]


def test_overload_retries_once_then_switches(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(gemini_analyst.time, "sleep", slept.append)
    agent, models = make([api_error(503), api_error(503), [chunk(text("Backup answer."))]], tmp_path,
                         fallback="gemini-backup")
    out = list(agent.ask(agent.new_session(), "hi"))
    assert [r["model"] for r in models.requests] == ["gemini-test", "gemini-test", "gemini-backup"]
    assert slept == [gemini_analyst.RETRY_DELAYS[0]]
    assert [e.text for e in out if isinstance(e, MessageText)] == ["Backup answer."]


def test_signatures_are_only_sent_to_the_model_that_made_them(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_analyst.time, "sleep", lambda s: None)
    # Turn 1 on the main model leaves a signed function call in the history.
    agent, _ = make([[chunk(call("get_policy_rates", {}, "c1", b"main-sig"))], [chunk(text("Done."))]], tmp_path,
                    fallback="gemini-backup")
    sid = agent.new_session()
    list(agent.ask(sid, "first"))
    # Turn 2: the main model is out of quota, so the backup answers; it must not see the main model's signature.
    agent2, models2 = make([api_error(429), [chunk(text("Second."))]], tmp_path, fallback="gemini-backup")
    list(agent2.ask(sid, "second"))
    main_req, backup_req = models2.requests
    assert main_req["contents"][1].parts[0].thought_signature == b"main-sig"
    assert backup_req["contents"][1].parts[0].thought_signature is None
    saved = json.loads((tmp_path / f"{sid}.json").read_text())
    restored = types.Content.model_validate(saved["history"][1])
    assert restored.parts[0].thought_signature == b"main-sig"           # the saved history keeps it
    assert saved["owners"] == ["user", "gemini-test", "user", "gemini-test", "user", "gemini-backup"]


def test_without_a_backup_the_full_retry_schedule_is_used(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(gemini_analyst, "RETRY_DELAYS", [1, 2])
    monkeypatch.setattr(gemini_analyst.time, "sleep", slept.append)
    agent, models = make([api_error(429), api_error(429), [chunk(text("Finally."))]], tmp_path)
    out = list(agent.ask(agent.new_session(), "hi"))
    assert slept == [1, 2] and [e.text for e in out if isinstance(e, MessageText)] == ["Finally."]
