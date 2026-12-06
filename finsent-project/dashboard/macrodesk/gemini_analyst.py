"""The Macro Desk analyst on Google Gemini (CHAT_PROVIDER=gemini in the .env file).

Same system prompt, tools and chat events as the Claude analyst (analyst.py), but
here the dashboard runs the conversation loop itself: it streams Gemini's reply,
runs the tools Gemini asks for (in parallel), sends the results back, and repeats
until Gemini answers. Conversations are saved in dashboard/.chats/ so they can be
resumed, including Gemini's thought signatures, which it must see again on later
turns.
"""
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import DASHBOARD_DIR, agent_spec, settings, tools
from .analyst import (MessageText, Notice, TextDelta, ToolActivity, TurnEnd, Waiting, _custom_detail, strip_context,
                      with_context)

CHATS_DIR = DASHBOARD_DIR / ".chats"
MAX_TOOL_ROUNDS = 12            # after this many rounds of tool calls, Gemini must answer with what it has
THINKING_LEVELS = {"high": "HIGH", "medium": "MEDIUM", "low": "LOW"}
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
RETRY_DELAYS = [4, 8, 16, 30]   # seconds; the dashboard retries itself so the chat can say what's happening
REQUEST_TIMEOUT_MS = 180_000    # per request; a streamed answer normally finishes well inside this
SESSION_ID = re.compile(r"[A-Za-z0-9_-]{6,64}")
BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY"}


def make_client(api_key=None):
    """A google-genai client with a request timeout. Retries are done by GeminiAnalyst, visibly."""
    from google import genai
    from google.genai import types

    key = api_key or settings.gemini_api_key()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the .env file.")
    # Without a timeout a stalled stream (e.g. an overloaded model) would hang the chat forever.
    return genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1)))


def is_transient(err):
    """Worth retrying: rate limits, overloads and network hiccups (not bad requests or bad keys)."""
    code = getattr(err, "code", None)
    if isinstance(code, int):
        return code in RETRY_STATUSES
    name = type(err).__name__.lower()
    return isinstance(err, (TimeoutError, ConnectionError)) or "timeout" in name or "connect" in name


def error_message(err, model):
    """Plain-language explanation of a Gemini API error."""
    code = getattr(err, "code", None)
    detail = getattr(err, "message", None) or str(err)
    if not isinstance(code, int):
        return (f"Wallify couldn't reach Gemini ({type(err).__name__}: {detail}). "
                "Check the internet connection and try again.")
    if code == 429:
        return ("Wallify is out of requests for now: Gemini's rate limit or quota for your API key was reached (429). "
                "Wait a minute and ask again. Free-tier keys allow only a few requests per minute and per day, "
                "and one answer can take several.")
    if code in (500, 503, 504):
        return (f"Wallify couldn't get through: Gemini is overloaded or unavailable right now ({code}). Try again "
                "in a minute, or set CHAT_MODEL to another Gemini model in the .env file.")
    if code in (401, 403):
        return f"Gemini rejected the API key ({code}), so Wallify can't answer. Check GEMINI_API_KEY in the .env file."
    if code == 404:
        return f"Gemini doesn't recognise the model {model!r} (404). Check CHAT_MODEL in the .env file."
    return f"Wallify hit an error from Gemini ({code}): {detail}"


def _finish_name(reason):
    return getattr(reason, "name", None) or (str(reason).split(".")[-1] if reason else None)


class GeminiAnalyst:
    provider = "gemini"

    def __init__(self, client, model=None, run_tool=tools.run, chats_dir=None, fallback_model=None):
        self.client = client
        self.model = model or settings.chat_model("gemini")
        self.fallback_model = fallback_model      # used when the main model is out of quota or overloaded
        self.run_tool = run_tool
        self.chats_dir = Path(chats_dir or CHATS_DIR)
        self.no_thinking = set()                  # models that rejected a thinking level

    # conversations (local files) ---------------------------------------------

    def _path(self, session_id):
        if not SESSION_ID.fullmatch(str(session_id)):
            raise ValueError(f"Not a conversation id: {session_id!r}")
        return self.chats_dir / f"{session_id}.json"

    def _load(self, session_id):
        return json.loads(self._path(session_id).read_text(encoding="utf-8"))

    def _save(self, data):
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(data["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def new_session(self, title="Macro Desk chat", effort=None, budget_usd=None):
        """Start a conversation. Gemini has no server-side spending cap, so budget_usd is ignored."""
        session_id = "gem_" + uuid.uuid4().hex[:16]
        self._save({"id": session_id, "title": title[:120], "model": self.model,
                    "effort": effort or agent_spec.DEFAULT_EFFORT,
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "history": [], "usage": {"input_tokens": 0, "output_tokens": 0}})
        return session_id

    def session_info(self, session_id):
        data = self._load(session_id)
        return {"status": "idle", "title": data.get("title", ""), "cost_usd": None, "budget_usd": None,
                "tokens": data.get("usage"), "model": data.get("model")}

    def console_url(self, session_id):
        return None

    def transcript(self, session_id):
        """Rebuild the conversation for display: [{"role", "text", "tools"}]."""
        from google.genai import types

        turns = []
        for raw in self._load(session_id)["history"]:
            content = types.Content.model_validate(raw)
            parts = content.parts or []
            if content.role == "user":
                text = "".join(p.text for p in parts if p.text)
                if text:            # (user turns that only carry tool results aren't shown)
                    turns.append({"role": "user", "text": strip_context(text), "tools": []})
                continue
            if not turns or turns[-1]["role"] != "assistant":
                turns.append({"role": "assistant", "text": "", "tools": []})
            text = "".join(p.text for p in parts if p.text and not p.thought)
            if text:
                turns[-1]["text"] = f"{turns[-1]['text']}\n\n{text}".strip()
            for p in parts:
                if p.function_call:
                    t = tools.get(p.function_call.name)
                    turns[-1]["tools"].append({"label": t.label if t else p.function_call.name,
                                               "detail": _custom_detail(dict(p.function_call.args or {}))})
        return turns

    # one turn ----------------------------------------------------------------

    def _config(self, effort, model, allow_tools=True):
        from google.genai import types

        declarations = [types.FunctionDeclaration(name=t.name, description=t.description,
                                                  parameters_json_schema=t.input_schema)
                        for t in tools.all_tools().values()]
        config = types.GenerateContentConfig(
            system_instruction=agent_spec.system_prompt("read_web_page (trusted sites only)",
                                                        engine=f"Google Gemini ({model})"),
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if model not in self.no_thinking:
            level = THINKING_LEVELS.get(effort or agent_spec.DEFAULT_EFFORT, "HIGH")
            config.thinking_config = types.ThinkingConfig(thinking_level=level)
        if not allow_tools:   # make Gemini answer in text
            config.tool_config = types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="NONE"))
        return config

    def _stream(self, model, contents, config):
        from google.genai import errors

        try:
            yield from self.client.models.generate_content_stream(model=model, contents=contents, config=config)
        except errors.ClientError as err:
            # A model that doesn't take a thinking level rejects the request before streaming anything.
            if err.code == 400 and "think" in str(err).lower() and config.thinking_config is not None:
                self.no_thinking.add(model)
                config.thinking_config = None
                yield from self.client.models.generate_content_stream(model=model, contents=contents, config=config)
            else:
                raise

    @staticmethod
    def _visible_to(model, history, owners):
        """History as one model may see it: thought signatures are only valid for the model that made them."""
        def strip(content):
            parts = [p.model_copy(update={"thought_signature": None}) for p in (content.parts or [])]
            return content.model_copy(update={"parts": parts})
        return [c if owner in ("user", model) else strip(c) for c, owner in zip(history, owners)]

    def ask(self, session_id, text):
        """Send a user message and yield UI events until Wallify has answered.

        The turn runs on the main model; if that one is out of quota or keeps failing with
        overload errors, it restarts on the backup model (fallback_model), if one is set.
        """
        from google.genai import types

        data = self._load(session_id)
        history = [types.Content.model_validate(c) for c in data["history"]]
        owners = list(data.get("owners") or [])
        if len(owners) != len(history):     # conversations saved before owners were recorded
            owners = ["user" if c.role == "user" else data.get("model", self.model) for c in history]
        usage = data.setdefault("usage", {"input_tokens": 0, "output_tokens": 0})
        question = types.Content(role="user", parts=[types.Part.from_text(text=with_context(text))])
        models = [self.model] + ([self.fallback_model] if self.fallback_model not in (None, "", self.model) else [])
        for k, model in enumerate(models):
            outcome = yield from self._turn(session_id, model, self._visible_to(model, history, owners), question,
                                            data.get("effort"), usage, has_backup=k + 1 < len(models))
            if outcome == "switch":
                yield Waiting(f"Wallify is switching to its backup model ({models[k + 1]})...")
                continue
            if outcome is None:             # failed or declined: reported already, and nothing is saved
                return
            new_contents, new_owners = outcome
            data["history"] = [c.model_dump(mode="json", exclude_none=True) for c in history + new_contents]
            data["owners"] = owners + new_owners
            data["usage"] = usage
            self._save(data)
            yield TurnEnd("end_turn", {"tokens": dict(usage), "model": model})
            return

    def _turn(self, session_id, model, base, question, effort, usage, has_backup):
        """One attempt at a turn on one model. Returns (new contents, their owners), "switch" or None."""
        from google.genai import errors, types

        contents = base + [question]
        new, new_owners = [question], ["user"]
        retried_malformed = False
        round_no = 0
        while True:
            round_no += 1
            if round_no > MAX_TOOL_ROUNDS + 2:   # still calling tools after they were switched off: give up
                yield Notice("warning", "Wallify kept asking for tools, so the dashboard stopped this answer. "
                                        "Try a narrower question.")
                yield TurnEnd("tool_limit", {"tokens": usage})
                return None
            config = self._config(effort, model, allow_tools=round_no <= MAX_TOOL_ROUNDS)
            message_id = f"{session_id}-{len(contents)}"
            for attempt in range(len(RETRY_DELAYS) + 1):
                parts, calls, answer, finish, last_usage, blocked = [], [], "", None, None, None
                yield Waiting("Wallify is thinking..." if round_no == 1 else "Wallify is reading the results...")
                try:
                    for chunk in self._stream(model, contents, config):
                        last_usage = chunk.usage_metadata or last_usage
                        feedback = getattr(chunk, "prompt_feedback", None)
                        if feedback is not None and getattr(feedback, "block_reason", None):
                            blocked = _finish_name(feedback.block_reason)
                        candidate = chunk.candidates[0] if chunk.candidates else None
                        if candidate is None:
                            continue
                        finish = candidate.finish_reason or finish
                        for part in (candidate.content.parts if candidate.content and candidate.content.parts else []):
                            parts.append(part)
                            if part.function_call:
                                calls.append(part.function_call)
                            elif part.text and not part.thought:
                                answer += part.text
                                yield TextDelta(message_id, answer)
                    break
                except Exception as err:
                    # Retry only if nothing has streamed yet (a retry after partial output would duplicate it).
                    transient = is_transient(err) and not parts
                    code = getattr(err, "code", None)
                    if transient and has_backup and (code == 429 or attempt >= 1):
                        return "switch"     # out of quota, or still busy after one retry: use the backup model
                    if transient and attempt < len(RETRY_DELAYS):
                        delay = RETRY_DELAYS[attempt]
                        yield Waiting(f"Wallify is retrying in {delay}s: the model is busy ({code or type(err).__name__}), "
                                      f"attempt {attempt + 2} of {len(RETRY_DELAYS) + 1}...")
                        time.sleep(delay)
                        continue
                    if not isinstance(err, errors.APIError) and not is_transient(err):
                        raise
                    yield Notice("error", error_message(err, model))
                    yield TurnEnd("error")
                    return None     # nothing from the failed turn is saved, so the conversation stays consistent
            if last_usage is not None:
                usage["input_tokens"] += last_usage.prompt_token_count or 0
                usage["output_tokens"] += (last_usage.candidates_token_count or 0) + (last_usage.thoughts_token_count or 0)
            if answer:
                yield MessageText(message_id, answer)
            finish_name = _finish_name(finish)
            if blocked or (finish_name in BLOCKED and not answer and not calls):
                yield Notice("warning", f"Wallify can't answer this one: the model declined it ({blocked or finish_name}).")
                yield TurnEnd("refusal", {"tokens": usage})
                return None
            if finish_name == "MALFORMED_FUNCTION_CALL" and not calls and not retried_malformed:
                retried_malformed = True    # Gemini occasionally garbles a tool call; one retry usually fixes it
                continue
            if parts:
                content = types.Content(role="model", parts=parts)
                contents.append(content)
                new.append(content)
                new_owners.append(model)
            if not calls:
                if finish_name == "MAX_TOKENS":
                    yield Notice("warning", "Wallify's answer was cut off at the model's output limit.")
                elif not answer:
                    yield Notice("warning", "Wallify came back without an answer. Try rephrasing the question.")
                return new, new_owners
            results = yield from self._run_calls(calls, contents)
            new.append(results)
            new_owners.append("user")

    def _run_calls(self, calls, contents):
        """Run the requested tools in parallel, add their results to the conversation and return them."""
        from google.genai import types

        ids = [c.id or f"call-{len(contents)}-{k}" for k, c in enumerate(calls)]
        args = [dict(c.args or {}) for c in calls]
        for c, cid, a in zip(calls, ids, args):
            t = tools.get(c.name)
            yield ToolActivity(cid, c.name, t.label if t else c.name, _custom_detail(a))
        with ThreadPoolExecutor(max_workers=min(8, len(calls))) as pool:
            results = list(pool.map(lambda pair: self.run_tool(*pair), [(c.name, a) for c, a in zip(calls, args)]))
        response_parts = []
        for c, cid, a, (text, is_error) in zip(calls, ids, args, results):
            t = tools.get(c.name)
            yield ToolActivity(cid, c.name, t.label if t else c.name, _custom_detail(a), "error" if is_error else "done")
            try:
                payload = json.loads(text)
            except ValueError:
                payload = text
            if is_error:
                response = {"error": payload.get("error", payload) if isinstance(payload, dict) else payload}
            else:
                response = {"result": payload}
            response_parts.append(types.Part.from_function_response(name=c.name, response=response, id=c.id))
        results = types.Content(role="user", parts=response_parts)
        contents.append(results)
        return results
