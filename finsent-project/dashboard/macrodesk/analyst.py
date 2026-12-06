"""Client for the Macro Desk analyst, a Claude Managed Agent.

Anthropic runs the agent loop; the dashboard opens a session per conversation,
sends the user's message, streams events back, and runs the analyst's custom
tools (tools.py) locally whenever the agent asks for one. Web search and web
fetch run on Anthropic's side.

    setup:   sync_agent(client)          -> creates/updates the environment and agent, saves IDs
    chat:    analyst = Analyst(client, cfg)
             sid = analyst.new_session()
             for event in analyst.ask(sid, "How hawkish was the last FOMC statement?"):
                 ...                     # TextDelta, MessageText, ToolActivity, TurnEnd, Notice
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import DASHBOARD_DIR, agent_spec, settings, tools

CONFIG_PATH = DASHBOARD_DIR / ".agent.json"
SESSIONS_PATH = DASHBOARD_DIR / ".chat_sessions.json"   # recent conversations, for the Resume menu
TURN_TIMEOUT_S = 15 * 60          # hard wall-clock cap on one answer
MAX_RECONNECTS = 3
CONTEXT_PREFIX = "[Dashboard context:"
APP_METADATA = {"app": "finsent-macro-desk"}
EFFORT_LEVELS = {"Thorough": "high", "Balanced": "medium", "Quick": "low"}


# --------------------------------------------------------------------------- configuration

def make_client():
    """An Anthropic client from the environment (ANTHROPIC_API_KEY, or an `ant auth login` profile)."""
    import anthropic

    return anthropic.Anthropic()


def has_credentials():
    """Cheap check for whether a client could authenticate (doesn't call the API)."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


@dataclass
class AgentConfig:
    agent_id: str
    environment_id: str
    agent_version: int | None = None
    spec_hash: str = ""
    synced_at: str = ""
    search_domains: list = field(default_factory=list)   # domains the API accepted (some can be refused)
    fetch_domains: list = field(default_factory=list)
    dropped_domains: list = field(default_factory=list)

    @property
    def up_to_date(self):
        return self.spec_hash == agent_spec.spec_hash()


def load_config(path=CONFIG_PATH):
    if not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = AgentConfig.__dataclass_fields__
    return AgentConfig(**{k: v for k, v in data.items() if k in known})


def save_config(cfg, path=CONFIG_PATH):
    Path(path).write_text(json.dumps(cfg.__dict__, indent=2), encoding="utf-8")


def recent_sessions(provider=None, path=None):
    """Recently used conversations, newest first: [{"id", "title", "created", "provider"}].

    With a provider, only that provider's conversations (older entries without one are Claude's).
    """
    try:
        items = json.loads(Path(path or SESSIONS_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [s for s in items if provider is None or s.get("provider", "anthropic") == provider]


def remember_session(session_id, title, provider="anthropic", path=None):
    items = [s for s in recent_sessions(path=path) if s["id"] != session_id]
    items.insert(0, {"id": session_id, "title": title[:80], "provider": provider,
                     "created": datetime.now().isoformat(timespec="minutes")})
    Path(path or SESSIONS_PATH).write_text(json.dumps(items[:30], indent=2), encoding="utf-8")


REFUSED_DOMAIN = re.compile(r"configs\.(\d+)\.allowed_domains\.(\d+)|allowed_domains\.(\d+)")


def sync_agent(client, log=print, path=CONFIG_PATH):
    """Create the environment and agent on first run; afterwards update them in place.

    An update that changes the definition makes a new agent version; new chat
    sessions use the latest. If the API refuses a domain in a web tool's allow-list
    (for example a site Anthropic's crawler can't access), that domain is dropped
    for that tool and the call retried.
    """
    import anthropic

    cfg = load_config(path)
    env_params = agent_spec.environment_params()
    if cfg and cfg.environment_id:
        client.beta.environments.update(cfg.environment_id, **env_params)
        environment_id = cfg.environment_id
        log(f"Updated environment {environment_id}")
    else:
        environment_id = client.beta.environments.create(**env_params).id
        log(f"Created environment {environment_id}")

    search = list(cfg.search_domains) if cfg and cfg.search_domains else list(agent_spec.WEB_DOMAINS)
    fetch = list(cfg.fetch_domains) if cfg and cfg.fetch_domains else list(agent_spec.WEB_DOMAINS)
    dropped = list(cfg.dropped_domains) if cfg else []
    for _ in range(40):
        params = agent_spec.agent_params(search_domains=search, fetch_domains=fetch)
        try:
            if cfg and cfg.agent_id:
                agent = client.beta.agents.update(cfg.agent_id, **params)
            else:
                agent = client.beta.agents.create(**params)
            break
        except anthropic.BadRequestError as err:
            match = REFUSED_DOMAIN.search(str(err))
            if not match:
                raise
            config_index, index = match.group(1), int(match.group(2) or match.group(3))
            # configs[0] is web_search and configs[1] web_fetch (see agent_spec.agent_params)
            lists = {"0": [search], "1": [fetch]}.get(config_index, [search, fetch])
            for domains in lists:
                if index < len(domains):
                    removed = domains.pop(index)
                    dropped.append(removed)
                    log(f"The API refused {removed!r} for a web tool, so it was dropped: {err}")
    else:
        raise RuntimeError("Too many domains were refused; check WEB_DOMAINS in macrodesk/agent_spec.py")

    action = "Updated" if cfg and cfg.agent_id else "Created"
    log(f"{action} agent {agent.id} (version {agent.version})")
    cfg = AgentConfig(agent_id=agent.id, environment_id=environment_id, agent_version=agent.version,
                      spec_hash=agent_spec.spec_hash(), synced_at=datetime.now().isoformat(timespec="seconds"),
                      search_domains=search, fetch_domains=fetch, dropped_domains=sorted(set(dropped)))
    save_config(cfg, path)
    return cfg


# --------------------------------------------------------------------------- events for the UI

@dataclass
class TextDelta:          # a live preview of text still being written
    message_id: str
    text: str


@dataclass
class MessageText:        # the complete text of one agent message (replaces its preview)
    message_id: str
    text: str


@dataclass
class ToolActivity:
    call_id: str
    name: str
    label: str            # human-readable, e.g. "Checking market prices"
    detail: str = ""      # e.g. the search query
    status: str = "running"   # running, done, error, denied


@dataclass
class Notice:             # something the user should know (errors, budget, interruptions)
    level: str            # info, warning, error
    text: str


@dataclass
class Waiting:            # a progress line while nothing else is happening ("Gemini is busy, retrying...")
    text: str


@dataclass
class TurnEnd:
    stop_reason: str
    usage: dict | None = None


def _text_of(content):
    return "".join(getattr(b, "text", "") or "" for b in (content or []) if getattr(b, "type", "") == "text")


def _web_detail(name, tool_input):
    tool_input = tool_input or {}
    if name == "web_search":
        return str(tool_input.get("query", ""))
    if name == "web_fetch":
        return str(tool_input.get("url", ""))
    return ""


def _custom_detail(tool_input):
    if not isinstance(tool_input, dict):
        return ""
    for key in ("bank", "query", "symbol", "series_id", "category"):
        if tool_input.get(key):
            return str(tool_input[key])
    return ", ".join(f"{k}={v}" for k, v in list(tool_input.items())[:2])


def with_context(text, now=None):
    """Prefix a user message with the local date and time, so the analyst knows 'today'."""
    now = now or datetime.now().astimezone()
    stamp = now.strftime("%A %d %B %Y, %H:%M %Z (UTC%z)")
    return f"{CONTEXT_PREFIX} sent {stamp}]\n\n{text}"


def strip_context(text):
    if text.startswith(CONTEXT_PREFIX):
        return text.split("\n\n", 1)[1] if "\n\n" in text else ""
    return text


# --------------------------------------------------------------------------- the session client

class Analyst:
    provider = "anthropic"

    def __init__(self, client, cfg, run_tool=tools.run):
        self.client = client
        self.cfg = cfg
        self.run_tool = run_tool
        self.model = settings.claude_model()

    # sessions ----------------------------------------------------------------

    def new_session(self, title="Macro Desk chat", effort=None, budget_usd=None):
        """Start a conversation. effort overrides the agent's default for this session only."""
        agent = {"type": "agent", "id": self.cfg.agent_id}
        if effort and effort != agent_spec.DEFAULT_EFFORT:
            agent = {"type": "agent_with_overrides", "id": self.cfg.agent_id,
                     "model": {"id": self.model, "effort": effort}}
        params = {"agent": agent, "environment_id": self.cfg.environment_id, "title": title[:120],
                  "metadata": APP_METADATA}
        if budget_usd:
            cents = max(1, int(round(float(budget_usd) * 100)))
            params["budget"] = {"type": "limit", "max_list_cost": {"amount": str(cents), "currency": "USD"}}
        return self.client.beta.sessions.create(**params).id

    def session_info(self, session_id):
        """Status, cost so far (list price) and budget of a session."""
        s = self.client.beta.sessions.retrieve(session_id)
        usage = getattr(s, "usage", None)
        cost = getattr(usage, "list_cost", None) if usage else None
        budget = getattr(s, "budget", None)
        cap = getattr(getattr(budget, "max_list_cost", None), "amount", None) if budget else None
        return {"status": s.status, "title": getattr(s, "title", ""),
                "cost_usd": int(cost.amount) / 100 if cost is not None and cost.amount is not None else None,
                "budget_usd": int(cap) / 100 if cap else None}

    def console_url(self, session_id, workspace="default"):
        return f"https://platform.claude.com/workspaces/{workspace}/sessions/{session_id}"

    def _all_events(self, session_id):
        """Every persisted event of a session, oldest first."""
        return list(self.client.beta.sessions.events.list(session_id=session_id, order="asc"))

    def transcript(self, session_id):
        """Rebuild the conversation from the session's history: [{"role", "text", "tools"}]."""
        turns = []
        for ev in self._all_events(session_id):
            if ev.type == "user.message":
                turns.append({"role": "user", "text": strip_context(_text_of(ev.content)), "tools": []})
            elif ev.type in ("agent.message", "agent.custom_tool_use", "agent.tool_use"):
                if not turns or turns[-1]["role"] != "assistant":
                    turns.append({"role": "assistant", "text": "", "tools": []})
                if ev.type == "agent.message":
                    text = _text_of(ev.content)
                    turns[-1]["text"] = f"{turns[-1]['text']}\n\n{text}".strip() if text else turns[-1]["text"]
                elif ev.type == "agent.custom_tool_use":
                    t = tools.get(ev.name)
                    turns[-1]["tools"].append({"label": t.label if t else ev.name, "detail": _custom_detail(ev.input)})
                else:
                    turns[-1]["tools"].append({"label": ev.name.replace("_", " "), "detail": _web_detail(ev.name, ev.input)})
        return turns

    # one turn ----------------------------------------------------------------

    def ask(self, session_id, text):
        """Send a user message and yield UI events until the analyst finishes its answer."""
        yield from self._settle_leftovers(session_id)
        deadline = time.monotonic() + TURN_TIMEOUT_S
        state = _TurnState()
        # Stream first, then send, so no early event is missed.
        state.stream = self.client.beta.sessions.events.stream(session_id=session_id, event_deltas=["agent.message"])
        try:
            state.sent_text = with_context(text)   # unique: it carries the send time
            sent = self.client.beta.sessions.events.send(
                session_id=session_id,
                events=[{"type": "user.message", "content": [{"type": "text", "text": state.sent_text}]}])
            state.after_id = _first_id(sent)
            yield from self._consume(session_id, state, deadline)
        finally:
            state.stream.close()     # whichever stream is current, also after a reconnect

    def _consume(self, session_id, state, deadline):
        reconnects = 0
        events = iter(state.stream)
        while True:
            # Only reading the stream is guarded: an error while handling an event (say, an API error
            # when sending tool results) must reach the caller, not be mistaken for a dropped connection.
            try:
                ev = next(events)
            except StopIteration:
                failure = "The event stream closed before Wallify finished."
            except Exception as err:
                failure = f"Lost the connection to Wallify ({type(err).__name__}: {err})."
            else:
                yield from self._handle(session_id, ev, state)
                if state.finished:
                    return
                if time.monotonic() > deadline:
                    yield Notice("error", "Wallify took too long to answer, so the dashboard stopped "
                                          "waiting. The conversation is still open; ask again to continue.")
                    yield TurnEnd("timeout")
                    return
                continue
            if reconnects >= MAX_RECONNECTS:
                yield Notice("error", failure)
                yield TurnEnd("disconnected")
                return
            reconnects += 1
            state.stream.close()
            # Reconnect with consolidation: open the stream, then replay anything missed from history.
            state.stream = self.client.beta.sessions.events.stream(session_id=session_id,
                                                                   event_deltas=["agent.message"])
            events = iter(state.stream)
            for ev in self._events_since_sent(session_id, state):
                yield from self._handle(session_id, ev, state)
                if state.finished:
                    return

    def _events_since_sent(self, session_id, state):
        """History events after this turn's user message (so earlier turns aren't replayed)."""
        events = self._all_events(session_id)
        start = None
        for k, e in enumerate(events):
            if (state.after_id and e.id == state.after_id) or \
                    (e.type == "user.message" and _text_of(e.content) == state.sent_text):
                start = k + 1
        return events[start:] if start is not None else []

    def _handle(self, session_id, ev, state):
        kind = getattr(ev, "type", "")
        if kind == "event_start":
            return
        if kind == "event_delta":
            delta = getattr(ev, "delta", None)
            content = getattr(delta, "content", None)
            piece = getattr(content, "text", None)
            if piece:
                state.previews[ev.event_id] = state.previews.get(ev.event_id, "") + piece
                yield TextDelta(ev.event_id, state.previews[ev.event_id])
            return
        event_id = getattr(ev, "id", None)
        if event_id:
            if event_id in state.seen:   # already handled (the history replay after a reconnect overlaps)
                return
            state.seen.add(event_id)

        if kind == "agent.message":
            state.previews.pop(event_id, None)
            yield MessageText(event_id, _text_of(ev.content))
        elif kind == "span.model_request_end":
            # A preview that never got its final message (the request errored or was interrupted)
            # is incomplete: withdraw it rather than leave half a paragraph in the answer.
            for preview_id in list(state.previews):
                state.previews.pop(preview_id)
                yield MessageText(preview_id, "")
        elif kind == "agent.custom_tool_use":
            t = tools.get(ev.name)
            state.pending_custom[event_id] = ev
            yield ToolActivity(event_id, ev.name, t.label if t else ev.name, _custom_detail(ev.input))
        elif kind == "agent.tool_use":
            name = getattr(ev, "name", "tool")
            label = {"web_search": "Searching the web", "web_fetch": "Reading a web page"}.get(name, name)
            if getattr(ev, "evaluated_permission", None) == "ask":
                state.pending_confirm[event_id] = ev
            elif getattr(ev, "evaluated_permission", None) == "deny":
                yield ToolActivity(event_id, name, label, _web_detail(name, ev.input), "denied")
                return
            state.web_calls[getattr(ev, "id", "")] = (name, label, _web_detail(name, ev.input))
            yield ToolActivity(event_id, name, label, _web_detail(name, ev.input))
        elif kind == "agent.tool_result":
            call_id = getattr(ev, "tool_use_id", "")
            name, label, detail = state.web_calls.get(call_id, ("tool", "Tool", ""))
            status = "error" if getattr(ev, "is_error", False) else "done"
            yield ToolActivity(call_id, name, label, detail, status)
        elif kind == "session.status_idle":
            stop = getattr(ev, "stop_reason", None)
            reason = getattr(stop, "type", "end_turn") if stop else "end_turn"
            if reason == "requires_action":
                yield from self._settle(session_id, state, getattr(stop, "event_ids", None) or [])
                return
            if reason == "budget_reached":
                yield Notice("warning", "This conversation reached its spending cap, so Wallify paused. "
                                        "Start a new conversation or raise the cap in the sidebar.")
            elif reason == "refusal":
                details = getattr(ev, "stop_details", None)
                why = getattr(details, "explanation", None)
                yield Notice("warning", "Wallify declined to answer this request." + (f" {why}" if why else ""))
            elif reason == "retries_exhausted":
                yield Notice("error", "Wallify hit repeated errors and stopped. Try again, or start a new conversation.")
            state.finished = True
            yield TurnEnd(reason, state.usage)
        elif kind == "session.status_terminated":
            state.finished = True
            yield Notice("error", "This conversation has ended on the server. Start a new one.")
            yield TurnEnd("terminated", state.usage)
        elif kind == "session.error":
            err = getattr(ev, "error", None)
            message = getattr(err, "message", None) or str(err or "unknown error")
            yield Notice("warning", f"Wallify reported an error: {message}")
        elif kind == "session.usage":
            cost = getattr(ev, "list_cost", None) or getattr(getattr(ev, "usage", None), "list_cost", None)
            if cost is not None and getattr(cost, "amount", None) is not None:
                state.usage = {"cost_usd": int(cost.amount) / 100}

    def _settle(self, session_id, state, blocking_ids):
        """Answer everything the session is waiting on: run custom tools (in parallel), decline paused web calls."""
        custom = {i: state.pending_custom.pop(i) for i in list(state.pending_custom) if not blocking_ids or i in blocking_ids}
        confirm = {i: state.pending_confirm.pop(i) for i in list(state.pending_confirm) if not blocking_ids or i in blocking_ids}
        missing = [i for i in blocking_ids if i not in custom and i not in confirm]
        if missing:   # we missed those events (e.g. after a reconnect): look them up
            for ev in self._all_events(session_id):
                if ev.id in missing and ev.type == "agent.custom_tool_use":
                    custom[ev.id] = ev
                elif ev.id in missing and ev.type in ("agent.tool_use", "agent.mcp_tool_use"):
                    confirm[ev.id] = ev
        replies = []
        if custom:
            with ThreadPoolExecutor(max_workers=min(8, len(custom))) as pool:
                futures = {i: pool.submit(self.run_tool, ev.name, ev.input or {}) for i, ev in custom.items()}
            for event_id, future in futures.items():
                text, is_error = future.result()
                ev = custom[event_id]
                t = tools.get(ev.name)
                yield ToolActivity(event_id, ev.name, t.label if t else ev.name, _custom_detail(ev.input),
                                   "error" if is_error else "done")
                replies.append({"type": "user.custom_tool_result", "custom_tool_use_id": event_id,
                                "content": [{"type": "text", "text": text}], "is_error": is_error})
        for event_id, ev in confirm.items():
            # The server couldn't decide whether this call is safe. Nobody can approve it from the chat,
            # so decline it and let the analyst carry on without it.
            replies.append({"type": "user.tool_confirmation", "tool_use_id": event_id, "result": "deny",
                            "deny_message": "This dashboard can't ask the user to approve tool calls. "
                                            "Continue without this call, using the dashboard tools instead."})
            yield ToolActivity(event_id, getattr(ev, "name", "tool"), "Web call declined",
                               _web_detail(getattr(ev, "name", ""), getattr(ev, "input", {})), "denied")
        if replies:
            self.client.beta.sessions.events.send(session_id=session_id, events=replies)

    def _settle_leftovers(self, session_id):
        """If an earlier answer was interrupted while a tool call was pending, answer it now.

        A session waiting on tool results refuses new messages, so without this a
        chat interrupted mid-tool (e.g. the user switched page) would be stuck.
        """
        if self.client.beta.sessions.retrieve(session_id).status != "idle":
            return
        events = self._all_events(session_id)
        idles = [e for e in events if e.type == "session.status_idle"]
        if not idles or getattr(idles[-1].stop_reason, "type", "") != "requires_action":
            return
        blocking = list(getattr(idles[-1].stop_reason, "event_ids", None) or [])
        answered = {getattr(e, "custom_tool_use_id", None) for e in events if e.type == "user.custom_tool_result"}
        answered |= {getattr(e, "tool_use_id", None) for e in events if e.type == "user.tool_confirmation"}
        blocking = [i for i in blocking if i not in answered]
        if not blocking:
            return
        yield Notice("info", "Finishing the tool calls from the previous, interrupted answer first.")
        state = _TurnState()
        yield from self._settle(session_id, state, blocking)


def _first_id(sent):
    data = getattr(sent, "data", None) or []
    return getattr(data[0], "id", None) if data else None


@dataclass
class _TurnState:
    stream: object = None
    after_id: str | None = None
    sent_text: str = ""
    seen: set = field(default_factory=set)
    previews: dict = field(default_factory=dict)
    pending_custom: dict = field(default_factory=dict)
    pending_confirm: dict = field(default_factory=dict)
    web_calls: dict = field(default_factory=dict)
    usage: dict | None = None
    finished: bool = False
