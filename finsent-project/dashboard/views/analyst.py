"""AI Analyst: chat with a macro strategist that works from the dashboard's data.

The LLM comes from the .env file: CHAT_PROVIDER=gemini (Google) or anthropic (Claude,
run as a Claude Managed Agent), and CHAT_MODEL.
"""
import anthropic
import streamlit as st

from macrodesk import analyst, chrome, gemini_analyst, settings, ui
from macrodesk.analyst import MessageText, Notice, TextDelta, ToolActivity, TurnEnd, Waiting

SUGGESTIONS = [
    "Where is the Fed relative to a Taylor rule, and what are markets pricing for its next moves?",
    "Brief me on MAS's latest stance and what it means for USD/SGD, Singapore banks and REITs.",
    "Which central banks are tightening and which are easing? What's driving the divergence?",
    "How would a stronger US dollar and higher Treasury yields hit ASEAN equities and currencies?",
    "What's the news flow on oil and copper this week, and what does it say about global growth?",
    "Read the latest FOMC statement: how hawkish is it, and what changed from the previous one?",
]

try:
    provider = settings.chat_provider()
except ValueError as err:
    chrome.page_header("The Analyst Desk", "Ask Wallify")
    st.error(f"{err} Fix CHAT_PROVIDER in the .env file, then restart the dashboard.")
    st.stop()
model = settings.chat_model(provider)
fallback = settings.chat_fallback_model() if provider == "gemini" else None
engine = {"gemini": "Google Gemini", "anthropic": "Anthropic's Claude"}[provider] + f" ({model}" + \
    (f", with {fallback} as backup)" if fallback else ")")
chrome.page_header("The Analyst Desk", "Ask Wallify",
                   f"Wallify is your macro strategist and central-bank watcher, running on {engine}. "
                   "It answers from the dashboard's live data, FinBERT and trusted sources.")
AVATAR = "💵"


def doing(label):
    """'Checking market prices' -> 'Wallify is checking market prices...'"""
    return f"Wallify is {label[:1].lower()}{label[1:]}..."


# ------------------------------------------------------------------ provider setup
def show_key_help(name, line):
    st.warning(f"Wallify needs {name}.", icon=":material/key:")
    st.markdown("Add it to the `.env` file in the project folder (see `.env.example`), then restart the dashboard. "
                "Every other page works without it.")
    st.code(line, language="bash")
    st.stop()


if provider == "gemini":
    if not settings.gemini_api_key():
        show_key_help("a Gemini API key", f"CHAT_PROVIDER=gemini\nCHAT_MODEL={model}\nGEMINI_API_KEY=...")

    @st.cache_resource
    def get_gemini_client(key):
        return gemini_analyst.make_client(key)

    agent = gemini_analyst.GeminiAnalyst(get_gemini_client(settings.gemini_api_key()), model,
                                         fallback_model=fallback)
else:
    if not analyst.has_credentials():
        show_key_help("an Anthropic API key", "CHAT_PROVIDER=anthropic\nANTHROPIC_API_KEY=sk-ant-...")

    @st.cache_resource
    def get_claude_client():
        return analyst.make_client()

    def run_setup():
        with st.status("Setting up the analyst (environment and agent)...", expanded=True) as status:
            try:
                cfg = analyst.sync_agent(get_claude_client(), log=status.write)
            except anthropic.AuthenticationError:
                status.update(label="The API key was rejected", state="error")
                st.stop()
            except Exception as err:
                status.update(label="Setup failed", state="error")
                st.error(f"{type(err).__name__}: {err}")
                st.stop()
            status.update(label=f"Analyst ready (agent version {cfg.agent_version})", state="complete")
        return cfg

    cfg = analyst.load_config()
    if cfg is None:
        st.info("One-time setup: this creates the analyst on your Anthropic account (a Managed Agents environment "
                "and agent) and saves their IDs in `dashboard/.agent.json`. Conversations are billed to your API "
                "account: model tokens, web searches, and session running time.", icon=":material/rocket_launch:")
        if st.button("Set up the analyst", type="primary"):
            run_setup()
            st.rerun()
        st.stop()
    if not cfg.up_to_date:
        st.warning("The analyst's definition (prompt, tools or model) has changed since it was last synced.",
                   icon=":material/sync_problem:")
        if st.button("Update the analyst"):
            cfg = run_setup()
            st.rerun()
    agent = analyst.Analyst(get_claude_client(), cfg)


# ------------------------------------------------------------------ conversation state
state = st.session_state
state.setdefault("chat_session", None)
state.setdefault("chat_turns", [])
if state.get("chat_provider") != provider:          # the provider changed: start afresh
    state.chat_session, state.chat_turns, state.chat_provider = None, [], provider

with st.sidebar:
    st.subheader("Wallify")
    if st.button("New conversation", icon=":material/add_comment:", width="stretch"):
        state.chat_session, state.chat_turns = None, []
        st.rerun()
    depth = st.selectbox("Depth for new conversations", list(analyst.EFFORT_LEVELS),
                         index=list(analyst.EFFORT_LEVELS).index("Balanced"),
                         help="Balanced is the best mix of speed and quality. Thorough reasons longer (slower, more "
                              "tokens); Quick is fastest. Applies when a conversation starts.")
    budget = None
    if provider == "anthropic":
        budget = st.number_input("Spending cap per conversation (US$)", min_value=0.25, max_value=50.0, value=2.0,
                                 step=0.25, help="A hard cap at list prices; the analyst pauses when it's reached.")
    show_tools = st.toggle("Show tool activity", value=True)
    if state.chat_session:
        try:
            info = agent.session_info(state.chat_session)
            if info.get("tokens"):
                t = info["tokens"]
                st.caption(f"Tokens so far: {t.get('input_tokens', 0):,} in · {t.get('output_tokens', 0):,} out")
            elif info.get("cost_usd") is not None:
                cap = f" of ${info['budget_usd']:.2f}" if info.get("budget_usd") else ""
                st.caption(f"Spent so far: ${info['cost_usd']:.2f}{cap} (list price)")
        except Exception:
            pass
        url = agent.console_url(state.chat_session)
        if url:
            st.link_button("Open trace in Claude Console", url, icon=":material/open_in_new:", width="stretch")
    past = analyst.recent_sessions(provider)
    if past:
        choice = st.selectbox("Resume a conversation", [None, *[s["id"] for s in past]],
                              format_func=lambda sid: "—" if sid is None else
                              next(f"{s['created'][:10]} · {s['title']}" for s in past if s["id"] == sid))
        if choice and choice != state.chat_session and st.button("Open", width="stretch"):
            try:
                state.chat_turns = agent.transcript(choice)
                state.chat_session = choice
            except (anthropic.NotFoundError, FileNotFoundError):
                st.error("That conversation no longer exists.")
            st.rerun()


# ------------------------------------------------------------------ render history
def render_tools(entries):
    if show_tools and entries:
        with st.expander(f"Used {len(entries)} tool call{'s' if len(entries) > 1 else ''}", icon=":material/build:"):
            for e in entries:
                st.markdown(f"- {e['label']}" + (f": `{e['detail']}`" if e.get("detail") else ""))


for turn in state.chat_turns:
    with st.chat_message(turn["role"], avatar=AVATAR if turn["role"] == "assistant" else None):
        st.markdown(ui.safe_md(turn["text"]))
        render_tools(turn.get("tools"))

prompt = st.chat_input("Ask Wallify about markets, central banks, policy, commodities, banking...")
if not state.chat_turns and not prompt:
    st.markdown("**Ask Wallify:**")
    cols = st.columns(2)
    for k, s in enumerate(SUGGESTIONS):
        if cols[k % 2].button(s, key=f"suggest_{k}", width="stretch"):
            prompt = s


# ------------------------------------------------------------------ one turn
ICONS = {"running": "⏳", "done": "✓", "error": "⚠️", "denied": "⛔"}


def answer(question):
    if state.chat_session is None:
        state.chat_session = agent.new_session(title=question, effort=analyst.EFFORT_LEVELS[depth], budget_usd=budget)
        analyst.remember_session(state.chat_session, question, provider)
    state.chat_turns.append({"role": "user", "text": question, "tools": []})
    with st.chat_message("user"):
        st.markdown(ui.safe_md(question))

    with st.chat_message("assistant", avatar=AVATAR):
        status = st.status("Wallify is thinking...", expanded=False) if show_tools else None
        log = status.empty() if status else None
        body = st.empty()
        order, texts, calls = [], {}, {}

        def text_so_far(cursor=""):
            return "\n\n".join(texts[m] for m in order if texts.get(m)) + cursor

        for ev in agent.ask(state.chat_session, question):
            if isinstance(ev, (TextDelta, MessageText)):
                if ev.message_id not in order:
                    order.append(ev.message_id)
                texts[ev.message_id] = ev.text
                body.markdown(ui.safe_md(text_so_far("▌" if isinstance(ev, TextDelta) else "")))
            elif isinstance(ev, ToolActivity):
                calls[ev.call_id] = ev
                if status:
                    status.update(label=doing(ev.label) if ev.status == "running" else "Wallify is thinking...")
                    log.markdown("\n".join(f"{ICONS.get(c.status, '•')} {c.label}" + (f": `{c.detail}`" if c.detail else "")
                                           for c in calls.values()))
            elif isinstance(ev, Waiting):
                if status:
                    status.update(label=ev.text)
                elif not texts:
                    body.caption(ev.text)
            elif isinstance(ev, Notice):
                {"info": st.info, "warning": st.warning}.get(ev.level, st.error)(ev.text)
            elif isinstance(ev, TurnEnd):
                break
        body.markdown(ui.safe_md(text_so_far()) or "_No answer text was returned._")
        if status:
            n = len(calls)
            status.update(label=f"Wallify answered · {n} tool call{'s' if n != 1 else ''}" if n else "Wallify answered",
                          state="complete", expanded=False)
    state.chat_turns.append({"role": "assistant", "text": text_so_far(),
                             "tools": [{"label": c.label, "detail": c.detail} for c in calls.values()]})


if prompt:
    try:
        answer(prompt)
    except anthropic.AuthenticationError:
        st.error("The API key was rejected. Check ANTHROPIC_API_KEY in the .env file.")
    except anthropic.NotFoundError:
        st.error("The analyst or this conversation wasn't found on your account. If you switched API keys or "
                 "workspaces, delete dashboard/.agent.json and set the analyst up again.")
        state.chat_session = None
    except anthropic.RateLimitError:
        st.error("Rate limited by the API. Wait a moment and ask again.")
    except anthropic.APIStatusError as err:
        st.error(f"The API returned an error ({err.status_code}): {err.message}")
    except anthropic.APIConnectionError:
        st.error("Couldn't reach the Anthropic API. Check your internet connection.")
    except Exception as err:          # e.g. a network error talking to Gemini
        st.error(f"Wallify hit an error: {type(err).__name__}: {err}")
