"""Central Bank & Macro Policy Tracker: policy rates, decisions, the Fed lens, communications and stance."""
import difflib
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from macrodesk import chrome, fred, insights, macro_calcs, policy_rates, stance, ui
from macrodesk.config import BANKS_BY_CODE, CENTRAL_BANKS, TAYLOR_INPUTS, TRACKED_COMMUNICATIONS

chrome.page_header("Monetary Policy", "Central Bank Tracker",
                   "Where 25 central banks have set their rates, which way they are moving, how the Fed compares "
                   "with a policy rule, and whether their words read hawkish or dovish.")

section = st.segmented_control(
    "View", ["Policy board", "Rate paths", "Fed lens", "Communications", "Stance lab"],
    default="Policy board", label_visibility="collapsed") or "Policy board"


def recent_moves(rates, days):
    """All rate moves in the last `days` days, across banks (series breaks excluded)."""
    frames = []
    for bank in CENTRAL_BANKS:
        if bank.bis_area and bank.bis_area in rates:
            log = policy_rates.decisions(rates, bank.bis_area)
            log = log[~log["series_break"]]
            log["code"] = bank.code
            frames.append(log)
    moves = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "change_bp", "code"])
    return moves[moves["date"] >= rates.index.max() - pd.Timedelta(days=days)]


try:
    with st.spinner("Loading policy rates from the BIS..."):
        rates = policy_rates.daily_rates()
except Exception as err:
    st.error(f"Couldn't load policy rates from the BIS ({err}). Try Refresh data in a minute.")
    st.stop()

# ======================================================================== policy board
if section == "Policy board":
    board = policy_rates.board(rates)
    moves90 = recent_moves(rates, 90)
    c = st.columns(5)
    c[0].metric("Hikes, last 90 days", int((moves90["change_bp"] > 0).sum()), border=True,
                help="Number of rate increases across the banks tracked, last 90 days of BIS data.")
    c[1].metric("Cuts, last 90 days", int((moves90["change_bp"] < 0).sum()), border=True)
    c[2].metric("Banks hiking", int((board["cycle"] == "Hiking").sum()), border=True,
                help="Last move was a hike within 6 months.")
    c[3].metric("Banks cutting", int((board["cycle"] == "Cutting").sum()), border=True,
                help="Last move was a cut within 6 months.")
    c[4].metric("On hold / paused", int(board["cycle"].str.contains("hold|Paused").sum()), border=True)

    groups = st.pills("Groups", ["G10", "Asia", "Pegged", "EM"], selection_mode="multi",
                      default=["G10", "Asia", "Pegged", "EM"]) or ["G10", "Asia", "Pegged", "EM"]
    view = board[board["group"].isin(groups)].copy()
    cycle_icon = {"Hiking": "▲ Hiking", "Cutting": "▼ Cutting", "Paused after hikes": "⏸ Paused after hikes",
                  "Paused after cuts": "⏸ Paused after cuts", "On hold": "■ On hold"}
    view["cycle"] = view["cycle"].map(cycle_icon)
    shown = view[["bank", "economy", "rate", "last_move_bp", "last_move_date", "change_3m_bp", "change_12m_bp",
                  "moves_12m", "cycle", "target", "instrument", "as_of"]]
    shade = ui.diverging_cells(cap=100, positive_is="neg")    # hikes red (hawkish), cuts blue (dovish)
    st.dataframe(
        shown.style.map(shade, subset=["last_move_bp", "change_3m_bp", "change_12m_bp"])
        .format({"rate": "{:.2f}%", "last_move_bp": "{:+.0f}", "change_3m_bp": "{:+.0f}", "change_12m_bp": "{:+.0f}"},
                na_rep="—"),
        width="stretch", hide_index=True, height=min(38 * (len(shown) + 1), 800),
        column_config={"bank": "Central bank", "economy": "Economy", "rate": "Policy rate",
                       "last_move_bp": st.column_config.NumberColumn("Last move (bp)"),
                       "last_move_date": "Last move", "change_3m_bp": "3M (bp)", "change_12m_bp": "12M (bp)",
                       "moves_12m": "Moves in 12M", "cycle": "Cycle", "target": "Inflation objective",
                       "instrument": "Instrument", "as_of": "BIS data as of"})
    st.info("**Singapore (MAS)** has no policy interest rate: it steers the trade-weighted Singapore dollar "
            "(S$NEER) inside a band, adjusting its slope, width and mid-point. Follow its stance under "
            "Communications, and USD/SGD on the Markets page.", icon=":material/info:")

    st.subheader("Who is tightening, who is easing")
    bars = view.dropna(subset=["change_12m_bp"])
    ui.show(ui.ranked_bars(bars["bank"], bars["change_12m_bp"], x_title="Change in policy rate over 12 months (bp)",
                           positive_is="neg", suffix=" bp"))
    st.caption("Red = net tightening, blue = net easing. Pegged currencies (HKMA, SAMA, Danmarks Nationalbank) "
               "follow the Fed or the ECB by design.")

# ======================================================================== rate paths
elif section == "Rate paths":
    codes = [b.code for b in CENTRAL_BANKS if b.bis_area and b.bis_area in rates]
    c1, c2 = st.columns([3, 1])
    defaults = [c for c in ("FED", "ECB", "BOE", "BOJ", "PBOC") if c in codes]   # BIS may lack a series
    picked = c1.multiselect("Central banks", codes, default=defaults,
                            format_func=lambda c: BANKS_BY_CODE[c].name, max_selections=8)
    since = c2.selectbox("Since", ["2018", "2020", "2022", "2024", "2025"], index=2)
    if picked:
        paths = policy_rates.history(rates, picked, since=f"{since}-01-01")
        named = paths.rename(columns=lambda c: BANKS_BY_CODE[c].name)
        colors = {BANKS_BY_CODE[c].name: col for c, col in ui.stable_colors("cb_paths", picked).items()}
        ui.show(ui.lines(named, height=420, y_title="Policy rate", y_suffix="%", colors=colors, shape="hv"))
        ui.data_view(named.resample("ME").last().sort_index(ascending=False).round(3), "Show month-end rates")

    st.subheader("Decision log")
    bank = st.selectbox("Bank", codes, index=codes.index("FED") if "FED" in codes else 0,
                        format_func=lambda c: BANKS_BY_CODE[c].name)
    log = policy_rates.decisions(rates, BANKS_BY_CODE[bank].bis_area).sort_values("date", ascending=False)
    log["date"] = log["date"].dt.date
    log["move"] = log.apply(lambda r: "series break (not a decision)" if r["series_break"]
                            else ("hike" if r["change_bp"] > 0 else "cut"), axis=1)
    st.dataframe(log[["date", "rate", "change_bp", "move"]].head(40), hide_index=True, width="stretch",
                 column_config={"date": "Effective date", "rate": st.column_config.NumberColumn("New rate", format="%.3f%%"),
                                "change_bp": st.column_config.NumberColumn("Change (bp)", format="%+d"), "move": "Move"})
    st.caption(f"Instrument: {BANKS_BY_CODE[bank].instrument}. Dates are when the BIS series changed "
               "(usually the day the decision takes effect).")

# ======================================================================== Fed lens
elif section == "Fed lens":
    st.markdown("Policy rules give a benchmark for where the fed funds rate 'should' be given inflation and "
                "the output gap. They are not forecasts: the Fed weighs much more, and r* is uncertain.")
    c1, c2 = st.columns(2)
    r_star = c1.slider("Neutral real rate r* (%)", 0.0, 3.0, 1.0, 0.25,
                       help="Taylor (1993) used 2%. Recent estimates (e.g. Holston-Laubach-Williams) are nearer 0.5-1.5%.")
    rule = c2.radio("Rule", ["Taylor (1993): 0.5 on the output gap", "Balanced approach: 1.0 on the output gap"],
                    horizontal=False)
    a_gap = 0.5 if rule.startswith("Taylor") else 1.0
    ids = list(TAYLOR_INPUTS.values()) + ["DGS2", "DGS10"]
    with st.spinner("Loading FRED data..."):
        data, errors = fred.many(ids)
    if errors:
        ui.source_errors(errors, "Some FRED series")
    if all(k in data for k in TAYLOR_INPUTS.values()):
        tr = macro_calcs.taylor_rule(data["PCEPILFE"], data["GDPC1"], data["GDPPOT"], r_star=r_star, a_gap=a_gap)
        ffr = macro_calcs.fed_funds_mid(data["DFEDTARU"], data["DFEDTARL"])
        now = tr.iloc[-1]
        k = st.columns(5)
        k[0].metric("Fed funds (mid-point)", f"{ffr.iloc[-1]:.2f}%", border=True, help=f"As of {ffr.index[-1].date()}")
        k[1].metric("Rule-implied rate", f"{now['rule']:.2f}%", f"{(now['rule'] - ffr.iloc[-1]) * 100:+.0f} bp vs actual",
                    delta_color="off", border=True, help=f"For {tr.index[-1]:%b %Y}")
        k[2].metric("Real policy rate", f"{ffr.iloc[-1] - now['inflation']:.2f}%", border=True,
                    help="Fed funds mid-point minus core PCE inflation (y/y).")
        if "DGS2" in data:
            spread = (data["DGS2"].iloc[-1] - ffr.iloc[-1]) * 100
            k[3].metric("2Y yield minus fed funds", f"{spread:+.0f} bp", border=True,
                        help="Positive: markets lean towards hikes over the next two years; negative: towards cuts.")
        if "DGS10" in data and "DGS2" in data:
            k[4].metric("10Y minus 2Y", f"{(data['DGS10'].iloc[-1] - data['DGS2'].iloc[-1]) * 100:+.0f} bp", border=True)
        chart = pd.DataFrame({"Rule-implied rate": tr["rule"], "Fed funds (mid-point)": ffr.resample("MS").last()})
        chart = chart[chart.index >= "2000-01-01"]
        fig = ui.lines(chart, height=420, y_title="Percent", y_suffix="%")
        ui.reference_line(fig, 0)
        ui.show(fig)
        st.caption(f"Inputs: core PCE inflation {now['inflation']:.2f}% y/y, output gap {now['output_gap']:+.2f}% of "
                   f"CBO potential GDP{' (latest quarter carried forward)' if now['gap_carried'] else ''}. "
                   "Inflation target 2%.")
        ui.data_view(tr.sort_index(ascending=False).round(3), "Show rule inputs")

# ======================================================================== communications
elif section == "Communications":
    c1, c2, c3 = st.columns([4, 1, 1])
    code = c1.pills("Central bank", TRACKED_COMMUNICATIONS, default="FED", wrap=True) or "FED"
    origin = c2.selectbox("Source", ["All", "Official", "News"])
    days = c3.selectbox("Look-back", [7, 14, 30, 60], index=2, format_func=lambda d: f"{d} days")
    bank = BANKS_BY_CODE[code]
    st.markdown(f"**{bank.name}** · {bank.instrument} · objective: {bank.target or '—'}")
    with st.spinner("Reading feeds and scoring them with FinBERT and the stance rules..."):
        df, errors = insights.communications(code, limit=40, days=days)
    ui.source_errors(errors)
    if origin != "All":
        df = df[df["origin"] == origin.lower()]
    if df.empty:
        st.info("No items found for this bank in that window.")
    else:
        signal = df[df["stance"] != "No clear signal"]
        k = st.columns(4)
        k[0].metric("Items", len(df), border=True)
        k[1].metric("With a policy signal", len(signal), border=True,
                    help="Items whose wording matched any hawkish or dovish cue.")
        avg = signal["stance_score"].mean() if len(signal) else None
        k[2].metric("Average stance", ui.fmt(avg, 2, signed=True), stance.label_for(avg or 0, 1 if len(signal) else 0),
                    delta_color="off", delta_arrow="off", border=True,
                    help="-1 dovish to +1 hawkish, over items with a signal.")
        k[3].metric("FinBERT net sentiment", ui.fmt(df["finbert_score"].mean(), 2, signed=True), border=True,
                    help="Mean of P(positive) - P(negative) over the headlines.")

        plot = df.dropna(subset=["published"])
        if len(plot):
            fig = go.Figure()
            for k_, (name, part) in enumerate(plot.groupby("origin")):
                fig.add_trace(go.Scatter(
                    x=part["published"], y=part["stance_score"], mode="markers", name=name.title(),
                    marker=dict(size=10, color=ui.series_colors()[k_], line=dict(width=2, color=ui.surface())),
                    customdata=part[["title", "source", "stance"]],
                    hovertemplate="%{customdata[0]}<br>%{customdata[1]} · %{customdata[2]} (%{y:+.2f})<extra></extra>"))
            fig.update_yaxes(range=[-1.15, 1.15], tickvals=[-1, 0, 1], ticktext=["Dovish -1", "0", "Hawkish +1"])
            ui.style(fig, height=300, hover="closest")
            ui.reference_line(fig, 0)
            ui.show(fig)

        table = df.assign(published=df["published"].dt.strftime("%Y-%m-%d %H:%M"),
                          stance=df["stance"].map(ui.stance_tag), decision=df["decision"].fillna(""))
        st.dataframe(
            table[["published", "title", "source", "origin", "stance", "stance_score", "decision", "finbert", "link"]],
            hide_index=True, width="stretch",
            column_config={"published": "Published (UTC)", "title": st.column_config.TextColumn("Title", width="large"),
                           "source": "Source", "origin": "Type", "stance": "Stance",
                           "stance_score": st.column_config.NumberColumn("Score", format="%+.2f"),
                           "decision": "Decision", "finbert": "FinBERT",
                           "link": st.column_config.LinkColumn("Link", display_text="open")})
        st.caption("Stance is scored from each headline and summary with transparent phrase rules (see Stance lab); "
                   "FinBERT measures whether the news reads as good or bad, which isn't the same as hawkish or dovish.")

# ======================================================================== stance lab
else:
    tab1, tab2 = st.tabs(["Score a statement", "Compare two statements"])

    def highlight(sentences):
        d = ui.DIVERGING[ui.mode()]
        parts = []
        for s in sentences:
            net = s["hawkish"] - s["dovish"]
            color = d["neg"] if net > 0 else d["pos"] if net < 0 else None
            text = html.escape(s["sentence"])
            if color:
                cues = ", ".join(sorted({c[1] for c in s["cues"]}))
                parts.append(f'<span title="{html.escape(cues)}" style="background:{color}33;border-radius:4px;'
                             f'padding:1px 3px">{text}</span>')
            else:
                parts.append(text)
        return " ".join(parts)

    with tab1:
        text = st.text_area("Paste a policy statement, minutes or a speech", height=220,
                            placeholder="e.g. the latest FOMC statement")
        if text.strip():
            r = stance.score_text(text)
            k = st.columns(4)
            k[0].metric("Stance score", f"{r['score']:+.2f}", ui.stance_tag(r["label"]), delta_color="off",
                        delta_arrow="off", border=True)
            k[1].metric("Decision found", (r["decision"] or "none").title(), r["decision_size"], delta_color="off",
                        delta_arrow="off", border=True)
            k[2].metric("Hawkish weight", r["hawkish_weight"], border=True)
            k[3].metric("Dovish weight", r["dovish_weight"], border=True)
            st.markdown("**Sentences** (red = hawkish, blue = dovish; hover a sentence for the cues it matched)")
            st.markdown(f'<div style="line-height:1.9">{highlight(r["sentences"])}</div>', unsafe_allow_html=True)

    with tab2:
        c1, c2 = st.columns(2)
        old = c1.text_area("Previous statement", height=220)
        new = c2.text_area("Latest statement", height=220)
        if old.strip() and new.strip():
            a, b = stance.score_text(old), stance.score_text(new)
            k = st.columns(3)
            k[0].metric("Previous", f"{a['score']:+.2f}", ui.stance_tag(a["label"]), delta_color="off",
                        delta_arrow="off", border=True)
            k[1].metric("Latest", f"{b['score']:+.2f}", ui.stance_tag(b["label"]), delta_color="off",
                        delta_arrow="off", border=True)
            k[2].metric("Shift", f"{b['score'] - a['score']:+.2f}", "towards hawkish" if b["score"] > a["score"]
                        else "towards dovish" if b["score"] < a["score"] else "no change", delta_color="off",
                        delta_arrow="off", border=True)
            d = ui.DIVERGING[ui.mode()]
            old_words, new_words = old.split(), new.split()
            out = []
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old_words, b=new_words, autojunk=False).get_opcodes():
                if op == "equal":
                    out.append(html.escape(" ".join(old_words[i1:i2])))
                if op in ("delete", "replace"):
                    out.append(f'<del style="background:{d["neg"]}33">{html.escape(" ".join(old_words[i1:i2]))}</del>')
                if op in ("insert", "replace"):
                    out.append(f'<ins style="background:{d["pos"]}33;text-decoration:underline">'
                               f'{html.escape(" ".join(new_words[j1:j2]))}</ins>')
            st.markdown("**Redline** (struck through = removed, underlined = added)")
            st.markdown(f'<div style="line-height:1.9">{" ".join(out)}</div>', unsafe_allow_html=True)
