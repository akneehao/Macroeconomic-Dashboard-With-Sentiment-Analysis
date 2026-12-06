"""Macro Monitor: US macro indicators (FRED), recession and stress signals, and a global snapshot."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from macrodesk import chrome, fred, macro_calcs, ui, worldbank
from macrodesk.config import MACRO_CATEGORIES, MACRO_SERIES

chrome.page_header("The Economy", "Macro Monitor",
                   "Inflation, jobs, growth, credit and liquidity, and the recession signals Wall Street watches. "
                   "US data from FRED, global data from the World Bank; each figure shows its own release date.")

CURVE = {"3M": "DGS3MO", "2Y": "DGS2", "5Y": "DGS5", "10Y": "DGS10", "30Y": "DGS30"}
EXTRA = ["NROU", *CURVE.values()]

with st.spinner("Loading FRED data..."):
    data, errors = fred.many([m.id for m in MACRO_SERIES] + EXTRA)
ui.source_errors(errors, "Some FRED series")

# ------------------------------------------------------------------ recession and stress signals
st.subheader("Recession and stress signals")
cols = st.columns(len(macro_calcs.RISK_RULES))
for col, sig in zip(cols, macro_calcs.risk_signals(data)):
    with col:
        st.metric(sig["name"], ui.fmt(sig["value"], 2), ui.status_line(sig["status"], sig["label"]),
                  delta_color="off", delta_arrow="off", border=True,
                  help=f"{sig['meaning']} Latest: {sig['date']}.")

# ------------------------------------------------------------------ category view
f1, f2 = st.columns([4, 1])
category = f1.segmented_control("Category", [*MACRO_CATEGORIES, "Global"], default="Inflation",
                                wrap=True) or "Inflation"
years = f2.selectbox("Window", [2, 5, 10, 20, 50], index=1, format_func=lambda y: f"{y} years")
start = pd.Timestamp.today() - pd.DateOffset(years=years)


def series(series_id, how="level"):
    s = data.get(series_id)
    if s is None:
        return pd.Series(dtype=float)
    t = macro_calcs.transform(s, how)
    return t[t.index >= start]


def frame(spec):
    """{label: (series id, transform)} -> DataFrame of the transformed series."""
    return pd.DataFrame({label: series(sid, how) for label, (sid, how) in spec.items()})


def indicator_table(cat):
    rows = []
    for m in MACRO_SERIES:
        if m.category != cat or m.id not in data:
            continue
        info = macro_calcs.summarize(data[m.id], m.transform) or {}
        rows.append({"Indicator": m.label, "Latest": info.get("value"), "Previous": info.get("previous"),
                     "Year ago": info.get("year_ago"), "Units": m.units, "Date": info.get("date"),
                     "FRED id": f"https://fred.stlouisfed.org/series/{m.id}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Latest": st.column_config.NumberColumn(format="%.2f"),
                                "Previous": st.column_config.NumberColumn(format="%.2f"),
                                "Year ago": st.column_config.NumberColumn(format="%.2f"),
                                "FRED id": st.column_config.LinkColumn("Source", display_text=r".*/series/(.*)")})


def chart(df, title, y_suffix="%", ref=None, ref_text="", shape="linear"):
    if df.dropna(how="all").empty:
        st.caption(f"{title}: no data")
        return
    fig = ui.lines(df, title=title, height=320, y_suffix=y_suffix, shape=shape)
    if ref is not None:
        ui.reference_line(fig, ref, ref_text)
    ui.show(fig)


def polarity_bars(s, title, suffix=""):
    s = s.dropna()
    if s.empty:
        return
    fig = go.Figure(go.Bar(x=s.index, y=s.values, marker=dict(color=[ui.polarity_color(v) for v in s.values]),
                           hovertemplate="%{x|%b %Y}: %{y:+,.1f}" + suffix + "<extra></extra>"))
    fig.update_layout(title=dict(text=title, font=dict(size=15), x=0, y=0.98), bargap=0.15)
    ui.style(fig, height=320, legend=False, hover="closest", y_suffix=suffix)
    ui.show(fig)


if category == "Global":
    with st.spinner("Loading World Bank data..."):
        table, wb_errors = worldbank.snapshot()
    ui.source_errors(wb_errors, "Some World Bank indicators")
    st.caption("Annual data, so the latest year is usually last year. Use it for structure (growth gaps, external "
               "balances), not the latest print.")
    value_cols = [c for c in table.columns if c not in ("iso3", "country") and not c.endswith(" year")]
    st.dataframe(table[["country", *[c for c in table.columns if c in value_cols or c.endswith(' year')]]],
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in value_cols}
                 | {c: st.column_config.NumberColumn(format="%d") for c in table.columns if c.endswith(" year")})
    c1, c2 = st.columns(2)
    for col, metric in zip((c1, c2), ("GDP growth (%)", "Current account (% of GDP)")):
        if metric in table:
            with col:
                st.markdown(f"**{metric}**")
                ui.show(ui.ranked_bars(table["country"], table[metric], suffix="%"))
else:
    indicator_table(category)
    left, right = st.columns(2)
    if category == "Inflation":
        with left:
            chart(frame({"CPI": ("CPIAUCSL", "yoy"), "Core CPI": ("CPILFESL", "yoy"), "PCE": ("PCEPI", "yoy"),
                         "Core PCE": ("PCEPILFE", "yoy")}), "Consumer prices, % y/y", ref=2, ref_text="2% target")
        with right:
            chart(frame({"5Y breakeven": ("T5YIE", "level"), "5Y5Y forward": ("T5YIFR", "level")}),
                  "Market inflation expectations", ref=2, ref_text="2%")
    elif category == "Labour":
        with left:
            chart(frame({"Unemployment rate": ("UNRATE", "level"), "CBO natural rate": ("NROU", "level")}),
                  "Unemployment vs its natural rate")
        with right:
            polarity_bars(series("PAYEMS", "diff"), "Nonfarm payrolls, monthly change (thousands)")
        with left:
            chart(frame({"Initial claims": ("ICSA", "level")}), "Initial jobless claims (weekly)", y_suffix="")
        with right:
            chart(frame({"Sahm rule": ("SAHMREALTIME", "level")}), "Sahm rule indicator (pp)", y_suffix="",
                  ref=0.5, ref_text="0.5 = triggered")
    elif category == "Growth":
        with left:
            polarity_bars(series("A191RL1Q225SBEA"), "Real GDP growth, q/q annualised", suffix="%")
        with right:
            chart(frame({"Industrial production": ("INDPRO", "yoy"), "Retail sales": ("RSAFS", "yoy")}),
                  "Activity, % y/y", ref=0)
        with left:
            chart(frame({"Consumer sentiment": ("UMCSENT", "level")}), "University of Michigan consumer sentiment",
                  y_suffix="")
    elif category == "Policy & rates":
        with left:
            snap = {}
            last_day = max((data[s].index[-1] for s in CURVE.values() if s in data), default=None)
            for label, offset in (("Latest", None), ("1 month ago", pd.DateOffset(months=1)),
                                  ("1 year ago", pd.DateOffset(years=1))):
                if last_day is None:
                    break
                when = last_day - offset if offset else last_day
                snap[f"{label} ({when:%d %b %Y})"] = {m: data[s].asof(when) for m, s in CURVE.items() if s in data}
            curve = pd.DataFrame(snap)
            fig = go.Figure()
            colors = ui.series_colors()
            for k, col in enumerate(curve.columns):
                fig.add_trace(go.Scatter(x=curve.index, y=curve[col], name=col, mode="lines+markers",
                                         line=dict(width=2, color=colors[k]), marker=dict(size=8),
                                         hovertemplate="%{x}: %{y:.2f}%<extra>" + col + "</extra>"))
            fig.update_layout(title=dict(text="Treasury yield curve", font=dict(size=15), x=0, y=0.98))
            ui.show(ui.style(fig, height=320, y_suffix="%", hover="x unified"))
        with right:
            chart(frame({"10Y–2Y": ("T10Y2Y", "level"), "10Y–3M": ("T10Y3M", "level")}),
                  "Curve spreads (pp)", y_suffix="", ref=0, ref_text="inverted below 0")
        with left:
            chart(frame({"Fed funds target (upper)": ("DFEDTARU", "level"), "2Y Treasury": ("DGS2", "level"),
                         "10Y Treasury": ("DGS10", "level")}), "Policy rate and Treasury yields")
        with right:
            chart(frame({"10Y real yield (TIPS)": ("DFII10", "level"), "30Y mortgage": ("MORTGAGE30US", "level")}),
                  "Real yields and mortgage rates")
    elif category == "Credit & conditions":
        with left:
            chart(frame({"High yield": ("BAMLH0A0HYM2", "level"), "Investment grade": ("BAMLC0A0CM", "level")}),
                  "Corporate credit spreads (OAS)")
        with right:
            chart(frame({"Chicago Fed NFCI": ("NFCI", "level"), "St. Louis Fed stress": ("STLFSI4", "level")}),
                  "Financial conditions and stress (0 = average)", y_suffix="", ref=0)
        with left:
            chart(frame({"VIX": ("VIXCLS", "level")}), "Equity implied volatility (VIX)", y_suffix="",
                  ref=30, ref_text="stress")
        with right:
            chart(frame({"Broad dollar index": ("DTWEXBGS", "level")}), "Trade-weighted US dollar", y_suffix="")
    elif category == "Liquidity":
        with left:
            bs = pd.DataFrame({"Fed total assets": series("WALCL") / 1e6, "Bank reserves": series("WRESBAL") / 1e6})
            chart(bs, "Fed balance sheet and reserves ($ trillion)", y_suffix="")
        with right:
            chart(frame({"Overnight reverse repo": ("RRPONTSYD", "level")}), "Overnight reverse repo ($ billion)",
                  y_suffix="")
        with left:
            chart(frame({"M2": ("M2SL", "yoy")}), "M2 money supply, % y/y", ref=0)
