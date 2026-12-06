"""Markets: cross-asset prices, performance and comparisons."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from macrodesk import chrome, markets, ui
from macrodesk.config import ASSET_GROUPS, ASSETS_BY_SYMBOL, HEADLINE_SYMBOLS, MARKETS

chrome.page_header("Markets Data Center", "Markets",
                   "Stocks, Treasuries, currencies and commodities, from Wall Street to Raffles Place. Closing prices "
                   "from Yahoo Finance; yields move in basis points, everything else in percent.")

with st.spinner("Loading prices..."):
    try:
        snap = markets.snapshot()
        prices = markets.closes(tuple(a.symbol for a in MARKETS), "2y")
    except Exception as err:
        st.error(f"Couldn't load prices from Yahoo Finance ({err}). Try Refresh data in a minute.")
        st.stop()

# ------------------------------------------------------------------ headline tiles
cols = st.columns(4)
for k, sym in enumerate(HEADLINE_SYMBOLS):
    row = snap.loc[snap["symbol"] == sym]
    if row.empty or pd.isna(row["last"].iloc[0]):
        continue
    row = row.iloc[0]
    is_yield = row["unit"] == "yield"
    # Up is "good" only for equities and gold; a rising VIX is bad; for yields and FX it depends.
    delta_color = "inverse" if sym == "^VIX" else ("off" if row["group"] in ("Rates", "FX", "Commodities") else "normal")
    spark = prices[sym].dropna().tail(63) if sym in prices else None
    with cols[k % 4]:
        st.metric(row["name"], f"{row['last']:,.2f}{'%' if is_yield else ''}", ui.fmt_change(row["1D"], is_yield),
                  delta_color=delta_color, border=True, chart_data=spark, chart_type="line",
                  help=f"{sym}, close on {row['as_of']}; change on the previous close; line = last 3 months.")

# ------------------------------------------------------------------ filters (one row, scoping everything below)
f1, f2 = st.columns([3, 2])
groups = f1.pills("Asset groups", ASSET_GROUPS, selection_mode="multi", default=ASSET_GROUPS,
                  wrap=True) or ASSET_GROUPS
horizon = f2.segmented_control("Horizon", list(markets.HORIZONS), default="1M", wrap=True) or "1M"
view = snap[snap["group"].isin(groups)].copy()

# ------------------------------------------------------------------ performance table
st.subheader("Performance")
table = view[["name", "group", "region", "last", *markets.HORIZONS, "unit", "as_of"]].copy()
table["unit"] = table["unit"].map({"yield": "bp", "price": "%"})


def shade(row):
    shader = ui.diverging_cells(cap=25 if row["unit"] == "bp" else 5)
    return [shader(row[c]) if c in markets.HORIZONS else "" for c in row.index]


st.dataframe(
    table.style.apply(shade, axis=1).format({c: "{:+.2f}" for c in markets.HORIZONS} | {"last": "{:,.2f}"}, na_rep="—"),
    width="stretch", hide_index=True, height=min(38 * (len(table) + 1), 720),
    column_config={"name": "Asset", "group": "Group", "region": "Region", "last": "Last",
                   "unit": st.column_config.TextColumn("Units", help="Changes in % for prices, basis points for yields"),
                   "as_of": "Close date"})

# ------------------------------------------------------------------ ranked changes (prices only: % and bp don't share an axis)
movers = view[view["unit"] == "price"].dropna(subset=[horizon])
if not movers.empty:
    st.subheader(f"{horizon} change")
    ui.show(ui.ranked_bars(movers["name"], movers[horizon], x_title=f"{horizon} change (%)", suffix="%"))
    yields = view[view["unit"] == "yield"].dropna(subset=[horizon])
    if not yields.empty:
        st.caption("Treasury yields, " + horizon + ": " + ", ".join(
            f"{n} {v:+.0f} bp" for n, v in zip(yields["name"], yields[horizon])))

# ------------------------------------------------------------------ comparison chart
st.subheader("Compare paths")
c1, c2 = st.columns([3, 1])
choices = [a.symbol for a in MARKETS if a.unit == "price"]
picked = c1.multiselect("Assets (rebased to 100)", choices, default=["^GSPC", "^STI", "GC=F", "BZ=F", "DX-Y.NYB"],
                        format_func=lambda s: ASSETS_BY_SYMBOL[s].name, max_selections=8)
period = c2.selectbox("Period", ["3mo", "6mo", "ytd", "1y", "2y", "5y", "10y"], index=3)
if picked:
    try:
        hist = markets.closes(tuple(picked), period)
    except Exception as err:
        st.warning(f"Couldn't load that history ({err}).")
    else:
        rebased = markets.normalized(hist.ffill()).rename(columns=lambda s: ASSETS_BY_SYMBOL[s].name)
        colors = {ASSETS_BY_SYMBOL[s].name: c for s, c in ui.stable_colors("markets_compare", picked).items()}
        fig = ui.lines(rebased, height=380, y_title="Rebased (start = 100)", colors=colors)
        ui.reference_line(fig, 100)
        ui.show(fig)
        ui.data_view(hist.rename(columns=lambda s: ASSETS_BY_SYMBOL[s].name).sort_index(ascending=False),
                     "Show prices")

# ------------------------------------------------------------------ Treasury yields
st.subheader("US Treasury yields")
ylds = [a.symbol for a in MARKETS if a.unit == "yield"]
try:
    ytd = markets.closes(tuple(ylds), period)
except Exception as err:
    st.warning(f"Couldn't load yields ({err}).")
else:
    named = ytd.ffill().rename(columns=lambda s: ASSETS_BY_SYMBOL[s].name)
    ui.show(ui.lines(named, height=340, y_title="Yield", y_suffix="%"))
    ui.data_view(named.sort_index(ascending=False), "Show yields")
