"""Streamlit helpers shared by the pages: theme-aware colours, chart styling and formatting.

Colours follow one rule each:
  - identity (which series)  -> CATEGORICAL, assigned in fixed order, never cycled;
  - polarity (up/down, hawkish/dovish, positive/negative) -> DIVERGING blue / gray / red;
  - state (good/warning/serious/critical) -> STATUS, always shown with an icon and a label.
Light and dark values are separate, validated steps of the same hues.
"""
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# "Wall Street" categorical palette: navy, brass, teal, vermilion copper, slate violet, crimson, steel, olive.
# The order is part of the design: it passed the dataviz validator in both modes against the chart surfaces
# (currency paper #eaeddc / vault #0a1410; checked first on newsprint #f5f1e8 / midnight #0b111c): worst adjacent
# colour-blind separation dE 10.1, normal-vision floor met, lightness and chroma in band. Brass sits just under
# 3:1 on the light paper, so every chart keeps its table view.
CATEGORICAL = {
    "light": ["#2459a6", "#b8860b", "#0b8a74", "#cc5f24", "#6a5acd", "#b23a48", "#2f8fb5", "#7d8f1f"],
    "dark": ["#5b93e6", "#c4912c", "#2aa592", "#dc7140", "#9b8cf0", "#e2626f", "#3c9fc8", "#8fa02c"],
}
DIVERGING = {   # neg (crimson: hawkish / hikes / falls), mid (gray-green), pos (navy blue: dovish / cuts / gains)
    "light": {"neg": "#b23a48", "mid": "#a9b29c", "pos": "#2459a6"},
    "dark": {"neg": "#e2626f", "mid": "#3f5448", "pos": "#5b93e6"},
}
# Engraving ink on currency paper by day, pale ink in the vault by night (see .streamlit/config.toml).
INK = {
    "light": {"primary": "#15201a", "secondary": "#4f5b52", "grid": "#d3d9c4", "axis": "#9aa38e"},
    "dark": {"primary": "#e6eadb", "secondary": "#9fb0a5", "grid": "#1b2c23", "axis": "#2f4639"},
}
SURFACE = {"light": "#eaeddc", "dark": "#0a1410"}   # the panel colour charts sit on
STATUS_ICON = {"good": "✅", "warning": "⚠️", "serious": "🟠", "critical": "🔴", "unknown": "❔"}
FONT = '"Libre Franklin", system-ui, -apple-system, "Segoe UI", sans-serif'


def mode():
    """'light' or 'dark', following the app's active theme."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def series_colors():
    return CATEGORICAL[mode()]


def surface():
    """The page background, for the 2px ring that separates overlapping markers."""
    return SURFACE[mode()]


def color_map(keys):
    """Stable colour per entity: the i-th key of a fixed list gets slot i (wrapping is avoided by callers)."""
    palette = series_colors()
    return {k: palette[i % len(palette)] for i, k in enumerate(keys)}


def stable_colors(key, items):
    """Colours for a user's selection that survive changes to it.

    Each item keeps the palette slot it got when first selected; a slot freed by
    a deselected item is reused by the next new one. (Selections are capped at 8.)
    """
    slots = st.session_state.setdefault(f"_colors_{key}", {})
    for gone in [k for k in slots if k not in items]:
        del slots[gone]
    for item in items:
        if item not in slots:
            free = [i for i in range(8) if i not in slots.values()]
            slots[item] = free[0] if free else len(slots) % 8
    palette = series_colors()
    return {item: palette[slots[item]] for item in items}


def polarity_color(value, positive_is="pos"):
    """Blue for positive values, red for negative, gray for ~zero (flip with positive_is='neg')."""
    d = DIVERGING[mode()]
    if value is None or (isinstance(value, float) and math.isnan(value)) or abs(value) < 1e-9:
        return d["mid"]
    up, down = (d["pos"], d["neg"]) if positive_is == "pos" else (d["neg"], d["pos"])
    return up if value > 0 else down


def style(fig, height=340, y_title=None, x_title=None, legend=True, hover="x unified", y_suffix=None):
    """Quiet chart chrome: transparent background, hairline grid, legend above the plot."""
    ink = INK[mode()]
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=48 if legend else 24, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=ink["primary"], size=13),
        showlegend=legend, hovermode=hover,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None,
                    font=dict(color=ink["secondary"], size=12)),
        hoverlabel=dict(font=dict(family=FONT, size=12, color=ink["primary"]), bgcolor=SURFACE[mode()],
                        bordercolor=ink["axis"]),
    )
    # automargin: grow the margins to fit tick labels and titles instead of clipping them.
    fig.update_xaxes(automargin=True, showgrid=False, linecolor=ink["axis"], ticks="",
                     tickfont=dict(color=ink["secondary"]),
                     title=dict(text=x_title, font=dict(color=ink["secondary"], size=12)) if x_title else None)
    fig.update_yaxes(automargin=True, gridcolor=ink["grid"], gridwidth=1, zeroline=False, linecolor=ink["axis"],
                     tickfont=dict(color=ink["secondary"]), ticksuffix=y_suffix or "",
                     title=dict(text=y_title, font=dict(color=ink["secondary"], size=12)) if y_title else None)
    return fig


def reference_line(fig, y, text="", dash="dot"):
    """A thin horizontal guide (target, zero line) labelled at its right end."""
    ink = INK[mode()]
    fig.add_hline(y=y, line=dict(color=ink["axis"], width=1, dash=dash), annotation_text=text,
                  annotation_position="top right", annotation_font=dict(color=ink["secondary"], size=11))
    return fig


def lines(df, title=None, height=340, y_title=None, y_suffix=None, colors=None, shape="linear", end_labels=True):
    """Line chart, one trace per column; the last value of up to four series is labelled at the line end."""
    fig = go.Figure()
    colors = colors or color_map(df.columns)
    for col in df.columns:
        s = df[col].dropna()
        if s.empty:
            continue
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=str(col), mode="lines", line_shape=shape,
                                 line=dict(width=2, color=colors.get(col)),
                                 hovertemplate="%{y:,.2f}" + (y_suffix or "")))
    if end_labels and 0 < len(df.columns) <= 4:
        for col in df.columns:
            s = df[col].dropna()
            if len(s):
                fig.add_annotation(x=s.index[-1], y=s.iloc[-1], text=f"{s.iloc[-1]:,.2f}{y_suffix or ''}",
                                   showarrow=False, xanchor="left", xshift=6,
                                   font=dict(size=11, color=INK[mode()]["secondary"]))
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=15), x=0, xanchor="left", y=0.98))
    return style(fig, height=height, y_title=y_title, y_suffix=y_suffix, legend=len(df.columns) > 1)


def ranked_bars(labels, values, height=None, x_title=None, positive_is="pos", suffix="", hover_extra=None):
    """Horizontal bars sorted by value, coloured by sign (one series: polarity, not identity)."""
    data = pd.DataFrame({"label": labels, "value": values}).dropna().sort_values("value")
    colors = [polarity_color(v, positive_is) for v in data["value"]]
    custom = hover_extra.reindex(data.index) if hover_extra is not None else None
    fig = go.Figure(go.Bar(
        x=data["value"], y=data["label"], orientation="h", marker=dict(color=colors, cornerradius=4),
        customdata=custom, hovertemplate="%{y}: %{x:+,.2f}" + suffix + ("<br>%{customdata}" if custom is not None else "")
        + "<extra></extra>"))
    fig.update_layout(bargap=0.25)
    style(fig, height=height or max(220, 26 * len(data) + 60), x_title=x_title, legend=False, hover="closest")
    fig.update_xaxes(showgrid=True, gridcolor=INK[mode()]["grid"], zeroline=True,
                     zerolinecolor=INK[mode()]["axis"], zerolinewidth=1, ticksuffix=suffix)
    fig.update_yaxes(showgrid=False)
    return fig


def show(fig, key=None):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False})


def data_view(df, label="Show data", **kwargs):
    """Every chart gets a table twin."""
    with st.expander(label):
        st.dataframe(df, width="stretch", **kwargs)


def diverging_cells(cap=5.0, positive_is="pos"):
    """A pandas Styler function that shades cells by sign and size (text keeps its normal colour)."""
    d = DIVERGING[mode()]

    def rgba(hex_color, alpha):
        h = hex_color.lstrip("#")
        return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha:.2f})"

    def shade(v):
        if v is None or not isinstance(v, (int, float)) or math.isnan(v) or v == 0:
            return ""
        up, down = (d["pos"], d["neg"]) if positive_is == "pos" else (d["neg"], d["pos"])
        alpha = 0.08 + 0.32 * min(abs(v) / cap, 1.0)
        return f"background-color: {rgba(up if v > 0 else down, alpha)}"
    return shade


def fmt(value, decimals=2, suffix="", signed=False):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:{'+' if signed else ''},.{decimals}f}{suffix}"


def fmt_change(value, is_yield):
    """'+1.24%' for prices, '+6 bp' for yields."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return f"{value:+.0f} bp" if is_yield else f"{value:+.2f}%"


def safe_md(text):
    """Escape characters Streamlit's markdown would misread ('$' starts LaTeX)."""
    return (text or "").replace("$", "\\$")


def status_line(status, label):
    """Status = icon + label, never colour alone."""
    return f"{STATUS_ICON.get(status, '❔')} {label}"


def stance_tag(label):
    return {"Hawkish": "▲ Hawkish", "Dovish": "▼ Dovish", "Balanced": "◆ Balanced"}.get(label, "· No clear signal")


def link(title, url):
    """A markdown link whose text can't break the link syntax."""
    title = safe_md((title or "").replace("[", "(").replace("]", ")"))
    return f"[{title}]({url.replace(')', '%29')})" if url else title


def source_errors(errors, what="Some sources"):
    """Show failed sources without stopping the page."""
    if errors:
        with st.expander(f"⚠️ {what} couldn't be reached ({len(errors)})"):
            for key, err in errors.items():
                st.write(f"**{key}**: {err}")
