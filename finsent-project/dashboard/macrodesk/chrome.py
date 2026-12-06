"""The Wall Street look: a dollar-bill page, the masthead, ticker tape, page headers and colophon.

Colours and fonts come from .streamlit/config.toml (currency paper and greenback ink
by day, the vault at night); this module adds what a theme can't express: the
banknote texture (lathe-work waves and guilloche rosettes from textures.py), the
masthead framed like the top of a bill with its two seals, the New York dateline
and NYSE status, the scrolling ticker tape, kicker/headline/deck page headers,
and solid "printed panels" behind tiles, charts and chat so data stays crisp.
"""
import html
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from . import markets, textures, ui

NY = ZoneInfo("America/New_York")
OPEN, CLOSE = time(9, 30), time(16, 0)

# (Yahoo ticker, tape label)
TAPE = [("^GSPC", "S&P 500"), ("^NDX", "NASDAQ 100"), ("^RUT", "RUSSELL 2000"), ("^VIX", "VIX"),
        ("^TNX", "UST 10Y"), ("^IRX", "UST 3M"), ("DX-Y.NYB", "DOLLAR INDEX"), ("EURUSD=X", "EUR/USD"),
        ("JPY=X", "USD/JPY"), ("SGD=X", "USD/SGD"), ("GC=F", "GOLD"), ("CL=F", "WTI CRUDE"),
        ("BZ=F", "BRENT"), ("HG=F", "COPPER"), ("BTC-USD", "BITCOIN"), ("^STOXX50E", "EURO STOXX 50"),
        ("^FTSE", "FTSE 100"), ("^N225", "NIKKEI 225"), ("^HSI", "HANG SENG"), ("^STI", "STRAITS TIMES")]

# Per-mode palette: ink, paper and the engraving lines of the texture.
PALETTES = {
    "light": {   # currency paper, greenback and black ink
        "ink": "#15201a", "muted": "#4f5b52", "rule": "#15201a", "hair": "#c4cbb2", "accent": "#1c4d36",
        "brass": "#a8832f", "paper": "#eaeddc", "panel": "rgba(234,237,220,.95)", "up": "#0a7d3e", "down": "#b3261e",
        "tape_bg": "#0c1f16", "tape_fg": "#eaeddc", "tape_gold": "#d4af37", "tape_up": "#5cc98a",
        "tape_down": "#ef6a6a", "tape_dim": "#7f9688", "tape_sep": "#2c4a3a",
        "line": "#2b5a40", "waves": 0.22, "rosette": 0.30, "hatch": "rgba(43,90,64,.045)", "seal": 0.45,
    },
    "dark": {    # the vault at night: engraving ink and gold
        "ink": "#e6eadb", "muted": "#9fb0a5", "rule": "#e6eadb", "hair": "#22382c", "accent": "#d4af37",
        "brass": "#d4af37", "paper": "#0a1410", "panel": "rgba(12,24,18,.95)", "up": "#5cc98a", "down": "#ef6a6a",
        "tape_bg": "#050c08", "tape_fg": "#e6eadb", "tape_gold": "#d4af37", "tape_up": "#5cc98a",
        "tape_down": "#ef6a6a", "tape_dim": "#7f9688", "tape_sep": "#1d3329",
        "line": "#8fc2a2", "waves": 0.07, "rosette": 0.09, "hatch": "rgba(143,194,162,.025)", "seal": 0.30,
    },
}

CSS = """
<style>
:root { --md-ink:$ink; --md-muted:$muted; --md-rule:$rule; --md-hair:$hair; --md-accent:$accent; --md-brass:$brass;
        --md-paper:$paper; --md-panel:$panel; --md-up:$up; --md-down:$down; --md-tape-bg:$tape_bg; --md-tape-fg:$tape_fg;
        --md-tape-gold:$tape_gold; --md-tape-up:$tape_up; --md-tape-down:$tape_down;
        --md-rosette:$rosette_uri; --md-seal-rosette:$seal_uri; }

/* the page is a dollar bill: currency paper, lathe-work waves, fine engraving and two guilloche rosettes */
.stApp, [data-testid="stApp"] {
  background-color: var(--md-paper) !important;
  background-image: var(--md-rosette), var(--md-rosette), $waves_uri,
                    repeating-linear-gradient(115deg, $hatch 0 1px, transparent 1px 5px) !important;
  background-size: 700px 700px, 470px 470px, 240px 44px, auto !important;
  background-position: right -230px top 70px, left -190px bottom -210px, 0 0, 0 0 !important;
  background-repeat: no-repeat, no-repeat, repeat, repeat !important;
  background-attachment: fixed, fixed, fixed, fixed !important;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"] { background: transparent !important; }
[data-testid="stHeader"] { background: color-mix(in srgb, var(--md-paper) 88%, transparent) !important; backdrop-filter: blur(6px); }

/* printed panels: solid paper behind data so the texture never fights it */
[data-testid="stMetric"], [data-testid="stExpander"] details, [data-testid="stChatMessage"] { background: var(--md-panel); }
[data-testid="stPlotlyChart"] { background: var(--md-panel); border: 1px solid var(--md-hair); padding: .3rem .3rem 0; }

/* masthead: framed like the top of a bill, with two seals */
.md-mast { position:relative; text-align:center; color:var(--md-ink); margin:-1.2rem 0 .35rem; padding:.7rem 1.4rem 0;
           border:1px solid var(--md-rule); outline:1px solid var(--md-rule); outline-offset:-6px;
           background: color-mix(in srgb, var(--md-paper) 55%, transparent) $waves_strong_uri; }
.md-mast__ears { display:flex; justify-content:space-between; font:600 .66rem/1 "Libre Franklin",sans-serif;
                 letter-spacing:.18em; text-transform:uppercase; color:var(--md-muted); padding:.25rem .3rem .4rem; }
.md-mast__row { display:flex; align-items:center; justify-content:center; gap:1.6rem; }
.md-mast__title { font-family:"Playfair Display",Georgia,serif; font-weight:900; text-transform:uppercase;
                  font-size:clamp(2.1rem, 5.2vw, 4rem); line-height:1; letter-spacing:.015em; margin:.15rem 0 .55rem; }
.md-seal { flex:none; width:66px; height:66px; border-radius:50%; display:grid; place-items:center;
           border:2px solid currentColor; box-shadow: inset 0 0 0 4px var(--md-paper), inset 0 0 0 5px currentColor;
           background: var(--md-seal-rosette) center / 120% 120% no-repeat, var(--md-paper);
           font:900 1.5rem/1 "Playfair Display",Georgia,serif; }
.md-seal--fed { color: var(--md-ink); }          /* black, like the Federal Reserve seal */
.md-seal--treasury { color: var(--md-accent); }  /* green, like the Treasury seal */
.md-mast__dateline { display:flex; flex-wrap:wrap; justify-content:center; gap:.4rem 1.4rem; margin: 0 -1.4rem;
                     border-top:3px solid var(--md-rule); padding:.45rem 1rem .42rem; background: var(--md-panel);
                     font:600 .72rem/1.2 "Libre Franklin",sans-serif; letter-spacing:.12em; text-transform:uppercase; }
.md-status { display:inline-flex; align-items:center; gap:.4rem; }
.md-status i { width:.5rem; height:.5rem; border-radius:50%; background:var(--md-muted); display:inline-block; }
.md-status--open i { background:var(--md-up); box-shadow:0 0 0 3px color-mix(in srgb, var(--md-up) 25%, transparent); }
.md-status--pre i, .md-status--after i { background:var(--md-brass); }
@media (max-width: 760px) { .md-seal { display:none; } .md-mast__ears span:last-child { display:none; } }

/* ticker tape */
.md-tape { overflow:hidden; white-space:nowrap; background:var(--md-tape-bg); color:var(--md-tape-fg);
           border-top:1px solid var(--md-tape-gold); border-bottom:1px solid var(--md-tape-gold);
           font:500 .8rem/2.15rem "IBM Plex Mono",ui-monospace,monospace; margin:.25rem 0 1.1rem; }
.md-tape__track { display:inline-block; animation:md-tape 120s linear infinite; }
.md-tape:hover .md-tape__track { animation-play-state:paused; }
.md-tape__item { padding:0 1.6rem 0 0; }
.md-tape__item b { color:var(--md-tape-gold); font-weight:600; letter-spacing:.04em; margin-right:.45rem; }
.md-tape__item .up { color:var(--md-tape-up); } .md-tape__item .down { color:var(--md-tape-down); }
.md-tape__item .flat { color:$tape_dim; }
.md-tape__sep { color:$tape_sep; padding-right:1.6rem; }
@keyframes md-tape { from { transform:translateX(0); } to { transform:translateX(-50%); } }
@media (prefers-reduced-motion: reduce) { .md-tape__track { animation:none; } .md-tape { overflow-x:auto; } }

/* page header: kicker, headline, deck */
.md-head { margin:.4rem 0 1rem; color:var(--md-ink); }
.md-kicker { display:inline-block; font:700 .72rem/1 "Libre Franklin",sans-serif; letter-spacing:.18em;
             text-transform:uppercase; color:var(--md-accent); border-bottom:2px solid var(--md-brass); padding-bottom:.3rem; }
.md-head h1 { font-family:"Playfair Display",Georgia,serif; font-weight:800; font-size:clamp(1.9rem,3.6vw,2.7rem);
              line-height:1.08; margin:.55rem 0 .35rem; padding:0; color:var(--md-ink); }
.md-deck { font-family:"Playfair Display",Georgia,serif; font-style:italic; font-size:1.08rem; line-height:1.45;
           color:var(--md-muted); margin:0; max-width:56rem; }

/* section headings get a newspaper rule; Playfair's old-style figures make "1M" read "ıM", so use lining ones */
[data-testid="stMain"] [data-testid="stHeading"] h3 { border-top:2px solid var(--md-rule); padding-top:.5rem; margin-top:.6rem; }
h1, h2, h3, h4, .md-mast__title, .md-head h1, .md-deck { font-variant-numeric: lining-nums; }

/* metric tiles: a stock-table box with a heavy top rule */
[data-testid="stMetric"] { border-top:3px solid var(--md-rule) !important; }
[data-testid="stMetricLabel"] p { text-transform:uppercase; letter-spacing:.09em; font-size:.7rem !important; font-weight:700; }
[data-testid="stMetricValue"] { font-variant-numeric: lining-nums; letter-spacing:-.01em; }

/* segmented controls and pills read like section labels */
[data-testid="stButtonGroup"] button p { text-transform:uppercase; letter-spacing:.07em; font-size:.76rem; font-weight:600; }

/* the colophon */
.md-colophon { margin-top:2.2rem; padding:.6rem 0 .2rem; border-top:3px double var(--md-rule); background: var(--md-panel);
               font:500 .74rem/1.5 "Libre Franklin",sans-serif; color:var(--md-muted); text-align:center; letter-spacing:.02em; }
.md-colophon b { letter-spacing:.14em; text-transform:uppercase; color:var(--md-ink); }
</style>
"""


def css(mode):
    """The stylesheet for 'light' or 'dark', with that mode's banknote texture."""
    p = PALETTES[mode]
    values = {k: str(v) for k, v in p.items()}
    values["waves_uri"] = textures.lathe_waves(p["line"], p["waves"])
    values["waves_strong_uri"] = textures.lathe_waves(p["line"], round(min(p["waves"] * 1.8, 0.5), 3))
    values["rosette_uri"] = textures.rosette(p["line"], p["rosette"])
    values["seal_uri"] = textures.rosette(p["line"], p["seal"], size=140, stroke=0.5)
    out = CSS
    for key in sorted(values, key=len, reverse=True):   # longest first, so $waves_uri isn't hit by $waves
        out = out.replace("$" + key, values[key])
    return out


def inject_css():
    st.html(css(ui.mode()))


def _clock(now):
    return f"{now.hour % 12 or 12}:{now:%M} {'AM' if now.hour < 12 else 'PM'}"


def market_status(now=None):
    """('open' | 'pre' | 'after' | 'closed', label) for the NYSE at a time (default: now). Ignores holidays."""
    now = (now or datetime.now(NY)).astimezone(NY)
    weekday, t = now.weekday() < 5, now.time()
    if weekday and OPEN <= t < CLOSE:
        return "open", "NYSE open · closes 4:00 PM ET"
    if weekday and time(4, 0) <= t < OPEN:
        return "pre", "Pre-market · opening bell 9:30 AM ET"
    if weekday and CLOSE <= t < time(20, 0):
        return "after", "After hours · NYSE closed"
    nxt = now.date() + timedelta(days=0 if (weekday and t < OPEN) else 1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    day = "today" if nxt == now.date() else "tomorrow" if nxt == now.date() + timedelta(days=1) else nxt.strftime("%A")
    return "closed", f"NYSE closed · opens {day} 9:30 AM ET"


def masthead(now=None):
    now = (now or datetime.now(NY)).astimezone(NY)
    state, label = market_status(now)
    st.html(f"""
<div class="md-mast">
  <div class="md-mast__ears"><span>Series {now.year} · FinSent Research</span><span>In Data We Trust</span></div>
  <div class="md-mast__row">
    <span class="md-seal md-seal--fed" aria-hidden="true">M</span>
    <div class="md-mast__title">The Macro Desk</div>
    <span class="md-seal md-seal--treasury" aria-hidden="true">$</span>
  </div>
  <div class="md-mast__dateline">
    <span>New York</span><span>{now:%A}, {now:%B} {now.day}, {now.year}</span><span>{_clock(now)} ET</span>
    <span class="md-status md-status--{state}"><i></i>{html.escape(label)}</span>
  </div>
</div>""")


def _tape_item(label, last, change, is_yield):
    if pd.isna(last):
        return ""
    value = f"{last:,.2f}%" if is_yield else (f"{last:,.4f}" if abs(last) < 10 else f"{last:,.2f}")
    if pd.isna(change):
        move, cls = "", "flat"
    else:
        cls = "up" if change > 0 else "down" if change < 0 else "flat"
        arrow = {"up": "▲", "down": "▼", "flat": "■"}[cls]
        move = f"{arrow} {abs(change):.0f}bp" if is_yield else f"{arrow} {abs(change):.2f}%"
    return (f'<span class="md-tape__item"><b>{html.escape(label)}</b>{value} '
            f'<span class="{cls}">{move}</span></span><span class="md-tape__sep">|</span>')


def tape_html(snapshot):
    """The ticker tape for a markets.snapshot() table (content repeated once for a seamless loop)."""
    rows = snapshot.set_index("symbol")
    items = "".join(_tape_item(label, rows.at[sym, "last"], rows.at[sym, "1D"], rows.at[sym, "unit"] == "yield")
                    for sym, label in TAPE if sym in rows.index)
    if not items:
        return ""
    return (f'<div class="md-tape" role="marquee" aria-label="Market ticker: last price and change on the day">'
            f'<div class="md-tape__track">{items}<span aria-hidden="true">{items}</span></div></div>')


def ticker_tape():
    """Draw the tape from the cached market snapshot (the same download the Markets page uses)."""
    try:
        tape = tape_html(markets.snapshot())
    except Exception:          # no prices right now: leave the tape out rather than break the page
        return
    if tape:
        st.html(tape)


def page_header(kicker, title, deck=None):
    deck_html = f'<p class="md-deck">{html.escape(deck)}</p>' if deck else ""
    st.html(f'<div class="md-head"><span class="md-kicker">{html.escape(kicker)}</span>'
            f'<h1>{html.escape(title)}</h1>{deck_html}</div>')


def colophon():
    st.html('<div class="md-colophon"><b>The Macro Desk</b> · Data: Yahoo Finance, BIS, FRED, World Bank, '
            'central bank feeds and Google News. Prices may be delayed. Sentiment by FinBERT. '
            'For research and education, not investment advice.</div>')
