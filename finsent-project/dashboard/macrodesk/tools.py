"""The AI analyst's custom tools.

Each tool is a plain function over the dashboard's data layer. The agent (see
agent_spec.py) only sees the name, description and input schema; when it calls a
tool, the dashboard runs the function locally and sends the JSON result back.
The same registry drives both sides, so a tool can't be declared without an
implementation or vice versa.
"""
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from html.parser import HTMLParser
from typing import Callable
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from . import fred, http, insights, macro_calcs, markets, policy_rates, sentiment, stance, worldbank
from .config import (ASSET_GROUPS, ASSETS_BY_SYMBOL, BANKS_BY_CODE, MACRO_CATEGORIES, MACRO_SERIES,
                     TAYLOR_INPUTS, WB_COUNTRIES, WEB_DOMAINS, Asset)

MAX_RESULT_CHARS = 40_000


class ToolInputError(ValueError):
    """The model passed an input the tool can't use; the message tells it how to fix the call."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable
    label: str          # short progress label shown in the chat while the tool runs


TOOLS = {}          # offered to every provider
WEB_TOOLS = {}      # only for providers without built-in web tools (Gemini here; Claude has web_fetch)


def tool(name, description, properties=None, required=(), label="", web=False):
    def register(fn):
        schema = {"type": "object", "properties": properties or {}, "required": list(required),
                  "additionalProperties": False}
        (WEB_TOOLS if web else TOOLS)[name] = Tool(name, description.strip(), schema, fn, label or name)
        return fn
    return register


def get(name):
    return TOOLS.get(name) or WEB_TOOLS.get(name)


def definitions():
    """Custom-tool definitions in the shape Managed Agents expects (Claude has its own web tools)."""
    return [{"type": "custom", "name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in TOOLS.values()]


def all_tools():
    """Every tool, including the web tools, for providers that need them."""
    return {**TOOLS, **WEB_TOOLS}


def _clean(value):
    """Make a result JSON-friendly and compact: round floats, turn dates and numpy types into plain values."""
    if isinstance(value, pd.DataFrame):
        return _clean(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return _clean(value.to_dict())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, datetime):          # includes pd.Timestamp
        midnight = value.hour == value.minute == value.second == 0 and value.tzinfo is None
        return value.date().isoformat() if midnight else value.isoformat(timespec="minutes")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) or math.isinf(value) else round(float(value), 4)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def run(name, tool_input):
    """Run one tool. Returns (result text, is_error)."""
    t = get(name)
    if t is None:
        return json.dumps({"error": f"Unknown tool {name!r}. Available: {sorted(all_tools())}"}), True
    if not isinstance(tool_input, dict):
        return json.dumps({"error": "Tool input must be a JSON object."}), True
    unknown = set(tool_input) - set(t.input_schema["properties"])
    if unknown:
        return json.dumps({"error": f"Unexpected argument(s) {sorted(unknown)} for {name}."}), True
    try:
        result = t.fn(**tool_input)
        text = json.dumps(_clean(result), ensure_ascii=False, separators=(",", ":"))
    except ToolInputError as err:
        return json.dumps({"error": str(err)}), True
    except Exception as err:   # data source down, bad ticker, ...: tell the model, don't crash the chat
        return json.dumps({"error": f"{type(err).__name__}: {err}"}), True
    if len(text) > MAX_RESULT_CHARS:   # the tools are designed to stay well below this
        text = text[:MAX_RESULT_CHARS] + f' ... [result cut at {MAX_RESULT_CHARS} of {len(text)} characters]'
    return text, False


def _bank(code):
    code = str(code).strip().upper()
    if code not in BANKS_BY_CODE:
        raise ToolInputError(f"Unknown central bank {code!r}. Use one of: {', '.join(BANKS_BY_CODE)}")
    return BANKS_BY_CODE[code]


def _records(df, columns=None):
    df = df if columns is None else df[[c for c in columns if c in df.columns]]
    return df.replace({np.nan: None}).to_dict(orient="records")


# --------------------------------------------------------------------------- markets

@tool("get_market_snapshot", """
Latest levels and changes for the dashboard's cross-asset watchlist from Yahoo Finance: equity
indices (US, Europe, Japan, China, Hong Kong, Singapore STI, India, Korea, Indonesia, EM), US
Treasury yields, FX (DXY, EUR, JPY, GBP, CNY, SGD, AUD, INR, KRW, IDR), commodities (oil, gas,
gold, silver, copper, grains), volatility (VIX, MOVE) and crypto. Changes are over 1D, 1W, 1M,
3M, YTD and 1Y: percent for prices, basis points for yields. Filter by asset group, or pass extra
Yahoo tickers (e.g. "D05.SI" for DBS, "^GDAXI" for the DAX) to include them.""",
      {"groups": {"type": "array", "items": {"type": "string", "enum": ASSET_GROUPS},
                  "description": "Only these asset groups (default: all)."},
       "symbols": {"type": "array", "items": {"type": "string"}, "maxItems": 15,
                   "description": "Extra Yahoo Finance tickers to include."}},
      label="Checking market prices")
def get_market_snapshot(groups=None, symbols=None):
    assets = [a for a in ASSETS_BY_SYMBOL.values() if not groups or a.group in groups]
    for sym in symbols or []:
        sym = str(sym).strip()
        if sym and sym not in ASSETS_BY_SYMBOL:
            assets.append(Asset(sym, sym, "Other"))
        elif sym in ASSETS_BY_SYMBOL and ASSETS_BY_SYMBOL[sym] not in assets:
            assets.append(ASSETS_BY_SYMBOL[sym])
    if not assets:
        raise ToolInputError(f"No assets match groups={groups}. Groups are: {ASSET_GROUPS}")
    table = markets.snapshot(assets)
    missing = table.loc[table["last"].isna(), "symbol"].tolist()
    rows = _records(table.dropna(subset=["last"]),
                    ["symbol", "name", "group", "last", "as_of", *markets.HORIZONS])
    return {"source": "Yahoo Finance (closing prices; may be delayed)",
            "change_units": "percent for prices, basis points for Rates-group yields",
            "assets": rows, "no_data_for": missing}


@tool("get_price_history", """
Price-history statistics for any single Yahoo Finance ticker (index, stock, ETF, FX pair, future,
crypto): changes over standard horizons, high/low with dates, annualised volatility, maximum and
current drawdown, and the last 26 weekly closes. Use it for trend and risk questions.""",
      {"symbol": {"type": "string", "description": "Yahoo ticker, e.g. '^GSPC', 'CL=F', 'SGD=X', 'D05.SI'."},
       "period": {"type": "string", "enum": markets.PERIODS, "description": "Look-back window (default 1y)."}},
      required=["symbol"], label="Reading price history")
def get_price_history(symbol, period="1y"):
    if period not in markets.PERIODS:
        raise ToolInputError(f"period must be one of {markets.PERIODS}")
    return {"source": "Yahoo Finance", **markets.stats(str(symbol).strip(), period)}


# --------------------------------------------------------------------------- central banks

@tool("get_policy_rates", """
Current central bank policy rates for about 25 economies from the BIS policy-rate dataset: the
rate, its date, the last move (bp and date), changes over 3 and 12 months, the number of moves in
12 months, a cycle label (Hiking, Cutting, Paused, On hold), the instrument and the inflation
objective. MAS (Singapore) has no policy rate because it steers the S$NEER exchange-rate band, so it
isn't in this table; use get_central_bank_communications("MAS") for its stance. Codes: FED, ECB,
BOE, BOJ, PBOC, RBA, BOC, SNB, RBNZ, RIKSBANK, NORGES, RBI, BOK, BI, BNM, BOT, BSP, HKMA, SAMA, DN,
BCB, BANXICO, SARB, CBRT.""",
      {"banks": {"type": "array", "items": {"type": "string"}, "description": "Bank codes (default: all)."}},
      label="Checking central bank policy rates")
def get_policy_rates(banks=None):
    table = policy_rates.board()
    if banks:
        wanted = [_bank(b).code for b in banks]
        table = table[table["code"].isin(wanted)]
    return {"source": "BIS central bank policy rates (daily); latest date varies by bank",
            "banks": _records(table)}


@tool("get_rate_decisions", """
The full decision log for one central bank since a start date: every change in its policy rate
(date, new rate, change in bp) from BIS daily data, plus the current level. Series-break steps
(an instrument switch, not a decision) are flagged.""",
      {"bank": {"type": "string", "description": "Bank code, e.g. FED, ECB, BOJ, PBOC, RBI."},
       "since": {"type": "string", "description": "Start date YYYY-MM-DD (default 2020-01-01)."}},
      required=["bank"], label="Reading the rate decision log")
def get_rate_decisions(bank, since="2020-01-01"):
    b = _bank(bank)
    if not b.bis_area:
        raise ToolInputError(f"{b.name} has no policy interest rate ({b.instrument}).")
    try:
        start = pd.Timestamp(since)
    except ValueError as err:
        raise ToolInputError(f"since must be a date like 2022-01-01 ({err})") from None
    rates = policy_rates.daily_rates()
    if b.bis_area not in rates:
        raise ToolInputError(f"No BIS data for {b.name}.")
    log = policy_rates.decisions(rates, b.bis_area)
    log = log[log["date"] >= start]
    s = rates[b.bis_area].dropna()
    return {"bank": b.name, "instrument": b.instrument, "current_rate": float(s.iloc[-1]),
            "as_of": s.index[-1], "decisions": _records(log), "source": "BIS central bank policy rates"}


@tool("get_central_bank_communications", """
Latest communications about one central bank: official press releases and speeches where the bank
has an RSS feed (Fed, ECB, BoE, BoJ, SNB, RBI), plus recent news coverage. Each item has its date,
source, a rule-based hawkish/dovish score of its title and summary (-1 dovish to +1 hawkish), any
decision it announces (hike/cut/hold), and FinBERT sentiment of the title. Use web_fetch on an
item's link to read the full statement when it matters.""",
      {"bank": {"type": "string", "description": "Bank code, e.g. FED, ECB, BOE, BOJ, PBOC, MAS, RBA, RBI."},
       "limit": {"type": "integer", "minimum": 1, "maximum": 25, "description": "Number of items (default 12)."},
       "days": {"type": "integer", "minimum": 1, "maximum": 90, "description": "News look-back in days (default 30)."}},
      required=["bank"], label="Reading central bank communications")
def get_central_bank_communications(bank, limit=12, days=30):
    b = _bank(bank)
    df, errors = insights.communications(b.code, limit=int(limit), days=int(days))
    overall = None
    if not df.empty:
        overall = stance.score_text(" ".join(f"{t}. {s}" for t, s in zip(df["title"], df["summary"].fillna(""))))
        df = df.assign(published=df["published"].dt.strftime("%Y-%m-%d %H:%M UTC"), summary=df["summary"].str[:300])
    cols = ["published", "title", "source", "origin", "link", "summary", "stance", "stance_score", "decision",
            "finbert", "finbert_score"]
    return {"bank": b.name, "instrument": b.instrument, "inflation_objective": b.target,
            "overall_stance_of_items": {k: overall[k] for k in ("score", "label")} if overall else None,
            "items": _records(df, cols) if not df.empty else [], "fetch_errors": errors or None}


@tool("score_policy_stance", """
Score any central bank text (statement, minutes, speech, headline) for hawkish/dovish tone with
the dashboard's rule-based scorer. Returns a score from -1 (dovish) to +1 (hawkish), a label, any
decision announced (hike/cut/hold and size), and the most hawkish and most dovish sentences with
the cues that fired. It's a transparent heuristic; read the sentences it highlights.""",
      {"text": {"type": "string", "description": "The text to score (up to ~50,000 characters)."}},
      required=["text"], label="Scoring policy stance")
def score_policy_stance(text):
    if not str(text).strip():
        raise ToolInputError("text is empty")
    result = stance.score_text(str(text)[:50_000])
    simplify = lambda rows: [{"sentence": r["sentence"][:400], "hawkish": r["hawkish"], "dovish": r["dovish"],
                              "cues": [c[1] for c in r["cues"]]} for r in rows]
    result["top_hawkish"] = simplify(result["top_hawkish"])
    result["top_dovish"] = simplify(result["top_dovish"])
    result.pop("sentences")
    return result


# --------------------------------------------------------------------------- macro

def _indicator_rows(series_defs):
    data, errors = fred.many([m.id for m in series_defs])
    rows = []
    for m in series_defs:
        s = data.get(m.id)
        info = macro_calcs.summarize(s, m.transform) if s is not None else None
        rows.append({"id": m.id, "indicator": m.label, "category": m.category, "units": m.units,
                     **(info or {"value": None})})
    return rows, data, errors


@tool("get_macro_indicators", """
Latest US macro indicators from FRED with the previous reading and the value a year earlier:
inflation (CPI, core CPI, PCE, core PCE, breakevens, 5y5y), labour (unemployment, payrolls, claims,
Sahm rule), growth (real GDP, industrial production, retail sales, sentiment), policy & rates (fed
funds, 2Y/10Y, real yield, curve spreads, mortgages), credit & conditions (HY/IG spreads, NFCI,
stress index, VIX, dollar) and liquidity (Fed balance sheet, reserves, RRP, M2). Also returns
recession/stress signals (yield curve, Sahm rule, credit spreads, financial conditions, VIX).""",
      {"category": {"type": "string", "enum": MACRO_CATEGORIES, "description": "One category (default: all)."}},
      label="Reading US macro data")
def get_macro_indicators(category=None):
    defs = [m for m in MACRO_SERIES if not category or m.category == category]
    rows, data, errors = _indicator_rows(defs)
    risk_ids = [rule[0] for rule in macro_calcs.RISK_RULES]
    risk_data, risk_errors = fred.many(risk_ids)
    errors.update(risk_errors)
    return {"source": "FRED, Federal Reserve Bank of St. Louis", "indicators": rows,
            "risk_signals": macro_calcs.risk_signals(risk_data), "fetch_errors": errors or None}


@tool("get_fred_series", """
Any FRED series by id (there are 800,000+, e.g. 'CPIAUCSL', 'DGS10', 'IRLTLT01DEM156N' for the
German 10Y yield, 'ECBDFR' for the ECB deposit rate, 'GDPNOW' for the Atlanta Fed nowcast) with a
transform: level, yoy (% y/y) or diff (change). Returns the latest value, previous, year-ago and
the last N observations. Use when a question needs data beyond the standard indicators.""",
      {"series_id": {"type": "string", "description": "FRED series id."},
       "transform": {"type": "string", "enum": ["level", "yoy", "diff"], "description": "Default level."},
       "observations": {"type": "integer", "minimum": 1, "maximum": 120,
                        "description": "How many recent observations to return (default 24)."}},
      required=["series_id"], label="Fetching a FRED series")
def get_fred_series(series_id, transform="level", observations=24):
    s = fred.series(str(series_id))
    t = macro_calcs.transform(s, transform)
    if t.empty:
        raise ToolInputError(f"{series_id} has too little history for transform={transform}")
    return {"series_id": s.name, "transform": transform, "url": fred.FRED_PAGE.format(s.name),
            "summary": macro_calcs.summarize(s, transform),
            "observations": {str(d.date()): float(v) for d, v in t.tail(int(observations)).items()}}


@tool("compute_taylor_rule", """
Taylor-rule benchmarks for the Fed versus the actual fed funds rate: the original Taylor (1993)
rule (0.5 weight on the output gap) and the balanced-approach rule (1.0), using core PCE inflation
and the CBO output gap. Adjust the neutral real rate r* and the inflation target. Returns the latest
estimate, its inputs and the recent path. A benchmark for where policy 'should' be, not a forecast.""",
      {"r_star": {"type": "number", "minimum": -2, "maximum": 5,
                  "description": "Neutral real rate in % (default 2.0 as in Taylor 1993; many estimates are 0.5-1.5)."},
       "inflation_target": {"type": "number", "minimum": 0, "maximum": 5, "description": "Default 2.0."}},
      label="Computing the Taylor rule")
def compute_taylor_rule(r_star=2.0, inflation_target=2.0):
    data, errors = fred.many(TAYLOR_INPUTS.values())
    if errors:
        raise RuntimeError(f"Couldn't fetch inputs from FRED: {errors}")
    args = (data[TAYLOR_INPUTS["core_pce"]], data[TAYLOR_INPUTS["real_gdp"]], data[TAYLOR_INPUTS["potential_gdp"]])
    original = macro_calcs.taylor_rule(*args, r_star=r_star, pi_star=inflation_target, a_gap=0.5)
    balanced = macro_calcs.taylor_rule(*args, r_star=r_star, pi_star=inflation_target, a_gap=1.0)
    actual = macro_calcs.fed_funds_mid(data[TAYLOR_INPUTS["upper"]], data[TAYLOR_INPUTS["lower"]])
    last = original.index[-1]
    path = pd.DataFrame({"taylor_1993": original["rule"], "balanced": balanced["rule"]}).tail(12)
    path["fed_funds_mid"] = actual.resample("MS").last().reindex(path.index)
    return {
        "as_of_month": last, "r_star": r_star, "inflation_target": inflation_target,
        "core_pce_inflation_yoy": original["inflation"].iloc[-1],
        "output_gap_pct": original["output_gap"].iloc[-1],
        "output_gap_carried_forward": bool(original["gap_carried"].iloc[-1]),
        "taylor_1993": original["rule"].iloc[-1], "balanced_approach": balanced["rule"].iloc[-1],
        "fed_funds_mid_now": float(actual.iloc[-1]), "fed_funds_date": actual.index[-1],
        "recent_path": {str(d.date()): row.to_dict() for d, row in path.round(3).iterrows()},
        "source": "FRED: PCEPILFE, GDPC1, GDPPOT (CBO), DFEDTARU/DFEDTARL",
    }


@tool("get_global_macro_snapshot", """
Annual World Bank data for major and ASEAN economies: GDP growth, CPI inflation, unemployment and
the current-account balance (% of GDP), with the year of each value. It lags by about a year, so
use it for structural context (external vulnerabilities, growth differentials), not the latest
print. Country codes are ISO3, e.g. USA, CHN, JPN, SGP, IDN, IND, EMU (euro area), WLD (world).""",
      {"countries": {"type": "array", "items": {"type": "string"}, "description": "ISO3 codes (default: all tracked)."}},
      label="Reading World Bank data")
def get_global_macro_snapshot(countries=None):
    codes = tuple(c.strip().upper() for c in countries) if countries else tuple(WB_COUNTRIES)
    table, errors = worldbank.snapshot(codes)
    return {"source": "World Bank World Development Indicators (annual)", "countries": _records(table),
            "fetch_errors": errors or None}


# --------------------------------------------------------------------------- sentiment

@tool("analyze_sentiment", """
Run the dashboard's FinBERT financial-sentiment model on up to 64 sentences or headlines. Returns,
per text, the label (positive/negative/neutral), the three probabilities and a net score
(P(positive) - P(negative)), plus the average. FinBERT judges whether financial news is good or bad
for the company/market mentioned; it doesn't measure monetary stance (use score_policy_stance).""",
      {"texts": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 64,
                 "description": "Sentences or headlines (each is cut at 128 tokens)."}},
      required=["texts"], label="Running FinBERT")
def analyze_sentiment(texts):
    texts = [str(t) for t in texts if str(t).strip()][:64]
    if not texts:
        raise ToolInputError("texts is empty")
    scored = sentiment.score_texts(texts)
    return {"model": sentiment.get_model().ref, "summary": sentiment.summarize(scored),
            "results": _records(scored.round(3))}


@tool("get_news_sentiment", """
Recent news headlines (Google News) for any query, scored with FinBERT. Returns the aggregate net
sentiment (-1 to +1), counts per label, the most positive and most negative headlines, and the
latest headlines with dates and publishers. Good for "what's the news flow on X" questions, e.g.
'copper prices', 'Singapore REITs', 'Bank Indonesia', 'OPEC+ output'.""",
      {"query": {"type": "string", "description": "Search query (Google News operators like OR and quotes work)."},
       "days": {"type": "integer", "minimum": 1, "maximum": 30, "description": "Look-back in days (default 7)."},
       "region": {"type": "string", "enum": ["US", "SG", "GB", "IN", "AU"],
                  "description": "Google News edition (default US; SG for Singapore-focused coverage)."},
       "limit": {"type": "integer", "minimum": 5, "maximum": 60, "description": "Headlines to score (default 40)."}},
      required=["query"], label="Scanning news sentiment")
def get_news_sentiment(query, days=7, region="US", limit=40):
    if not str(query).strip():
        raise ToolInputError("query is empty")
    if region not in ("US", "SG", "GB", "IN", "AU"):
        raise ToolInputError("region must be one of US, SG, GB, IN, AU")
    df, errors = insights.news(str(query).strip(), days=int(days), region=region, limit=int(limit))
    if df.empty:
        return {"query": query, "headlines": 0, "fetch_errors": errors or None,
                "note": "No headlines found; try a broader query or more days."}
    df = df.assign(published=df["published"].dt.strftime("%Y-%m-%d"))
    summary = sentiment.summarize(df.rename(columns={"finbert": "label", "finbert_score": "score"}))
    cols = ["title", "finbert", "finbert_score", "published", "source"]
    ranked = df.sort_values("finbert_score")
    return {
        "query": query, "days": days, "region": region, "summary": summary,
        "most_negative": _records(ranked.head(5).round(3), cols),
        "most_positive": _records(ranked.tail(5).iloc[::-1].round(3), cols),
        "latest": _records(df.head(15).round(3), cols),
        "model": sentiment.get_model().ref, "source": "Google News RSS",
    }


# --------------------------------------------------------------------------- web (providers without built-in web tools)

PAGE_CHARS = 20_000


class _PageText(HTMLParser):
    """Visible text of an HTML page: skips scripts, styles and navigation, breaks lines at block elements."""
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "form", "button", "iframe", "template"}
    BLOCK = {"p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header",
             "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.title, self._skip, self._in_title = [], "", 0, False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)

    def text(self):
        raw = re.sub(r"[ \t\r\f\v]+", " ", "".join(self.parts))
        lines = [line.strip() for line in raw.split("\n")]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def page_text(html):
    """(title, text) of an HTML document."""
    parser = _PageText()
    parser.feed(html)
    parser.close()
    return " ".join(parser.title.split()), parser.text()


def allowed_site(host):
    host = (host or "").lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in WEB_DOMAINS)


@tool("read_web_page", """
Read the text of a web page on a trusted site: central banks, statistics agencies, the IMF, BIS, OECD
and World Bank, and the main financial news outlets. Use it to read an official statement, minutes or
a data release in full, for example a link from get_central_bank_communications. Returns the page
title and up to 20,000 characters of text. PDFs and pages on other sites can't be read.""",
      {"url": {"type": "string", "description": "Full https URL of the page."}},
      required=["url"], label="Reading a web page", web=True)
def read_web_page(url):
    parsed = urlparse(str(url).strip())
    if parsed.scheme not in ("http", "https") or not allowed_site(parsed.hostname):
        raise ToolInputError("Only pages on the trusted sites can be read: " + ", ".join(WEB_DOMAINS))
    response = http.get(parsed.geturl(), timeout=(10, 30))
    final = urlparse(response.url)
    if not allowed_site(final.hostname):
        raise ToolInputError(f"The page redirected to {final.hostname}, which isn't a trusted site.")
    kind = response.headers.get("content-type", "").lower()
    if not any(t in kind for t in ("html", "text/plain", "xml")):
        raise ToolInputError(f"That URL isn't a text page ({kind or 'unknown type'}); PDFs can't be read.")
    title, text = page_text(response.text) if "html" in kind or "xml" in kind else ("", response.text)
    return {"url": response.url, "title": title, "characters": len(text),
            "truncated": len(text) > PAGE_CHARS, "text": text[:PAGE_CHARS]}
