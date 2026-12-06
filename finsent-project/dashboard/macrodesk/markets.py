"""Cross-asset prices from Yahoo Finance (via yfinance), no API key needed.

Yields (unit "yield") are quoted in percent, so their changes are reported in
basis points; everything else changes in percent.
"""
import logging

import numpy as np
import pandas as pd

from .cache import ttl_cache
from .config import ASSETS_BY_SYMBOL, MARKETS

logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # it logs every failed ticker loudly

PERIODS = ["1mo", "3mo", "6mo", "ytd", "1y", "2y", "5y", "10y", "max"]

# Horizons for the performance table: label -> calendar days back (None = special case).
HORIZONS = {"1D": None, "1W": 7, "1M": 30, "3M": 91, "YTD": None, "1Y": 365}


@ttl_cache(10 * 60)
def closes(symbols, period="2y", interval="1d"):
    """Closing prices, one column per symbol (tuple of tickers), indexed by date."""
    import yfinance as yf

    symbols = tuple(dict.fromkeys(symbols))
    data = yf.download(list(symbols), period=period, interval=interval, auto_adjust=True,
                       progress=False, threads=True, group_by="column")
    if data is None or data.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {', '.join(symbols)}")
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:   # a single ticker can come back with flat columns
        close = data[["Close"]].rename(columns={"Close": symbols[0]})
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = close.dropna(how="all")
    return close.reindex(columns=[s for s in symbols if s in close.columns])


def _is_yield(symbol):
    asset = ASSETS_BY_SYMBOL.get(symbol)
    return asset is not None and asset.unit == "yield"


def change(last, reference, is_yield):
    """Basis-point change for yields, percent change for prices."""
    if reference is None or pd.isna(reference) or reference == 0:
        return np.nan
    return (last - reference) * 100 if is_yield else (last / reference - 1) * 100


def performance(s, is_yield=False):
    """Last value and its change over each horizon in HORIZONS for one price series."""
    s = s.dropna()
    if len(s) < 2:
        return None
    last, asof = float(s.iloc[-1]), s.index[-1]
    row = {"last": last, "as_of": asof.date()}
    for label, days in HORIZONS.items():
        if label == "1D":
            ref = s.iloc[-2]
        elif label == "YTD":
            prior = s[s.index.year < asof.year]
            ref = prior.iloc[-1] if len(prior) else np.nan
        else:
            past = s[:asof - pd.Timedelta(days=days)]
            ref = past.iloc[-1] if len(past) else np.nan
        row[label] = change(last, ref, is_yield)
    return row


def snapshot(assets=None, period="2y"):
    """Performance table for a list of Asset objects (default: the whole watchlist)."""
    assets = MARKETS if assets is None else assets
    prices = closes(tuple(a.symbol for a in assets), period)
    rows = []
    for a in assets:
        perf = performance(prices[a.symbol], a.unit == "yield") if a.symbol in prices else None
        base = {"symbol": a.symbol, "name": a.name, "group": a.group, "region": a.region, "unit": a.unit}
        rows.append({**base, **(perf or {"last": np.nan, "as_of": None})})
    return pd.DataFrame(rows)


def stats(symbol, period="1y"):
    """Summary statistics for any Yahoo ticker: returns, volatility, drawdown, range, recent path."""
    s = closes((symbol,), period)[symbol].dropna()
    if len(s) < 5:
        raise ValueError(f"Not enough price history for {symbol!r}")
    is_yield = _is_yield(symbol) or symbol.upper() in {"^IRX", "^FVX", "^TNX", "^TYX"}
    daily = s.diff() if is_yield else np.log(s).diff()
    weekly = s.resample("W-FRI").last().dropna()
    out = {
        "symbol": symbol,
        "name": ASSETS_BY_SYMBOL[symbol].name if symbol in ASSETS_BY_SYMBOL else symbol,
        "period": period, "start": s.index[0].date(), "end": s.index[-1].date(),
        "last": round(float(s.iloc[-1]), 4),
        "high": round(float(s.max()), 4), "high_date": s.idxmax().date(),
        "low": round(float(s.min()), 4), "low_date": s.idxmin().date(),
        "changes": {k: (None if pd.isna(v) else round(float(v), 2))
                    for k, v in (performance(s, is_yield) or {}).items() if k in HORIZONS},
        "change_units": "bp" if is_yield else "%",
        "recent_weekly_closes": {str(d.date()): round(float(v), 4) for d, v in weekly.tail(26).items()},
    }
    if is_yield:
        out["daily_change_std_bp"] = round(float(daily.std() * 100), 2)
    else:
        out["annualised_volatility_pct"] = round(float(daily.std() * np.sqrt(252) * 100), 2)
        drawdown = s / s.cummax() - 1
        out["max_drawdown_pct"] = round(float(drawdown.min() * 100), 2)
        out["current_drawdown_pct"] = round(float(drawdown.iloc[-1] * 100), 2)
    return out


def normalized(prices, base=100.0):
    """Rebase each column to `base` at its first valid value, for comparing paths on one axis."""
    return prices.apply(lambda col: col / col.dropna().iloc[0] * base if col.notna().any() else col)
