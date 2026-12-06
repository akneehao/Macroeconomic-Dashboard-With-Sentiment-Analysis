"""Central bank policy rates from the BIS (Bank for International Settlements).

The BIS "WS_CBPOL" dataset has daily policy rates for ~40 economies, free and
without a key. From it we build the decision log (every rate change) and the
policy board: where each bank's rate is, its last move, and which way the cycle is
going.
"""
import io

import numpy as np
import pandas as pd

from . import http
from .cache import ttl_cache
from .config import BANK_BY_AREA, BIS_SERIES_BREAKS, CENTRAL_BANKS

BIS_URL = "https://stats.bis.org/api/v1/data/WS_CBPOL/D.{areas}/all"
DEFAULT_START = "2018-01-01"


@ttl_cache(12 * 3600)
def daily_rates(start=DEFAULT_START):
    """Daily policy rates (in %), one column per BIS area code; NaN on days an area didn't report."""
    areas = "+".join(sorted({b.bis_area for b in CENTRAL_BANKS if b.bis_area}))
    response = http.get(BIS_URL.format(areas=areas), timeout=(10, 120),
                        params={"startPeriod": start, "format": "csv", "detail": "dataonly"})
    df = pd.read_csv(io.StringIO(response.text), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    wide = df.pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index().round(4)


def decisions(rates, area):
    """Every change in one area's policy rate: date, new rate, change in basis points.

    A step on a known series-break date (e.g. the ECB series switching instrument)
    is kept but flagged, because it isn't a policy decision.
    """
    s = rates[area].dropna() if area in rates else pd.Series(dtype=float)
    if len(s) < 2:
        return pd.DataFrame(columns=["date", "rate", "change_bp", "series_break"])
    step = s.diff()
    moved = step.abs() > 1e-6
    out = pd.DataFrame({
        "date": s.index[moved],
        "rate": s[moved].to_numpy(),
        "change_bp": (step[moved] * 100).round().astype(int).to_numpy(),
    })
    breaks = set(pd.to_datetime(BIS_SERIES_BREAKS.get(area, [])))
    out["series_break"] = out["date"].isin(breaks)
    return out.reset_index(drop=True)


def _change_since(s, asof, days):
    past = s[:asof - pd.Timedelta(days=days)]
    return (s.iloc[-1] - past.iloc[-1]) * 100 if len(past) else np.nan


def cycle_label(last_move_bp, days_since):
    """Rough cycle phase from the size and age of the last move."""
    if last_move_bp is None or pd.isna(last_move_bp) or days_since > 365:
        return "On hold"
    if last_move_bp > 0:
        return "Hiking" if days_since <= 180 else "Paused after hikes"
    return "Cutting" if days_since <= 180 else "Paused after cuts"


def board(rates=None):
    """One row per central bank with a policy rate: level, last move, 3M/12M changes and cycle phase."""
    rates = daily_rates() if rates is None else rates
    rows = []
    for area in rates.columns:
        bank = BANK_BY_AREA.get(area)
        s = rates[area].dropna()
        if bank is None or s.empty:
            continue
        asof = s.index[-1]
        moves = decisions(rates, area)
        moves = moves[~moves["series_break"]]
        last = moves.iloc[-1] if len(moves) else None
        days_since = (asof - last["date"]).days if last is not None else np.inf
        rows.append({
            "code": bank.code, "bank": bank.name, "economy": bank.economy, "group": bank.group,
            "rate": float(s.iloc[-1]), "as_of": asof.date(),
            "last_move_bp": int(last["change_bp"]) if last is not None else None,
            "last_move_date": last["date"].date() if last is not None else None,
            "change_3m_bp": _change_since(s, asof, 91),
            "change_12m_bp": _change_since(s, asof, 365),
            "moves_12m": int((moves["date"] > asof - pd.Timedelta(days=365)).sum()),
            "cycle": cycle_label(last["change_bp"] if last is not None else None, days_since),
            "instrument": bank.instrument, "target": bank.target,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    order = {"G10": 0, "Asia": 1, "Pegged": 2, "EM": 3}
    out["_order"] = out["group"].map(order)
    return out.sort_values(["_order", "economy"]).drop(columns="_order").reset_index(drop=True)


def history(rates, codes, since=None):
    """Policy rates for the given bank codes, columns renamed to bank codes."""
    by_code = {b.code: b.bis_area for b in CENTRAL_BANKS if b.bis_area}
    cols = {by_code[c]: c for c in codes if c in by_code and by_code[c] in rates.columns}
    out = rates[list(cols)].rename(columns=cols).ffill()
    return out[out.index >= pd.Timestamp(since)] if since else out
