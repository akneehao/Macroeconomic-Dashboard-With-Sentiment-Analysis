"""Transformations and rules of thumb used by the Macro and Central Bank pages."""
import numpy as np
import pandas as pd


def frequency(s):
    """'D', 'W', 'M', 'Q' or 'A' from the typical spacing of a series' dates."""
    if len(s) < 3:
        return "M"
    days = s.index.to_series().diff().dt.days.median()
    if days <= 3:
        return "D"
    if days <= 8:
        return "W"
    if days <= 35:
        return "M"
    if days <= 100:
        return "Q"
    return "A"


def yoy(s):
    """Percent change on a year earlier, whatever the series' frequency."""
    freq = frequency(s)
    if freq == "D":
        year_ago = s.asof(s.index - pd.DateOffset(years=1))
        year_ago.index = s.index
        return (s / year_ago - 1) * 100
    periods = {"W": 52, "M": 12, "Q": 4, "A": 1}[freq]
    return (s / s.shift(periods) - 1) * 100


def transform(s, how):
    """Apply a display transform: 'level', 'yoy' (% y/y) or 'diff' (change on the previous observation)."""
    if how == "yoy":
        return yoy(s).dropna()
    if how == "diff":
        return s.diff().dropna()
    return s


def summarize(s, how="level"):
    """Latest value of a transformed series, with the previous value and the value a year earlier."""
    t = transform(s, how)
    if t.empty:
        return None
    last_date = t.index[-1]
    year_ago = t[:last_date - pd.DateOffset(years=1)]
    return {
        "date": last_date.date(),
        "value": float(t.iloc[-1]),
        "previous": float(t.iloc[-2]) if len(t) > 1 else None,
        "year_ago": float(year_ago.iloc[-1]) if len(year_ago) else None,
        "frequency": frequency(s),
    }


def fed_funds_mid(upper, lower):
    """Mid-point of the fed funds target range."""
    both = pd.concat({"upper": upper, "lower": lower}, axis=1).ffill().dropna()
    return (both["upper"] + both["lower"]) / 2


def taylor_rule(core_pce, real_gdp, potential_gdp, r_star=2.0, pi_star=2.0, a_pi=0.5, a_gap=0.5):
    """Monthly Taylor-rule rate:  i = r* + pi + a_pi * (pi - pi*) + a_gap * gap.

    pi is core PCE inflation (% y/y) and gap the output gap (% of CBO potential GDP).
    Taylor (1993) used r* = 2 and 0.5 on both gaps; the "balanced approach" rule puts
    1.0 on the output gap. GDP is quarterly, so each month uses its quarter's gap,
    and months after the latest GDP release carry the last known gap forward
    (flagged in `gap_carried`).
    """
    inflation = yoy(core_pce).dropna()
    gap_q = (100 * (real_gdp / potential_gdp.reindex(real_gdp.index) - 1)).dropna()
    if inflation.empty or gap_q.empty:
        return pd.DataFrame(columns=["inflation", "output_gap", "gap_carried", "rule"])
    months = inflation.index
    gap = gap_q.reindex(gap_q.index.union(months)).ffill().reindex(months)
    quarter_start = months.to_period("Q").to_timestamp()
    carried = ~quarter_start.isin(gap_q.index)
    df = pd.DataFrame({"inflation": inflation, "output_gap": gap, "gap_carried": carried}, index=months).dropna()
    df["rule"] = r_star + df["inflation"] + a_pi * (df["inflation"] - pi_star) + a_gap * df["output_gap"]
    return df


# --------------------------------------------------------------------------- risk signals

STATUS_ICON = {"good": "✅", "warning": "⚠️", "serious": "🟠", "critical": "🔴", "unknown": "❔"}


def _band(value, cuts, labels):
    """Pick the label for value from ascending cut points (len(labels) == len(cuts) + 1)."""
    if value is None or np.isnan(value):
        return None
    for cut, label in zip(cuts, labels):
        if value < cut:
            return label
    return labels[-1]


# Each rule: series id, readable name, cut points, (status, label) per band, and what it means.
RISK_RULES = [
    ("T10Y3M", "Yield curve (10Y–3M)", [0.0, 0.5],
     [("serious", "Inverted"), ("warning", "Flat"), ("good", "Positive")],
     "An inverted curve has preceded every US recession since the 1960s, usually by 6–18 months."),
    ("SAHMREALTIME", "Sahm rule", [0.3, 0.5],
     [("good", "Not triggered"), ("warning", "Rising"), ("critical", "Triggered")],
     "Triggers when the 3-month average unemployment rate is 0.5pp above its 12-month low."),
    ("BAMLH0A0HYM2", "High-yield spread", [4.0, 5.0, 7.0],
     [("good", "Tight"), ("warning", "Near average"), ("serious", "Elevated"), ("critical", "Distressed")],
     "Extra yield on junk bonds over Treasuries (%). Widening signals credit stress."),
    ("NFCI", "Financial conditions (NFCI)", [0.0, 0.5],
     [("good", "Looser than average"), ("warning", "Tighter than average"), ("serious", "Tight")],
     "Chicago Fed index; 0 is average, positive means tighter-than-average conditions."),
    ("VIXCLS", "Equity volatility (VIX)", [20.0, 30.0],
     [("good", "Calm"), ("warning", "Nervous"), ("critical", "Stressed")],
     "Implied volatility of the S&P 500; above 30 usually means market stress."),
]


def risk_signals(data):
    """Status of each recession/stress indicator from a {series id: Series} mapping."""
    out = []
    for series_id, name, cuts, bands, meaning in RISK_RULES:
        s = data.get(series_id)
        if s is None or s.empty:
            out.append({"id": series_id, "name": name, "value": None, "date": None,
                        "status": "unknown", "label": "No data", "meaning": meaning})
            continue
        value = float(s.iloc[-1])
        status, label = _band(value, cuts, bands)
        out.append({"id": series_id, "name": name, "value": value, "date": s.index[-1].date(),
                    "status": status, "label": label, "meaning": meaning})
    return out
