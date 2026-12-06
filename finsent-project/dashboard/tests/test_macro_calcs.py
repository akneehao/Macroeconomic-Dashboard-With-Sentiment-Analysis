import numpy as np
import pandas as pd
import pytest

from macrodesk import macro_calcs


def monthly(values, start="2020-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype=float)


def test_frequency_detection():
    assert macro_calcs.frequency(monthly(range(30))) == "M"
    assert macro_calcs.frequency(pd.Series(1.0, index=pd.date_range("2020", periods=40, freq="QS"))) == "Q"
    assert macro_calcs.frequency(pd.Series(1.0, index=pd.bdate_range("2020", periods=60))) == "D"
    assert macro_calcs.frequency(pd.Series(1.0, index=pd.date_range("2020", periods=60, freq="W-FRI"))) == "W"


def test_yoy_monthly_index_growing_10pct():
    s = monthly(100 * 1.1 ** (np.arange(36) / 12))
    yoy = macro_calcs.yoy(s).dropna()
    assert len(yoy) == 24
    assert np.allclose(yoy, 10.0)


def test_yoy_daily_uses_calendar_year():
    idx = pd.bdate_range("2022-01-03", "2024-12-31")
    s = pd.Series(np.linspace(100, 121, len(idx)), index=idx)
    assert macro_calcs.yoy(s).dropna().iloc[-1] > 0


def test_summarize_reports_latest_previous_and_year_ago():
    s = monthly(range(1, 25))
    info = macro_calcs.summarize(s, "level")
    assert info["value"] == 24 and info["previous"] == 23 and info["year_ago"] == 12
    assert macro_calcs.summarize(s, "diff")["value"] == 1


def test_taylor_rule_matches_hand_calculation():
    # core PCE rising 3% a year, output 1% above potential -> i = 2 + 3 + 0.5*(3-2) + 0.5*1 = 6.0
    months = pd.date_range("2020-01-01", "2023-12-01", freq="MS")
    core_pce = pd.Series(100 * 1.03 ** (np.arange(len(months)) / 12), index=months)
    quarters = pd.date_range("2020-01-01", "2023-07-01", freq="QS")
    potential = pd.Series(1000.0, index=quarters)
    gdp = potential * 1.01
    rule = macro_calcs.taylor_rule(core_pce, gdp, potential)
    assert rule["rule"].iloc[-1] == pytest.approx(6.0, abs=1e-6)
    assert bool(rule["gap_carried"].iloc[-1])          # Q4 2023 GDP isn't in the data yet
    balanced = macro_calcs.taylor_rule(core_pce, gdp, potential, a_gap=1.0)
    assert balanced["rule"].iloc[-1] == pytest.approx(6.5, abs=1e-6)


def test_fed_funds_mid():
    idx = pd.date_range("2024-01-01", periods=3)
    mid = macro_calcs.fed_funds_mid(pd.Series([5.5, 5.5, 5.25], idx), pd.Series([5.25, 5.25, 5.0], idx))
    assert list(mid) == [5.375, 5.375, 5.125]


def test_risk_signal_bands():
    idx = pd.date_range("2024-01-01", periods=2)
    data = {"T10Y3M": pd.Series([0.2, -0.4], idx), "SAHMREALTIME": pd.Series([0.1, 0.6], idx),
            "BAMLH0A0HYM2": pd.Series([3.0, 4.5], idx), "NFCI": pd.Series([0, -0.3], idx)}
    signals = {s["id"]: s for s in macro_calcs.risk_signals(data)}
    assert signals["T10Y3M"]["label"] == "Inverted" and signals["T10Y3M"]["status"] == "serious"
    assert signals["SAHMREALTIME"]["status"] == "critical"
    assert signals["BAMLH0A0HYM2"]["label"] == "Near average"
    assert signals["NFCI"]["label"] == "Looser than average"
    assert signals["VIXCLS"]["status"] == "unknown"     # missing data is shown, not dropped
