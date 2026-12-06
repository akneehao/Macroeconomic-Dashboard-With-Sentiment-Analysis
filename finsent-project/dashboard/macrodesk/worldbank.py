"""Annual macro data for many economies from the World Bank API (no key).

Annual data lag by about a year, so this is structural context (growth,
inflation, external balances), not a timely tracker.
"""
import pandas as pd

from . import http
from .cache import ttl_cache
from .config import WB_COUNTRIES, WB_INDICATORS

WB_URL = "https://api.worldbank.org/v2/country/{countries}/indicator/{indicator}"


@ttl_cache(24 * 3600)
def indicator(code, countries=tuple(WB_COUNTRIES), first_year=2019):
    """One indicator for several countries: rows = (country, year), value."""
    response = http.get(WB_URL.format(countries=";".join(countries), indicator=code),
                        params={"format": "json", "date": f"{first_year}:2030", "per_page": 2000})
    payload = response.json()
    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        raise ValueError(f"World Bank returned no data for {code}")
    rows = [{"iso3": r["countryiso3code"] or r["country"]["id"], "country": r["country"]["value"],
             "year": int(r["date"]), "value": r["value"]}
            for r in payload[1] if r.get("value") is not None]
    return pd.DataFrame(rows)


def snapshot(countries=tuple(WB_COUNTRIES)):
    """Latest available value (and its year) of each indicator, one row per country."""
    results, errors = http.fetch_all(lambda code: indicator(code, tuple(countries)), list(WB_INDICATORS))
    table = pd.DataFrame({"country": [WB_COUNTRIES.get(c, c) for c in countries]}, index=list(countries))
    for code, label in WB_INDICATORS.items():
        df = results.get(code)
        if df is None or df.empty:
            continue
        latest = df.sort_values("year").groupby("iso3").last()
        table[label] = latest["value"].reindex(table.index)
        table[label + " year"] = latest["year"].reindex(table.index)
    return table.reset_index(names="iso3"), errors
