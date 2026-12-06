"""US macro data from FRED (Federal Reserve Bank of St. Louis), no API key needed.

FRED's public CSV endpoint returns a series' whole history in one small file, so
we fetch everything once and cache it for a few hours.
"""
import io

import pandas as pd

from . import http
from .cache import ttl_cache

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_PAGE = "https://fred.stlouisfed.org/series/{}"


@ttl_cache(6 * 3600)
def series(series_id):
    """Full history of one FRED series as a float Series indexed by date (missing values dropped)."""
    series_id = series_id.strip().upper()
    response = http.get(FRED_CSV, params={"id": series_id}, timeout=(10, 45))
    df = pd.read_csv(io.StringIO(response.text))
    if series_id not in df.columns:
        raise ValueError(f"FRED has no series {series_id!r}")
    values = pd.to_numeric(df[series_id], errors="coerce")   # FRED marks gaps with "."
    values.index = pd.to_datetime(df[df.columns[0]])
    values = values.dropna()
    if values.empty:
        raise ValueError(f"FRED series {series_id!r} is empty")
    values.name = series_id
    return values


def many(series_ids):
    """Fetch several series in parallel. Returns ({id: Series}, {id: error message})."""
    return http.fetch_all(series, [s.strip().upper() for s in series_ids])
