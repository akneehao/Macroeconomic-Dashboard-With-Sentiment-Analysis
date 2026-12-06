"""Scored news and communications, shared by the pages and the analyst's tools.

Feeds are fetched and run through FinBERT (sentiment) and the stance scorer
once, then cached, so switching pages or asking the analyst about the same bank
doesn't redo the work.
"""
import pandas as pd

from . import feeds, sentiment, stance
from .cache import ttl_cache
from .config import TOPICS_BY_KEY

ITEM_COLUMNS = ["published", "title", "source", "origin", "link", "summary"]


def _items_frame(items):
    df = pd.DataFrame([i.to_dict() for i in items], columns=ITEM_COLUMNS)
    df["published"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    return df


def _add_sentiment(df, model_ref):
    if df.empty:
        for col in ("finbert", "finbert_score", "positive", "neutral", "negative"):
            df[col] = pd.Series(dtype=float if col != "finbert" else object)
        return df
    scored = sentiment.score_texts(df["title"].tolist(), model_ref)
    df["finbert"] = scored["label"].to_numpy()
    df["finbert_score"] = scored["score"].to_numpy()
    for col in ("positive", "neutral", "negative"):
        df[col] = scored[col].to_numpy()
    return df


@ttl_cache(15 * 60)
def communications(code, limit=20, days=30, model_ref=None):
    """A central bank's latest items with stance (rule-based) and FinBERT sentiment. Returns (df, errors)."""
    items, errors = feeds.bank_communications(code, limit=limit, days=days)
    df = _add_sentiment(_items_frame(items), model_ref)
    if not df.empty:
        results = [stance.score_text(f"{t}. {s}") for t, s in zip(df["title"], df["summary"].fillna(""))]
        df["stance_score"] = [r["score"] for r in results]
        df["stance"] = [r["label"] for r in results]
        df["decision"] = [r["decision"] for r in results]
    return df, errors


@ttl_cache(15 * 60)
def news(query, days=7, region="US", limit=60, model_ref=None):
    """Google News headlines for a query, scored with FinBERT. Returns (df, errors)."""
    errors = {}
    try:
        items = feeds.dedupe(feeds.google_news(query, days=days, region=region, limit=limit))
    except Exception as err:
        items, errors = [], {"google_news": f"{type(err).__name__}: {err}"}
    return _add_sentiment(_items_frame(items), model_ref), errors


@ttl_cache(15 * 60)
def topic(key, days=7, limit=80, model_ref=None):
    """Headlines for a predefined topic (NEWS_TOPICS), scored with FinBERT. Returns (df, errors)."""
    items, errors = feeds.topic_headlines(key, days=days, limit=limit)
    df = _add_sentiment(_items_frame(items), model_ref)
    df["topic"] = TOPICS_BY_KEY[key].label
    return df, errors


def daily_net_sentiment(df, by="topic"):
    """Mean FinBERT net score per calendar day (UTC) and group, with the number of headlines."""
    if df.empty or df["published"].isna().all():
        return pd.DataFrame(columns=["day", by, "net_score", "headlines"])
    d = df.dropna(subset=["published"]).copy()
    d["day"] = d["published"].dt.tz_convert(None).dt.floor("D")
    out = d.groupby(["day", by]).agg(net_score=("finbert_score", "mean"), headlines=("title", "size"))
    return out.reset_index()
