"""Headlines and central bank communications from RSS feeds (no API keys).

Official feeds (Fed, ECB, BoE, BoJ, SNB, RBI) are used where they work; Google
News RSS search covers the rest and any topic query.
"""
import html
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus

import feedparser

from . import http
from .cache import ttl_cache
from .config import BANKS_BY_CODE, MARKET_FEEDS, TOPICS_BY_KEY

GOOGLE_NEWS = "https://news.google.com/rss/search?q={q}&hl=en-{gl}&gl={gl}&ceid={gl}:en"
TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class FeedItem:
    title: str
    link: str
    published: datetime | None   # UTC
    source: str
    summary: str = ""
    origin: str = ""             # "official" or "news"

    def to_dict(self):
        d = asdict(self)
        d["published"] = self.published.isoformat(timespec="minutes") if self.published else None
        return d


def clean_text(text):
    """Strip HTML tags and entities and collapse whitespace."""
    return SPACE.sub(" ", html.unescape(TAG.sub(" ", text or ""))).strip()


def _published(entry):
    stamp = entry.get("published_parsed") or entry.get("updated_parsed")
    return datetime(*stamp[:6], tzinfo=timezone.utc) if stamp else None


@ttl_cache(15 * 60)
def fetch_feed(url, source="", origin="news", limit=50):
    """Parse one RSS/Atom feed into FeedItems (newest first)."""
    response = http.get(url)
    parsed = feedparser.parse(response.content)
    if parsed.bozo and not parsed.entries:
        raise ValueError(f"Couldn't parse feed {url}: {parsed.bozo_exception}")
    feed_title = clean_text(parsed.feed.get("title", "")) if parsed.feed else ""
    items = []
    for entry in parsed.entries[:limit]:
        title = clean_text(entry.get("title", ""))
        if not title:
            continue
        publisher = source or feed_title
        src = entry.get("source")
        if src and src.get("title"):           # Google News names the publisher per item
            publisher = clean_text(src["title"])
            suffix = f" - {publisher}"
            if title.endswith(suffix):
                title = title[: -len(suffix)].strip()
        summary = clean_text(entry.get("summary", ""))
        if summary == title or summary.startswith(title + " "):   # Google News repeats the title
            summary = ""
        items.append(FeedItem(title=title, link=entry.get("link", ""), published=_published(entry),
                              source=publisher, summary=summary[:600], origin=origin))
    return tuple(sorted(items, key=lambda i: i.published or datetime.min.replace(tzinfo=timezone.utc),
                        reverse=True))


def google_news(query, days=7, region="US", limit=60):
    """Recent Google News results for a search query (any language operators Google supports)."""
    q = quote_plus(f"{query} when:{int(days)}d")
    return fetch_feed(GOOGLE_NEWS.format(q=q, gl=region.upper()), limit=limit)


def dedupe(items):
    """Drop repeated headlines (same text, ignoring case and punctuation), keeping the first."""
    seen, out = set(), []
    for item in items:
        key = re.sub(r"[^a-z0-9]+", " ", item.title.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _newest_first(items):
    return sorted(items, key=lambda i: i.published or datetime.min.replace(tzinfo=timezone.utc), reverse=True)


def bank_communications(code, limit=20, days=30, include_news=True):
    """Latest official releases (where a feed exists) plus news coverage for one central bank.

    Returns (items, errors). Official items come first in each date tie.
    """
    bank = BANKS_BY_CODE[code]
    sources = [(url, "official") for url in bank.feeds]
    errors = {}
    items = []
    results, errs = http.fetch_all(lambda url: fetch_feed(url, bank.name, "official"), [u for u, _ in sources])
    errors.update(errs)
    for url, _ in sources:
        items.extend(results.get(url, ()))
    if include_news and bank.news_query:
        try:
            items.extend(google_news(bank.news_query, days=days, region=bank.news_region))
        except Exception as err:
            errors["google_news"] = f"{type(err).__name__}: {err}"
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    recent = [i for i in items if i.published is None or i.published >= cutoff or i.origin == "official"]
    return _newest_first(dedupe(recent))[:limit], errors


def topic_headlines(key, days=7, limit=80):
    """Headlines for one of the predefined NEWS_TOPICS. Returns (items, errors)."""
    topic = TOPICS_BY_KEY[key]
    items, errors = [], {}
    try:
        items.extend(google_news(topic.query, days=days, region=topic.region, limit=limit))
    except Exception as err:
        errors["google_news"] = f"{type(err).__name__}: {err}"
    if key == "global":
        results, errs = http.fetch_all(lambda name: fetch_feed(MARKET_FEEDS[name], name), list(MARKET_FEEDS))
        errors.update(errs)
        for name in MARKET_FEEDS:
            items.extend(results.get(name, ()))
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    items = [i for i in items if i.published is None or i.published >= cutoff]
    return _newest_first(dedupe(items))[:limit], errors
