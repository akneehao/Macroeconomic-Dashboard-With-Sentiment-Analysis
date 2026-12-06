"""Offline tests of the cache, the policy-rate logic and feed parsing (no network)."""
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from macrodesk import cache, feeds, http, policy_rates


def test_ttl_cache_reuses_and_expires():
    calls = []

    @cache.ttl_cache(0.2)
    def f(x):
        calls.append(x)
        return pd.DataFrame({"x": [x]})

    a = f(1)
    a.loc[0, "x"] = 99            # callers get a copy, so this can't corrupt the cache
    assert f(1).loc[0, "x"] == 1
    assert calls == [1]
    time.sleep(0.25)
    f(1)
    assert calls == [1, 1]


def test_ttl_cache_does_not_cache_errors_and_runs_once_per_key():
    calls = []

    @cache.ttl_cache(60)
    def slow(x):
        calls.append(x)
        time.sleep(0.1)
        if x < 0:
            raise ValueError("bad")
        return x

    with pytest.raises(ValueError):
        slow(-1)
    with pytest.raises(ValueError):
        slow(-1)
    assert calls.count(-1) == 2

    threads = [threading.Thread(target=slow, args=(5,)) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls.count(5) == 1


def test_decisions_and_series_break_flag():
    idx = pd.date_range("2024-09-15", periods=6)
    rates = pd.DataFrame({"XM": [4.25, 4.25, 4.25, 3.50, 3.50, 3.25]}, index=idx)   # 2024-09-18 is a break
    log = policy_rates.decisions(rates, "XM")
    assert list(log["change_bp"]) == [-75, -25]
    assert list(log["series_break"]) == [True, False]


def test_board_skips_series_breaks_and_labels_cycle():
    idx = pd.date_range("2024-01-01", "2026-12-01", freq="D")
    us = pd.Series(5.375, index=idx)
    us[idx >= "2026-09-17"] = 5.625
    rates = pd.DataFrame({"US": us})
    row = policy_rates.board(rates).iloc[0]
    assert row["code"] == "FED"
    assert row["last_move_bp"] == 25 and str(row["last_move_date"]) == "2026-09-17"
    assert row["cycle"] == "Hiking"
    assert row["change_12m_bp"] == pytest.approx(25)


@pytest.mark.parametrize("bp, days, label", [
    (25, 30, "Hiking"), (25, 300, "Paused after hikes"), (-25, 10, "Cutting"),
    (-50, 200, "Paused after cuts"), (25, 400, "On hold"), (None, float("inf"), "On hold"),
])
def test_cycle_label(bp, days, label):
    assert policy_rates.cycle_label(bp, days) == label


RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>News</title>
<item><title>Fed holds rates steady - Reuters</title><link>https://example.com/a</link>
<pubDate>Fri, 05 Dec 2026 14:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source>
<description>&lt;a href="x"&gt;Fed holds rates steady&lt;/a&gt;</description></item>
<item><title>Older &amp; wiser</title><link>https://example.com/b</link>
<pubDate>Thu, 04 Dec 2026 09:30:00 GMT</pubDate><description>Some &lt;b&gt;summary&lt;/b&gt; text</description></item>
</channel></rss>"""


def test_fetch_feed_parses_google_news_style_items(monkeypatch):
    monkeypatch.setattr(http, "get", lambda url, **kw: SimpleNamespace(content=RSS))
    feeds.fetch_feed.cache_clear()
    items = feeds.fetch_feed("https://example.com/rss")
    assert [i.title for i in items] == ["Fed holds rates steady", "Older & wiser"]
    assert items[0].source == "Reuters"            # publisher taken from <source>, suffix removed
    assert items[0].summary == ""                  # Google News repeats the title as the summary
    assert items[1].summary == "Some summary text"
    assert items[0].published.isoformat() == "2026-12-05T14:00:00+00:00"


def test_dedupe_ignores_case_and_punctuation():
    a = feeds.FeedItem("Fed holds rates!", "x", None, "A")
    b = feeds.FeedItem("fed holds rates", "y", None, "B")
    assert feeds.dedupe([a, b]) == [a]


def test_user_agent_per_host():
    assert http.user_agent("https://fred.stlouisfed.org/graph/fredgraph.csv") == http.PLAIN_UA
    assert http.user_agent("https://www.bankofengland.co.uk/rss/news") == http.BROWSER_UA
