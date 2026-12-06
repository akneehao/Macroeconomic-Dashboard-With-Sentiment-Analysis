"""The Macro Desk: markets, central banks, macro, FinBERT news sentiment and an AI analyst.

    streamlit run dashboard/app.py        (from the project folder, so .streamlit/config.toml applies)
"""
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))      # so `import macrodesk` works however Streamlit is started

from macrodesk import cache, chrome, settings  # noqa: E402

settings.load_env()                    # models and API keys from finsent-project/.env (or dashboard/.env)

st.set_page_config(page_title="The Macro Desk", page_icon="🐂", layout="wide")

# Newspaper-style section bar across the top.
nav = st.navigation([
    st.Page("views/markets.py", title="Markets", icon=":material/candlestick_chart:", default=True),
    st.Page("views/central_banks.py", title="Central Banks", icon=":material/account_balance:"),
    st.Page("views/macro.py", title="Economy", icon=":material/query_stats:"),
    st.Page("views/news.py", title="News Sentiment", icon=":material/newspaper:"),
    st.Page("views/analyst.py", title="Ask Wallify", icon=":material/forum:"),
    st.Page("views/research.py", title="Research", icon=":material/science:"),
], position="top")

chrome.inject_css()
chrome.masthead()
tape = st.empty()                      # filled after the page, so a slow price download never delays it
try:
    nav.run()
finally:
    with tape.container():
        chrome.ticker_tape()
    chrome.colophon()
    _, mid, _ = st.columns([2, 1, 2])
    if mid.button("Refresh data", icon=":material/refresh:", type="tertiary", width="stretch",
                  help="Fetch everything again (data is cached for 10 minutes to 12 hours)."):
        cache.clear_all()
        st.rerun()
