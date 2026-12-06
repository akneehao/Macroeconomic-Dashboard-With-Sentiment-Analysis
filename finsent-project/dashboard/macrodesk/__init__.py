"""Macro Desk: the data layer, models and AI analyst behind the FinSent dashboard.

Everything in this package works without Streamlit, so the pages, the analyst's
tools and the tests all share the same functions (and the same caches).
"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DASHBOARD_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = DASHBOARD_DIR.parent

__version__ = "0.1.0"
