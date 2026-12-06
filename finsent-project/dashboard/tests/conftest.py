import sys
from pathlib import Path

import pytest

# Make `import macrodesk` work when pytest runs from the project root or from dashboard/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SETTINGS_VARS = ["CHAT_PROVIDER", "CHAT_MODEL", "CHAT_FALLBACK_MODEL", "SENTIMENT_MODEL", "GEMINI_API_KEY",
                 "GOOGLE_API_KEY"]


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    """Tests never see the developer's .env settings (and never load the .env file)."""
    for name in SETTINGS_VARS:
        monkeypatch.delenv(name, raising=False)
