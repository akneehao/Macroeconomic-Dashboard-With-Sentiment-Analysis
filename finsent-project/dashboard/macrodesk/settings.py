"""Model and provider settings, read from the .env file.

The .env file lives in the project folder (finsent-project/.env); dashboard/.env
also works. See .env.example for every setting:

    CHAT_PROVIDER=gemini            # which LLM runs Wallify, the AI analyst: gemini or anthropic
    CHAT_MODEL=gemini-4-hydrogen    # the model for that provider (a default is used if blank)
    CHAT_FALLBACK_MODEL=gemini-3.5-flash-lite   # Gemini only: backup when the main model is busy
    GEMINI_API_KEY=...              # for gemini (GOOGLE_API_KEY also works)
    ANTHROPIC_API_KEY=...           # for anthropic
    SENTIMENT_MODEL=ProsusAI/finbert

Values are read when they're needed, not at import, so the app picks up the
.env file whatever order modules load in.
"""
import os

from . import DASHBOARD_DIR, PROJECT_ROOT
from .config import DEFAULT_SENTIMENT_MODEL

ENV_FILES = [PROJECT_ROOT / ".env", DASHBOARD_DIR / ".env"]   # the first one that sets a value wins

PROVIDERS = {"anthropic": "Claude (Anthropic)", "gemini": "Gemini (Google)"}
ALIASES = {"claude": "anthropic", "google": "gemini"}
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "gemini": "gemini-4-hydrogen"}


def load_env():
    """Load the .env files. Settings already in the process environment are never overridden."""
    from dotenv import load_dotenv

    for path in ENV_FILES:
        if path.exists():
            load_dotenv(path, override=False)


def chat_provider():
    """'anthropic' or 'gemini' (default anthropic). Raises ValueError for anything else."""
    value = os.environ.get("CHAT_PROVIDER", "").strip().lower() or "anthropic"
    value = ALIASES.get(value, value)
    if value not in PROVIDERS:
        raise ValueError(f"CHAT_PROVIDER={value!r} isn't supported; use one of: {', '.join(PROVIDERS)}")
    return value


def chat_model(provider=None):
    """The model for a provider. CHAT_MODEL applies to CHAT_PROVIDER; other providers get their default."""
    provider = provider or chat_provider()
    configured = os.environ.get("CHAT_MODEL", "").strip()
    try:
        active = chat_provider()
    except ValueError:
        active = None
    return configured if configured and provider == active else DEFAULT_MODELS[provider]


def claude_model():
    return chat_model("anthropic")


def chat_fallback_model():
    """CHAT_FALLBACK_MODEL: a second Gemini model for when the main one is out of quota or overloaded."""
    return os.environ.get("CHAT_FALLBACK_MODEL", "").strip() or None


def gemini_api_key():
    """GEMINI_API_KEY, else GOOGLE_API_KEY (blank values don't count), else None."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def sentiment_model():
    """The default FinBERT model: SENTIMENT_MODEL, else ProsusAI/finbert."""
    return os.environ.get("SENTIMENT_MODEL", "").strip() or DEFAULT_SENTIMENT_MODEL
