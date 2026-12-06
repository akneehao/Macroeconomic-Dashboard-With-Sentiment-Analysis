import pytest

from macrodesk import settings


def test_defaults_without_env():
    assert settings.chat_provider() == "anthropic"
    assert settings.chat_model() == "claude-opus-5-5"
    assert settings.sentiment_model() == "ProsusAI/finbert"
    assert settings.gemini_api_key() is None


def test_chat_model_belongs_to_the_chosen_provider(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "gemini")
    monkeypatch.setenv("CHAT_MODEL", "gemini-3.7-flash")
    assert settings.chat_model() == "gemini-3.7-flash"
    assert settings.claude_model() == "claude-opus-5-5"     # CHAT_MODEL isn't a Claude model here


@pytest.mark.parametrize("value, expected", [("Gemini", "gemini"), ("google", "gemini"), ("claude", "anthropic"),
                                             (" anthropic ", "anthropic"), ("", "anthropic")])
def test_provider_names_and_aliases(monkeypatch, value, expected):
    monkeypatch.setenv("CHAT_PROVIDER", value)
    assert settings.chat_provider() == expected


def test_unknown_provider_is_an_error(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "mystery")
    with pytest.raises(ValueError, match="mystery"):
        settings.chat_provider()


def test_google_api_key_is_accepted_and_blank_values_ignored(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    monkeypatch.setenv("GOOGLE_API_KEY", "abc")
    assert settings.gemini_api_key() == "abc"
    monkeypatch.setenv("SENTIMENT_MODEL", "yiyanghkust/finbert-tone")
    assert settings.sentiment_model() == "yiyanghkust/finbert-tone"


def test_load_env_reads_files_in_order_without_overriding(monkeypatch, tmp_path):
    first, second = tmp_path / "a.env", tmp_path / "b.env"
    first.write_text("CHAT_PROVIDER=gemini\nCHAT_MODEL = gemini-3.7-flash\n", encoding="utf-8")
    second.write_text("CHAT_PROVIDER=anthropic\nSENTIMENT_MODEL=x/y\n", encoding="utf-8")
    monkeypatch.setattr(settings, "ENV_FILES", [first, second, tmp_path / "missing.env"])
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    settings.load_env()
    assert settings.chat_provider() == "gemini"              # the first file wins
    assert settings.chat_model() == "gemini-3.7-flash"       # spaces around '=' are fine
    assert settings.sentiment_model() == "x/y"               # later files fill the gaps
    assert settings.gemini_api_key() == "from-shell"         # the real environment is never overridden


def test_fallback_model_is_optional(monkeypatch):
    assert settings.chat_fallback_model() is None
    monkeypatch.setenv("CHAT_FALLBACK_MODEL", " gemini-3.5-flash-lite ")
    assert settings.chat_fallback_model() == "gemini-3.5-flash-lite"
