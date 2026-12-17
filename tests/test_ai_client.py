"""Tests for setup problems in the AI client. No real API calls are made."""

import pytest

from src.ai_client import AIError, _status_error, ask_ai


def test_missing_claude_key_gives_setup_message(monkeypatch):
    """No ANTHROPIC_API_KEY -> a clear message pointing to .env, not a crash."""
    monkeypatch.setenv("AI_PROVIDER", "claude")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(AIError, match="No Claude API key"):
        ask_ai("system", "user")


def test_placeholder_key_treated_as_missing(monkeypatch):
    """The placeholder from .env.example is not a real key."""
    monkeypatch.setenv("AI_PROVIDER", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your-anthropic-api-key-here")
    with pytest.raises(AIError, match="No Claude API key"):
        ask_ai("system", "user")


def test_missing_groq_key_gives_setup_message(monkeypatch):
    """Same check for the Groq alternative."""
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(AIError, match="No Groq API key"):
        ask_ai("system", "user")


def test_unknown_provider_rejected(monkeypatch):
    """A typo in AI_PROVIDER is reported clearly."""
    monkeypatch.setenv("AI_PROVIDER", "gpt")
    with pytest.raises(AIError, match="must be 'claude' or 'groq'"):
        ask_ai("system", "user")


class FakeStatusError(Exception):
    """Stands in for an API error object: a status code plus the provider's JSON body."""

    def __init__(self, status_code, body):
        super().__init__("fake")
        self.status_code = status_code
        self.body = body
        self.message = "fake"


def test_rejected_request_shows_providers_reason():
    """A 400 (e.g. no credits) shows the provider's own explanation, not just the code."""
    exc = FakeStatusError(400, {"type": "error", "error": {
        "type": "invalid_request_error", "message": "Your credit balance is too low."}})
    err = _status_error("Claude", exc)
    assert "Claude rejected the request" in str(err)
    assert "credit balance is too low" in str(err)


def test_server_error_says_try_again():
    """A 5xx is the provider's problem, so the message says to try again."""
    err = _status_error("Groq", FakeStatusError(503, None))
    assert "HTTP 503" in str(err) and "Try again" in str(err)


def test_too_large_request_gets_friendly_message():
    """Groq's "Request too large" becomes a short message saying what to do."""
    exc = FakeStatusError(413, {"error": {"message": "Request too large for model on input tokens per minute"}})
    err = _status_error("Groq", exc)
    assert "too long for Groq's free limit" in str(err)
    assert "switch AI_PROVIDER to claude" in str(err)
