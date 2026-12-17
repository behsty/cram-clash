"""One place to talk to the AI model (Claude or Groq), with clear errors instead of crashes.

Which provider and model are used comes from .env:
    AI_PROVIDER=claude | groq
    ANTHROPIC_API_KEY, CLAUDE_MODEL     (for claude)
    GROQ_API_KEY, GROQ_MODEL            (for groq)
"""

from __future__ import annotations

import os
import re

from dotenv import load_dotenv

load_dotenv()

PLACEHOLDER_KEYS = {"", "your-anthropic-api-key-here", "your-groq-api-key-here"}
DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-5"


class AIError(RuntimeError):
    """A problem talking to the AI, with a message that is safe to show to the player."""


def _env(name: str, default: str = "") -> str:
    """Read a setting from the environment, trimmed of spaces."""
    return os.environ.get(name, default).strip()


def _require_key(name: str, provider: str) -> str:
    """Return an API key, or explain clearly how to set it up."""
    key = _env(name)
    if key in PLACEHOLDER_KEYS:
        raise AIError(f"No {provider} API key is set. Copy .env.example to .env and add your "
                      f"{name} (see the README setup steps).")
    return key


def _error_detail(exc: Exception) -> str:
    """Pull the provider's own explanation out of an API error (e.g. "Your credit balance is too low")."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and isinstance(inner.get("message"), str):
            return inner["message"].strip()[:300]
    return str(getattr(exc, "message", "") or exc).strip()[:300]


def _status_error(provider: str, exc: Exception) -> AIError:
    """Explain an HTTP error: a 4xx means our request was refused (say why); a 5xx is their side."""
    status = getattr(exc, "status_code", 0) or 0
    detail = _error_detail(exc)
    if status == 413 or "request too large" in detail.lower():
        if provider == "Groq":
            return AIError("This lecture is too long for Groq's free limit (about 7,000 tokens per request). "
                           "Use a shorter lecture, or switch AI_PROVIDER to claude.")
        return AIError(f"This lecture is too long for {provider}. Please use a shorter lecture.")
    if 400 <= status < 500:
        return AIError(f"{provider} rejected the request: {detail}")
    return AIError(f"{provider} is having problems right now (HTTP {status}). Try again shortly.")


def ask_ai(system: str, user: str, *, effort: str = "medium",
           max_tokens: int = 8000, timeout: float = 90.0) -> str:
    """Send one system + user message to the configured provider and return the reply text.

    effort ("low" / "medium" / "high") controls how much Claude thinks; Groq ignores it.
    max_tokens caps the length of the reply (on Claude it also includes thinking).
    """
    provider = _env("AI_PROVIDER", "claude").lower()
    if provider == "claude":
        return _ask_claude(system, user, effort, max_tokens, timeout)
    if provider == "groq":
        return _ask_groq(system, user, max_tokens, timeout)
    raise AIError(f"AI_PROVIDER must be 'claude' or 'groq', not {provider!r}. Check your .env file.")


def _ask_claude(system: str, user: str, effort: str, max_tokens: int, timeout: float) -> str:
    """Call the Claude Messages API and return only the text parts of the reply."""
    import anthropic

    client = anthropic.Anthropic(api_key=_require_key("ANTHROPIC_API_KEY", "Claude"),
                                 timeout=timeout, max_retries=2)
    try:
        response = client.messages.create(
            model=_env("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL),
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort},
        )
    except anthropic.AuthenticationError:
        raise AIError("Claude rejected the API key. Check ANTHROPIC_API_KEY in your .env file.") from None
    except anthropic.RateLimitError:
        raise AIError("Too many requests to Claude right now. Wait a moment and try again.") from None
    except anthropic.APITimeoutError:
        raise AIError("Claude took too long to reply. Try again, or use a shorter lecture.") from None
    except anthropic.APIConnectionError:
        raise AIError("Could not reach Claude. Check your internet connection.") from None
    except anthropic.APIStatusError as exc:
        raise _status_error("Claude", exc) from None

    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if not text:
        if response.stop_reason == "max_tokens":
            raise AIError("Claude ran out of space before finishing its answer. Try again.")
        raise AIError("Claude sent back an empty reply. Try again.")
    return text


def _ask_groq(system: str, user: str, max_tokens: int, timeout: float) -> str:
    """Call the Groq chat API and return the reply text (without any <think> section)."""
    import groq

    client = groq.Groq(api_key=_require_key("GROQ_API_KEY", "Groq"), timeout=timeout, max_retries=2)
    model = _env("GROQ_MODEL")
    if not model:
        raise AIError("GROQ_MODEL is not set. Add a model name from your Groq console to .env.")
    try:
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=0.3,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
    except groq.AuthenticationError:
        raise AIError("Groq rejected the API key. Check GROQ_API_KEY in your .env file.") from None
    except groq.RateLimitError:
        raise AIError("Groq's free limit was reached. Wait a bit, or switch AI_PROVIDER to claude.") from None
    except groq.APITimeoutError:
        raise AIError("Groq took too long to reply. Try again, or use a shorter lecture.") from None
    except groq.APIConnectionError:
        raise AIError("Could not reach Groq. Check your internet connection.") from None
    except groq.APIStatusError as exc:
        raise _status_error("Groq", exc) from None

    text = (response.choices[0].message.content or "") if response.choices else ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not text:
        raise AIError("Groq sent back an empty reply. Try again.")
    return text
