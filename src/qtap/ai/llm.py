"""OpenAI client construction and safe error messages.

The API key is read from settings (environment / .env) only at this point
and is never logged, stored in the database or returned by the API.
"""

from qtap.settings import Settings, get_settings


class LLMError(Exception):
    """The model call failed. The message is safe to show the user."""


class LLMNotConfigured(LLMError):
    pass


def build_client(settings: Settings | None = None):
    settings = settings or get_settings()
    if not settings.llm_configured:
        raise LLMNotConfigured("The AI assistant is not configured: set OPENAI_API_KEY in the environment or .env.")
    from openai import OpenAI  # imported lazily so the platform runs without the SDK configured
    return OpenAI(api_key=settings.openai_api_key.get_secret_value(), timeout=settings.openai_timeout_seconds)


def describe_error(exc: Exception) -> str:
    try:
        import openai
    except ImportError:  # pragma: no cover
        return "The AI assistant is unavailable right now."
    if isinstance(exc, openai.AuthenticationError):
        return "The configured OpenAI API key was rejected. Check OPENAI_API_KEY."
    if isinstance(exc, openai.RateLimitError):
        return "The OpenAI account is rate limited or out of quota. Try again shortly."
    if isinstance(exc, openai.APITimeoutError):
        return "The model timed out. Try a narrower question."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not reach OpenAI. Check the network connection."
    if isinstance(exc, openai.BadRequestError):
        return "The model rejected the request. Try rephrasing the question."
    if isinstance(exc, openai.APIStatusError):
        return f"OpenAI returned an error (HTTP {exc.status_code})."
    return "The AI assistant is unavailable right now."
