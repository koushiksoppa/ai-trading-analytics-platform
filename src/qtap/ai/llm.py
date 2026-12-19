"""LLM client construction and safe error messages.

Both providers use the OpenAI Python SDK: OpenAI directly, Groq through its
OpenAI-compatible endpoint (``GROQ_BASE_URL``). The API key is read from settings
(environment, ``.env`` or Streamlit secrets) only at this point and is never logged,
stored in the database or returned by the API.
"""

from qtap.settings import Settings, get_settings


class LLMError(Exception):
    """The model call failed. The message is safe to show the user."""


class LLMNotConfigured(LLMError):
    pass


def build_client(settings: Settings | None = None):
    settings = settings or get_settings()
    if not settings.llm_configured:
        raise LLMNotConfigured(settings.llm_status)
    from openai import OpenAI  # imported lazily so the platform runs without the SDK configured
    kwargs = {"api_key": settings.llm_api_key(), "timeout": settings.llm_timeout_seconds}
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    return OpenAI(**kwargs)


def describe_error(exc: Exception, settings: Settings | None = None) -> str:
    """A user-safe message for a provider error (never includes the key or the raw response)."""
    settings = settings or get_settings()
    name, key_var = settings.provider_label, settings.key_variable
    try:
        import openai
    except ImportError:  # pragma: no cover
        return "The AI assistant is unavailable right now."
    if isinstance(exc, openai.AuthenticationError):
        return f"The configured {name} API key was rejected. Check {key_var}."
    if isinstance(exc, openai.PermissionDeniedError):
        return f"The {name} API key is not allowed to use model {settings.llm_model}."
    if isinstance(exc, openai.NotFoundError):
        return f"{name} does not offer model {settings.llm_model}. Check the model setting."
    if isinstance(exc, openai.RateLimitError):
        return f"The {name} account is rate limited or out of quota. Try again shortly."
    if isinstance(exc, openai.APITimeoutError):
        return "The model timed out. Try a narrower question."
    if isinstance(exc, openai.APIConnectionError):
        return f"Could not reach {name}. Check the network connection."
    if isinstance(exc, openai.BadRequestError):
        return "The model rejected the request. Try rephrasing the question."
    if isinstance(exc, openai.APIStatusError):
        return f"{name} returned an error (HTTP {exc.status_code})."
    return "The AI assistant is unavailable right now."
