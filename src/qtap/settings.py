"""Runtime settings, read from environment variables, a local ``.env`` or Streamlit secrets.

Secrets never live in code. API keys are optional, held as ``SecretStr`` (masked in
repr/logs) and only read where the LLM client is built. Without a valid key every
deterministic feature still works; only the LLM narrative and the conversational
assistant are disabled.

LLM providers (``LLM_PROVIDER``):

* ``openai`` (default, unchanged behaviour): ``OPENAI_API_KEY`` and ``OPENAI_MODEL``.
* ``groq``: ``GROQ_API_KEY``, ``GROQ_MODEL`` and ``GROQ_BASE_URL``, called through the
  OpenAI Python SDK against Groq's OpenAI-compatible endpoint.

Precedence: environment variables, then ``.env``, then Streamlit secrets
(``.streamlit/secrets.toml`` locally, or the Secrets panel on Streamlit Community Cloud).
Streamlit secrets are read explicitly; nothing assumes they appear as environment variables.

Public deployments: an LLM credential found in Streamlit secrets is a shared, hosted key.
The assistant stays disabled whenever such a key is present or ``PUBLIC_DEPLOYMENT=true``,
until per-user usage controls (authentication, rate limits, quotas) exist and are verified.
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, PrivateAttr, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from qtap.config import PROJECT_ROOT

APP_DATA_DIR = PROJECT_ROOT / "data" / "app"

PROVIDERS = {"openai": "OpenAI", "groq": "Groq"}
KEY_VARIABLES = {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY"}
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"
DALALOS_BASE_URL = "https://mcp.dalalos.in/v1"
# settings that may come from Streamlit secrets (root-level keys, any case)
SECRET_SETTINGS = ("llm_provider", "openai_api_key", "openai_model", "groq_api_key", "groq_model", "groq_base_url",
                   "dalalos_api_key", "dalalos_base_url")
CREDENTIAL_SETTINGS = ("openai_api_key", "groq_api_key")  # LLM keys: a hosted one blocks public AI access
# template text such as "<your-groq-key>" or "replace_me"; long enough not to occur inside a random key
_PLACEHOLDER_MARKERS = ("<", ">", "your_", "your-", "replace", "changeme", "...", "placeholder")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    # "openai" (default) or "groq"
    llm_provider: str = "openai"

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_timeout_seconds: float = 60.0

    groq_api_key: SecretStr | None = None
    groq_base_url: str = GROQ_BASE_URL
    groq_model: str = GROQ_MODEL
    groq_timeout_seconds: float = 60.0

    # DalalOS fundamentals data (REST). Responses are cached on disk to conserve API credits.
    dalalos_api_key: SecretStr | None = None
    dalalos_base_url: str = DALALOS_BASE_URL
    dalalos_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    dalalos_cache_ttl_hours: float = Field(default=24.0, ge=0)
    dalalos_cache_dir: Path = APP_DATA_DIR / "dalalos_cache"

    # "local" (TF-IDF, offline and reproducible) or "openai" (only with the OpenAI provider)
    rag_embeddings: str = "local"

    # true on any internet-facing deployment: keeps the AI assistant off until usage controls exist
    public_deployment: bool = False

    # SQLite for development; set e.g. postgresql+psycopg://user:pass@host/db in production
    database_url: str = f"sqlite:///{(APP_DATA_DIR / 'qtap.db').as_posix()}"
    upload_dir: Path = APP_DATA_DIR / "uploads"
    knowledge_upload_dir: Path = APP_DATA_DIR / "knowledge"
    max_upload_mb: float = Field(default=10.0, gt=0, le=100)

    # optional shared secret for the REST API (X-API-Key header); unset = open (local use only)
    api_token: SecretStr | None = None

    # agent guard rails
    max_tool_rounds: int = Field(default=6, ge=1, le=15)
    max_tool_output_chars: int = Field(default=12_000, ge=1_000)

    # set by get_settings() when an LLM credential was found in Streamlit secrets (not settable from env)
    _hosted_credentials: bool = PrivateAttr(default=False)
    # set by get_settings() when the DalalOS key was found in Streamlit secrets (a hosted, shared key)
    _hosted_dalalos_key: bool = PrivateAttr(default=False)

    # ------------------------------------------------------------------ provider selection
    @property
    def provider(self) -> str:
        return (self.llm_provider or "openai").strip().lower() or "openai"

    @property
    def provider_label(self) -> str:
        return PROVIDERS.get(self.provider, self.provider)

    @property
    def key_variable(self) -> str:
        return KEY_VARIABLES.get(self.provider, "the provider API key")

    @property
    def llm_model(self) -> str:
        """The chat model of the selected provider (used for chat, tool calling and reports)."""
        return self.groq_model if self.provider == "groq" else self.openai_model

    @property
    def llm_base_url(self) -> str | None:
        """None for OpenAI (SDK default); the OpenAI-compatible endpoint for Groq."""
        return self.groq_base_url if self.provider == "groq" else None

    @property
    def llm_timeout_seconds(self) -> float:
        return self.groq_timeout_seconds if self.provider == "groq" else self.openai_timeout_seconds

    def _key(self) -> SecretStr | None:
        return {"openai": self.openai_api_key, "groq": self.groq_api_key}.get(self.provider)

    def llm_api_key(self) -> str:
        """The selected provider's key. Only the client factory should call this; never log it."""
        key = self._key()
        return key.get_secret_value().strip() if key else ""

    # ------------------------------------------------------------------ status
    @property
    def llm_config_error(self) -> str | None:
        """Why the selected provider cannot be used (never contains a secret), or None."""
        if self.provider not in PROVIDERS:
            return (f"LLM_PROVIDER={self.provider!r} is not supported; use one of "
                    f"{', '.join(PROVIDERS)}.")
        if self.provider == "groq" and not self.groq_base_url.startswith("https://"):
            return "GROQ_BASE_URL must be an https:// URL."
        if not self.llm_model.strip():
            return f"No model is configured for {self.provider_label}."
        key = self.llm_api_key()
        if not key:
            return f"The AI assistant is not configured: set {self.key_variable} (environment, .env or " \
                   f"Streamlit secrets)."
        lowered = key.lower()
        if len(key) < 20 or any(c.isspace() or c in "\"'" for c in key) or any(
                m in lowered for m in _PLACEHOLDER_MARKERS):
            return (f"{self.key_variable} does not look like a valid API key. Paste the key itself, "
                    "without quotes, spaces or placeholder text.")
        return None

    @property
    def ai_public_access_blocked(self) -> bool:
        return self.public_deployment or self._hosted_credentials

    @property
    def llm_configured(self) -> bool:
        return self.llm_config_error is None and not self.ai_public_access_blocked

    @property
    def llm_status(self) -> str:
        """One line for the UI and error messages. Never includes a key."""
        if self.llm_config_error:
            return self.llm_config_error
        if self.ai_public_access_blocked:
            return (f"{self.provider_label} is configured, but AI access is disabled on this public deployment "
                    "until usage controls (authentication, rate limits, quotas) are in place.")
        return f"{self.provider_label} · {self.llm_model}"


    # ------------------------------------------------------------------ DalalOS
    def dalalos_api_key_value(self) -> str:
        """The DalalOS key. Only the fundamentals client should call this; never log it."""
        return self.dalalos_api_key.get_secret_value().strip() if self.dalalos_api_key else ""

    @property
    def dalalos_config_error(self) -> str | None:
        """Why DalalOS cannot be used (never contains the key), or None."""
        if not self.dalalos_base_url.startswith("https://"):
            return "DALALOS_BASE_URL must be an https:// URL."
        key = self.dalalos_api_key_value()
        if not key:
            return "DalalOS is not configured: set DALALOS_API_KEY (environment, .env or Streamlit secrets)."
        if any(c.isspace() or c in "\"'" for c in key) or any(m in key.lower() for m in _PLACEHOLDER_MARKERS):
            return ("DALALOS_API_KEY does not look like a valid API key. Paste the key itself, without quotes, "
                    "spaces or placeholder text.")
        return None

    @property
    def dalalos_public_access_blocked(self) -> bool:
        """Fundamentals data stays private until its usage permissions are confirmed."""
        return self.public_deployment or self._hosted_dalalos_key


def _streamlit_secrets() -> dict:
    """LLM settings from Streamlit secrets (root-level keys, any case), or {} if there are none.

    Read explicitly through ``st.secrets``; set ``QTAP_STREAMLIT_SECRETS=off`` to skip
    (the test suite does, so a developer's secrets file never leaks into tests).
    """
    if os.environ.get("QTAP_STREAMLIT_SECRETS", "").strip().lower() in ("0", "off", "false", "no"):
        return {}
    try:
        import streamlit as st

        if not st.secrets.load_if_toml_exists():
            return {}
        raw = {str(k).lower(): v for k, v in st.secrets.to_dict().items()}
    except Exception:  # noqa: BLE001 - secrets are optional; a broken file must not stop the app
        return {}
    return {k: str(raw[k]) for k in SECRET_SETTINGS if k in raw and isinstance(raw[k], (str, int, float))}


def load_settings(secrets: dict | None = None) -> Settings:
    """Settings from env/.env, filled in from Streamlit secrets for anything env/.env did not set."""
    settings = Settings()
    secrets = _streamlit_secrets() if secrets is None else secrets

    def set_by_env(name: str) -> bool:  # an empty value (e.g. "GROQ_API_KEY=" copied from .env.example) is unset
        value = getattr(settings, name)
        value = value.get_secret_value() if isinstance(value, SecretStr) else value
        return name in settings.model_fields_set and bool(str(value or "").strip())

    extra = {k: v for k, v in secrets.items() if k in SECRET_SETTINGS and not set_by_env(k)}
    if extra:
        settings = Settings(**({k: getattr(settings, k) for k in settings.model_fields_set} | extra))
    # a credential in Streamlit secrets is a shared hosted key, even if env also has it
    settings._hosted_credentials = any(str(secrets.get(k, "")).strip() for k in CREDENTIAL_SETTINGS)
    settings._hosted_dalalos_key = bool(str(secrets.get("dalalos_api_key", "")).strip())
    return settings


@lru_cache
def get_settings() -> Settings:
    return load_settings()
