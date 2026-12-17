"""Runtime settings, read from environment variables or a local ``.env``.

Secrets never live in code: ``OPENAI_API_KEY`` is optional, held as a
``SecretStr`` (masked in repr/logs) and only read where the client is built.
Without it every deterministic feature still works; only the LLM narrative
and the conversational assistant are disabled.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from qtap.config import PROJECT_ROOT

APP_DATA_DIR = PROJECT_ROOT / "data" / "app"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_timeout_seconds: float = 60.0
    # "local" (TF-IDF, offline and reproducible) or "openai"
    rag_embeddings: str = "local"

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

    @property
    def llm_configured(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
