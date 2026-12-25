"""Application configuration with strict local-only upstream enforcement."""

from pathlib import Path
from urllib.parse import urlparse

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "host.docker.internal"}


def validate_local_url(value: str) -> str:
    """Enforce strict local-only policy for upstream/downstream URLs."""
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Skema URL tidak valid: {value}")
    if parsed.hostname not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Kebijakan local-only melarang host eksternal '{parsed.hostname}'. "
            f"Hanya host lokal yang diizinkan: {sorted(ALLOWED_LOCAL_HOSTS)}"
        )
    return value.rstrip("/")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Tata.id Private AI Server"

    # Comma-separated valid API keys
    API_KEYS: str = "tata-dev-key-2026"

    # Local-only Ollama server
    OLLAMA_HOST: str = "http://127.0.0.1:11434"
    LLM_MODEL: str = "qwen2.5:3b"
    EMBED_MODEL: str = "paraphrase-multilingual"
    LLM_NUM_CTX: int = 4096
    LLM_TEMPERATURE: float = 0.1
    OLLAMA_TIMEOUT_SECONDS: float = 120.0

    # Data paths
    DOCS_DIR: str = "data/dokumen"
    INDIKATOR_CSV_PATH: str = "data/indikator.csv"
    EMBED_CACHE_PATH: str = ".cache/embeddings.json"

    # Mock downstream API (api_tiruan.py)
    MOCK_API_URL: str = "http://127.0.0.1:8099/hasil"

    @field_validator("OLLAMA_HOST", "MOCK_API_URL")
    @classmethod
    def enforce_local_only(cls, value: str) -> str:
        return validate_local_url(value)

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.API_KEYS.split(",") if k.strip()]

    @property
    def docs_path(self) -> Path:
        return Path(self.DOCS_DIR)

    @property
    def indikator_csv_path(self) -> Path:
        return Path(self.INDIKATOR_CSV_PATH)

    @property
    def embed_cache_path(self) -> Path:
        return Path(self.EMBED_CACHE_PATH)


settings = Settings()
