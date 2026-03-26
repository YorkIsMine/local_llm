from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    telegram_bot_token: str = Field(alias="TELEGRAM_BOT_TOKEN")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3", alias="OLLAMA_MODEL")
    sqlite_path: str = Field(default="data/bot_memory.db", alias="SQLITE_PATH")
    max_history_messages: int = Field(default=6, alias="MAX_HISTORY_MESSAGES")
    request_timeout: float = Field(default=9999.0, alias="REQUEST_TIMEOUT")

    # LLM generation parameters
    temperature: float = Field(default=0.3, alias="TEMPERATURE")
    max_tokens: int = Field(default=1024, alias="MAX_TOKENS")
    num_ctx: int = Field(default=4096, alias="NUM_CTX")
    top_p: float = Field(default=0.9, alias="TOP_P")
    top_k: int = Field(default=40, alias="TOP_K_SAMPLING")
    repeat_penalty: float = Field(default=1.1, alias="REPEAT_PENALTY")

    # RAG settings
    rag_index_dir: str = Field(default="data/rag_index", alias="RAG_INDEX_DIR")
    rag_embedding_model: str = Field(default="nomic-embed-text", alias="RAG_EMBEDDING_MODEL")
    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    rag_threshold: float = Field(default=0.3, alias="RAG_THRESHOLD")
    rag_enabled: bool = Field(default=True, alias="RAG_ENABLED")

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("ollama_base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("max_history_messages")
    @classmethod
    def validate_max_history_messages(cls, value: int) -> int:
        if value < 0:
            raise ValueError("MAX_HISTORY_MESSAGES must be >= 0")
        return value

    @field_validator("sqlite_path")
    @classmethod
    def validate_sqlite_path(cls, value: str) -> str:
        path = Path(value)
        if not path.is_absolute():
            path = BASE_DIR / path
        return str(path)

    @field_validator("rag_index_dir")
    @classmethod
    def validate_rag_index_dir(cls, value: str) -> str:
        path = Path(value)
        if not path.is_absolute():
            path = BASE_DIR / path
        return str(path)

    @field_validator("request_timeout")
    @classmethod
    def validate_request_timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("REQUEST_TIMEOUT must be > 0")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
