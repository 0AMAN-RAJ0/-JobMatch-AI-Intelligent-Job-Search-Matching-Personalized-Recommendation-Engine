from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "JobMatch AI"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = (
        "postgresql+psycopg://jobmatch:jobmatch_dev_password@localhost:5432/jobmatch"
    )

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_max_candidates: int = 25
    rrf_k: int = 60

    ltr_model_path: str = "models/xgb_ltr.json"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
