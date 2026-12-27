"""Typed application configuration loaded from .env and environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    opensearch_host: str = "127.0.0.1"
    opensearch_port: int = 9200
    opensearch_index: str = "localdoc_chunks"
    opensearch_pipeline: str = "hybrid-pipeline"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    chunk_size_chars: int = Field(default=1400, gt=0)
    chunk_overlap_chars: int = Field(default=200, ge=0)

    retrieval_candidates: int = Field(default=20, gt=0)
    context_chunks: int = Field(default=6, gt=0)
    context_max_chars: int = Field(default=7000, gt=0)

    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    hybrid_fusion: str = "rrf"  # "rrf" | "min_max"
    rrf_rank_constant: int = Field(default=60, gt=0)

    @field_validator("hybrid_fusion")
    @classmethod
    def _validate_hybrid_fusion(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"rrf", "min_max"}:
            raise ValueError("hybrid_fusion must be 'rrf' or 'min_max'")
        return normalized

    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_num_ctx: int = Field(default=8192, gt=0)
    llm_think: str = "auto"

    @field_validator("llm_think", mode="before")
    @classmethod
    def _normalize_llm_think(cls, value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        normalized = str(value if value is not None else "auto").strip().lower()
        if normalized not in {"auto", "true", "false"}:
            raise ValueError("llm_think must be 'auto', 'true', or 'false'")
        return normalized

    max_upload_mb: int = Field(default=50, gt=0)
    data_dir: Path = Path("./data")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def opensearch_url(self) -> str:
        return f"http://{self.opensearch_host}:{self.opensearch_port}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
