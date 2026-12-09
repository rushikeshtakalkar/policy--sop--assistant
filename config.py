"""Centralised, environment-driven configuration."""
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    llm_base_url: str | None = field(default_factory=lambda: os.getenv("LLM_BASE_URL") or None)
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))

    # Embeddings / storage
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    persist_dir: Path = field(default_factory=lambda: _path("PERSIST_DIR", "./data/chroma"))
    data_dir: Path = field(default_factory=lambda: _path("DATA_DIR", "./data"))

    # Chunking & retrieval
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "120")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    candidate_k: int = field(default_factory=lambda: int(os.getenv("CANDIDATE_K", "20")))
    min_relevance: float = field(default_factory=lambda: float(os.getenv("MIN_RELEVANCE", "0.15")))

    # Limits & memory
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "25")))
    memory_turns: int = field(default_factory=lambda: int(os.getenv("MEMORY_TURNS", "6")))
    max_sessions: int = field(default_factory=lambda: int(os.getenv("MAX_SESSIONS", "500")))

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def seed_dir(self) -> Path:
        return self.data_dir / "docs"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    for p in (s.persist_dir, s.upload_dir, s.seed_dir):
        p.mkdir(parents=True, exist_ok=True)
    return s
