"""All tunable knobs, read from .env. Nothing is hardcoded elsewhere."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # generation
    google_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    llm_max_output_tokens: int = 400
    llm_temperature: float = 0.1

    # vector db
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "pdf_chunks"

    # embeddings
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_batch_size: int = 64

    # retrieval
    top_k_ann: int = 20
    top_k_final: int = 5  # 8 lifts recall but costs citation accuracy and hallucination
    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # chunking — changing these invalidates the index
    chunk_tokens: int = 800
    chunk_overlap_tokens: int = 120

    # ocr
    ocr_enabled: bool = True
    ocr_min_chars: int = 100
    ocr_dpi: int = 200

    # paths
    pdf_dir: Path = Path("data/pdfs")

    @property
    def pdf_path(self) -> Path:
        return self.pdf_dir if self.pdf_dir.is_absolute() else ROOT / self.pdf_dir


settings = Settings()
