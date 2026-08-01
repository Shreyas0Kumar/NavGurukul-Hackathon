"""bge-small embeddings. Model is loaded once and reused."""

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import settings

# bge models expect this prefix on queries but not on passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embed_model)
    return _model


def dim() -> int:
    return get_model().get_sentence_embedding_dimension()


def embed_passages(texts: list[str], show_progress: bool = False) -> np.ndarray:
    return get_model().encode(
        texts,
        batch_size=settings.embed_batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )


def embed_query(text: str) -> np.ndarray:
    return get_model().encode(QUERY_PREFIX + text, normalize_embeddings=True)
