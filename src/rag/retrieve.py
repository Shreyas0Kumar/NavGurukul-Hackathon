"""ANN search, then an optional cross-encoder rerank."""

from sentence_transformers import CrossEncoder

from . import embed, store
from .config import settings
from .models import Hit

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.rerank_model, max_length=512)
    return _reranker


def rerank(query: str, hits: list[Hit], top_k: int) -> list[Hit]:
    if not hits:
        return []
    scores = get_reranker().predict([(query, h.chunk.text) for h in hits])
    for hit, score in zip(hits, scores):
        hit.rerank_score = float(score)
    return sorted(hits, key=lambda h: h.rerank_score, reverse=True)[:top_k]


def retrieve(query: str, top_k: int | None = None) -> tuple[list[Hit], dict[str, float]]:
    """Returns the final hits plus per-stage timings in ms."""
    import time

    top_k = top_k or settings.top_k_final
    timings: dict[str, float] = {}

    t = time.perf_counter()
    vector = embed.embed_query(query)
    timings["embed"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    hits = store.search(vector, top_k=settings.top_k_ann)
    timings["search"] = (time.perf_counter() - t) * 1000

    if settings.rerank_enabled:
        t = time.perf_counter()
        hits = rerank(query, hits, top_k)
        timings["rerank"] = (time.perf_counter() - t) * 1000
    else:
        hits = hits[:top_k]

    return hits, timings


def warm() -> None:
    """Load models up front so the first user query is not the slow one."""
    embed.get_model()
    if settings.rerank_enabled:
        get_reranker()
