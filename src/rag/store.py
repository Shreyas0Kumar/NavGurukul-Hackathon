"""Qdrant collection with an HNSW index."""

import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    PointStruct,
    SearchParams,
    VectorParams,
)

from .config import settings
from .models import Chunk, Hit

_client: QdrantClient | None = None


def client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url, timeout=60)
    return _client


def _point_id(chunk_id: str) -> str:
    """Qdrant needs a uuid/int id; derive one from chunk_id so re-ingest overwrites."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def ensure_collection(vector_size: int, recreate: bool = False) -> None:
    c = client()
    exists = c.collection_exists(settings.qdrant_collection)
    if exists and recreate:
        c.delete_collection(settings.qdrant_collection)
        exists = False
    if not exists:
        c.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
        )


def upsert(chunks: list[Chunk], vectors: np.ndarray) -> None:
    points = [
        PointStruct(id=_point_id(ch.chunk_id), vector=vec.tolist(), payload=ch.model_dump())
        for ch, vec in zip(chunks, vectors)
    ]
    # wait=True so counts/searches right after ingest reflect what was written
    client().upsert(collection_name=settings.qdrant_collection, points=points, wait=True)


def search(vector: np.ndarray, top_k: int, ef: int = 128) -> list[Hit]:
    res = client().query_points(
        collection_name=settings.qdrant_collection,
        query=vector.tolist(),
        limit=top_k,
        search_params=SearchParams(hnsw_ef=ef),
        with_payload=True,
    ).points
    return [Hit(chunk=Chunk(**p.payload), score=p.score) for p in res]


def count() -> int:
    if not client().collection_exists(settings.qdrant_collection):
        return 0
    return client().count(settings.qdrant_collection, exact=True).count


def ingested_doc_ids() -> set[str]:
    """doc_ids already in the collection, so ingest can skip them."""
    if not client().collection_exists(settings.qdrant_collection):
        return set()
    seen: set[str] = set()
    offset = None
    while True:
        points, offset = client().scroll(
            settings.qdrant_collection, limit=1000, offset=offset, with_payload=["doc_id"]
        )
        seen.update(p.payload["doc_id"] for p in points)
        if offset is None:
            return seen
