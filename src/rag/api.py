"""FastAPI front end.

    uv run uvicorn rag.api:app --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import pipeline, store
from .config import settings
from .models import Answer


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline.warm()  # load embed + rerank models so the first query is not the slow one
    yield


app = FastAPI(title="RAG Chatbot", lifespan=lifespan)


class Query(BaseModel):
    q: str
    top_k: int | None = None


@app.post("/query", response_model=Answer)
def query(body: Query) -> Answer:
    if not body.q.strip():
        raise HTTPException(400, "q must not be empty")
    return pipeline.answer(body.q, top_k=body.top_k)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "collection": settings.qdrant_collection,
        "vector_count": store.count(),
        "model": settings.gemini_model,
    }
