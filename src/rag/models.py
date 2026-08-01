"""Shared data contracts. Every module imports these; nobody redefines them."""

from pydantic import BaseModel


class Block(BaseModel):
    """A text block on a page, with its position. Lets chunks inherit a bbox."""

    bbox: tuple[float, float, float, float]
    text: str
    start: int  # char offset of this block within PageText.text
    end: int


class PageText(BaseModel):
    """One PDF page after extraction."""

    doc_id: str
    filename: str
    page: int
    text: str
    blocks: list[Block] = []
    via_ocr: bool
    lang: str = "unknown"


class Chunk(BaseModel):
    """A passage sent to the embedder and, if retrieved, to the LLM."""

    chunk_id: str  # "{doc_id}:{page_start}:{ordinal}" — deterministic
    doc_id: str
    filename: str
    page_start: int
    page_end: int
    bbox: tuple[float, float, float, float] | None = None
    text: str
    token_count: int
    via_ocr: bool = False


class Hit(BaseModel):
    """A retrieved chunk with its scores."""

    chunk: Chunk
    score: float  # cosine similarity from the ANN search
    rerank_score: float | None = None  # cross-encoder, None if reranking is off


class Citation(BaseModel):
    filename: str
    page: int
    chunk_id: str


class Answer(BaseModel):
    text: str
    citations: list[Citation] = []
    hits: list[Hit] = []
    timings_ms: dict[str, float] = {}
