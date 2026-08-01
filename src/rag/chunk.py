"""Deterministic token chunking. Same input always yields the same chunk_ids."""

import re
from dataclasses import dataclass

import tiktoken

from .config import settings
from .models import Chunk, PageText

_enc = None
_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _encoder():
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding("cl100k_base")
    return _enc


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


@dataclass
class _Seg:
    """A sentence-ish unit carrying where it came from."""

    text: str
    page: int
    bbox: tuple[float, float, float, float] | None
    tokens: int


def _bbox_at(page: PageText, start: int, end: int):
    """Union the bboxes of every block overlapping this char range."""
    boxes = [b.bbox for b in page.blocks if b.start < end and b.end > start]
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    )


def _split_long(seg: _Seg, limit: int) -> list[_Seg]:
    """Hard-split anything that alone exceeds the chunk budget."""
    ids = _encoder().encode(seg.text)
    out = []
    for i in range(0, len(ids), limit):
        piece = _encoder().decode(ids[i : i + limit])
        out.append(_Seg(piece, seg.page, seg.bbox, min(limit, len(ids) - i)))
    return out


def _segments(pages: list[PageText]) -> list[_Seg]:
    segs: list[_Seg] = []
    for page in pages:
        cursor = 0
        for part in _SENT.split(page.text):
            part = part.strip()
            if not part:
                continue
            start = page.text.find(part, cursor)
            if start == -1:
                start = cursor
            end = start + len(part)
            cursor = end

            # Cap segments at (budget - overlap) so an overlap tail plus one
            # segment can never exceed chunk_tokens.
            limit = settings.chunk_tokens - settings.chunk_overlap_tokens
            seg = _Seg(part, page.page, _bbox_at(page, start, end), count_tokens(part))
            segs.extend(_split_long(seg, limit) if seg.tokens > limit else [seg])
    return segs


def _emit(buf: list[_Seg], pages_by_no: dict[int, PageText], ordinal: int,
          doc_id: str, filename: str) -> Chunk:
    page_start = buf[0].page
    page_end = buf[-1].page
    # bbox only makes sense within one page, so use the chunk's first page.
    boxes = [s.bbox for s in buf if s.page == page_start and s.bbox]
    bbox = (
        (min(b[0] for b in boxes), min(b[1] for b in boxes),
         max(b[2] for b in boxes), max(b[3] for b in boxes))
        if boxes else None
    )
    return Chunk(
        chunk_id=f"{doc_id}:{page_start}:{ordinal}",
        doc_id=doc_id,
        filename=filename,
        page_start=page_start,
        page_end=page_end,
        bbox=bbox,
        text=" ".join(s.text for s in buf),
        token_count=sum(s.tokens for s in buf),
        via_ocr=any(pages_by_no[s.page].via_ocr for s in buf),
    )


def chunk_document(pages: list[PageText]) -> list[Chunk]:
    """Pack sentences into ~chunk_tokens passages with chunk_overlap_tokens of overlap."""
    pages = [p for p in pages if p.text.strip()]
    if not pages:
        return []

    doc_id, filename = pages[0].doc_id, pages[0].filename
    pages_by_no = {p.page: p for p in pages}
    segs = _segments(pages)

    chunks: list[Chunk] = []
    buf: list[_Seg] = []
    total = 0
    ordinal = 0

    for seg in segs:
        # close the chunk *before* overflowing, so nothing exceeds chunk_tokens
        if buf and total + seg.tokens > settings.chunk_tokens:
            chunks.append(_emit(buf, pages_by_no, ordinal, doc_id, filename))
            ordinal += 1

            # carry the tail forward as overlap, staying under the overlap budget
            tail: list[_Seg] = []
            carried = 0
            for s in reversed(buf):
                if carried + s.tokens > settings.chunk_overlap_tokens:
                    break
                tail.insert(0, s)
                carried += s.tokens
            buf, total = tail, carried

        buf.append(seg)
        total += seg.tokens

    # trailing remainder, if it is more than just the overlap we already emitted
    if buf and (not chunks or total > settings.chunk_overlap_tokens):
        chunks.append(_emit(buf, pages_by_no, ordinal, doc_id, filename))

    return chunks
