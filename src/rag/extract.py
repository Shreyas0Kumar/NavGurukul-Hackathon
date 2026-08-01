"""PDF -> PageText. Native text via PyMuPDF, OCR fallback for scanned pages."""

import re
from pathlib import Path
from typing import Iterator

import fitz

from .config import settings
from .models import Block, PageText

_ocr = None


def _get_ocr():
    """RapidOCR is slow to construct, so build it once and only if needed."""
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr = RapidOCR()
    return _ocr


def doc_id_for(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")


def _blocks_to_page_text(raw: list[tuple], doc_id: str, filename: str, page_no: int,
                         via_ocr: bool) -> PageText:
    """Join block texts into one page string, remembering each block's char span."""
    blocks: list[Block] = []
    buf = ""
    for bbox, text in raw:
        text = text.strip()
        if not text:
            continue
        if buf:
            # "sup-" + "ports" is a line-break hyphen, not a real one
            if buf.endswith("-") and text[:1].islower():
                buf = buf[:-1]
                blocks[-1].text = blocks[-1].text[:-1]  # keep block spans in sync
                blocks[-1].end -= 1
            else:
                buf += "\n"
        start = len(buf)
        buf += text
        blocks.append(Block(bbox=bbox, text=text, start=start, end=len(buf)))

    return PageText(
        doc_id=doc_id,
        filename=filename,
        page=page_no,
        text=buf,
        blocks=blocks,
        via_ocr=via_ocr,
    )


def _native_blocks(page: fitz.Page) -> list[tuple]:
    out = []
    for x0, y0, x1, y1, text, _no, btype in page.get_text("blocks"):
        if btype == 0:  # 0 = text, 1 = image
            out.append(((x0, y0, x1, y1), text))
    return out


def _ocr_blocks(page: fitz.Page) -> list[tuple]:
    """Rasterize the page and OCR it. Returns the same (bbox, text) shape."""
    import numpy as np
    from PIL import Image

    pix = page.get_pixmap(dpi=settings.ocr_dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    result, _ = _get_ocr()(np.array(img))
    if not result:
        return []

    # OCR coords are in image pixels; scale back to PDF points.
    scale = 72.0 / settings.ocr_dpi
    out = []
    for box, text, _score in result:
        xs = [p[0] * scale for p in box]
        ys = [p[1] * scale for p in box]
        out.append(((min(xs), min(ys), max(xs), max(ys)), text))
    return out


def extract_pdf(path: Path) -> Iterator[PageText]:
    """Yield one PageText per page, OCR'ing pages that have no usable text layer."""
    doc_id = doc_id_for(path)
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            raw = _native_blocks(page)
            native_chars = sum(len(t.strip()) for _, t in raw)

            via_ocr = False
            if settings.ocr_enabled and native_chars < settings.ocr_min_chars:
                ocr_raw = _ocr_blocks(page)
                if ocr_raw:
                    raw, via_ocr = ocr_raw, True

            yield _blocks_to_page_text(raw, doc_id, path.name, i, via_ocr)
