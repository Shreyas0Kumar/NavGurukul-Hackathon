"""Normalize page text, strip repeated headers/footers, detect language."""

import re
from collections import Counter

from langdetect import DetectorFactory, LangDetectException, detect

from .extract import _blocks_to_page_text
from .models import PageText

DetectorFactory.seed = 0  # deterministic language detection

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}

# A header/footer template is the line with all digits blanked, so "Page 12" and
# "Page 13" collapse to the same thing.
_DIGITS = re.compile(r"\d+")
_WS = re.compile(r"[ \t]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def normalize(text: str) -> str:
    for bad, good in LIGATURES.items():
        text = text.replace(bad, good)
    text = text.replace("­", "")  # soft hyphen
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # rejoin words split across lines
    text = _WS.sub(" ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _template(text: str) -> str:
    return _DIGITS.sub("#", text.strip().lower())


# Some documents stack several boilerplate lines (title, rule, chapter, page, DOI),
# so look at a band of blocks at each edge rather than just the outermost one.
EDGE = 3


def _edge_blocks(blocks: list) -> list:
    return blocks[:EDGE] + blocks[-EDGE:] if len(blocks) > EDGE else blocks


def _repeated_edges(pages: list[PageText], threshold: float = 0.25) -> set[str]:
    """Templates that show up near the top or bottom of many pages."""
    counts: Counter[str] = Counter()
    for p in pages:
        for block in _edge_blocks(p.blocks):
            if len(block.text) <= 200:  # real paragraphs are longer
                counts[_template(block.text)] += 1

    cutoff = max(3, int(len(pages) * threshold))
    return {t for t, n in counts.items() if n >= cutoff and t}


def _detect_lang(text: str) -> str:
    try:
        return detect(text[:1000])
    except LangDetectException:
        return "unknown"


def clean_pages(pages: list[PageText]) -> list[PageText]:
    """Clean a whole document at once — header detection needs cross-page frequency."""
    junk = _repeated_edges(pages)

    cleaned: list[PageText] = []
    for p in pages:
        kept = []
        n = len(p.blocks)
        for i, block in enumerate(p.blocks):
            is_edge = i < EDGE or i >= n - EDGE
            if is_edge and _template(block.text) in junk:
                continue
            text = normalize(block.text)
            if text:
                kept.append((block.bbox, text))

        page = _blocks_to_page_text(kept, p.doc_id, p.filename, p.page, p.via_ocr)
        page.lang = _detect_lang(page.text) if len(page.text) > 40 else "unknown"
        cleaned.append(page)

    return cleaned
