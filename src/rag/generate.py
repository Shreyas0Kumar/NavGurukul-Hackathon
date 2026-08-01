"""Grounded answer generation with Gemini, with citations back to PDF + page."""

import re
import time

from google import genai
from google.genai import types

from .config import settings
from .models import Citation, Hit

SYSTEM = """You answer questions using ONLY the numbered sources provided.

Rules:
- Every factual sentence must end with a citation like [Biology2e.pdf p.312].
- Cite only the filename and page shown in the source header. Never invent one.
- If the sources do not contain the answer, reply exactly: "I could not find this in the provided documents." Do not guess.
- Be direct. No preamble, no restating the question."""

_client: genai.Client | None = None
# Matches a bracket holding a filename plus one or more page refs, so
# "[Biology2e.pdf p.12, p.17]" and "[Biology2e.pdf p.12-14]" both work.
_CITE = re.compile(r"\[([^\]\[]*?\.pdf)([^\]\[]*)\]", re.IGNORECASE)


# Counts 429 retries since import. evaluate.py reads this to exclude rate-limited
# queries from latency stats, so waiting on a quota never looks like slow retrieval.
RETRIES = 0

_RETRY_DELAY = re.compile(r"retryDelay['\":\s]+(\d+(?:\.\d+)?)")


def is_rate_limit(msg: str) -> bool:
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def backoff_seconds(msg: str, attempt: int) -> float:
    """Honour the delay the API asks for, else exponential."""
    m = _RETRY_DELAY.search(msg)
    return float(m.group(1)) + 1 if m else 2.0**attempt


def retry_429(fn, retries: int = 5):
    """Run fn(), waiting out free-tier rate limits."""
    global RETRIES
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            if not is_rate_limit(msg) or attempt == retries - 1:
                raise
            RETRIES += 1
            time.sleep(backoff_seconds(msg, attempt))


def client() -> genai.Client:
    global _client
    if _client is None:
        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is empty — set it in .env")
        _client = genai.Client(
            api_key=settings.google_api_key,
            # The SDK retries 429s itself (5 attempts, up to 60s backoff), which hides
            # rate-limit waits inside our latency numbers. Ours is the only retry layer.
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )
    return _client


def build_prompt(query: str, hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        pages = f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"
        blocks.append(f"[Source {i}] {c.filename} {pages}\n{c.text}")
    return f"SOURCES:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQUESTION: {query}\n\nANSWER:"


def parse_citations(text: str, hits: list[Hit]) -> list[Citation]:
    """Keep only citations that match a chunk we actually retrieved."""
    out: list[Citation] = []
    seen: set[tuple[str, int]] = set()
    for filename, pages in _CITE.findall(text):
        filename = filename.strip()
        for raw in re.findall(r"\d+", pages):
            page = int(raw)
            key = (filename.lower(), page)
            if key in seen:
                continue
            for h in hits:
                c = h.chunk
                if c.filename.lower() == filename.lower() and c.page_start <= page <= c.page_end:
                    out.append(Citation(filename=c.filename, page=page, chunk_id=c.chunk_id))
                    seen.add(key)
                    break
    return out


def _config(no_thinking: bool) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
        # Disabling reasoning tokens roughly halves latency. Not every model
        # accepts this knob, so _call falls back if it is rejected.
        thinking_config=types.ThinkingConfig(thinking_budget=0) if no_thinking else None,
    )


def generate(query: str, hits: list[Hit], retries: int = 3) -> tuple[str, float]:
    """Returns (answer text, elapsed ms). Retries on free-tier rate limits."""
    if not hits:
        return "I could not find this in the provided documents.", 0.0

    global RETRIES
    prompt = build_prompt(query, hits)
    no_thinking = True
    t0 = time.perf_counter()

    for attempt in range(retries):
        try:
            resp = client().models.generate_content(
                model=settings.gemini_model, contents=prompt, config=_config(no_thinking)
            )
            return (resp.text or "").strip(), (time.perf_counter() - t0) * 1000
        except Exception as e:
            msg = str(e)
            if no_thinking and "INVALID_ARGUMENT" in msg:
                no_thinking = False  # model rejects the thinking knob; retry without it
                continue
            if not is_rate_limit(msg) or attempt == retries - 1:
                raise
            RETRIES += 1
            time.sleep(backoff_seconds(msg, attempt))

    return "", (time.perf_counter() - t0) * 1000
