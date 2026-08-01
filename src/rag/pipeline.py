"""Query -> retrieve -> generate -> cited Answer, with per-stage timings."""

import time

from . import generate as gen
from . import retrieve
from .models import Answer


def answer(query: str, top_k: int | None = None) -> Answer:
    t0 = time.perf_counter()

    hits, timings = retrieve.retrieve(query, top_k=top_k)
    text, gen_ms = gen.generate(query, hits)
    timings["generate"] = gen_ms
    timings["total"] = (time.perf_counter() - t0) * 1000

    return Answer(
        text=text,
        citations=gen.parse_citations(text, hits),
        hits=hits,
        timings_ms={k: round(v, 1) for k, v in timings.items()},
    )


def warm() -> None:
    retrieve.warm()
