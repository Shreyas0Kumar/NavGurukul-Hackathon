"""Build a golden eval set by sampling indexed chunks and asking the LLM to write
a question answerable only from that chunk. The chunk's doc+page is the ground truth.

    uv run python scripts/make_goldens.py --n 30

These questions are synthetic, not human-authored — the README says so.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from rag import store  # noqa: E402
from rag.config import ROOT, settings  # noqa: E402
from rag.generate import retry_429  # noqa: E402

PROMPT = """Read the passage and write ONE specific factual question that can be answered \
only by reading it. The question must name concrete entities so it is unambiguous on its own. \
Do not reference "the passage" or "the text". Output only the question.

PASSAGE:
{text}"""


def sample_chunks(n: int, seed: int = 0) -> list[dict]:
    """Pull chunks from Qdrant, keeping only prose long enough to ask about."""
    points, offset = [], None
    while True:
        batch, offset = store.client().scroll(
            settings.qdrant_collection, limit=1000, offset=offset, with_payload=True
        )
        points.extend(batch)
        if offset is None:
            break

    usable = [p.payload for p in points if p.payload["token_count"] > 400]
    random.Random(seed).shuffle(usable)

    # spread across documents so one big textbook does not dominate
    per_doc: dict[str, int] = {}
    picked = []
    cap = max(1, n // max(1, len({p["doc_id"] for p in usable})) + 1)
    for p in usable:
        if per_doc.get(p["doc_id"], 0) >= cap:
            continue
        per_doc[p["doc_id"]] = per_doc.get(p["doc_id"], 0) + 1
        picked.append(p)
        if len(picked) == n:
            break
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    # free tier allows 15 requests/min, so stay under 13/min
    ap.add_argument("--delay", type=float, default=4.6, help="seconds between calls")
    args = ap.parse_args()

    chunks = sample_chunks(args.n)
    if not chunks:
        raise SystemExit("no chunks in the index — run ingestion first")

    client = genai.Client(api_key=settings.google_api_key)
    cfg = types.GenerateContentConfig(temperature=0.3, max_output_tokens=100)

    out = ROOT / "data" / "eval" / "goldens.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, ch in enumerate(chunks, 1):
        try:
            r = retry_429(lambda: client.models.generate_content(
                model=settings.gemini_model,
                contents=PROMPT.format(text=ch["text"][:4000]),
                config=cfg,
            ))
            q = (r.text or "").strip().strip('"')
        except Exception as e:
            print(f"  skip {i}: {str(e)[:120]}")
            continue

        if len(q) < 15:
            continue
        rows.append({
            "question": q,
            "filename": ch["filename"],
            "doc_id": ch["doc_id"],
            "page_start": ch["page_start"],
            "page_end": ch["page_end"],
            "chunk_id": ch["chunk_id"],
        })
        print(f"{i:3d}. [{ch['filename']} p.{ch['page_start']}] {q}")
        time.sleep(args.delay)

    out.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    print(f"\nwrote {len(rows)} goldens to {out}")


if __name__ == "__main__":
    main()
