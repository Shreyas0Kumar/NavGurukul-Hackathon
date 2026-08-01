"""Evaluate retrieval quality, latency, citations and hallucination.

    uv run python scripts/evaluate.py [--n 30] [--no-judge]

Metrics
  R@k          fraction of questions whose gold page appears in the top-k chunks
  MRR          mean reciprocal rank of the first correct chunk
  latency      p50 / p95 of the full query -> answer path
  citation acc fraction of answers citing the gold page
  hallucination fraction of answers the judge marks unsupported by the retrieved text
"""

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from rag import generate as gen  # noqa: E402
from rag import pipeline, retrieve  # noqa: E402
from rag.config import ROOT, settings  # noqa: E402

JUDGE = """You check whether an answer is grounded.

SOURCES:
{sources}

ANSWER:
{answer}

Is every factual claim in the answer supported by the sources? Reply with exactly one word: \
SUPPORTED or UNSUPPORTED."""


def hit_is_gold(hit, gold: dict) -> bool:
    """A hit counts if it is the right file and its page range covers the gold page."""
    c = hit.chunk
    return (
        c.filename == gold["filename"]
        and c.page_start <= gold["page_start"] <= c.page_end
    )


def judge(client, answer: str, hits) -> bool | None:
    """True if grounded. None when the judge call fails."""
    if not answer or answer.startswith("I could not find"):
        return True  # a refusal is not a hallucination
    sources = "\n\n".join(f"[{h.chunk.filename} p.{h.chunk.page_start}]\n{h.chunk.text}"
                          for h in hits)
    try:
        r = gen.retry_429(lambda: client.models.generate_content(
            model=settings.gemini_model,
            contents=JUDGE.format(sources=sources[:20000], answer=answer),
            config=types.GenerateContentConfig(temperature=0, max_output_tokens=10),
        ))
        return "UNSUPPORTED" not in (r.text or "").upper()
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int)
    # each question costs 2 calls (answer + judge) and the free tier allows 15/min
    ap.add_argument("--delay", type=float, default=9.0, help="seconds between questions")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    path = ROOT / "data" / "eval" / "goldens.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} missing — run scripts/make_goldens.py first")
    golds = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    golds = golds[: args.n] if args.n else golds

    retrieve.warm()
    client = genai.Client(api_key=settings.google_api_key)

    ranks: list[int | None] = []
    latencies: list[float] = []
    cited_ok = 0
    grounded, judged = 0, 0

    rate_limited = 0
    for i, g in enumerate(golds, 1):
        before = gen.RETRIES
        t0 = time.perf_counter()
        ans = pipeline.answer(g["question"])
        elapsed = (time.perf_counter() - t0) * 1000

        # a query that waited out a 429 measures the quota, not the system
        if gen.RETRIES == before:
            latencies.append(elapsed)
        else:
            rate_limited += 1

        rank = next((j for j, h in enumerate(ans.hits, 1) if hit_is_gold(h, g)), None)
        ranks.append(rank)

        if any(c.filename == g["filename"] and g["page_start"] <= c.page <= g["page_end"]
               for c in ans.citations):
            cited_ok += 1

        if not args.no_judge:
            verdict = judge(client, ans.text, ans.hits)
            if verdict is not None:
                judged += 1
                grounded += int(verdict)

        flag = "" if gen.RETRIES == before else "  [rate-limited, excluded]"
        print(f"{i:3d}/{len(golds)}  rank={rank or '-':<3} {elapsed:6.0f}ms  "
              f"{g['question'][:55]}{flag}")
        time.sleep(args.delay)

    n = len(golds)
    found = [r for r in ranks if r]
    k = settings.top_k_final
    report = {
        "questions": n,
        f"recall_at_{k}": round(len(found) / n, 3),
        "recall_at_1": round(sum(1 for r in found if r == 1) / n, 3),
        "mrr": round(sum(1 / r for r in found) / n, 3),
        "citation_accuracy": round(cited_ok / n, 3),
        "hallucination_rate": (round(1 - grounded / judged, 3) if judged else None),
        "judged": judged,
        "latency_ms": {
            "measured_on": len(latencies),
            "excluded_rate_limited": rate_limited,
            "p50": round(st.median(latencies)),
            "p95": round(sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)]),
            "mean": round(st.mean(latencies)),
            "max": round(max(latencies)),
        },
        "config": {
            "model": settings.gemini_model,
            "embed_model": settings.embed_model,
            "top_k_ann": settings.top_k_ann,
            "top_k_final": settings.top_k_final,
            "rerank_enabled": settings.rerank_enabled,
        },
    }

    out = ROOT / "data" / "eval" / "results.json"
    out.write_text(json.dumps(report, indent=2))
    print("\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
