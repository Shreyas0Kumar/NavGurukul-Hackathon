"""Ingestion CLI: PDFs -> pages -> clean -> chunks -> embeddings -> Qdrant.

    uv run python -m rag.ingest [--recreate] [--limit N]
"""

import argparse
import json
import time
from pathlib import Path

from tqdm import tqdm

from . import embed, store
from .chunk import chunk_document
from .clean import clean_pages
from .config import ROOT, settings
from .extract import doc_id_for, extract_pdf


def ingest_pdf(path: Path) -> dict:
    t0 = time.perf_counter()

    pages = list(tqdm(extract_pdf(path), desc=f"  extract {path.name}", unit="pg", leave=False))
    ocr_pages = sum(p.via_ocr for p in pages)
    pages = clean_pages(pages)
    chunks = chunk_document(pages)

    if not chunks:
        return {"filename": path.name, "pages": len(pages), "chunks": 0, "ocr_pages": ocr_pages,
                "seconds": round(time.perf_counter() - t0, 1)}

    # embed in slices so a 1000-page book does not sit in memory as one array
    for i in tqdm(range(0, len(chunks), 512), desc=f"  embed   {path.name}", unit="batch", leave=False):
        batch = chunks[i : i + 512]
        store.upsert(batch, embed.embed_passages([c.text for c in batch]))

    langs = {p.lang for p in pages if p.lang != "unknown"}
    return {
        "filename": path.name,
        "doc_id": doc_id_for(path),
        "pages": len(pages),
        "chunks": len(chunks),
        "ocr_pages": ocr_pages,
        "langs": sorted(langs),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true", help="wipe the collection first")
    ap.add_argument("--limit", type=int, help="only ingest the first N PDFs")
    args = ap.parse_args()

    pdfs = sorted(settings.pdf_path.glob("*.pdf"))[: args.limit]
    if not pdfs:
        raise SystemExit(f"no PDFs in {settings.pdf_path} — run scripts/fetch_corpus.py first")

    store.ensure_collection(embed.dim(), recreate=args.recreate)
    done = set() if args.recreate else store.ingested_doc_ids()

    stats, t0 = [], time.perf_counter()
    for pdf in pdfs:
        if doc_id_for(pdf) in done:
            print(f"skip  {pdf.name} (already ingested)")
            continue
        s = ingest_pdf(pdf)
        stats.append(s)
        print(f"done  {s['filename']}: {s['pages']}pp -> {s['chunks']} chunks, "
              f"{s['ocr_pages']} OCR'd, {s['seconds']}s")

    total = time.perf_counter() - t0
    report = {
        "docs": len(stats),
        "pages": sum(s["pages"] for s in stats),
        "chunks": sum(s["chunks"] for s in stats),
        "ocr_pages": sum(s["ocr_pages"] for s in stats),
        "vectors_in_db": store.count(),
        "seconds": round(total, 1),
        "per_doc": stats,
    }
    out = ROOT / "data" / "ingest_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"\n{report['docs']} docs | {report['pages']} pages | {report['chunks']} chunks "
          f"| {report['ocr_pages']} OCR pages | {report['vectors_in_db']} vectors | {total:.0f}s")


if __name__ == "__main__":
    main()
