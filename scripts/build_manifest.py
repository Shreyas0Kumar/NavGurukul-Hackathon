"""Rebuild data/corpus_manifest.json from whatever is actually in data/pdfs.

    uv run python scripts/build_manifest.py
"""

import json
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdfs"
MIN_PAGES = 200

SOURCES = {
    "biology_2e.pdf": "https://archive.org/download/Biology2e/Biology2e-OP.pdf",
    "college_physics.pdf": "https://archive.org/download/CollegePhysics_201811/CollegePhysics-OP_uZAa6O0.pdf",
    "us_history.pdf": "https://archive.org/download/USHistory_201905/USHistory-OP_tkj0lZo.pdf",
    "university_physics_vol2.pdf": "https://archive.org/download/UniversityPhysicsVolume2/UniversityPhysicsVolume2-OP.pdf",
    "financial_accounting.pdf": "https://archive.org/download/FinancialAccounting_201906/FinancialAccounting-OP_VzAhRvu.pdf",
    "precalculus.pdf": "https://archive.org/download/Precalculus/Precalculus-OP_88kwxYo.pdf",
    "principles_of_management.pdf": "https://archive.org/download/PrinciplesofManagement/PrinciplesofManagement-OP_ulIS5L6.pdf",
    "business_ethics.pdf": "https://archive.org/download/BusinessEthics/BusinessEthics-OP_r0iTgqn.pdf",
    "sociology_2e.pdf": "https://archive.org/download/IntroductionToSociology2e/IntroductionToSociology2e-OP_oAii5Yb.pdf",
    "nist_sp_800_53.pdf": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf",
    "fed_annual_report_2023.pdf": "https://www.federalreserve.gov/publications/files/2023-annual-report.pdf",
    "scanned_origin_of_species.pdf": "https://archive.org/download/onoriginofspecie00darw/onoriginofspecie00darw.pdf (text layer stripped by scripts/make_scanned.py)",
}


def main() -> None:
    rows = []
    for p in sorted(PDF_DIR.glob("*.pdf")):
        doc = fitz.open(p)
        pages = len(doc)
        sample = min(15, pages)
        chars = sum(len(doc[i].get_text().strip()) for i in range(sample))
        doc.close()
        rows.append({
            "filename": p.name,
            "url": SOURCES.get(p.name, "unknown"),
            "pages": pages,
            "has_text_layer": chars > 100,
            "needs_ocr": chars <= 100,
            "size_mb": round(p.stat().st_size / 1e6, 1),
            "meets_min_pages": pages >= MIN_PAGES,
        })

    out = ROOT / "data" / "corpus_manifest.json"
    out.write_text(json.dumps(rows, indent=2))

    print(f"{'filename':34s} {'pages':>6} {'MB':>7}  text_layer")
    for r in rows:
        print(f"{r['filename']:34s} {r['pages']:6d} {r['size_mb']:7.1f}  {r['has_text_layer']}")

    ok = [r for r in rows if r["meets_min_pages"]]
    print(f"\n{len(rows)} PDFs, {len(ok)} with >={MIN_PAGES} pages, "
          f"{sum(r['pages'] for r in rows)} pages total, "
          f"{sum(1 for r in rows if r['needs_ocr'])} needing OCR")
    print(f"wrote {out}")

    if len(ok) < 10:
        sys.exit(f"FAILED: only {len(ok)} PDFs meet the >={MIN_PAGES} page requirement")


if __name__ == "__main__":
    main()
