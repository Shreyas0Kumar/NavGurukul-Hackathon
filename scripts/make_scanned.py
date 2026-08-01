"""Build the image-only PDF that exercises the OCR path.

Source is a real archive.org scan of Darwin's On the Origin of Species (1859).
archive.org adds an invisible OCR text layer to everything it scans, so PyMuPDF
would read that instead of ever calling our OCR. This strips the text layer and
keeps the original page photographs, giving a genuinely image-only PDF.

Labelled honestly in the manifest as text-layer-stripped, not a found artifact.

    uv run python scripts/make_scanned.py
"""

import sys
import urllib.request
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "_darwin_source.pdf"
SRC_URL = "https://archive.org/download/onoriginofspecie00darw/onoriginofspecie00darw.pdf"
DEST = ROOT / "data" / "pdfs" / "scanned_origin_of_species.pdf"

SKIP_FRONT = 20  # covers, blanks and library plates
PAGES = 220
DPI = 150  # verified to keep OCR accuracy while holding file size down


def main() -> None:
    if not SRC.exists():
        print(f"downloading source scan -> {SRC.name}", flush=True)
        SRC.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SRC_URL, SRC)

    src = fitz.open(SRC)
    out = fitz.open()

    end = min(SKIP_FRONT + PAGES, len(src))
    for i in range(SKIP_FRONT, end):
        page = src[i]
        pix = page.get_pixmap(dpi=DPI)  # rasterizing drops the invisible text layer
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, pixmap=pix)
        if (i - SKIP_FRONT + 1) % 25 == 0:
            print(f"  {i - SKIP_FRONT + 1}/{end - SKIP_FRONT}", flush=True)

    out.save(DEST, deflate=True)
    out.close()
    src.close()

    # confirm it really has no text layer
    check = fitz.open(DEST)
    chars = sum(len(check[i].get_text().strip()) for i in range(min(20, len(check))))
    pages = len(check)
    check.close()

    print(f"\n{DEST.name}: {pages} pages, {DEST.stat().st_size / 1e6:.1f} MB, "
          f"{chars} chars of native text")
    if chars > 100:
        sys.exit("FAILED: still has a text layer")
    print("OK — image-only, OCR will be required")


if __name__ == "__main__":
    main()
