"""Fetch corpus PDFs for RAG chatbot benchmarking."""

import json
import os
import sys
from pathlib import Path
import fitz  # PyMuPDF
import requests

DATA_DIR = Path("data/pdfs")
MANIFEST_PATH = Path("data/corpus_manifest.json")
MIN_PAGES = 200

TARGETS = [
    {
        "filename": "biology_2e.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/Biology2e/Biology2e-OP.pdf",
        ],
    },
    {
        "filename": "college_physics.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/CollegePhysics_201811/CollegePhysics-OP_uZAa6O0.pdf",
        ],
    },
    {
        "filename": "us_history.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/USHistory_201905/USHistory-OP_tkj0lZo.pdf",
        ],
    },
    {
        "filename": "university_physics_vol2.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/UniversityPhysicsVolume2/UniversityPhysicsVolume2-OP.pdf",
        ],
    },
    {
        "filename": "financial_accounting.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/FinancialAccounting_201906/FinancialAccounting-OP_VzAhRvu.pdf",
        ],
    },
    {
        "filename": "precalculus.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/Precalculus/Precalculus-OP_88kwxYo.pdf",
        ],
    },
    {
        "filename": "principles_of_management.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/PrinciplesofManagement/PrinciplesofManagement-OP_ulIS5L6.pdf",
        ],
    },
    {
        "filename": "business_ethics.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/BusinessEthics/BusinessEthics-OP_r0iTgqn.pdf",
        ],
    },
    {
        "filename": "sociology_2e.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://archive.org/download/IntroductionToSociology2e/IntroductionToSociology2e-OP_oAii5Yb.pdf",
        ],
    },
    {
        "filename": "fed_annual_report_2023.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://www.federalreserve.gov/publications/files/2023-annual-report.pdf",
            "https://www.federalreserve.gov/publications/files/2022-annual-report.pdf",
        ],
    },
    {
        "filename": "nist_sp_800_53.pdf",
        "expect_text_layer": True,
        "urls": [
            "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf",
        ],
    },
    {
        "filename": "scanned_image_only_book.pdf",
        "expect_text_layer": False,
        "urls": [
            "https://archive.org/download/gulliverstravels00swif_0/gulliverstravels00swif_0.pdf",
        ],
    },
]


def log(msg: str):
    """Print message with immediate stdout flush."""
    print(msg, flush=True)


def check_text_layer(doc, sample_pages=15) -> bool:
    """Check if PDF contains text layer across sample pages."""
    n = min(len(doc), sample_pages)
    total_chars = sum(len(doc[i].get_text().strip()) for i in range(n))
    return total_chars > 100


def rasterize_pdf_to_scanned(src_path: Path, dest_path: Path, max_pages=220):
    """Rasterize pages of src_path into a text-less image-only PDF."""
    log(f"[SCANNED-GEN] Generating image-only PDF from {src_path.name}...")
    src_doc = fitz.open(src_path)
    new_doc = fitz.open()

    n = min(len(src_doc), max_pages)
    for i in range(n):
        page = src_doc[i]
        # 150dpi: low enough to keep the file small, high enough that OCR stays accurate
        pix = page.get_pixmap(dpi=150)
        new_page = new_doc.new_page(width=page.rect.width, height=page.rect.height)
        new_page.insert_image(new_page.rect, pixmap=pix)

    src_doc.close()
    new_doc.save(dest_path)
    new_doc.close()
    log(f"[SCANNED-GEN] Created image-only PDF at {dest_path.name} ({n} pages).")


def download_file(url: str, dest_path: Path) -> bool:
    """Download file using streaming GET with desktop User-Agent."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    try:
        response = requests.get(url, stream=True, timeout=180, headers=headers)
        if response.status_code != 200:
            log(f"  [HTTP {response.status_code}] Failed for {url}")
            return False

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=2 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
        return True
    except Exception as e:
        log(f"  [ERROR] Downloading {url}: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def process_target(target: dict, text_pdf_sample: Path | None) -> tuple[dict | None, Path | None]:
    filename = target["filename"]
    dest_path = DATA_DIR / filename
    expect_text_layer = target["expect_text_layer"]

    # Check existing file
    if dest_path.exists():
        try:
            doc = fitz.open(dest_path)
            pages = len(doc)
            has_text = check_text_layer(doc)
            doc.close()

            if pages >= MIN_PAGES and has_text == expect_text_layer:
                size_mb = round(dest_path.stat().st_size / (1024 * 1024), 2)
                log(f"[EXISTS] {filename}: {pages} pages, text_layer={has_text}, {size_mb} MB")
                return {
                    "filename": filename,
                    "url": target["urls"][0],
                    "pages": pages,
                    "has_text_layer": has_text,
                    "size_mb": size_mb,
                }, dest_path if has_text else text_pdf_sample
            else:
                log(f"[REJECT] Existing {filename} invalid (pages={pages}, has_text={has_text}). Deleting...")
                dest_path.unlink()
        except Exception as e:
            log(f"[WARN] Parsing existing {filename}: {e}. Deleting...")
            if dest_path.exists():
                dest_path.unlink()

    # Try downloading candidate URLs
    for url in target["urls"]:
        log(f"[DOWNLOADING] {filename} from {url}...")
        if download_file(url, dest_path):
            try:
                doc = fitz.open(dest_path)
                pages = len(doc)
                has_text = check_text_layer(doc)
                doc.close()

                if pages < MIN_PAGES:
                    log(f"  [REJECT] {filename} has {pages} pages (< {MIN_PAGES}). Deleting.")
                    dest_path.unlink()
                    continue

                if has_text != expect_text_layer:
                    log(f"  [REJECT] {filename} text_layer={has_text} (expected {expect_text_layer}). Deleting.")
                    dest_path.unlink()
                    continue

                size_mb = round(dest_path.stat().st_size / (1024 * 1024), 2)
                log(f"[SUCCESS] {filename}: {pages} pages, text_layer={has_text}, {size_mb} MB")
                return {
                    "filename": filename,
                    "url": url,
                    "pages": pages,
                    "has_text_layer": has_text,
                    "size_mb": size_mb,
                }, dest_path if has_text else text_pdf_sample
            except Exception as e:
                log(f"  [REJECT] Corrupted PDF from {url}: {e}")
                if dest_path.exists():
                    dest_path.unlink()

    # If scanned PDF direct download failed, rasterize a text sample to create image-only PDF
    if not expect_text_layer and text_pdf_sample and text_pdf_sample.exists():
        rasterize_pdf_to_scanned(text_pdf_sample, dest_path, max_pages=220)
        try:
            doc = fitz.open(dest_path)
            pages = len(doc)
            has_text = check_text_layer(doc)
            doc.close()

            assert pages >= MIN_PAGES, f"Rasterized PDF page count {pages} < {MIN_PAGES}"
            assert not has_text, "Rasterized PDF still contains text layer"

            size_mb = round(dest_path.stat().st_size / (1024 * 1024), 2)
            log(f"[SUCCESS-SCANNED] {filename}: {pages} pages, text_layer={has_text}, {size_mb} MB")
            return {
                "filename": filename,
                "url": "local_rasterized_from_" + text_pdf_sample.name,
                "pages": pages,
                "has_text_layer": has_text,
                "size_mb": size_mb,
            }, text_pdf_sample
        except Exception as e:
            log(f"  [REJECT] Failed generating scanned PDF: {e}")
            if dest_path.exists():
                dest_path.unlink()

    log(f"[FAILURE] Could not obtain valid PDF for {filename}")
    return None, text_pdf_sample


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    text_sample_path = None

    log("=== Fetching Corpus PDFs ===")
    for target in TARGETS:
        res, sample_path = process_target(target, text_sample_path)
        if sample_path and sample_path.exists():
            text_sample_path = sample_path
        if res:
            manifest.append(res)

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log("\n=== Corpus Manifest Summary ===")
    log(f"{'Filename':<30} | {'Pages':<6} | {'Text Layer':<10} | {'Size (MB)':<10} | {'URL'}")
    log("-" * 90)
    total_pages = 0
    total_size = 0.0

    for item in manifest:
        log(f"{item['filename']:<30} | {item['pages']:<6} | {str(item['has_text_layer']):<10} | {item['size_mb']:<10} | {item['url']}")
        total_pages += item["pages"]
        total_size += item["size_mb"]

    log("-" * 90)
    log(f"Total PDFs: {len(manifest)} / {len(TARGETS)}")
    log(f"Total Pages: {total_pages}")
    log(f"Total Size: {round(total_size, 2)} MB")
    log(f"Manifest written to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
