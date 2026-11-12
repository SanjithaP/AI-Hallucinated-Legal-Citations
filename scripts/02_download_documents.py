"""
Step 2: Download the actual source documents (PDFs/pages) linked from
the case index we scraped in step 1.

Reads: data/index/case_index.csv
Saves: data/raw_docs/<row_number>.pdf  (or .html for non-PDF links)

Resumable: skips files that already exist, so you can re-run this if it
gets interrupted partway through.
"""
import csv
import re
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, ".")
from utils import safe_get

INDEX_PATH = "data/index/case_index.csv"
OUT_DIR = Path("data/raw_docs")
DELAY_BETWEEN_DOWNLOADS = 1.5  # seconds, be polite to the server


def safe_filename(s: str) -> str:
    return re.sub(r"[^\w\-]", "_", s)[:80]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(INDEX_PATH, encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    print(f"Loaded {len(reader)} cases from index.")

    downloaded, skipped, failed = 0, 0, 0

    for i, row in enumerate(tqdm(reader, desc="Downloading")):
        doc_url = row.get("doc_url", "").strip()
        if not doc_url or not doc_url.startswith("http"):
            skipped += 1
            continue

        case_name = row.get("case_name", f"case_{i}")
        ext = ".pdf" if doc_url.lower().endswith(".pdf") else ".html"
        out_path = OUT_DIR / f"{i:04d}_{safe_filename(case_name)}{ext}"

        if out_path.exists():
            skipped += 1
            continue

        resp = safe_get(doc_url)
        if resp is None:
            failed += 1
            continue

        out_path.write_bytes(resp.content)
        downloaded += 1
        time.sleep(DELAY_BETWEEN_DOWNLOADS)

    print(f"\nDone. Downloaded: {downloaded}, skipped (already had / no link): {skipped}, failed: {failed}")
    print(f"Files saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
