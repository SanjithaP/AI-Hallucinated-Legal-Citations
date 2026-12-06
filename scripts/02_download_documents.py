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
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from tqdm import tqdm

sys.path.insert(0, ".")
from utils import safe_get

INDEX_PATH = "data/index/case_index.csv"
OUT_DIR = Path("data/raw_docs")
DELAY_BETWEEN_DOWNLOADS = 1.5  # seconds, be polite to the server


def safe_filename(s: str) -> str:
    return re.sub(r"[^\w\-]", "_", s)[:80]


def find_document_link(case_page_url: str):
    """Newer index rows link to the tracker's own case page, not the court document.
    The case page has an 'Open PDF' link to the real document, so open the page and return that link
    (None if the page has no document link)."""
    resp = safe_get(case_page_url)
    if resp is None:
        return None
    soup = BeautifulSoup(resp.text, "lxml")
    for a in soup.find_all("a", href=True):
        if "/documents/" in a["href"]:
            return urljoin(case_page_url, a["href"])
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(INDEX_PATH, encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    print(f"Loaded {len(reader)} cases from index.")

    downloaded, skipped, failed, no_doc = 0, 0, 0, 0
    dup_rows = set()   # cases listed twice in the index (see 18_remove_duplicate_cases.py) are not downloaded again
    if Path("data/index/duplicate_cases.csv").exists():
        dup_rows = {int(d["row"]) for d in csv.DictReader(open("data/index/duplicate_cases.csv", encoding="utf-8-sig"))}

    for i, row in enumerate(tqdm(reader, desc="Downloading")):
        doc_url = row.get("doc_url", "").strip()
        if not doc_url or not doc_url.startswith("http"):
            skipped += 1
            continue

        case_name = row.get("case_name", f"case_{i}")
        if i in dup_rows:
            skipped += 1
            continue

        stem = OUT_DIR / f"{i:04d}_{safe_filename(case_name)}"
        if stem.with_suffix(".pdf").exists() or stem.with_suffix(".html").exists():
            skipped += 1
            continue

        if "/hallucinations/" in doc_url:  # tracker case page -> find the real court document on it
            doc_url = find_document_link(doc_url)
            time.sleep(DELAY_BETWEEN_DOWNLOADS)
            if not doc_url:
                no_doc += 1
                continue

        ext = ".pdf" if doc_url.lower().endswith(".pdf") else ".html"
        out_path = stem.with_suffix(ext)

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

    print(f"\nDone. Downloaded: {downloaded}, skipped (already had / no link): {skipped}, failed: {failed}, case page had no document link: {no_doc}")
    print(f"Files saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
