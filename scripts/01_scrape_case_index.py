"""
Step 1: Scrape the case index from the AI Hallucination Cases tracker.

This scrapes the paginated HTML table directly (not the pre-made CSV),
so we get the actual per-case document link, which is what we need for
the next step (downloading real source documents ourselves).

Output: data/index/case_index.csv
Columns: case_name, doc_url, court, date, party_using_ai, ai_tool,
         nature, outcome, monetary_penalty

NOTE: By default 3 pages (50 cases per page) are scraped. Use --pages N to go deeper and --max-new K to stop after K new cases.
Cases already in case_index.csv are kept in the same order and are never changed. New cases are added at the end,
so the case number (row position) of every existing case stays the same.
"""
import argparse
import csv
import re
import sys
from pathlib import Path
import time

from bs4 import BeautifulSoup
from tqdm import tqdm

sys.path.insert(0, ".")
from utils import safe_get

BASE_URL = "https://www.damiencharlotin.com/hallucinations/"

# The tracker has thousands of cases and keeps growing. This project used the first 3 pages (150 cases).
MAX_PAGES = 3  # default; override with --pages
DELAY_BETWEEN_PAGES = 2.0  # seconds, be polite


def clean_ws(s: str) -> str:
    """Collapse internal whitespace/newlines (the site's table cells have
    some stray formatting whitespace baked into the text nodes)."""
    return re.sub(r"\s+", " ", s).strip()


def parse_page(html: str, page_num: int) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    rows_out = []

    table = soup.find("table")
    if table is None:
        print(f"  [page {page_num}] no <table> found on this page -- site structure may differ from expected")
        return rows_out

    trs = table.find_all("tr")
    print(f"  [page {page_num}] found {len(trs)} <tr> rows in table")

    for tr in trs:
        tds = tr.find_all("td")
        # Skip header rows / description rows that don't look like a case row.
        # A real case row should have several populated cells and a link in the first one.
        if len(tds) < 5:
            continue

        first_link = tds[0].find("a")
        if first_link is None:
            continue

        case_name = clean_ws(first_link.get_text(strip=True))
        doc_url = first_link.get("href", "")
        if doc_url.startswith("/"):
            doc_url = "https://www.damiencharlotin.com" + doc_url

        # Take the other cells by position. If the site changes its column order,
        # check data/index/case_index.csv for scrambled columns.
        cell_texts = [clean_ws(td.get_text(" ", strip=True)) for td in tds]

        row = {
            "case_name": case_name,
            "doc_url": doc_url,
            "court": cell_texts[1] if len(cell_texts) > 1 else "",
            "date": cell_texts[2] if len(cell_texts) > 2 else "",
            "party_using_ai": cell_texts[3] if len(cell_texts) > 3 else "",
            "ai_tool": cell_texts[4] if len(cell_texts) > 4 else "",
            "nature": cell_texts[5] if len(cell_texts) > 5 else "",
            "outcome": cell_texts[6] if len(cell_texts) > 6 else "",
            "monetary_penalty": cell_texts[7] if len(cell_texts) > 7 else "",
        }
        rows_out.append(row)

    return rows_out


def load_existing(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=MAX_PAGES, help="how many pages of the tracker table to read")
    ap.add_argument("--max-new", type=int, default=None, help="stop after this many NEW cases were added")
    args = ap.parse_args()

    out_path = "data/index/case_index.csv"
    existing = load_existing(out_path)
    known = {r["doc_url"] for r in existing if r.get("doc_url")}
    # the same case can appear with a different link (court document vs tracker page), so also compare name and date
    norm = lambda t: "".join(ch for ch in (t or "").lower() if ch.isalnum())
    known_cases = {(norm(r["case_name"]), norm(r["date"])) for r in existing}
    print(f"{len(existing)} cases already in {out_path}")

    new_rows = []
    page = 1
    done = False
    while not done:
        if args.pages is not None and page > args.pages:
            print(f"Reached --pages {args.pages}, stopping.")
            break

        url = BASE_URL if page == 1 else f"{BASE_URL}?page={page}"
        print(f"Fetching page {page}: {url}")
        resp = safe_get(url)
        if resp is None:
            print(f"  Failed to fetch page {page} after retries, stopping.")
            break

        page_rows = parse_page(resp.text, page)
        if not page_rows:
            print(f"  No case rows parsed on page {page}. Stopping (might be the last page, or parsing needs a fix).")
            break

        added = 0
        for r in page_rows:
            case_key = (norm(r["case_name"]), norm(r["date"]))
            if r["doc_url"] in known or case_key in known_cases:
                continue
            known.add(r["doc_url"])
            known_cases.add(case_key)
            new_rows.append(r)
            added += 1
            if args.max_new is not None and len(new_rows) >= args.max_new:
                print(f"Reached --max-new {args.max_new}, stopping.")
                done = True
                break
        print(f"  page {page}: {len(page_rows)} rows, {added} new")

        if done:
            break
        if "Next" not in resp.text and "next" not in resp.text.lower():
            print("  No 'Next' link detected, assuming this is the last page.")
            break

        page += 1
        time.sleep(DELAY_BETWEEN_PAGES)

    print(f"\nNew cases: {len(new_rows)}. Total after adding: {len(existing) + len(new_rows)}")
    all_rows = existing + new_rows
    if not all_rows:
        print("Nothing scraped.")
        return

    # keep the same columns as before; existing rows are written back unchanged
    fields = ["case_name", "doc_url", "court", "date", "party_using_ai", "ai_tool", "nature", "outcome", "monetary_penalty"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
