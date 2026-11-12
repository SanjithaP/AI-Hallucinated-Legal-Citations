"""
Step 1: Scrape the case index from the AI Hallucination Cases tracker.

This scrapes the paginated HTML table directly (not the pre-made CSV),
so we get the actual per-case document link, which is what we need for
the next step (downloading real source documents ourselves).

Output: data/index/case_index.csv
Columns: case_name, doc_url, court, date, party_using_ai, ai_tool,
         nature, outcome, monetary_penalty

NOTE: This is a first-draft scraper. I have not been able to test it
against the live site (network restrictions on my end). Run it and if
it comes back with 0 cases found, or an error, paste the output back
and we'll fix the selectors together -- that's expected on a first pass
for a site I haven't seen the raw HTML of.
"""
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

# Start small for the prototype run. Once this works, bump this way up
# (or set to None) to pull the full set -- there were 2000+ cases as of
# when this was written, and that number keeps growing.
MAX_PAGES = 3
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

        # Grab the rest of the cell text, best-effort by position.
        # If the table's column order differs from what we expect, these
        # will still capture text, just possibly in the wrong field --
        # flag this to me if the CSV output looks scrambled and I'll adjust.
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


def main():
    all_rows = []
    page = 1

    while True:
        if MAX_PAGES is not None and page > MAX_PAGES:
            print(f"Reached MAX_PAGES={MAX_PAGES}, stopping (increase this constant to pull more).")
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

        all_rows.extend(page_rows)

        # Stop if there's no "Next" link (best-effort check)
        if "Next" not in resp.text and "next" not in resp.text.lower():
            print("  No 'Next' link detected, assuming this is the last page.")
            break

        page += 1
        time.sleep(DELAY_BETWEEN_PAGES)

    print(f"\nTotal cases scraped: {len(all_rows)}")

    if not all_rows:
        print("Nothing scraped -- do not proceed to step 2 yet. Send me the console output above.")
        return

    out_path = "data/index/case_index.csv"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
