"""One-off cleanup: undo the first attempt at the new cases (index rows 150 and up).

Those downloads were the tracker's own case pages, not the court documents, so everything
built from them is thrown away: the HTML pages are moved to data/case_pages_html/, the extraction
file is renamed, and rows for cases >= 150 are removed from the citation files.
Usage (from scripts/):  python3 archive/reset_new_batch.py [root]
"""
import csv
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
data = root / "data"
FIRST_NEW = 150

def num(name):
    return int(Path(name).name.split("_")[0])

moved = 0
(data / "case_pages_html").mkdir(exist_ok=True)
for p in sorted((data / "raw_docs").glob("*.html")):
    if num(p.name) >= FIRST_NEW:
        shutil.move(str(p), str(data / "case_pages_html" / p.name)); moved += 1
print("moved html pages:", moved)

bad = data / "extracted" / "extracted_fields_v3_new_llama3.2.csv"
if bad.exists():
    bad.rename(bad.with_name("INVALID_tracker_pages_extraction.csv")); print("renamed extraction file")

for name in ["citation_summary.csv", "citation_results.csv"]:
    f = data / "citations" / name
    if not f.exists():
        continue
    with open(f, encoding="utf-8", newline="") as fh:
        r = csv.DictReader(fh); cols = r.fieldnames; rows = list(r)
    keep = [x for x in rows if num(x["source_file"]) < FIRST_NEW]
    with open(f, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(keep)
    print(f"{name}: {len(rows)} -> {len(keep)} rows")
