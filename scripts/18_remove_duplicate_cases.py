"""
Step 18: remove cases that were added to the index twice.

When I scaled up, the tracker links for the first 150 cases looked different (court document link vs tracker page
link), so the scraper added them again as 'new' cases. A case is a duplicate when an earlier index row has the same
case name and date. The earlier row is kept, the later one is removed from the analysis.

What it does (only with --apply; without it, it just prints counts):
  * writes data/index/duplicate_cases.csv (row number, duplicate of, case name, date)
  * moves the duplicate documents from data/raw_docs/ to data/duplicate_docs/
  * removes the duplicates' rows from the result files (citation results and summary, not-found context and flags,
    name check, new extraction file). Backups go to data/before_dedup_backup/.
The case index itself is not changed, so every case keeps its number.

Usage (from scripts/):  python3 18_remove_duplicate_cases.py            (dry run)
                        python3 18_remove_duplicate_cases.py --apply
"""
import argparse, csv, re, shutil
from pathlib import Path

D = Path("data")
RESULT_FILES = ["citations/citation_results.csv", "citations/citation_summary.csv", "citations/not_found_context.csv",
                "citations/not_found_flagged.csv", "citations/name_check.csv", "extracted/extracted_fields_v3_new_llama3.2.csv"]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def find_duplicates():
    idx = list(csv.DictReader(open(D / "index/case_index.csv", encoding="utf-8-sig")))
    first, dups = {}, []
    for i, r in enumerate(idx):
        key = (norm(r["case_name"]), norm(r["date"]))
        if key in first:
            dups.append((i, first[key], r["case_name"], r["date"]))
        else:
            first[key] = i
    return idx, dups


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true"); a = ap.parse_args()
    idx, dups = find_duplicates()
    drop = {d[0] for d in dups}
    print(f"{len(idx)} index rows, {len(drop)} duplicates, {len(idx) - len(drop)} distinct cases")
    print("duplicates of a case among the first 150:", sum(1 for d in dups if d[1] < 150))
    docs = [p for p in (D / "raw_docs").glob("*") if int(p.name.split("_")[0]) in drop]
    print("duplicate documents in raw_docs:", len(docs))
    for f in RESULT_FILES:
        p = D / f
        if p.exists():
            rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
            n = sum(int(r["source_file"].split("_")[0]) in drop for r in rows)
            print(f"  {f}: {len(rows)} rows, {n} belong to duplicates")
    if not a.apply:
        print("\nDry run only. Run with --apply to make the changes."); return
    bk = D / "before_dedup_backup"; bk.mkdir(exist_ok=True)
    with open(D / "index/duplicate_cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["row", "duplicate_of", "case_name", "date"]); w.writerows(dups)
    (D / "duplicate_docs").mkdir(exist_ok=True)
    for p in docs:
        shutil.move(str(p), str(D / "duplicate_docs" / p.name))
    for f in RESULT_FILES:
        p = D / f
        if not p.exists():
            continue
        shutil.copy(p, bk / p.name)
        enc = "utf-8-sig" if open(p, "rb").read(3) == b"\xef\xbb\xbf" else "utf-8"   # keep each file's own encoding
        with open(p, encoding="utf-8-sig", newline="") as fh:
            r = csv.DictReader(fh); cols = r.fieldnames; rows = list(r)
        keep = [x for x in rows if int(x["source_file"].split("_")[0]) not in drop]
        with open(p, "w", newline="", encoding=enc) as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(keep)
        print(f"  {f}: {len(rows)} -> {len(keep)} rows")
    print("Done. Backups in", bk)


if __name__ == "__main__":
    main()
