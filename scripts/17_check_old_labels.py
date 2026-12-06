"""
Step 17: spot-check my old fake-citation labels by hand.

The 200 labels used for scoring were made with the help of an LLM and I had only reviewed 10 of them.
This script
  1. (no filled sheet yet)  picks 30 of the 200 (15 old FAKE labels and 15 others, shuffled), with the labels hidden, and writes
        data/citations/review_sheet_old_labels.csv   <- I fill in the last column
        data/citations/review_key_old_labels.csv     <- the old labels (do not look before filling)
  2. (sheet filled in)      compares my labels with the old ones and prints how often we agree.

In the last column write FAKE (the court says THIS citation does not exist / cannot be found),
REAL (the court says nothing like that), or UNSURE. UNSURE rows are left out of the count.

Usage (from scripts/):  python3 17_check_old_labels.py
"""
import csv, os, random

D = "data/citations/"
FILES = ["hand_label_annotated.csv", "targeted_sample.csv", "targeted_sample_2.csv"]
SHEET, KEY = D + "review_sheet_old_labels.csv", D + "review_key_old_labels.csv"
COL = "your_answer (FAKE / REAL / UNSURE)"


def old_rows():
    rows = []
    for f in FILES:
        for r in csv.DictReader(open(D + f, encoding="utf-8-sig")):
            rows.append({"origin": f, "row": r["row"], "source_file": r["source_file"], "citation": r["citation"],
                         "context": " ".join((r.get("context") or "").split()), "label": r["label"].strip()})
    return rows


def make_sheet():
    rows = old_rows()
    rnd = random.Random(595)
    fakes = [r for r in rows if r["label"] == "FAKE"]
    others = [r for r in rows if r["label"] != "FAKE"]
    rnd.shuffle(fakes); rnd.shuffle(others)
    pick = fakes[:15] + others[:15]      # half old-FAKE labels, half the rest, mixed together below
    rnd.shuffle(pick)
    with open(SHEET, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "source_file", "citation", "text_around_citation", COL])
        for i, r in enumerate(pick, 1):
            w.writerow([i, r["source_file"], r["citation"], r["context"], ""])
    with open(KEY, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "origin", "row", "old_label"])
        for i, r in enumerate(pick, 1):
            w.writerow([i, r["origin"], r["row"], r["label"]])
    print(f"Wrote {SHEET} (30 rows). Fill in the last column, then run this script again.")


def score():
    key = {r["id"]: r["old_label"] for r in csv.DictReader(open(KEY, encoding="utf-8-sig"))}
    agree = total = 0
    tp = fp = fn = 0
    for r in csv.DictReader(open(SHEET, encoding="utf-8-sig")):
        mine = r[COL].strip().upper()
        if mine not in ("FAKE", "REAL"):
            continue
        old = "FAKE" if key[r["id"]] == "FAKE" else "REAL"   # REAL_WRONG and NO_COMMENT both count as not fake
        total += 1; agree += mine == old
        tp += mine == "FAKE" and old == "FAKE"; fp += mine == "REAL" and old == "FAKE"; fn += mine == "FAKE" and old == "REAL"
    if not total:
        print("No answers filled in yet."); return
    print(f"Labeled by me: {total}. Agree with the old labels: {agree} ({agree/total:.0%}).")
    print(f"Old label FAKE but I say REAL: {fp}.  Old label not-fake but I say FAKE: {fn}.  Both say FAKE: {tp}.")


if __name__ == "__main__":
    filled = os.path.exists(SHEET) and any(r[COL].strip() for r in csv.DictReader(open(SHEET, encoding="utf-8-sig")))
    score() if filled else make_sheet()
