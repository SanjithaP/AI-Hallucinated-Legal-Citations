"""
Step 16: score my hand review.

Reads the two review sheets after I filled in the last column:
  data/citations/review_sheet_not_found.csv   (FAKE / REAL / UNSURE)  + review_key_not_found.csv (the flags)
  data/citations/review_sheet_name_check.csv  (WRONG / SAME / UNSURE)

Prints:
  - how well the not-found flags do on these new, unseen citations (precision, recall, F1)
  - precision of the wrong-name check on the extra rows, plus the earlier 12-row sample

Usage: python3 16_score_review_labels.py [sheet_dir]
"""
import csv, sys
D = (sys.argv[1] if len(sys.argv) > 1 else "data/citations").rstrip("/") + "/"

def rd(f): return list(csv.DictReader(open(D + f, encoding="utf-8-sig")))
def last(r): return (list(r.values())[-1] or "").strip().upper()

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

sheet, key = rd("review_sheet_not_found.csv"), {r["row"]: r for r in rd("review_key_not_found.csv")}
lab = [(r["row"], last(r)) for r in sheet if last(r) in ("FAKE", "REAL")]
print(f"Not-found sheet: {len(lab)} labeled (FAKE/REAL) of {len(sheet)}; unsure/blank: {len(sheet) - len(lab)}")
n_fake = sum(1 for _, l in lab if l == "FAKE")
print(f"  fakes found in this sample: {n_fake}")
for name in ("flag_llama", "flag_rule", "flag_both"):
    tp = sum(1 for i, l in lab if l == "FAKE" and key[i][name] == "1")
    fp = sum(1 for i, l in lab if l == "REAL" and key[i][name] == "1")
    fn = sum(1 for i, l in lab if l == "FAKE" and key[i][name] != "1")
    p, r, f = prf(tp, fp, fn)
    print(f"  {name:11s} TP={tp} FP={fp} FN={fn}  precision={p:.2f} recall={r:.2f} F1={f:.2f}")
print("  (small sample: report the counts, not only the percentages)")

rows = rd("review_sheet_name_check.csv")
a = [last(r) for r in rows]
w, s, u = a.count("WRONG"), a.count("SAME"), len(a) - a.count("WRONG") - a.count("SAME")
print(f"\nName-check extra rows: WRONG={w} SAME={s} unsure/blank={u}")
if w + s:
    print(f"  precision on decided rows: {w}/{w + s} = {w / (w + s):.0%}")
print("  earlier 11 valid sample rows: 7 wrong, 2 same, 2 unsure (labels from the court text)")
tw, ts = w + 7, s + 2
print(f"  combined: {tw} wrong, {ts} same -> precision {tw}/{tw + ts} = {tw / (tw + ts):.0%} (lower bound; unsure rows left out)")
