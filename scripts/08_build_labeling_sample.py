"""
Step 5a: build a targeted sample for the fake-citation labeler.

A random sample of 'not found' citations is almost all harmless (WL/Lexis, real cases),
so it has too few fakes to score anything. Here we take only citations whose
surrounding text contains words like 'fictitious' or 'does not exist', cap
how many come from one document, skip the 40 rows already labeled, and
write a blind file (no hint column) for labeling.
"""
import csv, random
from collections import defaultdict

random.seed(595)
OUT = "data/citations/"
rows = list(csv.DictReader(open(OUT + "not_found_context.csv", encoding="utf-8-sig")))
done = {(r["source_file"], r["citation"]) for r in csv.DictReader(open(OUT + "hand_label_annotated.csv", encoding="utf-8-sig"))}

by_doc = defaultdict(list)
for r in rows:
    if r["hint_words"].strip() and (r["source_file"], r["citation"]) not in done:
        by_doc[r["source_file"]].append(r)

pool = []
for f, rs in by_doc.items():
    random.shuffle(rs)
    pool.extend(rs[:2])          # at most 2 per document
random.shuffle(pool)
sample = pool[:60]

with open(OUT + "targeted_sample.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["row", "source_file", "citation", "context", "label"])
    w.writeheader()
    for i, r in enumerate(sample, 1):
        w.writerow({"row": i, "source_file": r["source_file"], "citation": r["citation"], "context": r["context"], "label": ""})
print(f"{len(by_doc)} documents had hinted rows; pool {len(pool)}; wrote {len(sample)} rows to {OUT}targeted_sample.csv")
