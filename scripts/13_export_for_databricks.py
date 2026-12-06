"""
Step 7a: build four clean CSV files for Databricks (one row per record, no line breaks inside fields,
a numeric case_id on every table so they can be joined).

Output folder: databricks_upload/   -> upload these 4 files to a Unity Catalog volume.
"""
import csv, os, re

OUT = "databricks_upload/"
os.makedirs(OUT, exist_ok=True)
clean = lambda s: re.sub(r"\s+", " ", s or "").strip()
cid = lambda f: int(f.split("_")[0])


def write(name, fields, rows):
    with open(OUT + name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


# cases: tracker index; case_id = row position, which is also the number in each document's file name
idx = list(csv.DictReader(open("data/index/case_index.csv", encoding="utf-8-sig")))
dup_rows = set()   # rows found to be duplicates by 18_remove_duplicate_cases.py are left out
if os.path.exists("data/index/duplicate_cases.csv"):
    dup_rows = {int(d["row"]) for d in csv.DictReader(open("data/index/duplicate_cases.csv", encoding="utf-8-sig"))}
cases = []
for i, r in enumerate(idx):
    if i in dup_rows:
        continue
    m = re.search(r"\((USA|[^)]+)\)\s*$", r["court"])
    cases.append({"case_id": i, "case_name": clean(r["case_name"]), "court": clean(r["court"]),
                  "country": m.group(1) if m else "", "date": clean(r["date"]),
                  "year": (re.search(r"\b(20\d\d)\b", r["date"]) or [None, ""])[1],
                  "party_using_ai": clean(r["party_using_ai"]), "ai_tool": clean(r["ai_tool"]),
                  "nature": clean(r["nature"]), "outcome": clean(r["outcome"]), "monetary_penalty": clean(r["monetary_penalty"])})
write("cases.csv", list(cases[0].keys()), cases)

# citations: CourtListener results
LABEL = {"200": "FOUND", "404": "NOT_FOUND", "300": "AMBIGUOUS"}
cits = []
for r in csv.DictReader(open("data/citations/citation_results.csv", encoding="utf-8-sig")):
    c = clean(r["citation"])
    cits.append({"case_id": cid(r["source_file"]), "source_file": r["source_file"], "citation": c,
                 "status_code": r["status"], "status_label": LABEL.get(r["status"], "OTHER"),
                 "citation_type": "WL_LEXIS" if re.search(r"\bWL\b|LEXIS|Lexis", c) else "REPORTER",
                 "matched_case_name": clean(r["case_name"])})
write("citations.csv", list(cits[0].keys()), cits)

# flags: output of the fake-citation flagger
# how many DIFFERENT cases cite the same citation string (a fabricated citation almost never appears in a second case)
import collections
_seen = collections.defaultdict(set)
for c in cits:
    _seen[c["citation"]].add(c["case_id"])
flags = []
for r in csv.DictReader(open("data/citations/not_found_flagged.csv", encoding="utf-8-sig")):
    n_cases = len(_seen.get(clean(r["citation"]), {0}))
    flags.append({"case_id": cid(r["source_file"]), "citation": clean(r["citation"]), "is_wl_lexis": r["is_wl_lexis"],
                  "flag_llama": r["flag_llama"], "flag_rule": r["flag_rule"], "flag_both": r["flag_both"],
                  "cases_citing": n_cases,
                  "flag_final": int(r["flag_llama"] == "1" and n_cases < 2)})   # Llama flag, unless cited in 2+ cases
write("flags.csv", list(flags[0].keys()), flags)

# extracted: pipeline output (the v3 file holds the held-out half; the v3_new file holds cases added later)
srcs = ["data/extracted/extracted_fields_v3_llama3.2.csv", "data/extracted/extracted_fields_v3_new_llama3.2.csv"]
ex = []
for src in srcs:
  if not os.path.exists(src):
    continue
  for r in csv.DictReader(open(src, encoding="utf-8-sig")):
    ex.append({"case_id": cid(r["source_file"]), "pred_ai_tool": clean(r["ai_tool"]), "pred_monetary_penalty": clean(r["monetary_penalty"]),
               "pred_types": r["hallucination_types"], "pred_sanction": r["sanction"]})
write("extracted.csv", list(ex[0].keys()), ex)
print("\nUpload the 4 files in", OUT, "to your Databricks volume.")
