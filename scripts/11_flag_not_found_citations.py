"""
Step 5d: run the fake-citation flagger (Llama 3.2 YES/NO + 150-character rule) over every
'not found' citation (1,346 rows). Resumable: rows already written are skipped, and the file
is saved after every row, so you can stop with Ctrl+C and run it again later.

Output: data/citations/not_found_flagged.csv
  flag_llama = 1 if the model says the court calls THIS citation fake
  flag_rule  = 1 if a fakeness phrase appears within 150 characters after the citation
  flag_both  = 1 if both agree (higher precision, lower recall)

Usage:  python3 11_flag_not_found_citations.py [--model llama3.2]
"""
import argparse, csv, importlib.util, os
from tqdm import tqdm

D = "data/citations/"
OUT = D + "not_found_flagged.csv"
FIELDS = ["source_file", "citation", "is_wl_lexis", "flag_llama", "flag_rule", "flag_both"]

spec = importlib.util.spec_from_file_location("labeler", "09_fake_citation_labeler.py")
lab = importlib.util.module_from_spec(spec); spec.loader.exec_module(lab)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="llama3.2"); a = ap.parse_args()
    rows = list(csv.DictReader(open(D + "not_found_context.csv", encoding="utf-8-sig")))
    done = set()
    if os.path.exists(OUT):
        done = {(r["source_file"], r["citation"], ) for r in csv.DictReader(open(OUT, encoding="utf-8-sig"))}
    todo = [r for r in rows if (r["source_file"], r["citation"]) not in done]
    print(f"{len(rows)} not-found citations, {len(done)} already done, {len(todo)} to do ({a.model})")
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        for r in tqdm(todo, desc="Flagging"):
            ll = int(lab.llama_label(r["context"], r["citation"], a.model) == "FAKE")
            ru = int(lab.rule_label(r["context"], r["citation"]) == "FAKE")
            wl = int(any(k in r["citation"] for k in ("WL", "LEXIS", "Lexis")))
            w.writerow({"source_file": r["source_file"], "citation": r["citation"], "is_wl_lexis": wl,
                        "flag_llama": ll, "flag_rule": ru, "flag_both": int(ll and ru)})
            f.flush()
    out = list(csv.DictReader(open(OUT, encoding="utf-8-sig")))
    n = len(out)
    print(f"\n{n} citations flagged-or-not. Llama flags {sum(int(r['flag_llama']) for r in out)}, "
          f"rule flags {sum(int(r['flag_rule']) for r in out)}, both {sum(int(r['flag_both']) for r in out)}.")
    print("Saved", OUT)


if __name__ == "__main__":
    main()
