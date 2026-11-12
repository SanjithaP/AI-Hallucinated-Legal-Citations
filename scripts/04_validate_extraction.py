"""
Step 4 (v3): score step-3 extraction against the tracker's hand labels.

Usage:  python3 04_validate_extraction.py [extracted_csv]

Works on every version of the extraction file (v1/v2 single 'hallucination_type'
column, or v3 'hallucination_types' multi-label column).

Reports three slices: DEV (even case numbers, used while tuning), TEST (odd case
numbers, never looked at while tuning -- this is the headline number) and ALL.

Hallucination type is MULTI-LABEL in the tracker (a case can have fabricated cases
AND false quotes), so it is scored with precision / recall / F1 and compared to
the dumbest baseline (always predict "fabricated").
"""
import csv
import re
import sys
from collections import Counter

sys.path.insert(0, ".")
from utils import hallucination_type_categories, sanction_categories, parse_money

NOT_A_TOOL_NAME = {"implied", "unidentified", "unknown", "-", "—", ""}


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm(s):
    return (s or "").strip().lower()


def split_tools(s):
    return [p.strip() for p in re.split(r",| and ", norm(s)) if p.strip()]


def pred_types(r):
    if "hallucination_types" in r:
        v = r["hallucination_types"]
        return set() if v in ("", "PARSE_ERROR") else {x for x in v.split(";") if x}
    return hallucination_type_categories(r.get("hallucination_type"))


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score(pairs):
    """pairs: list of (tracker_row, extracted_row)."""
    out = {"n": len(pairs)}
    # AI tool
    elig = ok = 0
    for g, r in pairs:
        if norm(g["ai_tool"]) not in NOT_A_TOOL_NAME:
            elig += 1
            p = norm(r.get("ai_tool"))
            if p and any(p in t or t in p for t in split_tools(g["ai_tool"])):
                ok += 1
    out["tool"] = (ok, elig)
    # types, multi-label
    tp = fp = fn = btp = bfp = bfn = exact = anyo = n = 0
    per = {k: [0, 0, 0] for k in ("fabricated", "quote", "misrep")}
    for g, r in pairs:
        T = hallucination_type_categories(g["nature"])
        if not T:
            continue
        P = pred_types(r)
        n += 1
        tp += len(P & T); fp += len(P - T); fn += len(T - P)
        B = {"fabricated"}
        btp += len(B & T); bfp += len(B - T); bfn += len(T - B)
        exact += P == T
        anyo += bool(P & T)
        for k in per:
            per[k][0] += (k in P and k in T); per[k][1] += (k in P and k not in T); per[k][2] += (k not in P and k in T)
    out["type_n"] = n
    out["type_f1"] = f1(tp, fp, fn)
    out["type_base_f1"] = f1(btp, bfp, bfn)
    out["type_exact"] = exact
    out["type_any"] = anyo
    out["type_per"] = {k: f1(*v) for k, v in per.items()}
    # sanction
    sn = sok = 0
    cats = Counter()
    for g, r in pairs:
        G = sanction_categories(g["outcome"])
        if G:
            sn += 1
            cats.update(G)
            sok += bool(sanction_categories(r.get("sanction")) & G)
    out["san"] = (sok, sn)
    out["san_base"] = (cats.most_common(1)[0][1], sn) if cats else (0, 0)
    out["san_base_name"] = cats.most_common(1)[0][0] if cats else ""
    # money
    has = both = same = 0
    for g, r in pairs:
        gm, pm = parse_money(g["monetary_penalty"]), parse_money(r.get("monetary_penalty"))
        has += (gm is not None) == (pm is not None)
        if gm is not None and pm is not None:
            both += 1; same += abs(gm - pm) < 1
    out["has"] = (has, len(pairs))
    out["same"] = (same, both)
    out["parse_err"] = sum(1 for g, r in pairs if "PARSE_ERROR" in " ".join(str(v) for v in r.values()))
    return out


def pct(t):
    a, b = t
    return f"{100*a/b:5.1f}% ({a}/{b})" if b else "   n/a"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/extracted/extracted_fields_v2.csv"
    idx = load_csv("data/index/case_index.csv")
    ex = load_csv(path)
    pairs = []
    for r in ex:
        try:
            i = int(r["source_file"].split("_")[0])
        except (ValueError, IndexError):
            continue
        if i < len(idx):
            pairs.append((i, idx[i], r))
    splits = {
        "DEV (even)": [(g, r) for i, g, r in pairs if i % 2 == 0],
        "TEST (odd)": [(g, r) for i, g, r in pairs if i % 2 == 1],
        "ALL": [(g, r) for i, g, r in pairs],
    }
    res = {k: score(v) for k, v in splits.items() if v}
    print(f"File: {path}\n")
    hdr = f"{'':34s}" + "".join(f"{k:>22s}" for k in res)
    print(hdr)
    def line(label, fn):
        print(f"{label:34s}" + "".join(f"{fn(r):>22s}" for r in res.values()))
    line("cases scored", lambda r: str(r["n"]))
    line("parse errors", lambda r: str(r["parse_err"]))
    print("-- hallucination type (multi-label F1) --")
    line("model F1", lambda r: f"{r['type_f1'][2]:.3f}")
    line("baseline F1 (always fabricated)", lambda r: f"{r['type_base_f1'][2]:.3f}")
    line("model precision / recall", lambda r: f"{r['type_f1'][0]:.2f} / {r['type_f1'][1]:.2f}")
    line("exact-set match", lambda r: pct((r["type_exact"], r["type_n"])).strip())
    for k, name in (("fabricated", "recall: fabricated"), ("quote", "recall: false quotes"), ("misrep", "recall: misrepresented")):
        line(name, lambda r, k=k: f"{r['type_per'][k][1]:.2f}")
    print("-- sanction --")
    line("model", lambda r: pct(r["san"]).strip())
    line("baseline (majority category)", lambda r: pct(r["san_base"]).strip())
    print("-- other fields --")
    line("AI tool (named-tool rows only)", lambda r: pct(r["tool"]).strip())
    line("agree amount exists", lambda r: pct(r["has"]).strip())
    line("same amount (both have one)", lambda r: pct(r["same"]).strip())
    if "TEST (odd)" in res:
        print("\nHeadline numbers = the TEST column. Tune only by looking at DEV errors.")


if __name__ == "__main__":
    main()
