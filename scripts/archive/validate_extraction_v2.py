"""
Step 4: Score the step-3 extraction against the tracker's hand labels.

Usage:  python3 04_validate_extraction.py [extracted_csv]
        (default: data/extracted/extracted_fields_v2.csv)

What changed from v1 (and why):
  * hallucination_type: the tracker's `nature` field lists SEVERAL types per
    case, so a prediction is correct if it is one of them. v1 compared only the
    first word. We also print the 'always say Fabricated' baseline, because a
    score only means something next to the dumbest possible guess.
  * sanction: now scored too, against the tracker's `outcome` field, after
    mapping both sides to the same coarse categories (see utils.py).
  * monetary_penalty: scored two ways -- did we agree on whether an amount
    exists, and for cases where both have one, is it the same number.
  * ai_tool: unchanged (only rows where the tracker names a real tool).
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


def pct(a, b):
    return f"{a}/{b} ({100*a/b:.1f}%)" if b else "n/a"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/extracted/extracted_fields_v2.csv"
    index_rows = load_csv("data/index/case_index.csv")
    ex_rows = load_csv(path)
    print(f"Scoring: {path}\n")

    tool_elig = tool_ok = 0
    type_n = type_ok = type_fab_baseline = 0
    san_n = san_ok = 0
    san_gt_cats = Counter()
    amt_n = amt_agree_has = both_have = both_same = 0
    parse_errors = 0

    for r in ex_rows:
        try:
            i = int(r["source_file"].split("_")[0])
        except (ValueError, IndexError):
            continue
        if i >= len(index_rows):
            continue
        g = index_rows[i]
        if "PARSE_ERROR" in (r.get("hallucination_type", "") + r.get("sanction", "")):
            parse_errors += 1

        # ai_tool
        if norm(g["ai_tool"]) not in NOT_A_TOOL_NAME:
            tool_elig += 1
            pred = norm(r.get("ai_tool"))
            if pred and any(pred in t or t in pred for t in split_tools(g["ai_tool"])):
                tool_ok += 1

        # hallucination type (multi-label ground truth)
        gt_types = hallucination_type_categories(g["nature"])
        if gt_types:
            type_n += 1
            if hallucination_type_categories(r.get("hallucination_type")) & gt_types:
                type_ok += 1
            if "fabricated" in gt_types:
                type_fab_baseline += 1

        # sanction (skip rows where the tracker's outcome is blank/unmappable)
        gt_san = sanction_categories(g["outcome"])
        if gt_san:
            san_n += 1
            for c in gt_san:
                san_gt_cats[c] += 1
            if sanction_categories(r.get("sanction")) & gt_san:
                san_ok += 1

        # money
        gm, pm = parse_money(g["monetary_penalty"]), parse_money(r.get("monetary_penalty"))
        amt_n += 1
        if (gm is not None) == (pm is not None):
            amt_agree_has += 1
        if gm is not None and pm is not None:
            both_have += 1
            if abs(gm - pm) < 1:
                both_same += 1

    total = len(ex_rows)
    print(f"Rows scored: {total}   (parse errors: {parse_errors})\n")
    print("AI tool (only rows where the tracker names a real tool)")
    print(f"  {pct(tool_ok, tool_elig)}\n")
    print("Hallucination type (correct if the prediction is one of the tracker's types)")
    print(f"  Model:                          {pct(type_ok, type_n)}")
    print(f"  Baseline (always 'Fabricated'): {pct(type_fab_baseline, type_n)}\n")
    if san_n:
        top = san_gt_cats.most_common(1)[0]
        print("Sanction (tracker outcome mapped to coarse categories; blank outcomes skipped)")
        print(f"  Model:                          {pct(san_ok, san_n)}")
        print(f"  Baseline (always '{top[0]}'):  {pct(top[1], san_n)}\n")
    print("Monetary penalty")
    print(f"  Agree on whether an amount exists: {pct(amt_agree_has, amt_n)}")
    print(f"  Same amount, when both have one:   {pct(both_same, both_have)}")


if __name__ == "__main__":
    main()
