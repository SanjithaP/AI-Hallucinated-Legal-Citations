"""
Step 3 (v3): extract structured fields from each opinion.

Hallucination type and sanction come from keyword rules (utils.py), which beat the LLM on the dev half.
Two small Llama calls, each with its own keyword excerpt, find the AI tool and the money amount.

Usage:
    python3 03_extract_fields.py                          # llama3.2, all cases
    python3 03_extract_fields.py --split dev              # only the dev half (even case numbers)
    python3 03_extract_fields.py --split test             # only the test half (odd case numbers)
    python3 03_extract_fields.py --min-case 150           # only cases added after the first 150 (new test set), resumable

Output: data/extracted/extracted_fields_v3_<model>.csv
        (with --min-case: data/extracted/extracted_fields_v3_new_<model>.csv, appended to if it already exists)

dev/test split: even case number = dev, odd = test. Tune on dev, report on test.
Cases numbered 150 and above were added later and were never used for tuning.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader
from tqdm import tqdm

sys.path.insert(0, ".")
from utils import (call_ollama, SANCTION_LABELS, sanction_categories, parse_money, rule_hallucination_types, rule_sanction)

RAW_DOCS_DIR = Path("data/raw_docs")

AI_KEYWORDS = [
    "chatgpt", "gpt-4", "gpt-3", "openai", "generative ai", "generative artificial",
    "artificial intelligence", "claude", "gemini", "copilot", "casetext",
    "cocounsel", "co-counsel", "lexis", "clearbrief", "spellbook", "harvey",
    "westlaw", "bard", "perplexity", "ai tool", "ai-generated",
]
MONEY_KEYWORDS = ["$", "attorney's fees", "attorneys' fees", "pay the sum", "sanction", "costs", "fine "]
TYPE_KEYWORDS = [
    "fabricat", "hallucinat", "fictitious", "non-existent", "nonexistent", "does not exist",
    "do not exist", "fake", "bogus", "misquot", "misrepresent", "false quot", "not found in",
    "does not stand for", "does not support", "could not locate", "unable to locate",
    "generative ai", "artificial intelligence", "chatgpt",
]
SANCTION_KEYWORDS = [
    "sanction", "show cause", "admonish", "reprimand", "warn", "monetary", "fine ",
    "attorney's fees", "attorneys' fees", "costs", "dismiss", "struck", "stricken",
    "referral", "bar ", "suspend", "continuing legal education", " cle ", "ordered",
    "it is so ordered", "accordingly", "we conclude", "conclusion",
]


def extract_text(path: Path) -> str:
    if path.suffix == ".pdf":
        try:
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            print(f"  [warn] failed to read PDF {path.name}: {e}")
            return ""
    return re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8", errors="ignore"))


def _merge(spans):
    spans = sorted(spans)
    out = []
    for s, e in spans:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _subtract(span, blocked):
    """Pieces of `span` not covered by any (start, end) in `blocked`."""
    pieces = [span]
    for bs, be in blocked:
        nxt = []
        for s0, e0 in pieces:
            if be <= s0 or bs >= e0:
                nxt.append((s0, e0))
            else:
                if s0 < bs:
                    nxt.append((s0, bs))
                if be < e0:
                    nxt.append((be, e0))
        pieces = nxt
    return pieces


def excerpt(text, keywords, budget, window=800, lead=1200, tail=0):
    """Reserve the opening (lead) and the ending (tail) first -- they are never
    cut -- then spend the rest of the budget on windows around keyword hits,
    preferring hits nearest the END of the document (where rulings live)."""
    if len(text) <= budget:
        return text
    low = text.lower()
    must = []
    if lead:
        must.append((0, min(lead, len(text))))
    if tail:
        must.append((max(0, len(text) - tail), len(text)))
    must = _merge(must)
    total = sum(e - s for s, e in must)

    hits = []
    for kw in keywords:
        i = 0
        while True:
            i = low.find(kw, i)
            if i == -1:
                break
            hits.append((max(0, i - window), min(len(text), i + len(kw) + window)))
            i += len(kw)
    extra = []
    for sp in _merge(hits):
        extra.extend(_subtract(sp, must))
    chosen = list(must)
    for s0, e0 in sorted(extra, key=lambda x: -x[0]):
        room = budget - total
        if room <= 0:
            break
        e0 = min(e0, s0 + room)
        if e0 > s0:
            chosen.append((s0, e0)); total += e0 - s0
    return "\n\n...\n\n".join(text[s0:e0] for s0, e0 in sorted(chosen))


PROMPT_TOOL = """You are reading a legal document from a case where a party submitted AI-generated content (such as fake case citations) to a court.
Based ONLY on the text below: what AI tool was used (e.g. ChatGPT, Claude, Gemini, CoCounsel, Westlaw AI)? If no specific tool is named, answer "Unidentified".
Respond ONLY with JSON: {{"ai_tool": "..."}}

DOCUMENT TEXT:
{text}
"""

PROMPT_MONEY = """You are reading a court document from a case where a party submitted AI-generated content (such as fake case citations) to a court.
Based ONLY on the text below: what dollar amount did the court ORDER the party or lawyer to pay (sanction, fine, attorney's fees or costs), as a plain number like 5000? Ignore the value of the lawsuit, damages claimed, and amounts in other cases. If no payment was ordered, answer 0.
Respond ONLY with JSON: {{"monetary_penalty": "..."}}

DOCUMENT TEXT:
{text}
"""

_CAT_TO_LABEL = {
    "NO_SANCTION": "No Sanction", "BAR_REFERRAL": "Bar Referral or Suspension",
    "MONETARY": "Monetary Sanction or Costs", "STRUCK_DISMISSED": "Brief Struck or Case Dismissed",
    "SHOW_CAUSE": "Order to Show Cause", "TRAINING": "Training or CLE Required",
    "WARNING": "Warning or Admonishment",
}
_SEVERITY = ["BAR_REFERRAL", "MONETARY", "STRUCK_DISMISSED", "TRAINING", "SHOW_CAUSE", "WARNING", "NO_SANCTION"]


def first_json(raw):
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def truthy(v):
    return v is True or str(v).strip().lower() in ("true", "yes", "1")


def clean_sanction(raw):
    low = (raw or "").strip().lower()
    for label in SANCTION_LABELS:
        if label.lower() == low:
            return label
    if low in ("none", "n/a", "no"):
        return "No Sanction"
    cats = sanction_categories(low)
    for c in _SEVERITY:
        if c in cats:
            return _CAT_TO_LABEL[c]
    return "Other"


def clean_money(raw):
    v = parse_money(str(raw))
    return str(int(v)) if v and float(v).is_integer() else (str(v) if v else "0")


def ask(prompt, model):
    try:
        return call_ollama(prompt, model=model, timeout=300)
    except Exception as e:
        print(f"  [warn] Ollama call failed: {e}")
        return ""


def in_split(i, split):
    return split == "all" or (split == "dev" and i % 2 == 0) or (split == "test" and i % 2 == 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all")
    ap.add_argument("--min-case", type=int, default=0, help="only cases with a number >= this (new cases); resumable")
    ap.add_argument("--out", default=None, help="output file (default depends on the options)")
    args = ap.parse_args()

    tag = "v3_new" if args.min_case else "v3"
    default_out = f"data/extracted/extracted_fields_{tag}_{args.model.replace(':', '-')}.csv"
    out_path = Path(args.out or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(RAW_DOCS_DIR.glob("*"))
             if in_split(int(p.name.split("_")[0]), args.split) and int(p.name.split("_")[0]) >= args.min_case]
    rows = []
    if args.min_case and out_path.exists():
        # resume: keep rows already done and skip those documents
        with open(out_path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        done = {r["source_file"] for r in rows}
        files = [p for p in files if p.name not in done]
        print(f"Resuming: {len(done)} documents already in {out_path}")
    print(f"Model {args.model}: {len(files)} documents to do ({args.split}, case number >= {args.min_case}) -> {out_path}")

    for path in tqdm(files, desc="Extracting"):
        text = extract_text(path)
        if not text.strip():
            continue
        t1 = first_json(ask(PROMPT_TOOL.format(text=excerpt(text, AI_KEYWORDS, 12000, window=1000, lead=1500)), args.model)) or {}
        t2 = first_json(ask(PROMPT_MONEY.format(text=excerpt(text, MONEY_KEYWORDS, 9000, window=600, lead=800, tail=3000)), args.model)) or {}
        a = {**t1, **t2} if (t1 and t2) else {}
        b = {"rules": True}  # type comes from keyword rules, not from the model
        c = {}               # sanction comes from keyword rules, not from the model

        types = rule_hallucination_types(text)
        parse_fail = not a
        rows.append({
            "ai_tool": a.get("ai_tool", "PARSE_ERROR"),
            "monetary_penalty": clean_money(a.get("monetary_penalty", "0")) if a else "PARSE_ERROR",
            "hallucination_types": ";".join(types) if b else "PARSE_ERROR",
            "sanction": rule_sanction(text),
            "sanction_raw": c.get("sanction", ""),
            "types_raw": json.dumps(b) if b else "",
            "any_parse_failure": parse_fail,
            "source_file": path.name,
        })
        # save as we go so a stopped run keeps its progress
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {out_path}")
    print(f"Score it:  python3 04_validate_extraction.py {out_path}")


if __name__ == "__main__":
    main()
