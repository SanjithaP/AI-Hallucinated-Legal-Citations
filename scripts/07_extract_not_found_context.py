"""
Step 7: For every citation CourtListener could NOT find, pull out the text
around it in the original opinion, so we can tell which ones the court
itself calls fake vs. which are probably just gaps in the database.

Reads:  data/citations/citation_results.csv, data/raw_docs/*
Saves:  data/citations/not_found_context.csv   (all not-found citations)
        data/citations/hand_label_sample.csv   (40 random ones to label by hand)

No network needed. Run from inside scripts/.
"""
import csv
import random
import re
import sys
from pathlib import Path

from pypdf import PdfReader

RESULTS_PATH = Path("data/citations/citation_results.csv")
RAW_DOCS_DIR = Path("data/raw_docs")
OUT_PATH = Path("data/citations/not_found_context.csv")
SAMPLE_PATH = Path("data/citations/hand_label_sample.csv")

MAX_TEXT_CHARS = 64000   # same slice step 6 sent to CourtListener
CONTEXT_CHARS = 500      # characters kept before and after the citation
HINT_CHARS = 600         # window searched for "this case is fake" wording
SAMPLE_SIZE = 40
SEED = 595

HINT_WORDS = [
    "fictitious", "fabricat", "non-existent", "nonexistent", "does not exist",
    "do not exist", "doesn't exist", "hallucinat", "could not locate",
    "unable to locate", "cannot find", "could not find", "unable to find",
    "bogus", "fake", "made up", "made-up", "no such case", "misquot",
    "does not stand for", "does not say", "not contained",
]


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(str(path))
            raw = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            return ""
    else:
        raw = re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8", errors="ignore"))
    raw = raw.strip()[:MAX_TEXT_CHARS]
    return re.sub(r"\s+", " ", raw)


def citation_regex(citation: str) -> re.Pattern:
    parts = [re.escape(p) for p in citation.split()]
    return re.compile(r"\s*".join(parts))


def main():
    rows = [r for r in csv.DictReader(open(RESULTS_PATH, encoding="utf-8"))
            if r["status"] == "404"]
    print(f"{len(rows)} not-found citations to look up.")

    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["source_file"], []).append(r)

    out = []
    for i, (fname, items) in enumerate(sorted(by_doc.items()), 1):
        text = extract_text(RAW_DOCS_DIR / fname)
        lower_text = text.lower()
        for r in items:
            cit = r["citation"]
            matches = list(citation_regex(cit).finditer(text))
            if matches:
                m = matches[0]
                s, e = max(0, m.start() - CONTEXT_CHARS), min(len(text), m.end() + CONTEXT_CHARS)
                context = text[s:e]
                hs, he = max(0, m.start() - HINT_CHARS), min(len(text), m.end() + HINT_CHARS)
                window = lower_text[hs:he]
                hints = sorted({w for w in HINT_WORDS if w in window})
            else:
                context, hints = "", []
            out.append({
                "source_file": fname,
                "citation": cit,
                "mentions": len(matches),
                "hint_words": "; ".join(hints),
                "context": context,
                "my_label": "",
            })
        if i % 20 == 0:
            print(f"  processed {i}/{len(by_doc)} documents")

    fields = ["source_file", "citation", "mentions", "hint_words", "context", "my_label"]
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)

    with_ctx = [r for r in out if r["context"]]
    with_hint = [r for r in with_ctx if r["hint_words"]]
    print(f"\nSaved {len(out)} rows to {OUT_PATH}")
    print(f"  context found for {len(with_ctx)} ({len(with_ctx)/len(out):.0%})")
    print(f"  of those, {len(with_hint)} ({len(with_hint)/max(1,len(with_ctx)):.0%}) have 'fake/non-existent'-type wording nearby")

    if SAMPLE_PATH.exists():
        print(f"{SAMPLE_PATH} already exists, left unchanged (it was used for hand labeling).")
        return
    random.seed(SEED)
    sample = random.sample(with_ctx, min(SAMPLE_SIZE, len(with_ctx)))
    with open(SAMPLE_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sample)
    print(f"Saved {len(sample)} random rows to {SAMPLE_PATH} for hand-labeling")


if __name__ == "__main__":
    main()
