"""
Step 3: Use a local LLM (Ollama) to read each downloaded document and
extract structured fields -- this is your own extraction, independent
of the tracker's own manual labels (which we only use later, in step 4,
to check how well this pipeline agrees with a human expert's reading).

Reads: data/raw_docs/*.pdf and *.html
Saves: data/extracted/extracted_fields_v2.csv

Requires Ollama running locally with llama3.2 pulled:
    ollama pull llama3.2

v2 changes (prompted by the step-4 error analysis):
  * hallucination_type had 26/150 'Unknown/Other/error' answers and scored
    BELOW the 'always say Fabricated' baseline. The prompt now forces a choice
    among the three tracker categories, and the answer is normalized after.
  * sanction used a made-up label list ('Brief Struck' was over-used while
    the tracker barely uses it). It now uses a fixed list built from the
    tracker's own outcome wording (see utils.SANCTION_LABELS).
  * monetary_penalty sometimes grabbed unrelated dollar figures (e.g. the size
    of the lawsuit). The prompt now asks only for the amount ORDERED against
    the party, as a plain number, 0 if none.
  * the raw model answers are kept in *_raw columns so every fix is auditable.

Keeping the old results: copy data/extracted/extracted_fields_v2.csv to
extracted_fields_v1.csv BEFORE re-running (already done for you).
"""
import csv
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader
from tqdm import tqdm

sys.path.insert(0, ".")
from utils import (call_ollama, HALLUCINATION_TYPES, SANCTION_LABELS,
                   hallucination_type_categories, parse_money, sanction_categories)

RAW_DOCS_DIR = Path("data/raw_docs")
OUT_PATH = Path("data/extracted/extracted_fields_v2.csv")

# Keyword-anchored excerpting: find the passages that mention AI tools,
# hallucinations, sanctions, or money, and send those (plus the opening of
# the document for case context) instead of guessing a fixed slice.
KEYWORDS = [
    "chatgpt", "gpt-4", "gpt-3", "openai", "generative ai", "generative artificial",
    "artificial intelligence", "claude", "gemini", "copilot", "casetext",
    "cocounsel", "co-counsel", "lexis", "clearbrief", "spellbook", "harvey",
    "fabricat", "hallucinat", "sanction", "fictitious case", "non-existent case",
    "nonexistent case", "fake citation", "bogus citation",
    "show cause", "admonish", "reprimand", "monetary", "attorney's fees",
    "attorneys' fees", "costs", "dismiss", "struck", "stricken", "referral",
    "pay the sum", "$",
]
KEYWORD_WINDOW = 1000   # chars before/after each keyword hit
LEAD_CHARS = 1500       # always include the start, for case caption/context
EXCERPT_BUDGET = 16000  # total chars sent to the model
HEAD_CHARS = 5000       # fallback only
TAIL_CHARS = 5000       # fallback only


def _merge_spans(spans):
    spans = sorted(spans)
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


PROMPT_TEMPLATE = """You are reading a legal document from a case where a party submitted AI-generated content (fake case citations, false quotes, or similar) to a court.

Based ONLY on the text below, answer these four items. Use EXACTLY the allowed answers where a list is given.

1. ai_tool: the AI tool that was used (e.g. ChatGPT, Claude, Gemini, CoCounsel, Westlaw AI). If no tool is named, answer "Unidentified".

2. hallucination_type: the MAIN problem with the AI-generated material. You MUST choose exactly one of:
   - Fabricated Case Law (cases that do not exist)
   - False Quotes (real cases, but the quoted words are not in them)
   - Misrepresented Case Law (real cases, but they do not say what the filing claims)
   Never answer "Unknown" or "Other". If unsure, choose the closest one. If cases are described as nonexistent, fictitious, or fake, choose Fabricated Case Law.

3. sanction: what the court did to the party in THIS document. You MUST choose exactly one of:
{sanction_options}
   Choose "No Sanction" only if the court clearly imposed nothing. Use "Warning or Admonishment" for warnings, admonishments, or reprimands. If several things were imposed, choose the most serious.

4. monetary_penalty: the dollar amount the court ORDERED the party or lawyer to pay (sanction, fine, attorney's fees, or costs), as a plain number like 5000. Ignore amounts that are only the value of the lawsuit, damages claimed, or amounts in other cases. If no payment was ordered, answer 0.

Respond ONLY with valid JSON in this exact format, nothing else:
{{"ai_tool": "...", "hallucination_type": "...", "sanction": "...", "monetary_penalty": "..."}}

DOCUMENT TEXT:
{text}
"""

SANCTION_OPTIONS = "\n".join(f"   - {x}" for x in SANCTION_LABELS)


def extract_text(path: Path) -> str:
    if path.suffix == ".pdf":
        try:
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            print(f"  [warn] failed to read PDF {path.name}: {e}")
            return ""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return re.sub(r"<[^>]+>", " ", raw)


def build_excerpt(text: str) -> str:
    if len(text) <= EXCERPT_BUDGET:
        return text
    lower = text.lower()
    hit_spans = []
    for kw in KEYWORDS:
        start = 0
        while True:
            idx = lower.find(kw, start)
            if idx == -1:
                break
            hit_spans.append((max(0, idx - KEYWORD_WINDOW), min(len(text), idx + len(kw) + KEYWORD_WINDOW)))
            start = idx + len(kw)
    if not hit_spans:
        return f"{text[:HEAD_CHARS]}\n\n...[middle omitted]...\n\n{text[-TAIL_CHARS:]}"
    spans = _merge_spans(hit_spans + [(0, min(LEAD_CHARS, len(text)))])
    parts, total = [], 0
    for s, e in spans:
        if total >= EXCERPT_BUDGET:
            break
        e = min(e, s + (EXCERPT_BUDGET - total))
        if e > s:
            parts.append(text[s:e])
            total += e - s
    return "\n\n...\n\n".join(parts)


def parse_model_json(raw_response: str) -> dict:
    match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    bad = {"ai_tool": "PARSE_ERROR", "hallucination_type": "PARSE_ERROR",
           "sanction": "PARSE_ERROR", "monetary_penalty": "PARSE_ERROR"}
    if not match:
        return bad
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return bad


def clean_type(raw: str) -> str:
    """Map the model's answer onto one of the three allowed types."""
    cats = hallucination_type_categories(raw)
    if "quote" in cats and "fabricated" not in cats:
        return "False Quotes"
    if "misrep" in cats and "fabricated" not in cats:
        return "Misrepresented Case Law"
    if cats:
        return "Fabricated Case Law"
    # model ignored the list -- fall back to the most common category
    return "Fabricated Case Law"


_CATEGORY_TO_LABEL = {
    "NO_SANCTION": "No Sanction",
    "BAR_REFERRAL": "Bar Referral or Suspension",
    "MONETARY": "Monetary Sanction or Costs",
    "STRUCK_DISMISSED": "Brief Struck or Case Dismissed",
    "SHOW_CAUSE": "Order to Show Cause",
    "TRAINING": "Training or CLE Required",
    "WARNING": "Warning or Admonishment",
}
# if the model names several, keep the most serious (first in this list)
_SEVERITY = ["BAR_REFERRAL", "MONETARY", "STRUCK_DISMISSED", "TRAINING",
             "SHOW_CAUSE", "WARNING", "NO_SANCTION"]


def clean_sanction(raw: str) -> str:
    """Exact label if the model followed the list; otherwise map its wording."""
    low = (raw or "").strip().lower()
    for label in SANCTION_LABELS:
        if label.lower() == low:
            return label
    if low in ("none", "n/a", "no"):
        return "No Sanction"
    cats = sanction_categories(low)
    for c in _SEVERITY:
        if c in cats:
            return _CATEGORY_TO_LABEL[c]
    return "Other"


def clean_money(raw) -> str:
    v = parse_money(str(raw))
    return str(int(v)) if v and float(v).is_integer() else (str(v) if v else "0")


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW_DOCS_DIR.glob("*"))
    print(f"Found {len(files)} downloaded documents.")

    results = []
    for path in tqdm(files, desc="Extracting"):
        text = extract_text(path)
        if not text.strip():
            continue
        prompt = PROMPT_TEMPLATE.format(sanction_options=SANCTION_OPTIONS, text=build_excerpt(text))
        try:
            response = call_ollama(prompt)
        except Exception as e:
            print(f"  [warn] Ollama call failed for {path.name}: {e}")
            continue

        raw = parse_model_json(response)
        failed = raw.get("hallucination_type") == "PARSE_ERROR"
        results.append({
            "ai_tool": raw.get("ai_tool", ""),
            "hallucination_type": "PARSE_ERROR" if failed else clean_type(str(raw.get("hallucination_type", ""))),
            "sanction": "PARSE_ERROR" if failed else clean_sanction(str(raw.get("sanction", ""))),
            "monetary_penalty": "PARSE_ERROR" if failed else clean_money(raw.get("monetary_penalty", "0")),
            "hallucination_type_raw": raw.get("hallucination_type", ""),
            "sanction_raw": raw.get("sanction", ""),
            "monetary_penalty_raw": raw.get("monetary_penalty", ""),
            "source_file": path.name,
        })

    if not results:
        print("No results extracted. Check that Ollama is running (`ollama serve`) and llama3.2 is pulled.")
        return

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved {len(results)} extracted rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
