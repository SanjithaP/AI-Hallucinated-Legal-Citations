"""
Step 5e: for citations CourtListener FOUND, compare the case name written in the document with the case
name CourtListener returned for that citation. A real citation attached to the wrong case name is a classic AI error
that an 'exists / does not exist' check cannot see.

Output: data/citations/name_check.csv  (one row per found citation with a name we could read from the text)
Usage:  python3 15_case_name_mismatch_check.py
"""
import csv, re, difflib
from pathlib import Path
from pypdf import PdfReader

D = "data/citations/"
RAW = Path("data/raw_docs")


def text_of(path):
    if path.suffix == ".pdf":
        try:
            return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        except Exception:
            return ""
    return re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8", errors="ignore"))


NAME_RE = re.compile(r"([A-Z][\w.'’&\-]*(?:\s+[\w.'’&\-]+){0,6}?\s+v\.?\s+[A-Z][\w.'’&\-]*(?:\s+[\w.'’&\-,]+){0,8}?)[,\s]*$")
STOP = {"inc", "llc", "co", "corp", "et", "al", "the", "of", "v", "vs", "ltd", "company", "n.a", "na", "usa", "united", "states", "state", "city"}


def tokens(name):
    return {w for w in re.findall(r"[a-z]+", name.lower()) if w not in STOP and len(w) > 2}


def name_before(text, citation):
    t = re.sub(r"\s+", " ", text)
    m = re.search(r"\s*".join(re.escape(p) for p in citation.split()) + r"(?!\d)", t)
    if not m: return None
    left = t[max(0, m.start() - 140): m.start()].rstrip(" ,(")
    # use the last 'X v. Y' that ends right before the citation
    cands = list(NAME_RE.finditer(left))
    if not cands: return None
    nm = cands[-1].group(1).strip()
    nm = re.split(r"(?:[;:]\s+|\b(?:See|Citing|Citation to|cited to|quotes|clarified in|pursuant to|Cf\.|e\.g\.,)\s+)", nm)[-1].strip()
    if re.match(r"(?:Inc|LLC|Co|Corp|Ltd)\b\.?\s+v", nm): return None   # cut-off name
    if not re.search(r"\sv\.?\s", nm) or len(nm) < 8: return None
    return nm


def similarity(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb: return None
    overlap = len(ta & tb) / min(len(ta), len(tb))
    ratio = difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()
    return max(overlap, ratio)


def main():
    rows = [r for r in csv.DictReader(open(D + "citation_results.csv", encoding="utf-8-sig")) if r["status"] == "200" and r["case_name"] and not re.search(r"\bat\s+\d", r["citation"])]
    cache, out = {}, []
    for r in rows:
        f = r["source_file"]
        if f not in cache:
            p = RAW / f
            cache[f] = text_of(p) if p.exists() else ""
        nm = name_before(cache[f], r["citation"])
        if not nm: continue
        sim = similarity(nm, r["case_name"])
        if sim is None: continue
        out.append({"source_file": f, "citation": r["citation"], "name_in_document": nm, "name_courtlistener": r["case_name"], "similarity": round(sim, 3)})
    with open(D + "name_check.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    low = [o for o in out if o["similarity"] < 0.5]
    print(f"{len(rows)} found citations; {len(out)} with a readable case name; {len(low)} below 0.5 similarity")
    print("Saved", D + "name_check.csv")


if __name__ == "__main__":
    main()
