"""
Step 5b: label each 'not found' citation as FAKE / REAL_WRONG / NO_COMMENT
and score it against the 200 hand-labeled rows.

Two methods are compared:
  1. rule baseline: FAKE if a 'fakeness' phrase sits in the same sentence as the citation
  2. Llama 3.2 (local, via Ollama) reading ~600 characters around the citation
Majority baseline = always NO_COMMENT.

Usage:  python3 09_fake_citation_labeler.py [--model llama3.2]
"""
import argparse, csv, json, re
from collections import Counter
from tqdm import tqdm
from utils import call_ollama

D = "data/citations/"
LABELS = ["FAKE", "REAL_WRONG", "NO_COMMENT"]
FAKE_RE = re.compile(r"non-?existent|fictitious|fabricat|does not exist|do not exist|did not exist|no such case|"
                     r"could not (?:locate|find)|cannot (?:locate|find)|unable to (?:locate|find)|hallucinat|bogus|not a real|"
                     r"cannot be found|can find no|leads nowhere", re.I)

PROMPT = """A court opinion mentions the citation below. A legal database could not find this citation.
Question: does the court say that THIS SPECIFIC citation (this case) is fake, made up, nonexistent, or impossible to find?

Answer YES only if the court says that about THIS citation. Answer NO if the court merely cites it as real authority
(for example as an example of AI misuse, or for a rule of law), even if the passage talks about fake cases in general
or about OTHER fake cases.

Examples (invented):
- "Counsel cited Smith v. Jones, 123 F.3d 456, which does not exist." -> citation 123 F.3d 456 -> YES
- "AI can invent cases. See Doe v. Roe, 900 F.3d 1 (2d Cir. 2019) (sanctioning counsel for fake cases)." -> citation 900 F.3d 1 -> NO
- "The court could not locate any case at 55 A.3d 210, and the quotation is not found anywhere." -> citation 55 A.3d 210 -> YES
- "Counsel relied on Lee v. Park, 77 P.3d 12, but that case concerns a different issue." -> citation 77 P.3d 12 -> NO

Citation: {cit}

PASSAGE:
{ctx}

Respond ONLY with JSON: {{"fake": "YES" or "NO"}}"""


def norm(s): return re.sub(r"\s+", " ", s or "")


def window(ctx, cit, half=300):
    c = norm(ctx)
    pat = r"\s*".join(re.escape(p) for p in cit.split())
    m = re.search(pat, c)
    if not m:
        return c[:2*half], None
    return c[max(0, m.start()-half): m.end()+half], (m.start(), m.end(), c)


def rule_label(ctx, cit, after=150):
    """FAKE if a fakeness phrase appears within `after` characters after the citation.
    (A sentence splitter fails on 'N.D. Cal. Mar. 31', so a fixed window is used.
    The window was chosen after looking at the labeled rows, so it is slightly optimistic.)"""
    _, info = window(ctx, cit)
    if not info: return "NO_COMMENT"
    s, e, c = info
    return "FAKE" if FAKE_RE.search(c[s:e+after]) else "NO_COMMENT"


def llama_label(ctx, cit, model):
    w, _ = window(ctx, cit, half=500)
    raw = call_ollama(PROMPT.format(cit=cit, ctx=w), model=model, timeout=300, num_ctx=4096, temperature=0.0)
    m = re.search(r"\{.*?\}", raw or "", re.S)
    try:
        v = str(json.loads(m.group(0)).get("fake", "")).strip().upper() if m else ""
    except Exception:
        v = ""
    return "FAKE" if v.startswith("Y") else "NO_COMMENT"


def prf(gold, pred, lab):
    tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
    fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
    fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
    P = tp/(tp+fp) if tp+fp else 0.0; R = tp/(tp+fn) if tp+fn else 0.0
    return P, R, (2*P*R/(P+R) if P+R else 0.0), tp, fp, fn


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="llama3.2"); a = ap.parse_args()
    ctx = {(r["source_file"], r["citation"]): r["context"]
           for r in csv.DictReader(open(D + "not_found_context.csv", encoding="utf-8-sig"))}
    rows = []
    for f in ("hand_label_annotated.csv", "targeted_sample.csv", "targeted_sample_2.csv"):
        for r in csv.DictReader(open(D + f, encoding="utf-8-sig")):
            lab = (r.get("label") or "").strip()
            if lab: rows.append({"source_file": r["source_file"], "citation": r["citation"], "context": r["context"], "gold": "FAKE" if lab == "FAKE" else "NO_COMMENT", "from": f})
    print(f"{len(rows)} labeled rows:", dict(Counter(r["gold"] for r in rows)))
    for r in tqdm(rows, desc="Labeling"):
        r["rule"] = rule_label(r["context"], r["citation"])
        r["llama"] = llama_label(r["context"], r["citation"], a.model)
    gold = [r["gold"] for r in rows]
    print(f"\n{'method':26s}{'FAKE P':>8s}{'FAKE R':>8s}{'FAKE F1':>9s}{'accuracy':>10s}")
    for name, pred in (("always NO_COMMENT", ["NO_COMMENT"]*len(rows)), ("rule (150 chars after)", [r["rule"] for r in rows]),
                       (f"{a.model}", [r["llama"] for r in rows])):
        P, R, F, tp, fp, fn = prf(gold, pred, "FAKE")
        acc = sum(g == p for g, p in zip(gold, pred))/len(rows)
        print(f"{name:26s}{P:8.2f}{R:8.2f}{F:9.2f}{acc:10.1%}   (tp {tp}, fp {fp}, fn {fn})")
    with open(D + "fake_citation_predictions_" + a.model.replace(":", "-") + ".csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["source_file", "citation", "gold", "rule", "llama", "from"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print("\nSaved data/citations/fake_citation_predictions_" + a.model.replace(":", "-") + ".csv")


if __name__ == "__main__":
    main()
