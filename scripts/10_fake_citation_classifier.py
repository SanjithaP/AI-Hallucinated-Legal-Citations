"""
Step 5c: small supervised classifier for FAKE vs NOT-FAKE citations.

Features are simple facts about the words around the citation. A logistic regression is
scored with GROUPED cross-validation (all rows from one document stay in the same fold),
because rows from one document share wording and would otherwise leak between train and test.
Compared with: always NO_COMMENT, and the 150-character rule.

Usage:  python3 10_fake_citation_classifier.py
"""
import csv, re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

D = "data/citations/"
FILES = ["hand_label_annotated.csv", "targeted_sample.csv", "targeted_sample_2.csv"]

FAKE_RE = re.compile(r"non-?existent|fictitious|fabricat|does not exist|do not exist|did not exist|no such case|"
                     r"could not (?:locate|find|confirm)|cannot (?:locate|find)|unable to (?:locate|find|verify)|hallucinat|bogus|"
                     r"not a real|cannot be found|can find no|leads nowhere|do not appear to exist|does not appear to exist|"
                     r"not exist as cited|simply does not exist|purports to be", re.I)
EXIST_RE = re.compile(r"does not exist|do not exist|did not exist|non-?existent|no such case|not exist as cited|cannot be found|could not (?:locate|find|confirm)", re.I)
CITING_RE = re.compile(r"\b(?:see|see also|see e\.g\.|cf\.|c/f|citing|quoting|accord|aff.d|collecting|discussing)\b", re.I)
SANC_RE = re.compile(r"sanction|imposing|ordering|warning|admonish|striking|referring|awarding|fined|fee", re.I)
HEDGE_RE = re.compile(r"purport|apparent|supposed|alleged|attributed|misattribut", re.I)


def norm(s): return re.sub(r"\s+", " ", s or "")


def locate(ctx, cit):
    c = norm(ctx)
    m = re.search(r"\s*".join(re.escape(p) for p in cit.split()), c)
    return (c, m.start(), m.end()) if m else (c, len(c)//2, len(c)//2)


def feats(ctx, cit):
    c, s, e = locate(ctx, cit)
    b100, b250 = c[max(0, s-100):s], c[max(0, s-250):s]
    a60, a100, a150, a250 = c[e:e+60], c[e:e+100], c[e:e+150], c[e:e+250]
    f = [
        bool(FAKE_RE.search(a100)), bool(FAKE_RE.search(a150)), bool(FAKE_RE.search(a250)),
        bool(FAKE_RE.search(b100)), bool(FAKE_RE.search(b250)),
        bool(EXIST_RE.search(a100)), bool(EXIST_RE.search(a250)), bool(EXIST_RE.search(b250)),
        bool(CITING_RE.search(c[max(0, s-40):s])),                      # "See X", "(citing X"
        bool(re.search(r"\(\s*(?:[A-Z][\w.]*\s*){0,4}\d{4}\)", a60)),    # (court year) right after
        bool(SANC_RE.search(a150)),
        bool(re.match(r"\s*[,)]?\s*\(", a60)) and bool(SANC_RE.search(a150)),   # parenthetical describing a sanction
        bool(HEDGE_RE.search(c[max(0, s-200):e+200])),
        bool(re.search(r"\bat\b", cit)),                                  # short-form cite ("F.4th at 947")
        bool(re.search(r"\bWL\b|LEXIS", cit)),
        bool(re.search(r"\b202[56]\b", cit)),
        bool(re.search(r"\bwhich (?:do|does) exist|\bdo exist\b|\bdoes exist\b", c[max(0, s-100):e+150], re.I)),
        bool(re.search(r"\b(?:cites?|cited|relies|relied|citing)\b", b100, re.I)) and not bool(re.search(r"\(\s*citing", b100, re.I)),
        len(re.findall(FAKE_RE, c)) >= 3,                                 # passage is about fakes in general
    ]
    return [float(x) for x in f]


def cases_citing():
    """How many DIFFERENT cases cite this exact citation string (computed from all 3,587 extracted citations, no labels used).
    A fabricated citation almost never appears in a second, unrelated case; real authority that courts cite does."""
    import collections
    seen = collections.defaultdict(set)
    for r in csv.DictReader(open("databricks_upload/citations.csv", encoding="utf-8")):
        seen[re.sub(r"\s+", " ", r["citation"]).strip()].add(r["case_id"])
    return {k: len(v) for k, v in seen.items()}


def llama_preds():
    """Llama YES/NO answers saved by 09_fake_citation_labeler.py, one dict per model file (if present)."""
    out = {}
    for model in ("llama3.2", "llama3.1-8b"):
        try:
            out[model] = {(r["source_file"], r["citation"]): float(r["llama"] == "FAKE")
                          for r in csv.DictReader(open(D + f"fake_citation_predictions_{model}.csv", encoding="utf-8-sig"))}
        except FileNotFoundError:
            pass
    return out


def load():
    X, y, g, rule = [], [], [], []
    LP = llama_preds()
    CC = cases_citing()
    for fn in FILES:
        for r in csv.DictReader(open(D + fn, encoding="utf-8-sig")):
            lab = (r.get("label") or "").strip()
            if not lab: continue
            key = (r["source_file"], r["citation"])
            n_cases = CC.get(re.sub(r"\s+", " ", r["citation"]).strip(), 1)
            X.append(feats(r["context"], r["citation"]) + [LP[m].get(key, 0.0) for m in LP]
                     + [float(np.log1p(n_cases)), float(n_cases >= 2)])
            y.append(1 if lab == "FAKE" else 0)
            g.append(r["source_file"])
            c, s, e = locate(r["context"], r["citation"])
            rule.append(1 if FAKE_RE.search(c[s:e+150]) else 0)
    return np.array(X), np.array(y), np.array(g), np.array(rule)


def prf(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    P = tp/(tp+fp) if tp+fp else 0.0; R = tp/(tp+fn) if tp+fn else 0.0
    return P, R, (2*P*R/(P+R) if P+R else 0.0), tp, fp, fn


def main():
    X, y, g, rule = load()
    print("Llama features used:", list(llama_preds()) or "none")
    print(f"{len(y)} labeled rows, {int(y.sum())} FAKE, {len(set(g))} documents\n")
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    print(f"{'method':32s}{'P':>6s}{'R':>6s}{'F1':>6s}   counts")
    for name, p in (("always NO_COMMENT", np.zeros(len(y), int)), ("rule (150 chars after)", rule),
                    ("logistic regression, CV", (oof >= 0.5).astype(int))):
        P, R, F, tp, fp, fn = prf(y, p)
        print(f"{name:32s}{P:6.2f}{R:6.2f}{F:6.2f}   tp {tp}, fp {fp}, fn {fn}")
    print("\nF1 by decision threshold (out-of-fold):")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        P, R, F, tp, fp, fn = prf(y, (oof >= t).astype(int)); print(f"  {t:.1f}: P {P:.2f} R {R:.2f} F1 {F:.2f}")
    m = LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000).fit(X, y)
    names = ["fake_after100", "fake_after150", "fake_after250", "fake_before100", "fake_before250", "exist_after100", "exist_after250",
             "exist_before250", "preceded_by_see/citing", "court_year_paren_after", "sanction_words_after", "sanction_paren",
             "hedge_words", "short_form_cite", "WL/LEXIS", "recent_year_cite", "'does exist'", "cited_by_party_verb", "passage_many_fake_words"] + ["llama:" + m for m in llama_preds()] + ["log_cases_citing", "cited_in_2plus_cases"]
    print("\nlargest weights:")
    for n, w in sorted(zip(names, m.coef_[0]), key=lambda t: -abs(t[1]))[:8]: print(f"  {n:26s}{w:+.2f}")


if __name__ == "__main__":
    main()
