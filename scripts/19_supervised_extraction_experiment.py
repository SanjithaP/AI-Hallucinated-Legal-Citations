"""
Step 19: can a model trained on the tracker's labels beat my keyword rules?

For hallucination type and sanction I train a logistic regression on TF-IDF features of the document text.
Train on the dev half (even case numbers), test on the test half (odd case numbers), exactly like step 4.
The regularisation strength and decision threshold are chosen by cross-validation INSIDE the dev half only.
Scored with the same functions as 04_validate_extraction.py, so the numbers are comparable.

Usage (from scripts/):  python3 19_supervised_extraction_experiment.py
"""
import csv, importlib.util, json, re, sys, time
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

sys.path.insert(0, ".")
from utils import hallucination_type_categories, sanction_categories

CACHE = Path("data/text_cache.json")
MAX_CHARS = 200000
BUDGET = float(__import__('os').environ.get('TEXT_BUDGET_SECONDS', 0))   # 0 = no limit
t0 = time.time()
TAGS = ["fabricated", "quote", "misrep"]
SAN = ["WARNING", "MONETARY", "SHOW_CAUSE", "STRUCK_DISMISSED", "BAR_REFERRAL", "TRAINING", "NO_SANCTION"]
SAN_WORD = {"WARNING": "warning", "MONETARY": "monetary", "SHOW_CAUSE": "show cause", "STRUCK_DISMISSED": "dismissed",
            "BAR_REFERRAL": "bar referral", "TRAINING": "training", "NO_SANCTION": "no sanction"}


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def text_of(p):
    if p.suffix.lower() == ".pdf":
        try:
            return " ".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)[:MAX_CHARS]
        except Exception:
            return ""
    return re.sub(r"<[^>]+>", " ", p.read_text(encoding="utf-8", errors="ignore"))[:MAX_CHARS]


def main():
    import logging; logging.disable(logging.CRITICAL)
    v = load_mod("validate", "04_validate_extraction.py")
    idx = v.load_csv("data/index/case_index.csv")
    dups = {int(r["row"]) for r in csv.DictReader(open("data/index/duplicate_cases.csv", encoding="utf-8-sig"))}
    cache = json.load(open(CACHE)) if CACHE.exists() else {}
    docs = []
    for p in sorted(Path("data/raw_docs").glob("*")):
        i = int(p.name.split("_")[0])
        if i in dups or i >= len(idx):
            continue
        if p.name not in cache:
            if BUDGET and time.time() - t0 > BUDGET:      # only used when a time limit is set; the text is cached, so just run again
                json.dump(cache, open(CACHE, "w")); print("time limit reached,", len(cache), "texts cached so far. Run again."); return
            cache[p.name] = text_of(p)
        docs.append((i, p.name))
    json.dump(cache, open(CACHE, "w"))
    print(len(docs), "documents with text")
    T = {i: re.sub(r"\s+", " ", cache[n]) for i, n in docs}
    ids = [i for i, _ in docs]
    gold_t = {i: hallucination_type_categories(idx[i]["nature"]) for i in ids}
    gold_s = {i: sanction_categories(idx[i]["outcome"]) for i in ids}
    dev = [i for i in ids if i % 2 == 0]; test = [i for i in ids if i % 2 == 1]
    print("dev", len(dev), "test", len(test))

    # ---- features
    vec_all = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=120000, sublinear_tf=True, stop_words="english")
    vec_end = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True, stop_words="english")
    Xd_all = vec_all.fit_transform([T[i] for i in dev]); Xt_all = vec_all.transform([T[i] for i in test])
    Xd_end = vec_end.fit_transform([T[i][-8000:] for i in dev]); Xt_end = vec_end.transform([T[i][-8000:] for i in test])
    Xd = hstack([Xd_all, Xd_end]).tocsr(); Xt = hstack([Xt_all, Xt_end]).tocsr()

    # ---- hallucination type: one logistic regression per tag
    dev_lab = [i for i in dev if gold_t[i]]
    rows_d = [dev.index(i) for i in dev_lab]
    Yt = {k: np.array([k in gold_t[i] for i in dev_lab], int) for k in TAGS}
    best = None
    for C in (0.3, 1, 3, 10):
        for thr in (0.3, 0.4, 0.5):
            tp = fp = fn = 0
            for tr, te in KFold(5, shuffle=True, random_state=595).split(rows_d):
                for k in TAGS:
                    if Yt[k][tr].sum() < 3: continue
                    m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xd[[rows_d[j] for j in tr]], Yt[k][tr])
                    pr = (m.predict_proba(Xd[[rows_d[j] for j in te]])[:, 1] >= thr).astype(int)
                    tp += int(((pr == 1) & (Yt[k][te] == 1)).sum()); fp += int(((pr == 1) & (Yt[k][te] == 0)).sum()); fn += int(((pr == 0) & (Yt[k][te] == 1)).sum())
            F = 2 * tp / (2 * tp + fp + fn) if tp else 0
            if best is None or F > best[0]: best = (F, C, thr)
    print("type: best inside dev (cross-validation)  F1 %.3f  C=%s  threshold=%s" % best)
    _, C, thr = best
    pred_t = {i: set() for i in test}
    for k in TAGS:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xd[rows_d], Yt[k])
        pr = m.predict_proba(Xt)[:, 1] >= thr
        for j, i in enumerate(test):
            if pr[j]: pred_t[i].add(k)

    # ---- sanction: one logistic regression per category, take the most likely
    dev_s = [i for i in dev if gold_s[i]]
    rows_s = [dev.index(i) for i in dev_s]
    cats = [c for c in SAN if sum(c in gold_s[i] for i in dev_s) >= 8]
    Ys = {c: np.array([c in gold_s[i] for i in dev_s], int) for c in cats}
    bestc = None
    for C in (0.3, 1, 3, 10):
        ok = n = 0
        for tr, te in KFold(5, shuffle=True, random_state=595).split(rows_s):
            P = np.column_stack([LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
                                 .fit(Xd[[rows_s[j] for j in tr]], Ys[c][tr]).predict_proba(Xd[[rows_s[j] for j in te]])[:, 1] for c in cats])
            for a, j in enumerate(te):
                ok += cats[int(P[a].argmax())] in gold_s[dev_s[j]]; n += 1
        if bestc is None or ok / n > bestc[0]: bestc = (ok / n, C)
    print("sanction: best inside dev (cross-validation) accuracy %.3f  C=%s" % bestc)
    P = np.column_stack([LogisticRegression(C=bestc[1], class_weight="balanced", max_iter=3000).fit(Xd[rows_s], Ys[c]).predict_proba(Xt)[:, 1] for c in cats])
    pred_s = {i: cats[int(P[a].argmax())] for a, i in enumerate(test)}

    # ---- score on the test half with the same functions as step 4
    ex = {}
    for f in ["data/extracted/extracted_fields_v3_llama3.2.csv", "data/extracted/extracted_fields_v3_new_llama3.2.csv"]:
        if Path(f).exists():
            for r in v.load_csv(f):
                ex[int(r["source_file"].split("_")[0])] = r

    def pairs(kind):
        out = []
        for i in test:
            r = dict(ex.get(i, {}))
            if kind == "model":
                r["hallucination_types"] = ";".join(sorted(pred_t[i])); r["sanction"] = SAN_WORD[pred_s[i]]
            if kind == "rules" and i not in ex:
                continue
            out.append((idx[i], r))
        return out
    rules_ids = [i for i in test if i in ex]
    results = {"type_best_dev_cv": {"f1": best[0], "C": best[1], "threshold": best[2]},
               "sanction_best_dev_cv": {"accuracy": bestc[0], "C": bestc[1]},
               "n_dev": len(dev), "n_test": len(test)}
    for name, pr in (("keyword rules (current)", [(idx[i], ex[i]) for i in rules_ids]),
                     ("trained model (same cases)", [(idx[i], dict(ex[i], hallucination_types=";".join(sorted(pred_t[i])), sanction=SAN_WORD[pred_s[i]])) for i in rules_ids])):
        s = v.score(pr)
        print(f"\n{name}: {len(pr)} test cases")
        print("  type F1 %.3f (P %.2f R %.2f) vs baseline %.3f | exact set %d/%d" % (s["type_f1"][2], s["type_f1"][0], s["type_f1"][1], s["type_base_f1"][2], s["type_exact"], s["type_n"]))
        print("  recall  fabricated %.2f  false quotes %.2f  misrepresented %.2f" % tuple(s["type_per"][k][1] for k in TAGS))
        print("  sanction %s vs baseline %s (%s)" % (v.pct(s["san"]).strip(), v.pct(s["san_base"]).strip(), s["san_base_name"]))
        results["rules" if name.startswith("keyword") else "model"] = {"n": len(pr), **{k: s[k] for k in ("type_f1", "type_base_f1", "type_exact", "type_n", "type_per", "san", "san_base", "san_base_name")}}
    json.dump(results, open("data/extracted/supervised_results.json", "w"), indent=1, default=lambda o: list(o) if hasattr(o, "__iter__") else str(o))
    print("\nSaved data/extracted/supervised_results.json")


if __name__ == "__main__":
    main()
