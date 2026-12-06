"""
Step 6: log every experiment so far into MLflow, so the runs can be compared in one table.

Experiments created:
  1. extraction            v1 / v2 / v3 scored on the SAME held-out half of the cases (odd case numbers)
  2. fake_citation_labeler rule / Llama 3.2 3B / Llama 3.1 8B / classifier, scored on the labeled citations
  3. citation_verification counts from the CourtListener run and the flagger
  (extraction also gets the step-19 supervised model and the rules on the same test cases)

Run:    python3 12_log_experiments_mlflow.py
View:   mlflow ui --backend-store-uri sqlite:///mlflow.db        (then open http://127.0.0.1:5000)
"""
import argparse, csv, importlib.util, re
from pathlib import Path
import mlflow

D = "data/citations/"
EX = "data/extracted/"


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def ratio(t):
    return t[0] / t[1] if t[1] else 0.0


def log_extraction():
    v = load_mod("validate", "04_validate_extraction.py")
    idx = v.load_csv("data/index/case_index.csv")
    runs = [
        ("v1", "extracted_fields_v1.csv", "one LLM call, one answer per field", "llama3.2"),
        ("v2", "extracted_fields_v2.csv", "keyword excerpts, constrained answers", "llama3.2"),
        ("v3", "extracted_fields_v3_llama3.2.csv", "rules for type and sanction, 2 LLM calls (tool, money)", "llama3.2"),
    ]
    mlflow.set_experiment("extraction")
    for name, fn, desc, model in runs:
        path = EX + fn
        if not Path(path).exists():
            print("skip (missing):", path); continue
        ex = v.load_csv(path)
        pairs = []
        for r in ex:
            try:
                i = int(r["source_file"].split("_")[0])
            except (ValueError, IndexError):
                continue
            if i < len(idx): pairs.append((i, idx[i], r))
        for split, keep in (("test_odd", lambda i: i % 2 == 1), ("all", lambda i: True)):
            sub = [(g, r) for i, g, r in pairs if keep(i)]
            if not sub: continue
            s = v.score(sub)
            with mlflow.start_run(run_name=f"{name}_{split}"):
                mlflow.log_params({"version": name, "model": model, "split": split, "description": desc, "n_cases": len(sub)})
                mlflow.log_metrics({
                    "type_f1": s["type_f1"][2], "type_f1_baseline": s["type_base_f1"][2],
                    "type_recall_fabricated": s["type_per"]["fabricated"][1],
                    "type_recall_quote": s["type_per"]["quote"][1],
                    "type_recall_misrep": s["type_per"]["misrep"][1],
                    "sanction_acc": ratio(s["san"]), "sanction_acc_baseline": ratio(s["san_base"]),
                    "ai_tool_acc": ratio(s["tool"]), "amount_exists_acc": ratio(s["has"]), "amount_same_acc": ratio(s["same"]),
                })
                mlflow.log_artifact(path)
            print(f"logged extraction {name} / {split}: n={len(sub)} type F1 {s['type_f1'][2]:.3f}")

    # cases added after the first 150 (never used for tuning): a clean extra test set
    new_path = EX + "extracted_fields_v3_new_llama3.2.csv"
    if Path(new_path).exists():
        ex = v.load_csv(new_path)
        sub = []
        for r in ex:
            try:
                i = int(r["source_file"].split("_")[0])
            except (ValueError, IndexError):
                continue
            if i >= 150 and i < len(idx):
                sub.append((idx[i], r))
        if sub:
            s = v.score(sub)
            with mlflow.start_run(run_name="v3_new_cases"):
                mlflow.log_params({"version": "v3", "model": "llama3.2", "split": "new_cases (case number >= 150)",
                                   "description": "same rules and prompts as v3, run on cases never used for tuning", "n_cases": len(sub)})
                mlflow.log_metrics({
                    "type_f1": s["type_f1"][2], "type_f1_baseline": s["type_base_f1"][2],
                    "type_recall_fabricated": s["type_per"]["fabricated"][1],
                    "type_recall_quote": s["type_per"]["quote"][1],
                    "type_recall_misrep": s["type_per"]["misrep"][1],
                    "sanction_acc": ratio(s["san"]), "sanction_acc_baseline": ratio(s["san_base"]),
                    "ai_tool_acc": ratio(s["tool"]), "amount_exists_acc": ratio(s["has"]), "amount_same_acc": ratio(s["same"]),
                })
                mlflow.log_artifact(new_path)
            print(f"logged extraction v3 on {len(sub)} new cases: type F1 {s['type_f1'][2]:.3f}")


def prf(gold, pred):
    tp = sum(g and p for g, p in zip(gold, pred)); fp = sum((not g) and p for g, p in zip(gold, pred)); fn = sum(g and (not p) for g, p in zip(gold, pred))
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def log_labeler():
    mlflow.set_experiment("fake_citation_labeler")
    n_done = 0
    for model, label in (("llama3.2", "llama_3.2_3b"), ("llama3.1-8b", "llama_3.1_8b")):
        p = Path(D + f"fake_citation_predictions_{model}.csv")
        if not p.exists(): continue
        rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
        gold = [r["gold"] == "FAKE" for r in rows]
        for name, preds in ((label, [r["llama"] == "FAKE" for r in rows]),):
            for part, sl in (("all_200", slice(0, None)), ("last_100_untuned", slice(100, None))):
                P, R, F = prf(gold[sl], preds[sl])
                with mlflow.start_run(run_name=f"{name}_{part}"):
                    mlflow.log_params({"method": "llm_yes_no", "model": label, "window_chars": 1000, "prompt": "yes/no with 4 invented examples", "rows": len(gold[sl])})
                    mlflow.log_metrics({"fake_precision": P, "fake_recall": R, "fake_f1": F})
                    mlflow.log_artifact(str(p))
                print(f"logged labeler {name} / {part}: F1 {F:.2f}"); n_done += 1
        if model == "llama3.2":   # the rule predictions are identical in both files
            P, R, F = prf(gold, [r["rule"] == "FAKE" for r in rows])
            with mlflow.start_run(run_name="rule_150_chars_all_200"):
                mlflow.log_params({"method": "keyword_rule", "after_chars": 150, "rows": len(gold)})
                mlflow.log_metrics({"fake_precision": P, "fake_recall": R, "fake_f1": F})
            print(f"logged labeler rule: F1 {F:.2f}")
    # Llama 3B plus the cross-case frequency filter (a fake is never cited in 2+ different cases in the labeled data)
    try:
        clf0 = load_mod("clf0", "10_fake_citation_classifier.py")
        X0, y0, g0, rule0 = clf0.load()
        import numpy as np
        ge2 = X0[:, -1] == 1
        rows0 = list(csv.DictReader(open(D + "fake_citation_predictions_llama3.2.csv", encoding="utf-8-sig")))
        l3 = np.array([1 if r["llama"] == "FAKE" else 0 for r in rows0])
        P, R, F, *_ = clf0.prf(y0, (l3 * (~ge2)).astype(int))
        with mlflow.start_run(run_name="llama_3.2_3b_plus_frequency_filter"):
            mlflow.log_params({"method": "llm_yes_no + filter", "filter": "not cited in 2+ different cases", "rows": len(y0)})
            mlflow.log_metrics({"fake_precision": P, "fake_recall": R, "fake_f1": F})
        print(f"logged labeler llama 3B + frequency filter: F1 {F:.2f}")
    except Exception as e:
        print("frequency-filter run skipped:", e)
    try:
        clf = load_mod("clf", "10_fake_citation_classifier.py")
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold
        X, y, g, rule = clf.load()
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, g):
            oof[te] = LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        for thr in (0.5,):
            P, R, F, *_ = clf.prf(y, (oof >= thr).astype(int))
            with mlflow.start_run(run_name="classifier_grouped_cv"):
                mlflow.log_params({"method": "logistic_regression", "cv": "GroupKFold(5) by document", "threshold": thr, "C": 0.5,
                                   "features": "text-window features + both Llama answers", "rows": len(y)})
                mlflow.log_metrics({"fake_precision": P, "fake_recall": R, "fake_f1": F})
            print(f"logged labeler classifier: F1 {F:.2f}")
    except ImportError:
        print("scikit-learn not installed -> classifier run skipped (pip install scikit-learn)")


def log_citations():
    mlflow.set_experiment("citation_verification")
    rows = list(csv.DictReader(open(D + "citation_results.csv", encoding="utf-8-sig")))
    wl = [r for r in rows if re.search(r"\bWL\b|Lexis|LEXIS", r["citation"])]
    rep = [r for r in rows if r not in wl]
    def cnt(rs, c): return sum(r["status"] == c for r in rs)
    n_docs = len(list(csv.DictReader(open(D + "citation_summary.csv", encoding="utf-8-sig"))))
    with mlflow.start_run(run_name="courtlistener_all_checked_docs"):
        mlflow.log_params({"documents": n_docs, "source": "CourtListener citation-lookup API"})
        mlflow.log_metrics({
            "citations_total": len(rows), "citations_found": cnt(rows, "200"), "citations_not_found": cnt(rows, "404"), "citations_ambiguous": cnt(rows, "300"),
            "wl_lexis_total": len(wl), "wl_lexis_found": cnt(wl, "200"),
            "reporter_total": len(rep), "reporter_found_rate": cnt(rep, "200") / len(rep), "reporter_not_found_rate": cnt(rep, "404") / len(rep),
        })
        mlflow.log_artifact(D + "citation_results.csv")
    fp = Path(D + "not_found_flagged.csv")
    if fp.exists():
        fl = list(csv.DictReader(open(fp, encoding="utf-8-sig")))
        with mlflow.start_run(run_name="flagger_llama3.2_all_not_found"):
            mlflow.log_params({"model": "llama3.2", "rows": len(fl)})
            mlflow.log_metrics({"flag_llama": sum(int(r["flag_llama"]) for r in fl), "flag_rule": sum(int(r["flag_rule"]) for r in fl),
                                "flag_both": sum(int(r["flag_both"]) for r in fl)})
            mlflow.log_artifact(str(fp))
    print("logged citation_verification runs")


def log_supervised():
    """Step 19: trained TF-IDF + logistic regression vs keyword rules, same test cases."""
    import json
    f = Path(EX + "supervised_results.json")
    if not f.exists():
        print("supervised_results.json not found, run 19_supervised_extraction_experiment.py first"); return
    r = json.load(open(f))
    mlflow.set_experiment("extraction")
    for key, run_name, desc in (("rules", "keyword_rules_same_421_test_cases", "keyword rules, scored on the same test cases as the trained model"),
                                ("model", "supervised_tfidf_logreg", "TF-IDF + one logistic regression per tag, trained on dev half only")):
        m = r[key]
        with mlflow.start_run(run_name=run_name):
            params = {"version": key, "description": desc, "split": "test half (odd case numbers)", "n_cases": m["n"],
                      "n_dev_train": r["n_dev"], "n_test": r["n_test"]}
            if key == "model":
                params.update({"model": "TfidfVectorizer + LogisticRegression(class_weight=balanced)",
                               "type_C": r["type_best_dev_cv"]["C"], "type_threshold": r["type_best_dev_cv"]["threshold"],
                               "sanction_C": r["sanction_best_dev_cv"]["C"], "tuning": "5-fold CV inside dev half only"})
                mlflow.log_metrics({"dev_cv_type_f1": r["type_best_dev_cv"]["f1"], "dev_cv_sanction_acc": r["sanction_best_dev_cv"]["accuracy"]})
            else:
                params["model"] = "keyword rules"
            mlflow.log_params(params)
            ok, n = m["san"]; bok, _ = m["san_base"]
            mlflow.log_metrics({"type_precision": m["type_f1"][0], "type_recall": m["type_f1"][1], "type_f1": m["type_f1"][2],
                                "type_baseline_f1": m["type_base_f1"][2], "type_exact_set": m["type_exact"] / m["type_n"],
                                "recall_fabricated": m["type_per"]["fabricated"][1], "recall_false_quotes": m["type_per"]["quote"][1],
                                "recall_misrepresented": m["type_per"]["misrep"][1],
                                "sanction_accuracy": ok / n, "sanction_baseline_accuracy": bok / n})
        print(f"logged extraction {run_name}: type F1 {m['type_f1'][2]:.3f}, sanction {ok}/{n}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--only-supervised", action="store_true", help="log just the step-19 runs (does not repeat the others)"); a = ap.parse_args()
    mlflow.set_tracking_uri(a.tracking_uri)
    if a.only_supervised:
        log_supervised()
    else:
        log_extraction(); log_labeler(); log_citations(); log_supervised()
    print("\nDone. View with:  mlflow ui --backend-store-uri", a.tracking_uri)


if __name__ == "__main__":
    main()
