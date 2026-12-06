"""
ml_model.py - Pure ML analyzer, trained ONLY on human (manual) labels
=====================================================================
Independence from the rule-based engine
---------------------------------------
Earlier versions bootstrapped ML labels from regex output, so ML merely re-learned
the regex. This version never imports or calls regex_new.py and never uses
regex-derived labels. Supervision comes from ground_truth/manual_labels.json, which
must be passed explicitly (--gt) - no script reads it implicitly.

Task 1 - Profanity (utterance level)
  Manual labels give the FIRST profane utterance per speaker per call.
    * Positive : the annotated evidence utterance.
    * Negative : every other utterance from a speaker whose call-level flag is 0, and
                 utterances BEFORE the first annotated one for a flagged speaker.
    * Excluded : utterances AFTER the first annotated one for a flagged speaker
                 (not annotated, so their true label is unknown - not assumed clean).
  Model: MiniLM embeddings + char 3-5gram TF-IDF -> LogisticRegression (balanced).

Task 2 - Privacy & compliance (call level)
  Manual labels are call-level only (no utterance labels exist), so the model is a
  call-level classifier rather than a per-utterance one fed by regex.
  Features: positional MiniLM embeddings of the first 8 turns (ORDER matters for
  "disclosed before verified"), pooled agent/customer embeddings, and char n-gram
  TF-IDF of the speaker-tagged transcript.  LogisticRegression (balanced).
  Evidence line: occlusion - the Agent turn whose masking lowers P(breach) the most.

Evaluation
  * Trained on splits/split_train.csv calls only; test calls are never read at train time.
  * 5-fold grouped CV (calls are the groups) with out-of-fold threshold tuning.
  * No fallback: inference raises FileNotFoundError if models are not trained.

CLI
  python ml_model.py train --gt ground_truth/manual_labels.json --split splits/split_train.csv
  python ml_model.py run   --split splits/split_test.csv --out results/test_ml.json
"""

import argparse
import csv
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

warnings.filterwarnings("ignore", category=UserWarning)

LABELS_DIR = Path("./labels")
MODELS_DIR = Path("./ml_models")
DATASET_DIR = Path("./dataset")
PROFANITY_LABELS_CSV = LABELS_DIR / "labels_profanity_utterances_train.csv"
COMPLIANCE_LABELS_CSV = LABELS_DIR / "labels_compliance_calls_train.csv"
PROFANITY_MODEL_PATH = MODELS_DIR / "profanity_clf.joblib"
COMPLIANCE_MODEL_PATH = MODELS_DIR / "compliance_clf.joblib"
MAX_TURNS = 8
EMB_DIM = 384

LABELS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

_EMBED_MODEL = None
_PROF_BUNDLE = None
_COMP_BUNDLE = None


# --------------------------------------------------------------------------- utils
def _get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def embed(texts):
    return _get_embed_model().encode(
        list(texts), batch_size=64, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True,
    )


def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


def _iter_call_files(data_dir, allowed_ids=None):
    files = sorted(p for p in Path(data_dir).glob("*.json") if p.stem.upper().startswith("CALL_"))
    if allowed_ids is not None:
        files = [p for p in files if p.stem in allowed_ids]
    return files


def _load_utts(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else raw.get("utterances", [])


def _norm(s):
    return " ".join((s or "").split()).strip().lower()


def _select_threshold(y_true, probs):
    from sklearn.metrics import precision_recall_fscore_support
    best_thr, best_f1, stats = 0.5, -1.0, {}
    for thr in np.linspace(0.30, 0.80, 21):
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, (probs >= thr).astype(int), average="binary", zero_division=0)
        if f1 > best_f1 or (np.isclose(f1, best_f1) and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_thr, best_f1 = float(round(thr, 3)), float(f1)
            stats = {"precision_pos": round(float(p), 4), "recall_pos": round(float(r), 4),
                     "f1_pos": round(float(f1), 4)}
    return best_thr, stats


# ------------------------------------------------------------- label construction
def build_labels_from_manual(gt_json, split_csv, dataset_dir=DATASET_DIR):
    """Utterance-level profanity rows + call-level compliance rows, from MANUAL labels."""
    manual = {c["call_id"]: c for c in json.loads(Path(gt_json).read_text(encoding="utf-8"))["calls"]}
    with open(split_csv, encoding="utf-8") as f:
        train_ids = {r["call_id"] for r in csv.DictReader(f)}

    prof_rows, comp_rows, unmatched = [], [], []
    for p in _iter_call_files(dataset_dir, train_ids):
        cid = p.stem
        m = manual[cid]
        utts = _load_utts(p)

        # where is the annotated first-profanity utterance, per speaker?
        ev = m.get("first_profanity_evidence")
        first_idx = {}
        if ev:
            for i, u in enumerate(utts):
                if u.get("speaker") == ev["speaker"] and _norm(u.get("text")) == _norm(ev["text"]):
                    first_idx[ev["speaker"]] = i
                    break
            else:
                unmatched.append(cid)

        flagged_speakers = {s for s, flag in (("Agent", m["agent_profanity"]),
                                               ("Customer", m["customer_profanity"])) if flag}
        for i, u in enumerate(utts):
            spk = u.get("speaker", "")
            text = u.get("text", "").strip()
            if not text:
                continue
            if spk in flagged_speakers:
                if spk not in first_idx:
                    continue                      # evidence not located -> unknown, skip
                if i == first_idx[spk]:
                    label = "profane"
                elif i < first_idx[spk]:
                    label = "clean"
                else:
                    continue                      # after first annotation: unannotated
            else:
                label = "clean"                   # speaker not flagged in this call
            prof_rows.append({"call_id": cid, "utterance_index": i, "speaker": spk,
                              "text": text, "label": label})

        comp_rows.append({"call_id": cid,
                          "label": "breach" if m["privacy_compliance_breach"] else "ok"})

    for path, cols, rows in (
        (PROFANITY_LABELS_CSV, ["call_id", "utterance_index", "speaker", "text", "label"], prof_rows),
        (COMPLIANCE_LABELS_CSV, ["call_id", "label"], comp_rows),
    ):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    return prof_rows, comp_rows, unmatched


# ------------------------------------------------------------ compliance features
def _turn_tags(utts):
    return ["A" if u.get("speaker") == "Agent" else "C" for u in utts]


def _call_matrix(utts, emb, mask=None):
    """Dense (positional | agent-mean | customer-mean) vector; `mask` zeroes out turns."""
    n = len(utts)
    tags = _turn_tags(utts)
    keep = [i for i in range(n) if not (mask and i in mask)]
    pos = np.zeros((MAX_TURNS, EMB_DIM), dtype=np.float32)
    for i in range(min(n, MAX_TURNS)):
        if i in keep:
            pos[i] = emb[i]
    a = [emb[i] for i in keep if tags[i] == "A"]
    c = [emb[i] for i in keep if tags[i] == "C"]
    a_mean = np.mean(a, axis=0) if a else np.zeros(EMB_DIM, dtype=np.float32)
    c_mean = np.mean(c, axis=0) if c else np.zeros(EMB_DIM, dtype=np.float32)
    return np.concatenate([pos.ravel(), a_mean, c_mean])


def _call_text(utts, mask=None):
    tags = _turn_tags(utts)
    return " ".join(f"{tags[i]}: {utts[i].get('text', '').strip()}"
                    for i in range(len(utts)) if not (mask and i in mask))


def _fit_text_vec(texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1500, sublinear_tf=True)
    return tf, tf.fit_transform(texts)


# ------------------------------------------------------------------------ training
def train(gt_json, split_csv="splits/split_train.csv", dataset_dir=DATASET_DIR, cv_folds=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    global _PROF_BUNDLE, _COMP_BUNDLE
    _PROF_BUNDLE = _COMP_BUNDLE = None

    prof_rows, comp_rows, unmatched = build_labels_from_manual(gt_json, split_csv, dataset_dir)
    results = {"label_source": "ground_truth/manual_labels.json (human annotation)",
               "evidence_not_located_in_transcript": unmatched}

    # ---- Task 1: utterance-level profanity ----
    texts = [r["text"] for r in prof_rows]
    y = np.array([r["label"] for r in prof_rows])
    groups = np.array([r["call_id"] for r in prof_rows])
    X_emb = csr_matrix(embed(texts))

    oof = np.zeros(len(texts))
    for tr, va in StratifiedGroupKFold(n_splits=cv_folds).split(texts, y, groups):
        tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1200)
        Xtr = hstack([X_emb[tr], tf.fit_transform([texts[i] for i in tr])])
        Xva = hstack([X_emb[va], tf.transform([texts[i] for i in va])])
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(Xtr, y[tr])
        oof[va] = clf.predict_proba(Xva)[:, list(clf.classes_).index("profane")]
    thr_p, oof_stats_p = _select_threshold((y == "profane").astype(int), oof)

    tf_p = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1200)
    clf_p = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf_p.fit(hstack([X_emb, tf_p.fit_transform(texts)]), y)
    joblib.dump({"clf": clf_p, "tfidf": tf_p, "threshold": thr_p}, PROFANITY_MODEL_PATH)
    u, c = np.unique(y, return_counts=True)
    results["profanity"] = {
        "train_calls": len(set(groups)), "train_utterances": len(texts),
        "class_counts": dict(zip(u.tolist(), c.tolist())),
        "cv_scheme": f"{cv_folds}-fold StratifiedGroupKFold (by call_id)",
        "selected_threshold": thr_p, "oof_positive_metrics": oof_stats_p,
    }

    # ---- Task 2: call-level compliance ----
    call_ids = [r["call_id"] for r in comp_rows]
    yc = np.array([1 if r["label"] == "breach" else 0 for r in comp_rows])
    calls = [_load_utts(Path(dataset_dir) / f"{cid}.json") for cid in call_ids]
    dense = np.vstack([_call_matrix(u_, embed([x.get("text", "") for x in u_])) for u_ in calls])
    ctexts = [_call_text(u_) for u_ in calls]

    oof_c = np.zeros(len(calls))
    for tr, va in StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42).split(dense, yc):
        tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1500, sublinear_tf=True)
        Xtr = hstack([csr_matrix(dense[tr]), tf.fit_transform([ctexts[i] for i in tr])])
        Xva = hstack([csr_matrix(dense[va]), tf.transform([ctexts[i] for i in va])])
        clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=42)
        clf.fit(Xtr, yc[tr])
        oof_c[va] = clf.predict_proba(Xva)[:, 1]
    thr_c, oof_stats_c = _select_threshold(yc, oof_c)

    tf_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1500, sublinear_tf=True)
    clf_c = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=42)
    clf_c.fit(hstack([csr_matrix(dense), tf_c.fit_transform(ctexts)]), yc)
    joblib.dump({"clf": clf_c, "tfidf": tf_c, "threshold": thr_c}, COMPLIANCE_MODEL_PATH)
    results["compliance_call_level"] = {
        "train_calls": len(calls), "breach_calls": int(yc.sum()), "ok_calls": int((1 - yc).sum()),
        "cv_scheme": f"{cv_folds}-fold StratifiedKFold (one row = one call)",
        "selected_threshold": thr_c, "oof_positive_metrics": oof_stats_c,
    }

    Path("ml_models/training_cv_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _load_bundles():
    global _PROF_BUNDLE, _COMP_BUNDLE
    for attr, path in (("_PROF_BUNDLE", PROFANITY_MODEL_PATH), ("_COMP_BUNDLE", COMPLIANCE_MODEL_PATH)):
        if globals()[attr] is None:
            if not path.exists():
                raise FileNotFoundError(
                    f"Trained ML model missing at {path}. Run: python ml_model.py train "
                    f"--gt ground_truth/manual_labels.json --split splits/split_train.csv")
            globals()[attr] = joblib.load(path)
    return _PROF_BUNDLE, _COMP_BUNDLE


# ----------------------------------------------------------------------- inference
def _compliance_prob(bundle, utts, emb, mask=None):
    X = hstack([csr_matrix(_call_matrix(utts, emb, mask)[None, :]),
                bundle["tfidf"].transform([_call_text(utts, mask)])])
    return float(bundle["clf"].predict_proba(X)[0, 1])


def analyze_call_ml(call_id, utterances, profanity_threshold=None, financial_threshold=None):
    prof_b, comp_b = _load_bundles()
    p_thr = prof_b["threshold"] if profanity_threshold is None else profanity_threshold
    c_thr = comp_b["threshold"] if financial_threshold is None else financial_threshold
    approach = "ML (MiniLM + char-TFIDF + LogReg, manual-label trained)"

    texts = [u.get("text", "").strip() for u in utterances]
    if not any(texts):
        return {"call_id": call_id, "status": "Clean — No violations found", "approach": approach}
    emb = embed(texts)

    # Task 1 ---------------------------------------------------------------
    X = hstack([csr_matrix(emb), prof_b["tfidf"].transform(texts)])
    probs = prof_b["clf"].predict_proba(X)[:, list(prof_b["clf"].classes_).index("profane")]
    agent_inc, cust_inc = [], []
    for i, utt in enumerate(utterances):
        if probs[i] >= p_thr:
            spk = utt.get("speaker", "")
            inc = {"utterance_index": i, "line": i + 1, "speaker": spk,
                   "stime": utt.get("stime"), "etime": utt.get("etime"),
                   "time": fmt_range(utt.get("stime"), utt.get("etime")),
                   "said": texts[i], "category": "ml_profanity", "evidence": texts[i],
                   "ml_confidence": round(float(probs[i]), 3)}
            (agent_inc if spk == "Agent" else cust_inc).append(inc)

    # Task 2 ---------------------------------------------------------------
    p_breach = _compliance_prob(comp_b, utterances, emb)
    violations = []
    if p_breach >= c_thr:
        agent_idx = [i for i, u in enumerate(utterances) if u.get("speaker") == "Agent"]
        drops = {i: p_breach - _compliance_prob(comp_b, utterances, emb, mask={i}) for i in agent_idx}
        ev = max(drops, key=drops.get) if drops else 0
        utt = utterances[ev]
        violations.append({
            "utterance_index": ev, "line": ev + 1, "speaker": "Agent",
            "stime": utt.get("stime"), "etime": utt.get("etime"),
            "time": fmt_range(utt.get("stime"), utt.get("etime")),
            "agent_said": texts[ev], "category": "financial_before_verification",
            "evidence": texts[ev], "ml_confidence": round(p_breach, 3),
            "evidence_method": "occlusion (turn whose removal lowers P(breach) most)",
            "identity_was_verified_before": "No",
            "conversation_before_violation": [
                {"speaker": c.get("speaker"), "time": fmt_range(c.get("stime"), c.get("etime")),
                 "said": c.get("text")} for c in utterances[max(0, ev - 4):ev]],
        })

    if not agent_inc and not cust_inc and not violations:
        return {"call_id": call_id, "status": "Clean — No violations found", "approach": approach,
                "ml_breach_probability": round(p_breach, 3)}

    res = {"call_id": call_id, "status": "Flagged", "approach": approach,
           "violations_found": [], "ml_breach_probability": round(p_breach, 3)}
    if agent_inc:
        res["violations_found"].append("Agent Profanity")
        res["agent_profanity"] = {"total_incidents": len(agent_inc), "incidents": agent_inc}
    if cust_inc:
        res["violations_found"].append("Customer Profanity")
        res["customer_profanity"] = {"total_incidents": len(cust_inc), "incidents": cust_inc}
    if violations:
        res["violations_found"].append("Privacy and Compliance Breach")
        res["privacy_and_compliance"] = {
            "total_violations": 1,
            "identity_verified_at": "Model judged identity was not validly verified before disclosure",
            "violations": violations,
        }
    return res


def analyze_all_calls_ml(data_dir=DATASET_DIR, allowed_ids=None,
                         profanity_threshold=None, financial_threshold=None):
    results = []
    counts = {k: 0 for k in ("total", "clean", "any", "agent_prof", "cust_prof", "prof_only", "comp_only", "both")}
    ids = {k: [] for k in ("agent", "cust", "comp", "both", "clean")}
    for p in _iter_call_files(Path(data_dir), allowed_ids):
        r = analyze_call_ml(p.stem, _load_utts(p), profanity_threshold, financial_threshold)
        results.append(r)
        counts["total"] += 1
        a, c, k = "agent_profanity" in r, "customer_profanity" in r, "privacy_and_compliance" in r
        if r["status"].startswith("Clean"):
            counts["clean"] += 1
            ids["clean"].append(p.stem)
        else:
            counts["any"] += 1
        if a:
            counts["agent_prof"] += 1
            ids["agent"].append(p.stem)
        if c:
            counts["cust_prof"] += 1
            ids["cust"].append(p.stem)
        if (a or c) and not k:
            counts["prof_only"] += 1
        if k and not (a or c):
            counts["comp_only"] += 1
        if k:
            ids["comp"].append(p.stem)
        if k and (a or c):
            counts["both"] += 1
            ids["both"].append(p.stem)
    summary = {
        "overall_summary": {
            "Total calls analyzed": counts["total"],
            "Clean calls — no violations": counts["clean"],
            "Calls with at least one violation": counts["any"],
            "Calls where agent used profanity": counts["agent_prof"],
            "Calls where customer used profanity": counts["cust_prof"],
            "Calls with profanity only": counts["prof_only"],
            "Calls with privacy and compliance breach only": counts["comp_only"],
            "Calls with both profanity and compliance breach": counts["both"],
        },
        "call_ids_by_category": {
            "Agent used profanity": ids["agent"], "Customer used profanity": ids["cust"],
            "Privacy and compliance breach": ids["comp"],
            "Both profanity and compliance breach": ids["both"], "Clean": ids["clean"],
        },
    }
    return results, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pure ML analyzer (manual-label trained, no fallback)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--gt", required=True, help="Path to ground_truth/manual_labels.json (explicit opt-in)")
    tr.add_argument("--split", default="splits/split_train.csv")
    tr.add_argument("--data", default="./dataset")
    rn = sub.add_parser("run")
    rn.add_argument("--data", default="./dataset")
    rn.add_argument("--split", default=None)
    rn.add_argument("--out", default="results/ml.json")
    rn.add_argument("--summary-out", default="results/ml_summary.json")
    args = ap.parse_args()

    if args.cmd == "train":
        print(json.dumps(train(args.gt, args.split, args.data), indent=2))
    else:
        allowed = None
        if args.split:
            with open(args.split, encoding="utf-8") as sf:
                allowed = {r["call_id"] for r in csv.DictReader(sf)}
        res, summ = analyze_all_calls_ml(args.data, allowed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        Path(args.summary_out).write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
        s = summ["overall_summary"]
        print(f"Done (ML). {s['Total calls analyzed']} calls -> {args.out}")
        print(f"  Clean: {s['Clean calls — no violations']} | Agent prof: {s['Calls where agent used profanity']} | "
              f"Customer prof: {s['Calls where customer used profanity']} | "
              f"Compliance: {s['Calls with privacy and compliance breach only']} | "
              f"Both: {s['Calls with both profanity and compliance breach']}")
