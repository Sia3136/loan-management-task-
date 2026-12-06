"""
ML.PY — Pure Machine Learning Analyzer (Zero Rule-Based Fallback)
=================================================================
Separate, self-contained ML path using three trained supervised classifiers:
  1. profanity_clf.joblib    — utterance-level Profanity classifier (clean vs profane)
  2. compliance_clf.joblib   — Agent turn classifier (neutral vs verification_question vs financial_disclosure)
  3. cust_verify_clf.joblib  — Customer turn classifier (other vs provides_verification)

Features (no regex rules at inference):
  • sentence-transformers/all-MiniLM-L6-v2 (384-d semantic embeddings)
  • TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)) for masked/Hinglish/numeric tokens
  • Relative turn position (rel_pos) for compliance sequencing
  • LogisticRegression(class_weight="balanced", C=1.0) to reduce overfitting

Evaluation Rigor:
  • Supervised training uses ONLY calls in splits/split_train.csv (70 calls).
  • 5-fold StratifiedGroupKFold grouped by call_id with out-of-fold PR-curve threshold tuning.
  • NO regex fallback at inference time — raises FileNotFoundError if models are not trained.
"""

import argparse
import csv
import json
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

warnings.filterwarnings("ignore", category=UserWarning)

_EMBED_MODEL = None
_PROF_BUNDLE = None
_COMP_BUNDLE = None
_CUST_VER_BUNDLE = None

LABELS_DIR = Path("./labels")
MODELS_DIR = Path("./ml_models")
DATASET_DIR = Path("./dataset")

PROFANITY_LABELS_CSV = LABELS_DIR / "labels_profanity_train.csv"
COMPLIANCE_LABELS_CSV = LABELS_DIR / "labels_compliance_train.csv"
CUST_VER_LABELS_CSV = LABELS_DIR / "labels_cust_verify_train.csv"

PROFANITY_MODEL_PATH = MODELS_DIR / "profanity_clf.joblib"
COMPLIANCE_MODEL_PATH = MODELS_DIR / "compliance_clf.joblib"
CUST_VER_MODEL_PATH = MODELS_DIR / "cust_verify_clf.joblib"

LABELS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def _get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def embed(texts: list[str]) -> np.ndarray:
    model = _get_embed_model()
    return model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


def _iter_call_files(data_dir: Path, allowed_ids: set[str] | None = None) -> list[Path]:
    files = sorted(p for p in Path(data_dir).glob("*.json") if p.stem.upper().startswith("CALL_"))
    if allowed_ids is not None:
        files = [p for p in files if p.stem in allowed_ids]
    return files


# ── Training Data Preparation (Strictly split_train.csv ONLY) ─────────────────

def build_train_utterance_labels(
    split_csv: str | Path = "splits/split_train.csv",
    dataset_dir: str | Path = DATASET_DIR,
) -> tuple[Path, Path, Path]:
    """
    Derives utterance-level supervision strictly from the 70 calls in split_train.csv
    (never reads split_test.csv). Inference NEVER uses these bootstrap patterns.
    """
    _sup_prof = re.compile(
        r'\b(fuck|fucker|fucking|fucked|fucks|for fuck.s sake|shit|bullshit|ass|asshole|'
        r'bitch|bastard|idiot|stupid|fool|fools|moron|dumb|crap|freaking|frickin|'
        r'what the hell|why the hell|give a damn|damn time|damn fools|shut up|just pay up|'
        r'wasting my damn time|piece of shit|scammer|fraudster|cheater|haramkhor|chutiya|'
        r'bakwaas|bewakoof|saala|kamina|nikamma|will sue|send police|arrest you)\b'
        r'|f[\*\!\$\_@#]{1,3}k|sh[\*\!\$\_@#]{1,2}t',
        re.IGNORECASE,
    )
    _sup_fin = re.compile(
        r'\b(outstanding|balance|emi|overdue|dues|penalty|default|unpaid amount|'
        r'you owe|payment due|bounced|settlement|late fee|principal)\b|'
        r'(?:rs\.?|₹)\s*[\d,]+|[\d,]+\s*rupees?',
        re.IGNORECASE,
    )
    _sup_ver_q = re.compile(
        r'\b(date of birth|dob|aadhaar|aadhar|pan\b|pan number|customer id|'
        r'account number|last four|last 4|reference number|loan id|address|city|'
        r'pincode|pin code|registered mobile|otp|verify your identity|confirm your|'
        r'please verify|please confirm)\b',
        re.IGNORECASE,
    )
    _sup_leaked = re.compile(
        r'\b(ending\s+(?:with|in)|starting\s+with|id\s+is|number\s+is)\s+[A-Za-z0-9]{3,}\b',
        re.IGNORECASE,
    )
    _sup_bare = re.compile(
        r'^(yes|no|yeah|yep|nope|okay|ok|sure|speaking|yes speaking|that is mine|'
        r'yes that is mine|yes that is correct|that is correct|go ahead|who is this|'
        r'may i know who is calling|stop calling me)[\s\.,!\?]*$',
        re.IGNORECASE,
    )

    def _sup_cust_confirms(text: str, asked_addr: bool) -> bool:
        t = text.strip().rstrip(".,!?")
        norm = re.sub(r"[^\w\s]", "", t).strip()
        if not norm or _sup_bare.match(norm):
            return False
        if re.search(r"\b[A-Za-z]{0,5}\d{4,12}\b", t):
            return True
        if re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", t, re.IGNORECASE):
            return True
        if re.search(r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b", t):
            return True
        if re.search(
            r"\b\d{1,2}(st|nd|rd|th)?\s*(january|february|march|april|may|june|"
            r"july|august|september|october|november|december)\b",
            t,
            re.IGNORECASE,
        ):
            return True
        if asked_addr and "?" not in text and 1 <= len(norm.split()) <= 8:
            return True
        return False

    train_gt = {}
    with open(split_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            train_gt[r["call_id"]] = {
                "agent_profanity": int(r["agent_profanity"]),
                "customer_profanity": int(r["customer_profanity"]),
                "compliance": int(r["compliance"]),
            }

    prof_rows, comp_rows, cust_ver_rows = [], [], []

    for p in _iter_call_files(Path(dataset_dir), set(train_gt.keys())):
        cid = p.stem
        g = train_gt[cid]
        raw = json.loads(p.read_text(encoding="utf-8"))
        utts = raw if isinstance(raw, list) else raw.get("utterances", [])
        n_utts = max(len(utts), 1)

        verified = False
        pending_ver = False
        pending_addr = False

        for idx, u in enumerate(utts):
            speaker = u.get("speaker", "")
            text = u.get("text", "").strip()
            if not text:
                continue

            spk_pos = g["agent_profanity"] if speaker == "Agent" else g["customer_profanity"]
            p_label = "profane" if (spk_pos == 1 and _sup_prof.search(text)) else "clean"
            prof_rows.append({
                "call_id": cid,
                "utterance_index": idx,
                "speaker": speaker,
                "text": text,
                "your_label": p_label,
            })

            if speaker == "Agent":
                leaked = bool(_sup_leaked.search(text))
                is_ver = bool(_sup_ver_q.search(text)) and not leaked
                is_fin = bool(_sup_fin.search(text)) and not is_ver
                if is_fin and not (g["compliance"] == 0 and not verified):
                    c_label = "financial_disclosure"
                elif is_ver:
                    c_label = "verification_question"
                else:
                    c_label = "neutral"

                comp_rows.append({
                    "call_id": cid,
                    "utterance_index": idx,
                    "rel_pos": round(idx / n_utts, 4),
                    "speaker": speaker,
                    "text": text,
                    "your_label": c_label,
                })
                if c_label == "verification_question" and not verified:
                    pending_ver = True
                    pending_addr = bool(re.search(r"\b(address|city|pincode|pin code)\b", text, re.I))

            elif speaker == "Customer":
                provides_ver = bool(pending_ver and not verified and _sup_cust_confirms(text, pending_addr))
                cust_ver_rows.append({
                    "call_id": cid,
                    "utterance_index": idx,
                    "rel_pos": round(idx / n_utts, 4),
                    "speaker": speaker,
                    "text": text,
                    "your_label": "provides_verification" if provides_ver else "other",
                })
                if provides_ver:
                    verified = True
                    pending_ver = False
                    pending_addr = False

    for path, cols, rows in (
        (PROFANITY_LABELS_CSV, ["call_id", "utterance_index", "speaker", "text", "your_label"], prof_rows),
        (COMPLIANCE_LABELS_CSV, ["call_id", "utterance_index", "rel_pos", "speaker", "text", "your_label"], comp_rows),
        (CUST_VER_LABELS_CSV, ["call_id", "utterance_index", "rel_pos", "speaker", "text", "your_label"], cust_ver_rows),
    ):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    return PROFANITY_LABELS_CSV, COMPLIANCE_LABELS_CSV, CUST_VER_LABELS_CSV


def _select_best_threshold(y_true_bin: np.ndarray, oof_probs: np.ndarray) -> tuple[float, dict]:
    from sklearn.metrics import precision_recall_fscore_support

    best_thr, best_f1, best_stats = 0.50, -1.0, {}
    for thr in np.linspace(0.30, 0.80, 21):
        preds = (oof_probs >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true_bin, preds, average="binary", zero_division=0)
        if f1 > best_f1 or (np.isclose(f1, best_f1) and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_f1 = float(f1)
            best_thr = float(round(thr, 3))
            best_stats = {
                "precision_pos": round(float(p), 4),
                "recall_pos": round(float(r), 4),
                "f1_pos": round(float(f1), 4),
            }
    return best_thr, best_stats


def _train_binary_or_multi(rows, pos_label, use_rel_pos=False, cv_folds=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    texts = [r["text"] for r in rows]
    y = np.array([r["your_label"] for r in rows])
    groups = np.array([r["call_id"] for r in rows])

    X_emb = csr_matrix(embed(texts))
    X_pos = csr_matrix([[float(r["rel_pos"])] for r in rows]) if use_rel_pos else None

    sgkf = StratifiedGroupKFold(n_splits=cv_folds)
    oof_prob = np.zeros(len(texts), dtype=float)

    for tr_idx, va_idx in sgkf.split(texts, y, groups):
        tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1200)
        X_tr_tf = tf.fit_transform([texts[i] for i in tr_idx])
        X_va_tf = tf.transform([texts[i] for i in va_idx])
        tr_parts = [X_emb[tr_idx], X_tr_tf] + ([X_pos[tr_idx]] if X_pos is not None else [])
        va_parts = [X_emb[va_idx], X_va_tf] + ([X_pos[va_idx]] if X_pos is not None else [])

        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(hstack(tr_parts), y[tr_idx])
        pos_idx = list(clf.classes_).index(pos_label)
        oof_prob[va_idx] = clf.predict_proba(hstack(va_parts))[:, pos_idx]

    thr, oof_stats = _select_best_threshold((y == pos_label).astype(int), oof_prob)

    tf_full = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1200)
    full_parts = [X_emb, tf_full.fit_transform(texts)] + ([X_pos] if X_pos is not None else [])
    clf_full = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf_full.fit(hstack(full_parts), y)

    u, c = np.unique(y, return_counts=True)
    bundle = {"clf": clf_full, "tfidf": tf_full, "threshold": thr, "use_rel_pos": use_rel_pos}
    summary = {
        "train_calls": len(set(groups)),
        "train_utterances": len(texts),
        "class_counts": dict(zip(u.tolist(), c.tolist())),
        "cv_scheme": f"{cv_folds}-fold StratifiedGroupKFold (by call_id)",
        "selected_threshold": thr,
        "oof_positive_metrics": oof_stats,
    }
    return bundle, summary


def train(split_csv: str | Path = "splits/split_train.csv", dataset_dir: str | Path = DATASET_DIR) -> dict:
    global _PROF_BUNDLE, _COMP_BUNDLE, _CUST_VER_BUNDLE
    _PROF_BUNDLE = _COMP_BUNDLE = _CUST_VER_BUNDLE = None

    build_train_utterance_labels(split_csv=split_csv, dataset_dir=dataset_dir)

    p_rows = list(csv.DictReader(open(PROFANITY_LABELS_CSV, encoding="utf-8")))
    c_rows = list(csv.DictReader(open(COMPLIANCE_LABELS_CSV, encoding="utf-8")))
    v_rows = list(csv.DictReader(open(CUST_VER_LABELS_CSV, encoding="utf-8")))

    prof_bundle, prof_stats = _train_binary_or_multi(p_rows, "profane", use_rel_pos=False)
    comp_bundle, comp_stats = _train_binary_or_multi(c_rows, "financial_disclosure", use_rel_pos=True)
    cust_bundle, cust_stats = _train_binary_or_multi(v_rows, "provides_verification", use_rel_pos=True)

    joblib.dump(prof_bundle, PROFANITY_MODEL_PATH)
    joblib.dump(comp_bundle, COMPLIANCE_MODEL_PATH)
    joblib.dump(cust_bundle, CUST_VER_MODEL_PATH)

    results = {
        "profanity": prof_stats,
        "compliance_agent": comp_stats,
        "customer_verification": cust_stats,
    }
    Path("ml_models/training_cv_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _load_bundles():
    global _PROF_BUNDLE, _COMP_BUNDLE, _CUST_VER_BUNDLE
    for attr, path in (
        ("_PROF_BUNDLE", PROFANITY_MODEL_PATH),
        ("_COMP_BUNDLE", COMPLIANCE_MODEL_PATH),
        ("_CUST_VER_BUNDLE", CUST_VER_MODEL_PATH),
    ):
        if globals()[attr] is None:
            if not path.exists():
                raise FileNotFoundError(
                    f"Trained ML model missing at {path}. Run: python ML.PY train --split splits/split_train.csv"
                )
            globals()[attr] = joblib.load(path)
    return _PROF_BUNDLE, _COMP_BUNDLE, _CUST_VER_BUNDLE


# ── Pure ML Inference (No Rule-Based Fallback) ────────────────────────────────

def analyze_call_ml(
    call_id: str,
    utterances: list[dict],
    profanity_threshold: float | None = None,
    financial_threshold: float | None = None,
) -> dict:
    prof_b, comp_b, cust_b = _load_bundles()
    p_thr = profanity_threshold if profanity_threshold is not None else prof_b["threshold"]
    f_thr = financial_threshold if financial_threshold is not None else comp_b["threshold"]
    v_thr = cust_b["threshold"]

    all_texts = [u.get("text", "").strip() for u in utterances]
    n_utts = max(len(utterances), 1)
    if not all_texts:
        return {"call_id": call_id, "status": "Clean — No violations found", "approach": "ML (Pure MiniLM + Char-TFIDF + LogReg)"}

    emb_all = embed(all_texts)

    # 1) Pure ML Profanity prediction across all turns
    X_p = hstack([csr_matrix(emb_all), prof_b["tfidf"].transform(all_texts)])
    p_probs = prof_b["clf"].predict_proba(X_p)
    p_pos = list(prof_b["clf"].classes_).index("profane")

    agent_incidents, customer_incidents = [], []
    for idx, utt in enumerate(utterances):
        conf = float(p_probs[idx][p_pos])
        if conf >= p_thr:
            spk = utt.get("speaker", "")
            inc = {
                "utterance_index": idx,
                "line": idx + 1,
                "speaker": spk,
                "stime": utt.get("stime"),
                "etime": utt.get("etime"),
                "time": fmt_range(utt.get("stime"), utt.get("etime")),
                "said": all_texts[idx],
                "category": "ml_profanity",
                "evidence": all_texts[idx],
                "ml_confidence": round(conf, 3),
            }
            (agent_incidents if spk == "Agent" else customer_incidents).append(inc)

    # 2) Pure ML Compliance prediction (Agent disclosure/ask + Customer verification answer)
    rel_col = csr_matrix([[round(i / n_utts, 4)] for i in range(len(utterances))])

    X_c = hstack([csr_matrix(emb_all), comp_b["tfidf"].transform(all_texts), rel_col])
    c_probs = comp_b["clf"].predict_proba(X_c)
    c_classes = list(comp_b["clf"].classes_)
    fin_idx = c_classes.index("financial_disclosure")
    ver_q_idx = c_classes.index("verification_question")

    X_v = hstack([csr_matrix(emb_all), cust_b["tfidf"].transform(all_texts), rel_col])
    v_probs = cust_b["clf"].predict_proba(X_v)
    v_pos = list(cust_b["clf"].classes_).index("provides_verification")

    verified = False
    pending_verification = False
    _pending_agent_time = None
    verified_at = None
    violations = []

    for i, utt in enumerate(utterances):
        spk = utt.get("speaker", "")
        text = all_texts[i]
        stime, etime = utt.get("stime"), utt.get("etime")

        if spk == "Agent":
            fin_conf = float(c_probs[i][fin_idx])
            ver_conf = float(c_probs[i][ver_q_idx])
            if ver_conf >= 0.45 and fin_conf < f_thr and not verified:
                pending_verification = True
                _pending_agent_time = fmt_range(stime, etime)
            if fin_conf >= f_thr and not verified:
                ctx = [
                    {
                        "speaker": c.get("speaker"),
                        "time": fmt_range(c.get("stime"), c.get("etime")),
                        "said": c.get("text"),
                    }
                    for c in utterances[max(0, i - 4) : i]
                ]
                violations.append({
                    "utterance_index": i,
                    "line": i + 1,
                    "speaker": "Agent",
                    "stime": stime,
                    "etime": etime,
                    "time": fmt_range(stime, etime),
                    "agent_said": text,
                    "category": "financial_before_verification",
                    "evidence": text,
                    "ml_confidence": round(fin_conf, 3),
                    "identity_was_verified_before": "No",
                    "conversation_before_violation": ctx,
                })
        elif spk == "Customer":
            if pending_verification and not verified:
                if float(v_probs[i][v_pos]) >= v_thr:
                    verified = True
                    pending_verification = False
                    verified_at = {
                        "agent_asked_at": _pending_agent_time,
                        "customer_replied_at": fmt_range(stime, etime),
                    }

    has_agent = bool(agent_incidents)
    has_customer = bool(customer_incidents)
    has_comp = bool(violations)
    approach_label = "ML (Pure MiniLM + Char-TFIDF + LogReg)"

    if not has_agent and not has_customer and not has_comp:
        return {"call_id": call_id, "status": "Clean — No violations found", "approach": approach_label}

    result = {
        "call_id": call_id,
        "status": "Flagged",
        "approach": approach_label,
        "violations_found": [],
    }
    if has_agent:
        result["violations_found"].append("Agent Profanity")
        result["agent_profanity"] = {"total_incidents": len(agent_incidents), "incidents": agent_incidents}
    if has_customer:
        result["violations_found"].append("Customer Profanity")
        result["customer_profanity"] = {"total_incidents": len(customer_incidents), "incidents": customer_incidents}
    if has_comp:
        result["violations_found"].append("Privacy and Compliance Breach")
        id_verified = (
            f"Verified at {verified_at['customer_replied_at']} (agent asked at {verified_at['agent_asked_at']})"
            if verified_at
            else "Identity was never verified in this call"
        )
        result["privacy_and_compliance"] = {
            "total_violations": len(violations),
            "identity_verified_at": id_verified,
            "violations": violations,
        }
    return result


def analyze_all_calls_ml(
    data_dir: str | Path = DATASET_DIR,
    allowed_ids: set[str] | None = None,
    profanity_threshold: float | None = None,
    financial_threshold: float | None = None,
) -> tuple[list[dict], dict]:
    all_results = []
    counts = {
        "total": 0, "clean": 0, "any": 0,
        "agent_prof": 0, "cust_prof": 0,
        "prof_only": 0, "comp_only": 0, "both": 0,
        "ids_agent": [], "ids_cust": [], "ids_comp": [],
        "ids_both": [], "ids_clean": [],
    }

    for json_file in _iter_call_files(Path(data_dir), allowed_ids):
        call_id = json_file.stem
        raw = json.loads(json_file.read_text(encoding="utf-8"))
        utterances = raw if isinstance(raw, list) else raw.get("utterances", [])
        result = analyze_call_ml(
            call_id,
            utterances,
            profanity_threshold=profanity_threshold,
            financial_threshold=financial_threshold,
        )
        all_results.append(result)
        counts["total"] += 1

        is_clean = result["status"].startswith("Clean")
        has_agent = "agent_profanity" in result
        has_cust = "customer_profanity" in result
        has_prof = has_agent or has_cust
        has_comp = "privacy_and_compliance" in result
        has_both = has_prof and has_comp

        if is_clean:
            counts["clean"] += 1
            counts["ids_clean"].append(call_id)
        else:
            counts["any"] += 1
        if has_agent:
            counts["agent_prof"] += 1
            counts["ids_agent"].append(call_id)
        if has_cust:
            counts["cust_prof"] += 1
            counts["ids_cust"].append(call_id)
        if has_prof and not has_comp:
            counts["prof_only"] += 1
        if has_comp and not has_prof:
            counts["comp_only"] += 1
            counts["ids_comp"].append(call_id)
        if has_both:
            counts["both"] += 1
            counts["ids_comp"].append(call_id)
            counts["ids_both"].append(call_id)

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
            "Agent used profanity": counts["ids_agent"],
            "Customer used profanity": counts["ids_cust"],
            "Privacy and compliance breach": counts["ids_comp"],
            "Both profanity and compliance breach": counts["ids_both"],
            "Clean": counts["ids_clean"],
        },
    }
    return all_results, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pure ML Call Analyzer (No Rule Fallback)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Train 3 ML classifiers strictly on split_train.csv")
    tr.add_argument("--split", default="splits/split_train.csv")
    tr.add_argument("--data", default="./dataset")

    rn = sub.add_parser("run", help="Run trained ML analyzer on dataset or split")
    rn.add_argument("--data", default="./dataset")
    rn.add_argument("--split", default=None)
    rn.add_argument("--out", default="results_all_calls_ml.json")
    rn.add_argument("--summary-out", default="results_summary_ml.json")

    args = ap.parse_args()
    if args.cmd == "train":
        metrics = train(split_csv=args.split, dataset_dir=args.data)
        print(json.dumps(metrics, indent=2))
    elif args.cmd == "run":
        allowed = None
        if args.split:
            with open(args.split, encoding="utf-8") as sf:
                allowed = {r["call_id"] for r in csv.DictReader(sf)}
        all_results, summary = analyze_all_calls_ml(data_dir=args.data, allowed_ids=allowed)
        Path(args.out).write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
        Path(args.summary_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        s = summary["overall_summary"]
        print(f"Done (Pure ML). {s['Total calls analyzed']} calls processed -> {args.out}")
        print(f"  Clean:              {s['Clean calls — no violations']}")
        print(f"  Agent profanity:    {s['Calls where agent used profanity']}")
        print(f"  Customer profanity: {s['Calls where customer used profanity']}")
        print(f"  Compliance breach:  {s['Calls with privacy and compliance breach only']}")
        print(f"  Both:               {s['Calls with both profanity and compliance breach']}")
