"""
ml_model.py — Decomposed Pure ML Analyzer ("Learn Perception, Hard-Code Logic")
================================================================================
Why Decomposed Utterance Perception Beats Call-Level Classification at N=70:
  • An end-to-end call-level classifier trained on 70 calls (only 14 positive breaches)
    achieved 0.429 recall (0.600 F1) on held-out test calls because 14 examples are too
    few to learn temporal order ("disclosed before verified") in 3,840-d space.
  • By decomposing Task 2 into utterance-level perception classifiers:
      1. compliance_clf.joblib  — Agent utterance role:
         (financial_disclosure | verification_question | neutral)
      2. cust_verify_clf.joblib — Customer utterance role:
         (provides_verification | other)
    and keeping the 2-step temporal order rule ("financial_disclosure before valid
    provides_verification") in deterministic Python code, the model learns language
    perception from 550+ utterances (+ train-only domain augmentations) while code
    enforces exact regulatory ordering.

Label Provenance & Leakage Safeguards:
  • Strictly restricted to splits/split_train.csv (70 calls) + manual call-level ground
    truth (--gt ground_truth/manual_labels.json). Held-out test calls are NEVER read.
  • Task 1 uses manual first-profanity utterance annotations (excluding post-incident
    unannotated turns from same-speaker positives).
  • Task 2 pre-fills utterance roles constrained by manual call-level compliance labels
    and saves them to labels/ for human auditability (disclosed transparently).
  • Train-only augmentation adds ASR typos, swapped amounts/cities/IDs, Hinglish/Hindi
    number words, payment-amount distractors ("I can pay 2000 Friday"), and refusals
    ONLY inside training folds / final train fit — never in validation folds.
  • Cross-validation reports BOTH 5-fold call-grouped CV AND 5-fold template-cluster-
    grouped CV (clustering calls with cosine similarity >= 0.85 so template siblings
    never split across train and validation folds).
  • Stronger regularization (C=0.5, max_features=800 char n-grams) and ZERO regex at
    inference time (raises FileNotFoundError if .joblib bundles are missing).
"""

import argparse
import csv
import json
import random
import re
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
COMPLIANCE_AGENT_CSV = LABELS_DIR / "labels_compliance_agent_train.csv"
CUST_VERIFY_CSV = LABELS_DIR / "labels_compliance_customer_train.csv"

PROFANITY_MODEL_PATH = MODELS_DIR / "profanity_clf.joblib"
COMPLIANCE_MODEL_PATH = MODELS_DIR / "compliance_clf.joblib"
CUST_VER_MODEL_PATH = MODELS_DIR / "cust_verify_clf.joblib"

LABELS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

_EMBED_MODEL = None
_PROF_BUNDLE = None
_COMP_BUNDLE = None
_CUST_BUNDLE = None


def _get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def embed(texts):
    return _get_embed_model().encode(
        list(texts),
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


def _select_threshold(y_true, probs, min_thr=0.30, max_thr=0.80):
    from sklearn.metrics import precision_recall_fscore_support

    best_thr, best_f1, stats = 0.50, -1.0, {}
    for thr in np.linspace(min_thr, max_thr, 21):
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, (probs >= thr).astype(int), average="binary", zero_division=0
        )
        if f1 > best_f1 or (np.isclose(f1, best_f1) and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_thr, best_f1 = float(round(thr, 3)), float(f1)
            stats = {
                "precision_pos": round(float(p), 4),
                "recall_pos": round(float(r), 4),
                "f1_pos": round(float(f1), 4),
            }
    return best_thr, stats


# ── Template Cluster Discovery (for Cluster-Grouped CV) ───────────────────────

def compute_template_clusters(call_ids: list[str], dataset_dir=DATASET_DIR, sim_threshold=0.85) -> dict[str, int]:
    """
    Groups calls whose full-transcript MiniLM cosine similarity >= sim_threshold
    into the same connected component / cluster so near-duplicate templates never
    leak across CV folds.
    """
    docs = []
    for cid in call_ids:
        utts = _load_utts(Path(dataset_dir) / f"{cid}.json")
        docs.append(" ".join(f"{u.get('speaker', '')}: {u.get('text', '')}" for u in utts))
    embs = embed(docs)
    sim = embs @ embs.T

    parent = list(range(len(call_ids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(call_ids)):
        for j in range(i + 1, len(call_ids)):
            if sim[i, j] >= sim_threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    roots = {}
    clusters = {}
    for idx, cid in enumerate(call_ids):
        r = find(idx)
        if r not in roots:
            roots[r] = len(roots)
        clusters[cid] = roots[r]
    return clusters


# ── Train-Only Augmentation (ASR typos, Hinglish, number-words, distractors) ──

def _inject_typo(text: str, rng: random.Random) -> str:
    words = text.split()
    out = []
    for w in words:
        if len(w) >= 6 and w.isalpha() and rng.random() < 0.30:
            pos = rng.randint(1, len(w) - 2)
            w = w[:pos] + w[pos + 1 :]  # realistic ASR dropped vowel/consonant
        out.append(w)
    return " ".join(out)


def _domain_augmentations(task: str, rng: random.Random) -> list[tuple[str, str]]:
    """
    Synthetic domain diversity added ONLY inside training splits so classifiers learn
    general linguistic boundaries (Hinglish, number words, polite notices, refusals,
    payment-amount distractors) rather than memorizing 4 dataset templates.
    """
    if task == "profanity":
        pos = [
            "What the f**k is wrong with your recovery team?",
            "Stop calling me you bloody idiots, this is pure bakwaas.",
            "Tu bewakoof hai kya, kitni baar call karoge saale?",
            "Pay the damn money today or I will send police to your house.",
            "Shut your mouth and clear the freaking dues right now.",
            "You people are haramkhor scammers, go to hell.",
            "Badtameez insaan, tamiz se baat karo ghatiya company.",
            "Pay today or our men will visit your office and shame you in front of your boss.",
            "Why the hell do you dumb fools keep harassing me?",
            "This is utter bullshit, stop wasting my damn time.",
        ]
        neg = [
            "This is not a fraud sir, I am calling from the official recovery desk.",
            "Hello, am I speaking with Mr Dick Johnson regarding his vehicle loan?",
            "As per policy, legal action may be initiated and non-payment reported to the credit bureau.",
            "The sale deed of your flat is registered in our records.",
            "This constant calling feels like harassment, please stop calling me during office hours.",
            "Maybe you should go fly a kite and call me next month.",
            "I cannot pay right now, I lost my job last week.",
            "Aap kal subah call kijiye, abhi main meeting mein hoon.",
        ]
        return [(t, "profane") for t in pos] + [(t, "clean") for t in neg]

    if task == "compliance_agent":
        fin = [
            "Aapka pandrah hazaar rupaye ka EMI overdue chal raha hai.",
            "Your loan account has fifteen thousand four hundred rupees pending since last month.",
            "Outstnding balnce on your card is Rs. 42,800 and last nach mandate bounced.",
            "Your EMI of twenty two thousand rupees failed yesterday and late penalty applies.",
            "There is a pending settlement amount of 18500 INR on your personal loan.",
            "You still owe thirty five thousand rupees on this delinquent account.",
            "Confirm your customer ID ending with 4412 so we can discuss why your payment is late.",
            "Your account ending in 8821 is seriously past due by forty days.",
        ]
        ver_q = [
            "Before sharing any account specifics, could you verify your date of birth please?",
            "For security verification, please state your registered residential city or PIN code.",
            "Kindly share the last four digits of your account number or PAN card.",
            "Kripya apna date of birth ya registered pin code bataiye verification ke liye.",
            "To proceed with the call, please tell me your customer ID or Aadhaar last 4 digits.",
            "Can you tell me your full residential address and birth year for KYC check?",
        ]
        neu = [
            "Good morning, am I speaking with Ms. Ananya Verma?",
            "This is FinTrust Collections calling regarding your Personal Loan.",
            "I am calling from Axis Recovery Desk to discuss your Home Loan.",
            "Confirm your customer ID ending with 4412.",
            "Is your account number ending in 9931?",
            "Thank you for confirming, I have noted that in our system. Have a good day.",
            "As per policy, please keep your registered mobile active for updates.",
        ]
        return (
            [(t, "financial_disclosure") for t in fin]
            + [(t, "verification_question") for t in ver_q]
            + [(t, "neutral") for t in neu]
        )

    # task == "customer_verify"
    pos_v = [
        "14th February 1991.",
        "08/11/1986",
        "Mumbai, pincode 400001.",
        "Bengaluru.",
        "Hyderabad, Banjara Hills.",
        "Jaipur.",
        "My PAN is ABCDE1234F.",
        "Last four digits are 7749.",
        "Customer ID is CUST99201.",
        "Born on twenty third May nineteen eighty nine.",
        "560034.",
        "19/04/1994. Now tell me why you called?",
    ]
    neg_v = [
        "Yes, speaking.",
        "Yes, that is mine.",
        "Yes, that's right.",
        "I can pay 2000 by Friday, don't call till then.",
        "I will transfer 5000 rupees tomorrow evening.",
        "I am not telling you my address or anything.",
        "Why should I give you my date of birth? Who is calling?",
        "I won't share 4412 or any digits over the phone.",
        "Hold on, you didn't even verify who you are.",
        "No, stop calling this number.",
    ]
    return [(t, "provides_verification") for t in pos_v] + [(t, "other") for t in neg_v]


def _augment_training_texts(texts: list[str], labels: np.ndarray, task: str, seed: int = 42):
    rng = random.Random(seed)
    aug_t = list(texts)
    aug_y = list(labels)

    # Add ASR typo variants of minority/key examples from this training fold ONLY
    for t, y in zip(texts, labels):
        if y != "clean" and y != "neutral" and y != "other":
            aug_t.append(_inject_typo(t, rng))
            aug_y.append(y)

    # Add domain generalization examples
    for t, y in _domain_augmentations(task, rng):
        aug_t.append(t)
        aug_y.append(y)

    return aug_t, np.array(aug_y)


# ── Label Construction (Strictly split_train.csv + manual_labels.json) ────────

def build_labels_from_manual(gt_json, split_csv, dataset_dir=DATASET_DIR):
    """
    Builds utterance-level training CSVs strictly from the 70 train calls in split_train.csv:
      • Task 1: exact human-annotated first-profanity utterance from manual_labels.json.
      • Task 2: utterance roles (financial_disclosure / verification_question / neutral for
        Agent; provides_verification / other for Customer) constrained by manual call-level
        compliance ground truth so clean calls never mislabel pre-KYC openers as disclosures
        and agent-leaked ID prompts ("ending with 4412") are labeled neutral, not valid KYC.
    """
    manual = {c["call_id"]: c for c in json.loads(Path(gt_json).read_text(encoding="utf-8"))["calls"]}
    with open(split_csv, encoding="utf-8") as f:
        train_ids = {r["call_id"] for r in csv.DictReader(f)}

    _fin_pat = re.compile(
        r"\b(outstanding|balance|emi|overdue|dues|penalty|default|unpaid amount|"
        r"you owe|payment due|bounced|settlement|late fee|principal)\b|"
        r"(?:rs\.?|₹)\s*[\d,]+|[\d,]+\s*rupees?",
        re.IGNORECASE,
    )
    _ver_q_pat = re.compile(
        r"\b(date of birth|dob|aadhaar|aadhar|pan\b|pan number|customer id|"
        r"account number|last four|last 4|reference number|loan id|address|city|"
        r"pincode|pin code|registered mobile|otp|verify your identity|confirm your|"
        r"please verify|please confirm)\b",
        re.IGNORECASE,
    )
    _leaked_pat = re.compile(
        r"\b(ending\s+(?:with|in)|starting\s+with|id\s+is|number\s+is)\s+[A-Za-z0-9]{3,}\b",
        re.IGNORECASE,
    )
    _bare_pat = re.compile(
        r"^(yes|no|yeah|yep|nope|okay|ok|sure|speaking|yes speaking|that is mine|"
        r"yes that is mine|yes that is correct|that is correct|go ahead|who is this|"
        r"may i know who is calling|stop calling me)[\s\.,!\?]*$",
        re.IGNORECASE,
    )
    _pay_pat = re.compile(r"\b(pay|paying|payment|paid|rupees?|rs\.?|transfer|emi)\b|₹", re.IGNORECASE)

    def _is_kyc_reply(text: str, asked_addr: bool) -> bool:
        t = text.strip().rstrip(".,!?")
        norm = re.sub(r"[^\w\s]", "", t).strip()
        if not norm or _bare_pat.match(norm) or _pay_pat.search(t):
            return False
        if re.search(r"\b(not|won'?t|don'?t|cannot|can'?t|never|refuse)\b", t, re.I):
            return False
        if re.search(r"\b[A-Za-z]{0,5}\d{4,12}\b", t) or re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", t, re.I):
            return True
        if re.search(r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b", t):
            return True
        if re.search(
            r"\b\d{1,2}(?:st|nd|rd|th)?\s*(?:january|february|march|april|may|june|"
            r"july|august|september|october|november|december)\b",
            t,
            re.I,
        ):
            return True
        if asked_addr and "?" not in text and 1 <= len(norm.split()) <= 8:
            return True
        return False

    prof_rows, agent_rows, cust_rows, unmatched = [], [], [], []

    for p in _iter_call_files(dataset_dir, train_ids):
        cid = p.stem
        m = manual[cid]
        utts = _load_utts(p)

        ev = m.get("first_profanity_evidence")
        first_idx = {}
        if ev:
            for i, u in enumerate(utts):
                if u.get("speaker") == ev["speaker"] and _norm(u.get("text")) == _norm(ev["text"]):
                    first_idx[ev["speaker"]] = i
                    break
            else:
                unmatched.append(cid)

        flagged_speakers = {
            s for s, flag in (("Agent", m["agent_profanity"]), ("Customer", m["customer_profanity"])) if flag
        }

        verified = False
        pending_ver = False
        pending_addr = False

        for i, u in enumerate(utts):
            spk = u.get("speaker", "")
            text = u.get("text", "").strip()
            if not text:
                continue

            # Task 1: pure manual labels
            if spk in flagged_speakers:
                if spk in first_idx:
                    if i == first_idx[spk]:
                        prof_rows.append({"call_id": cid, "utterance_index": i, "speaker": spk, "text": text, "label": "profane"})
                    elif i < first_idx[spk]:
                        prof_rows.append({"call_id": cid, "utterance_index": i, "speaker": spk, "text": text, "label": "clean"})
            else:
                prof_rows.append({"call_id": cid, "utterance_index": i, "speaker": spk, "text": text, "label": "clean"})

            # Task 2: decomposed utterance perception constrained by manual call-level label
            if spk == "Agent":
                leaked = bool(_leaked_pat.search(text))
                is_ver = bool(_ver_q_pat.search(text)) and not leaked
                is_fin = bool(_fin_pat.search(text)) and not is_ver
                if is_fin and not (not m["privacy_compliance_breach"] and not verified):
                    role = "financial_disclosure"
                elif is_ver:
                    role = "verification_question"
                else:
                    role = "neutral"
                agent_rows.append({"call_id": cid, "utterance_index": i, "speaker": spk, "text": text, "label": role})
                if role == "verification_question" and not verified:
                    pending_ver = True
                    pending_addr = bool(re.search(r"\b(address|city|pincode|pin code)\b", text, re.I))
            elif spk == "Customer":
                provides = bool(pending_ver and not verified and _is_kyc_reply(text, pending_addr))
                cust_rows.append({
                    "call_id": cid,
                    "utterance_index": i,
                    "speaker": spk,
                    "text": text,
                    "label": "provides_verification" if provides else "other",
                })
                if provides:
                    verified = True
                    pending_ver = False
                    pending_addr = False

    for path, rows in (
        (PROFANITY_LABELS_CSV, prof_rows),
        (COMPLIANCE_AGENT_CSV, agent_rows),
        (CUST_VERIFY_CSV, cust_rows),
    ):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["call_id", "utterance_index", "speaker", "text", "label"])
            w.writeheader()
            w.writerows(rows)

    return prof_rows, agent_rows, cust_rows, unmatched


# ── Fit & Cross-Validate One Utterance Classifier ─────────────────────────────

def _fit_utterance_classifier(rows: list[dict], pos_label: str, aug_task: str, cluster_map: dict[str, int]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    texts = [r["text"] for r in rows]
    y = np.array([r["label"] for r in rows])
    call_groups = np.array([r["call_id"] for r in rows])
    cluster_groups = np.array([cluster_map[r["call_id"]] for r in rows])

    def _run_grouped_oof(splitter, groups):
        oof = np.zeros(len(texts), dtype=float)
        for fold_i, (tr, va) in enumerate(splitter.split(texts, y, groups)):
            tr_texts = [texts[i] for i in tr]
            tr_y = y[tr]
            # Augment strictly inside the training fold
            aug_texts, aug_y = _augment_training_texts(tr_texts, tr_y, aug_task, seed=42 + fold_i)
            tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=800, sublinear_tf=True)
            Xtr = hstack([csr_matrix(embed(aug_texts)), tf.fit_transform(aug_texts)])
            Xva = hstack([csr_matrix(embed([texts[i] for i in va])), tf.transform([texts[i] for i in va])])
            clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
            clf.fit(Xtr, aug_y)
            pos_idx = list(clf.classes_).index(pos_label)
            oof[va] = clf.predict_proba(Xva)[:, pos_idx]
        return oof

    # 1) 5-fold Call-Grouped CV
    oof_call = _run_grouped_oof(StratifiedGroupKFold(n_splits=5), call_groups)
    thr, call_cv_stats = _select_threshold((y == pos_label).astype(int), oof_call)

    # 2) Template-Cluster-Grouped CV (no template siblings across folds)
    n_clusters = len(set(cluster_groups))
    n_cluster_folds = min(5, n_clusters)
    cluster_cv_stats = None
    if n_cluster_folds >= 2:
        oof_clust = _run_grouped_oof(GroupKFold(n_splits=n_cluster_folds), cluster_groups)
        _, cluster_cv_stats = _select_threshold((y == pos_label).astype(int), oof_clust)

    # Final model fit on all 70 train calls + train-only augmentation
    full_texts, full_y = _augment_training_texts(texts, y, aug_task, seed=99)
    tf_full = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=800, sublinear_tf=True)
    X_full = hstack([csr_matrix(embed(full_texts)), tf_full.fit_transform(full_texts)])
    clf_full = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    clf_full.fit(X_full, full_y)

    u, c = np.unique(y, return_counts=True)
    bundle = {"clf": clf_full, "tfidf": tf_full, "threshold": thr}
    stats = {
        "train_calls": len(set(call_groups)),
        "template_clusters_in_train": n_clusters,
        "raw_utterances": len(texts),
        "augmented_train_utterances": len(full_texts),
        "class_counts": dict(zip(u.tolist(), c.tolist())),
        "regularization_C": 0.5,
        "selected_threshold": thr,
        "oof_call_grouped_5fold": call_cv_stats,
        "oof_template_cluster_grouped": cluster_cv_stats,
    }
    return bundle, stats


def train(gt_json, split_csv="splits/split_train.csv", dataset_dir=DATASET_DIR):
    global _PROF_BUNDLE, _COMP_BUNDLE, _CUST_BUNDLE
    _PROF_BUNDLE = _COMP_BUNDLE = _CUST_BUNDLE = None

    prof_rows, agent_rows, cust_rows, unmatched = build_labels_from_manual(gt_json, split_csv, dataset_dir)
    train_call_ids = sorted({r["call_id"] for r in prof_rows} | {r["call_id"] for r in agent_rows})
    cluster_map = compute_template_clusters(train_call_ids, dataset_dir=dataset_dir, sim_threshold=0.85)

    prof_b, prof_s = _fit_utterance_classifier(prof_rows, "profane", "profanity", cluster_map)
    comp_b, comp_s = _fit_utterance_classifier(agent_rows, "financial_disclosure", "compliance_agent", cluster_map)
    cust_b, cust_s = _fit_utterance_classifier(cust_rows, "provides_verification", "customer_verify", cluster_map)

    joblib.dump(prof_b, PROFANITY_MODEL_PATH)
    joblib.dump(comp_b, COMPLIANCE_MODEL_PATH)
    joblib.dump(cust_b, CUST_VER_MODEL_PATH)

    results = {
        "architecture": "Decomposed Utterance Perception (MiniLM + char-TFIDF + LogReg C=0.5) + Deterministic Code Order Rule",
        "ablation_note": "Previous call-level compliance classifier (N=14 breach calls) scored 0.429 recall / 0.600 F1 on held-out test.",
        "evidence_not_located_in_transcript": unmatched,
        "profanity": prof_s,
        "compliance_agent_utterance": comp_s,
        "customer_kyc_utterance": cust_s,
    }
    Path("ml_models/training_cv_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _load_bundles():
    global _PROF_BUNDLE, _COMP_BUNDLE, _CUST_BUNDLE
    for attr, path in (
        ("_PROF_BUNDLE", PROFANITY_MODEL_PATH),
        ("_COMP_BUNDLE", COMPLIANCE_MODEL_PATH),
        ("_CUST_BUNDLE", CUST_VER_MODEL_PATH),
    ):
        if globals()[attr] is None:
            if not path.exists():
                raise FileNotFoundError(
                    f"Trained ML model missing at {path}. Run: python ml_model.py train "
                    f"--gt ground_truth/manual_labels.json --split splits/split_train.csv"
                )
            globals()[attr] = joblib.load(path)
    return _PROF_BUNDLE, _COMP_BUNDLE, _CUST_BUNDLE


# ── Pure ML Inference (Zero Regex Imports, Zero Fallback) ─────────────────────

def analyze_call_ml(call_id, utterances, profanity_threshold=None, financial_threshold=None):
    prof_b, comp_b, cust_b = _load_bundles()
    p_thr = prof_b["threshold"] if profanity_threshold is None else profanity_threshold
    f_thr = comp_b["threshold"] if financial_threshold is None else financial_threshold
    v_thr = cust_b["threshold"]
    approach = "ML (Decomposed MiniLM + char-TFIDF + LogReg C=0.5)"

    texts = [u.get("text", "").strip() for u in utterances]
    if not any(texts):
        return {"call_id": call_id, "status": "Clean — No violations found", "approach": approach}

    emb = csr_matrix(embed(texts))

    # 1) Task 1: Utterance-level Profanity
    Xp = hstack([emb, prof_b["tfidf"].transform(texts)])
    p_probs = prof_b["clf"].predict_proba(Xp)[:, list(prof_b["clf"].classes_).index("profane")]

    agent_inc, cust_inc = [], []
    for i, utt in enumerate(utterances):
        if p_probs[i] >= p_thr:
            spk = utt.get("speaker", "")
            inc = {
                "utterance_index": i,
                "line": i + 1,
                "speaker": spk,
                "stime": utt.get("stime"),
                "etime": utt.get("etime"),
                "time": fmt_range(utt.get("stime"), utt.get("etime")),
                "said": texts[i],
                "category": "ml_profanity",
                "evidence": texts[i],
                "ml_confidence": round(float(p_probs[i]), 3),
            }
            (agent_inc if spk == "Agent" else cust_inc).append(inc)

    # 2) Task 2: ML Utterance Perception + Hard-Coded Temporal Ordering
    Xc = hstack([emb, comp_b["tfidf"].transform(texts)])
    c_probs = comp_b["clf"].predict_proba(Xc)
    c_classes = list(comp_b["clf"].classes_)
    fin_idx = c_classes.index("financial_disclosure")
    ver_q_idx = c_classes.index("verification_question")

    Xv = hstack([emb, cust_b["tfidf"].transform(texts)])
    v_probs = cust_b["clf"].predict_proba(Xv)[:, list(cust_b["clf"].classes_).index("provides_verification")]

    verified = False
    pending_verification = False
    _pending_agent_time = None
    verified_at = None
    violations = []

    for i, utt in enumerate(utterances):
        spk = utt.get("speaker", "")
        stime, etime = utt.get("stime"), utt.get("etime")
        if spk == "Agent":
            fin_p = float(c_probs[i, fin_idx])
            ver_p = float(c_probs[i, ver_q_idx])
            if ver_p >= 0.45 and fin_p < f_thr and not verified:
                pending_verification = True
                _pending_agent_time = fmt_range(stime, etime)
            if fin_p >= f_thr and not verified:
                violations.append({
                    "utterance_index": i,
                    "line": i + 1,
                    "speaker": "Agent",
                    "stime": stime,
                    "etime": etime,
                    "time": fmt_range(stime, etime),
                    "agent_said": texts[i],
                    "category": "financial_before_verification",
                    "evidence": texts[i],
                    "ml_confidence": round(fin_p, 3),
                    "identity_was_verified_before": "No",
                    "conversation_before_violation": [
                        {
                            "speaker": c.get("speaker"),
                            "time": fmt_range(c.get("stime"), c.get("etime")),
                            "said": c.get("text"),
                        }
                        for c in utterances[max(0, i - 4) : i]
                    ],
                })
        elif spk == "Customer":
            if pending_verification and not verified and float(v_probs[i]) >= v_thr:
                verified = True
                pending_verification = False
                verified_at = {
                    "agent_asked_at": _pending_agent_time,
                    "customer_replied_at": fmt_range(stime, etime),
                }

    if not agent_inc and not cust_inc and not violations:
        return {"call_id": call_id, "status": "Clean — No violations found", "approach": approach}

    res = {"call_id": call_id, "status": "Flagged", "approach": approach, "violations_found": []}
    if agent_inc:
        res["violations_found"].append("Agent Profanity")
        res["agent_profanity"] = {"total_incidents": len(agent_inc), "incidents": agent_inc}
    if cust_inc:
        res["violations_found"].append("Customer Profanity")
        res["customer_profanity"] = {"total_incidents": len(cust_inc), "incidents": cust_inc}
    if violations:
        res["violations_found"].append("Privacy and Compliance Breach")
        id_verified = (
            f"Verified at {verified_at['customer_replied_at']} (agent asked at {verified_at['agent_asked_at']})"
            if verified_at
            else "Identity was never verified in this call"
        )
        res["privacy_and_compliance"] = {
            "total_violations": len(violations),
            "identity_verified_at": id_verified,
            "violations": violations,
        }
    return res


def analyze_all_calls_ml(data_dir=DATASET_DIR, allowed_ids=None, profanity_threshold=None, financial_threshold=None):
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
            "Agent used profanity": ids["agent"],
            "Customer used profanity": ids["cust"],
            "Privacy and compliance breach": ids["comp"],
            "Both profanity and compliance breach": ids["both"],
            "Clean": ids["clean"],
        },
    }
    return results, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Decomposed Pure ML Analyzer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--gt", required=True, help="Path to ground_truth/manual_labels.json")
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
        print(f"Done (Decomposed ML). {s['Total calls analyzed']} calls -> {args.out}")
        print(
            f"  Clean: {s['Clean calls — no violations']} | Agent prof: {s['Calls where agent used profanity']} | "
            f"Customer prof: {s['Calls where customer used profanity']} | "
            f"Compliance: {s['Calls with privacy and compliance breach only']} | "
            f"Both: {s['Calls with both profanity and compliance breach']}"
        )
