"""
ML Analyzer — Loan Collection Call Profanity & Compliance Detection
====================================================================

MODEL CHOICE: sentence-transformers/all-MiniLM-L6-v2 + LogisticRegression
---------------------------------------------------------------------------
WHY THIS STACK:
  • all-MiniLM-L6-v2 produces 384-dim semantic embeddings that capture
    meaning beyond keywords ("your company is running a robbery" ≈ abusive
    even though no profanity word appears).
  • LogisticRegression gives calibrated probability outputs → real confidence
    scores, not just binary flags.
  • class_weight='balanced' handles natural class imbalance (more clean than
    profane utterances) without oversampling.
  • StratifiedKFold cross-validation gives honest metrics even on small
    annotated datasets (works with as few as 30 labeled samples per class).
  • One 80MB model loaded once, two lightweight classifiers on top — fast
    inference (~5ms per utterance after embedding).

WHY NOT BART-MNLI (zero-shot NLI):
  • 400MB model vs 80MB MiniLM.
  • 200ms/utterance vs 5ms after embedding.
  • Zero-shot confidence scores are NOT calibrated — 0.9 doesn't mean 90%
    accurate. LogReg probabilities are calibrated by design.
  • With even 50 labeled examples, supervised LogReg beats zero-shot BART
    on domain-specific text (Indian loan collections).

WORKFLOW:
  1. Run bootstrap_labels() once — reads your JSON call files, runs the
     rule-based system, and writes pre-filled CSV label templates.
  2. Open the CSVs, review/correct the `your_label` column (this is your
     manual annotation step — only fix what the rule-based got wrong).
  3. Run train() — embeds all labeled utterances, trains both classifiers,
     saves models to disk, prints cross-validation metrics.
  4. Run predict_call() on any new call — loads saved models, returns
     structured results with confidence scores.

INSTALL:
  pip install sentence-transformers scikit-learn joblib
"""

import csv
import json
import os
import re
import warnings
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

# ── Lazy import: sentence-transformers (heavy, only loaded when needed) ────────
_EMBED_MODEL = None

def _get_embed_model():
    """Load all-MiniLM-L6-v2 once and cache it."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("[ML] Loading all-MiniLM-L6-v2 (first run downloads ~80MB)...")
            _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
            print("[ML] Model loaded.")
        except ImportError:
            raise ImportError(
                "\n[ML] sentence-transformers not installed.\n"
                "     Run: pip install sentence-transformers\n"
            )
    return _EMBED_MODEL


def embed(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings using all-MiniLM-L6-v2.
    Returns shape (n, 384) float32 array.
    """
    model = _get_embed_model()
    return model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,   # unit vectors → cosine = dot product
    )


# ── Paths ──────────────────────────────────────────────────────────────────────

LABELS_DIR   = Path("./labels")
MODELS_DIR   = Path("./ml_models")
DATASET_DIR  = Path("./dataset")

PROFANITY_LABELS_CSV   = LABELS_DIR / "labels_profanity.csv"
COMPLIANCE_LABELS_CSV  = LABELS_DIR / "labels_compliance.csv"
PROFANITY_MODEL_PATH   = MODELS_DIR / "profanity_clf.joblib"
COMPLIANCE_MODEL_PATH  = MODELS_DIR / "compliance_clf.joblib"

LABELS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# ── Rule-based helpers for bootstrap labeling ─────────────────────────────────
# (Minimal versions — bootstrap only. Full rule-based is in analyzer_v2.py)

_RB_PROFANITY = re.compile(
    r'\b(fuck|shit|ass|bitch|bastard|idiot|stupid|fool|moron|dumb|'
    r'scammer|fraud|fraudster|cheat|cheater|liar|thief|jerk|loser|'
    r'deadbeat|lowlife|useless|worthless|pathetic|shut up|drop dead|'
    r'go fly a kite|crap|damn fool|bloody idiot|jackass|prick|'
    r'bakwaas|bewakoof|saala|kamina|haramkhor|chutiya|nikamma)\b',
    re.IGNORECASE
)
_RB_THREATENING = re.compile(
    r'\b(will sue|legal action|send police|arrest you|blacklist you|'
    r'destroy your credit|visit your house|tell your family|call your boss|'
    r'you will regret|file an fir|fir against)\b',
    re.IGNORECASE
)
_RB_FINANCIAL = re.compile(
    r'\b(outstanding|balance|emi|overdue|dues|penalty|default|'
    r'rupees|payment due|bounced|settlement|late fee|principal)\b|'
    r'(?:rs\.?|₹)\s*[\d,]+|[\d,]+\s*rupees?',
    re.IGNORECASE
)
_RB_VERIFICATION = re.compile(
    r'\b(date of birth|dob|aadhaar|aadhar|pan\b|pan number|'
    r'account number|last four|last 4|reference number|loan id|'
    r'registered mobile|otp|verify your|confirm your|please verify|'
    r'please confirm|before we proceed|for verification)\b',
    re.IGNORECASE
)


def _rb_profanity_label(text: str) -> str:
    if _RB_PROFANITY.search(text) or _RB_THREATENING.search(text):
        return "profane"
    return "clean"


def _rb_compliance_label(text: str) -> str:
    is_fin  = bool(_RB_FINANCIAL.search(text))
    is_ver  = bool(_RB_VERIFICATION.search(text))
    if is_fin and not is_ver:
        return "financial_disclosure"
    if is_ver:
        return "verification_question"
    return "neutral"


# ── Bootstrap: generate pre-filled label CSVs from rule-based output ──────────

def bootstrap_labels(dataset_dir: str | Path = DATASET_DIR, overwrite: bool = False):
    """
    Read all call JSON files, run the rule-based system to suggest labels,
    write two CSV files for manual review.

    After running this:
      1. Open labels/labels_profanity.csv
         → Change `your_label` where the rule-based was wrong (clean ↔ profane)
      2. Open labels/labels_compliance.csv
         → Change `your_label` where needed (financial_disclosure /
           verification_question / neutral)
      3. Run train() when you have enough corrected rows.

    Parameters
    ----------
    dataset_dir : path to folder containing call_XXXX.json files
    overwrite   : if False, skip files that already exist
    """
    dataset_dir = Path(dataset_dir)

    if not overwrite:
        if PROFANITY_LABELS_CSV.exists() and COMPLIANCE_LABELS_CSV.exists():
            print("[Bootstrap] Label CSVs already exist. Pass overwrite=True to regenerate.")
            return

    prof_rows  = []
    comp_rows  = []

    for json_file in sorted(dataset_dir.glob("call_*.json")):
        call_id = json_file.stem
        with open(json_file, encoding="utf-8") as f:
            raw = json.load(f)
        utterances = raw if isinstance(raw, list) else raw.get("utterances", [])

        for idx, utt in enumerate(utterances):
            speaker = utt.get("speaker", "")
            text    = utt.get("text", "").strip()
            if not text:
                continue

            # Profanity: all speakers
            rb_prof = _rb_profanity_label(text)
            prof_rows.append({
                "call_id":          call_id,
                "utterance_index":  idx,
                "speaker":          speaker,
                "text":             text,
                "rb_suggested":     rb_prof,
                "your_label":       rb_prof,   # pre-filled; human corrects
            })

            # Compliance: agent utterances only
            if speaker == "Agent":
                rb_comp = _rb_compliance_label(text)
                comp_rows.append({
                    "call_id":          call_id,
                    "utterance_index":  idx,
                    "speaker":          speaker,
                    "text":             text,
                    "rb_suggested":     rb_comp,
                    "your_label":       rb_comp,
                })

    # Write profanity CSV
    with open(PROFANITY_LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "call_id", "utterance_index", "speaker", "text",
            "rb_suggested", "your_label",
        ])
        w.writeheader()
        w.writerows(prof_rows)

    # Write compliance CSV
    with open(COMPLIANCE_LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "call_id", "utterance_index", "speaker", "text",
            "rb_suggested", "your_label",
        ])
        w.writeheader()
        w.writerows(comp_rows)

    print(f"[Bootstrap] Written {len(prof_rows)} profanity rows  → {PROFANITY_LABELS_CSV}")
    print(f"[Bootstrap] Written {len(comp_rows)} compliance rows → {COMPLIANCE_LABELS_CSV}")
    print()
    print("[Bootstrap] NEXT STEPS:")
    print("  1. Open both CSVs. The 'your_label' column is pre-filled by rule-based.")
    print("  2. Read each utterance and correct 'your_label' where the rule-based was wrong.")
    print("     Profanity values:   profane | clean")
    print("     Compliance values:  financial_disclosure | verification_question | neutral")
    print("  3. You do NOT need to label every row — focus on ones where rb_suggested")
    print("     looks wrong. The rest are trusted as correct.")
    print("  4. When done, run: train()")


# ── Load labeled CSV into (texts, labels) ─────────────────────────────────────

def _load_labels(csv_path: Path) -> tuple[list[str], list[str], list[dict]]:
    """
    Returns (texts, labels, rows).
    Skips rows where your_label is empty or '?'.
    """
    texts, labels, rows = [], [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = row["your_label"].strip()
            if not label or label == "?":
                continue
            texts.append(row["text"])
            labels.append(label)
            rows.append(row)
    return texts, labels, rows


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    min_samples_per_class: int = 10,
    cv_folds: int = 5,
) -> dict:
    """
    Train both classifiers (profanity + compliance) from labeled CSVs.
    Saves models to ml_models/. Returns dict with CV metrics for both tasks.

    Parameters
    ----------
    min_samples_per_class : minimum labeled examples required per class
                            before training proceeds
    cv_folds              : number of StratifiedKFold folds for CV metrics
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.metrics import classification_report
    from sklearn.preprocessing import LabelEncoder

    results = {}

    # ── Task 1: Profanity ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("TASK 1 — PROFANITY CLASSIFIER")
    print("="*60)

    if not PROFANITY_LABELS_CSV.exists():
        print("[Train] labels_profanity.csv not found. Run bootstrap_labels() first.")
    else:
        texts_p, labels_p, _ = _load_labels(PROFANITY_LABELS_CSV)
        unique_p, counts_p   = np.unique(labels_p, return_counts=True)
        print(f"[Train] Loaded {len(texts_p)} labeled utterances: {dict(zip(unique_p, counts_p))}")

        # Check minimum samples
        can_train_p = all(c >= min_samples_per_class for c in counts_p)
        if not can_train_p:
            print(f"[Train] WARNING: Need at least {min_samples_per_class} samples per class.")
            print(f"[Train] Current counts: {dict(zip(unique_p, counts_p))}")
            print(f"[Train] Skipping profanity training. Keep labeling and re-run.")
        else:
            print(f"[Train] Embedding {len(texts_p)} utterances...")
            X_p = embed(texts_p)
            y_p = np.array(labels_p)

            clf_p = LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                multi_class="auto",
                random_state=42,
            )

            # Cross-validation — honest estimate, same data used for final model
            actual_folds_p = min(cv_folds, min(counts_p))
            skf = StratifiedKFold(n_splits=actual_folds_p, shuffle=True, random_state=42)
            cv_p = cross_validate(
                clf_p, X_p, y_p,
                cv=skf,
                scoring=["precision_weighted", "recall_weighted", "f1_weighted"],
                return_train_score=False,
            )

            print(f"\n[CV — {actual_folds_p}-fold StratifiedKFold]")
            print(f"  Precision : {cv_p['test_precision_weighted'].mean():.3f} ± {cv_p['test_precision_weighted'].std():.3f}")
            print(f"  Recall    : {cv_p['test_recall_weighted'].mean():.3f} ± {cv_p['test_recall_weighted'].std():.3f}")
            print(f"  F1        : {cv_p['test_f1_weighted'].mean():.3f} ± {cv_p['test_f1_weighted'].std():.3f}")

            # Train final model on all data
            clf_p.fit(X_p, y_p)
            joblib.dump(clf_p, PROFANITY_MODEL_PATH)
            print(f"\n[Train] Profanity model saved → {PROFANITY_MODEL_PATH}")

            # Per-class breakdown
            y_pred_p = clf_p.predict(X_p)
            print("\n[Train-set classification report — for reference only, NOT test metrics]")
            print(classification_report(y_p, y_pred_p, zero_division=0))

            results["profanity"] = {
                "n_samples":       len(texts_p),
                "class_counts":    dict(zip(unique_p.tolist(), counts_p.tolist())),
                "cv_folds":        actual_folds_p,
                "precision_mean":  round(float(cv_p["test_precision_weighted"].mean()), 4),
                "recall_mean":     round(float(cv_p["test_recall_weighted"].mean()), 4),
                "f1_mean":         round(float(cv_p["test_f1_weighted"].mean()), 4),
                "f1_std":          round(float(cv_p["test_f1_weighted"].std()), 4),
            }

    # ── Task 2: Compliance ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("TASK 2 — COMPLIANCE UTTERANCE CLASSIFIER")
    print("="*60)

    if not COMPLIANCE_LABELS_CSV.exists():
        print("[Train] labels_compliance.csv not found. Run bootstrap_labels() first.")
    else:
        texts_c, labels_c, _ = _load_labels(COMPLIANCE_LABELS_CSV)
        unique_c, counts_c   = np.unique(labels_c, return_counts=True)
        print(f"[Train] Loaded {len(texts_c)} labeled agent utterances: {dict(zip(unique_c, counts_c))}")

        can_train_c = all(c >= min_samples_per_class for c in counts_c)
        if not can_train_c:
            print(f"[Train] WARNING: Need at least {min_samples_per_class} samples per class.")
            print(f"[Train] Current counts: {dict(zip(unique_c, counts_c))}")
            print(f"[Train] Skipping compliance training. Keep labeling and re-run.")
        else:
            print(f"[Train] Embedding {len(texts_c)} utterances...")
            X_c = embed(texts_c)
            y_c = np.array(labels_c)

            clf_c = LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                multi_class="multinomial",
                random_state=42,
            )

            actual_folds_c = min(cv_folds, min(counts_c))
            skf = StratifiedKFold(n_splits=actual_folds_c, shuffle=True, random_state=42)
            cv_c = cross_validate(
                clf_c, X_c, y_c,
                cv=skf,
                scoring=["precision_weighted", "recall_weighted", "f1_weighted"],
                return_train_score=False,
            )

            print(f"\n[CV — {actual_folds_c}-fold StratifiedKFold]")
            print(f"  Precision : {cv_c['test_precision_weighted'].mean():.3f} ± {cv_c['test_precision_weighted'].std():.3f}")
            print(f"  Recall    : {cv_c['test_recall_weighted'].mean():.3f} ± {cv_c['test_recall_weighted'].std():.3f}")
            print(f"  F1        : {cv_c['test_f1_weighted'].mean():.3f} ± {cv_c['test_f1_weighted'].std():.3f}")

            clf_c.fit(X_c, y_c)
            joblib.dump(clf_c, COMPLIANCE_MODEL_PATH)
            print(f"\n[Train] Compliance model saved → {COMPLIANCE_MODEL_PATH}")

            y_pred_c = clf_c.predict(X_c)
            print("\n[Train-set classification report — for reference only]")
            print(classification_report(y_c, y_pred_c, zero_division=0))

            results["compliance"] = {
                "n_samples":       len(texts_c),
                "class_counts":    dict(zip(unique_c.tolist(), counts_c.tolist())),
                "cv_folds":        actual_folds_c,
                "precision_mean":  round(float(cv_c["test_precision_weighted"].mean()), 4),
                "recall_mean":     round(float(cv_c["test_recall_weighted"].mean()), 4),
                "f1_mean":         round(float(cv_c["test_f1_weighted"].mean()), 4),
                "f1_std":          round(float(cv_c["test_f1_weighted"].std()), 4),
            }

    return results


# ── Evaluate on a held-out test CSV ───────────────────────────────────────────

def evaluate_on_test(test_csv: str | Path, task: str = "profanity") -> dict:
    """
    Compute precision, recall, F1, false positives, false negatives on a
    manually annotated test set that was NOT used for training.

    Parameters
    ----------
    test_csv : path to a CSV with same format as the label templates
               but separate from the training labels (held-out)
    task     : "profanity" or "compliance"

    Returns
    -------
    dict with per-class and weighted metrics, FP/FN counts
    """
    from sklearn.metrics import (
        classification_report, confusion_matrix,
        precision_recall_fscore_support,
    )

    model_path = PROFANITY_MODEL_PATH if task == "profanity" else COMPLIANCE_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model at {model_path}. Run train() first.")

    clf = joblib.load(model_path)
    texts, true_labels, _ = _load_labels(Path(test_csv))

    if not texts:
        raise ValueError("No labeled rows found in test CSV.")

    X     = embed(texts)
    y_true = np.array(true_labels)
    y_pred = clf.predict(X)
    proba  = clf.predict_proba(X)

    print(f"\n{'='*60}")
    print(f"HELD-OUT TEST EVALUATION — {task.upper()}")
    print(f"{'='*60}")
    print(f"Test samples: {len(texts)}")
    print()
    print(classification_report(y_true, y_pred, zero_division=0))

    # FP / FN per class
    cm     = confusion_matrix(y_true, y_pred, labels=clf.classes_)
    fp_fn  = {}
    for i, cls in enumerate(clf.classes_):
        fp = int(cm[:, i].sum() - cm[i, i])
        fn = int(cm[i, :].sum() - cm[i, i])
        fp_fn[cls] = {"false_positives": fp, "false_negatives": fn}
        print(f"  {cls}: FP={fp}, FN={fn}")

    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    return {
        "task":        task,
        "n_test":      len(texts),
        "precision":   round(float(p), 4),
        "recall":      round(float(r), 4),
        "f1":          round(float(f), 4),
        "per_class":   fp_fn,
    }


# ── Single utterance prediction ───────────────────────────────────────────────

def _predict_utterance(
    text: str,
    clf,
    positive_class: str,
) -> tuple[str, float]:
    """
    Predict label and confidence for a single utterance.
    Returns (label, confidence) where confidence is P(positive_class).
    """
    X     = embed([text])
    label = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]
    class_idx  = list(clf.classes_).index(positive_class) \
                 if positive_class in clf.classes_ else 0
    confidence = float(proba[class_idx])
    return label, confidence


# ── Full call analysis (ML) ───────────────────────────────────────────────────

def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"

def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


def analyze_call_ml(
    call_id: str,
    utterances: list[dict],
    profanity_threshold: float = 0.5,
    financial_threshold: float = 0.5,
) -> dict:
    """
    Analyze a single call using the trained ML models.

    Falls back to rule-based labels (from bootstrap regexes) if models are
    not trained yet, with a clear warning in the output.

    Parameters
    ----------
    call_id              : e.g. "call_0042"
    utterances           : list of dicts with speaker/text/stime/etime
    profanity_threshold  : P(profane) cutoff (default 0.5, tune upward to
                           reduce false positives)
    financial_threshold  : P(financial_disclosure) cutoff for compliance

    Returns
    -------
    Same structure as analyzer_v2.analyze_call() for Streamlit compatibility,
    plus a "ml_confidence" field on each incident/violation.
    """

    # ── Load models (or note that they're missing) ─────────────────────────
    prof_clf  = None
    comp_clf  = None
    using_rb_fallback_prof = False
    using_rb_fallback_comp = False

    if PROFANITY_MODEL_PATH.exists():
        prof_clf = joblib.load(PROFANITY_MODEL_PATH)
    else:
        using_rb_fallback_prof = True

    if COMPLIANCE_MODEL_PATH.exists():
        comp_clf = joblib.load(COMPLIANCE_MODEL_PATH)
    else:
        using_rb_fallback_comp = True

    # ── Profanity scan ─────────────────────────────────────────────────────
    agent_incidents    = []
    customer_incidents = []

    all_texts = [utt.get("text", "") for utt in utterances]

    if not using_rb_fallback_prof and all_texts:
        # Batch embed all utterances once for speed
        X_all  = embed(all_texts)
        probas = prof_clf.predict_proba(X_all)
        prof_class_idx = list(prof_clf.classes_).index("profane") \
                         if "profane" in prof_clf.classes_ else 0

        for i, utt in enumerate(utterances):
            speaker    = utt.get("speaker", "")
            text       = utt.get("text", "").strip()
            confidence = float(probas[i][prof_class_idx])

            if confidence >= profanity_threshold:
                incident = {
                    "time":          fmt_range(utt.get("stime"), utt.get("etime")),
                    "said":          text,
                    "ml_confidence": round(confidence, 3),
                }
                if speaker == "Agent":
                    agent_incidents.append(incident)
                else:
                    customer_incidents.append(incident)
    else:
        # Fallback: rule-based labels
        if using_rb_fallback_prof:
            print(f"[ML] WARNING: No profanity model found. Using rule-based fallback.")
            print(f"[ML]          Run train() after labeling to enable ML predictions.")
        for utt in utterances:
            speaker = utt.get("speaker", "")
            text    = utt.get("text", "").strip()
            if _rb_profanity_label(text) == "profane":
                incident = {
                    "time":          fmt_range(utt.get("stime"), utt.get("etime")),
                    "said":          text,
                    "ml_confidence": "rule-based (no ML model yet)",
                }
                if speaker == "Agent":
                    agent_incidents.append(incident)
                else:
                    customer_incidents.append(incident)

    # ── Compliance scan ────────────────────────────────────────────────────
    # Sequential state machine — identical to analyzer_v2.
    # ML replaces the per-utterance regex classification step.
    # The ORDER logic (pending_verification → customer confirms → verified)
    # is kept exactly the same because that's business logic, not ML.

    verified             = False
    pending_verification = False
    _pending_agent_time  = None
    verified_at          = None
    violations           = []

    # Collect all agent utterance texts for batch embedding
    agent_indices = [i for i, u in enumerate(utterances) if u.get("speaker") == "Agent"]
    agent_texts   = [utterances[i].get("text", "") for i in agent_indices]

    if not using_rb_fallback_comp and agent_texts:
        X_agent = embed(agent_texts)
        comp_probas = comp_clf.predict_proba(X_agent)
        classes_c   = list(comp_clf.classes_)
        fin_idx     = classes_c.index("financial_disclosure") \
                      if "financial_disclosure" in classes_c else None
        ver_idx     = classes_c.index("verification_question") \
                      if "verification_question" in classes_c else None
        agent_proba_map = {
            agent_indices[j]: {
                "fin":  float(comp_probas[j][fin_idx])  if fin_idx is not None else 0.0,
                "ver":  float(comp_probas[j][ver_idx])  if ver_idx is not None else 0.0,
                "pred": comp_clf.predict(X_agent[j:j+1])[0],
            }
            for j in range(len(agent_indices))
        }
    else:
        if using_rb_fallback_comp:
            print(f"[ML] WARNING: No compliance model found. Using rule-based fallback.")
        agent_proba_map = None

    def _customer_confirms(text: str) -> bool:
        """Check if customer provided a real verifiable detail."""
        t = text.strip().rstrip(".,")
        if re.search(r"\b\d{4}\b", t):             return True
        if re.search(r"\b\d{6}\b", t):             return True
        if re.search(r"\b\d{12}\b", t):            return True
        if re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", t): return True
        if re.search(r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b", t): return True
        if re.search(
            r"\b\d{1,2}(st|nd|rd|th)?\s*(january|february|march|april|may|june|"
            r"july|august|september|october|november|december)\b"
            r"|\b(january|february|march|april|may|june|july|august|september|"
            r"october|november|december)\s+\d{4}\b", t, re.IGNORECASE
        ): return True
        if re.search(
            r"\b(the last (four|4) digits are|my (dob|date of birth|account) is|"
            r"it.?s|that.?s|the number is)\b", t, re.IGNORECASE
        ): return True
        return False

    for i, utt in enumerate(utterances):
        speaker = utt.get("speaker", "")
        text    = utt.get("text", "").strip()
        stime   = utt.get("stime")
        etime   = utt.get("etime")

        if speaker == "Agent":
            if agent_proba_map is not None:
                p = agent_proba_map[i]
                is_fin_ml  = p["fin"]  >= financial_threshold
                is_ver_ml  = p["ver"]  >= financial_threshold
                fin_conf   = p["fin"]
                ver_conf   = p["ver"]
            else:
                # Fallback to rule-based
                is_fin_ml = bool(_RB_FINANCIAL.search(text))
                is_ver_ml = bool(_RB_VERIFICATION.search(text))
                fin_conf  = 1.0 if is_fin_ml else 0.0
                ver_conf  = 1.0 if is_ver_ml else 0.0

            # Agent asked a verification question → start waiting
            if is_ver_ml and not verified:
                pending_verification = True
                _pending_agent_time  = fmt_range(stime, etime)

            # Financial disclosure before identity confirmed → flag
            if is_fin_ml and not verified:
                # Build context window (last 4 turns)
                context_window = utterances[max(0, i - 4): i]
                context = [
                    {
                        "speaker": c.get("speaker"),
                        "time":    fmt_range(c.get("stime"), c.get("etime")),
                        "said":    c.get("text"),
                    }
                    for c in context_window
                ]
                violations.append({
                    "time":                          fmt_range(stime, etime),
                    "agent_said":                    text,
                    "ml_confidence":                 round(fin_conf, 3),
                    "identity_was_verified_before":  "No",
                    "conversation_before_violation": context,
                })

        elif speaker == "Customer":
            # Customer must provide a real verifiable detail to complete verification
            if pending_verification and not verified:
                if _customer_confirms(text):
                    verified             = True
                    pending_verification = False
                    verified_at          = {
                        "agent_asked_at":      _pending_agent_time,
                        "customer_replied_at": fmt_range(stime, etime),
                    }

    # ── Build result ───────────────────────────────────────────────────────
    has_agent    = bool(agent_incidents)
    has_customer = bool(customer_incidents)
    has_comp     = bool(violations)

    if not has_agent and not has_customer and not has_comp:
        return {
            "call_id": call_id,
            "status":  "Clean — No violations found",
            "approach": "ML" if not (using_rb_fallback_prof and using_rb_fallback_comp) else "Rule-Based Fallback",
        }

    result = {
        "call_id":          call_id,
        "status":           "Flagged",
        "violations_found": [],
        "approach":         "ML" if not (using_rb_fallback_prof and using_rb_fallback_comp) else "Rule-Based Fallback",
    }

    if has_agent or has_customer:
        result["violations_found"].append("Profanity")
    if has_comp:
        result["violations_found"].append("Privacy and Compliance Breach")

    if has_agent:
        result["agent_profanity"] = {
            "total_incidents": len(agent_incidents),
            "incidents":       agent_incidents,
        }
    if has_customer:
        result["customer_profanity"] = {
            "total_incidents": len(customer_incidents),
            "incidents":       customer_incidents,
        }
    if has_comp:
        if verified_at:
            id_verified = (
                f"Verified at {verified_at['customer_replied_at']} "
                f"(agent asked at {verified_at['agent_asked_at']})"
            )
        else:
            id_verified = "Identity was never verified in this call"

        result["privacy_and_compliance"] = {
            "total_violations":     len(violations),
            "identity_verified_at": id_verified,
            "violations":           violations,
        }

    return result


# ── Batch runner ───────────────────────────────────────────────────────────────

def analyze_all_calls_ml(
    data_dir: str | Path = DATASET_DIR,
    profanity_threshold: float = 0.5,
    financial_threshold: float = 0.5,
) -> tuple[list[dict], dict]:
    """
    Run ML analysis on all call JSON files in data_dir.
    Returns (all_results, summary) in the same format as analyzer_v2.
    """
    data_dir    = Path(data_dir)
    all_results = []

    counts = {
        "total": 0, "clean": 0, "any": 0,
        "agent_prof": 0, "cust_prof": 0,
        "prof_only": 0, "comp_only": 0, "both": 0,
        "ids_agent": [], "ids_cust": [], "ids_comp": [],
        "ids_both": [], "ids_clean": [],
    }

    for json_file in sorted(data_dir.glob("call_*.json")):
        call_id = json_file.stem
        with open(json_file, encoding="utf-8") as f:
            raw = json.load(f)
        utterances = raw if isinstance(raw, list) else raw.get("utterances", [])

        result = analyze_call_ml(
            call_id, utterances,
            profanity_threshold=profanity_threshold,
            financial_threshold=financial_threshold,
        )
        all_results.append(result)
        counts["total"] += 1

        is_clean  = result["status"].startswith("Clean")
        has_agent = "agent_profanity" in result
        has_cust  = "customer_profanity" in result
        has_prof  = has_agent or has_cust
        has_comp  = "privacy_and_compliance" in result
        has_both  = has_prof and has_comp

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
            "Total calls analyzed":                            counts["total"],
            "Clean calls — no violations":                     counts["clean"],
            "Calls with at least one violation":               counts["any"],
            "Calls where agent used profanity":                counts["agent_prof"],
            "Calls where customer used profanity":             counts["cust_prof"],
            "Calls with profanity only":                       counts["prof_only"],
            "Calls with privacy and compliance breach only":   counts["comp_only"],
            "Calls with both profanity and compliance breach": counts["both"],
        },
        "call_ids_by_category": {
            "Agent used profanity":                 counts["ids_agent"],
            "Customer used profanity":              counts["ids_cust"],
            "Privacy and compliance breach":        counts["ids_comp"],
            "Both profanity and compliance breach": counts["ids_both"],
            "Clean":                                counts["ids_clean"],
        },
    }

    return all_results, summary


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(__doc__)
        print("\nUSAGE:")
        print("  python ml_analyzer.py bootstrap   — generate label CSVs from dataset")
        print("  python ml_analyzer.py train       — train both classifiers")
        print("  python ml_analyzer.py run         — analyze all calls with ML")
        print("  python ml_analyzer.py evaluate <test_csv> <task>  — test-set metrics")
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "bootstrap":
        bootstrap_labels()

    elif cmd == "train":
        metrics = train()
        print("\n[Train] Final metrics summary:")
        print(json.dumps(metrics, indent=2))

    elif cmd == "run":
        all_results, summary = analyze_all_calls_ml()
        with open("results_all_calls_ml.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        with open("results_summary_ml.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        s = summary["overall_summary"]
        print(f"\nDone. {s['Total calls analyzed']} calls processed (ML).")
        print(f"  Clean:              {s['Clean calls — no violations']}")
        print(f"  Agent profanity:    {s['Calls where agent used profanity']}")
        print(f"  Customer profanity: {s['Calls where customer used profanity']}")
        print(f"  Compliance breach:  {s['Calls with privacy and compliance breach only']}")
        print(f"  Both:               {s['Calls with both profanity and compliance breach']}")

    elif cmd == "evaluate":
        if len(sys.argv) < 4:
            print("Usage: python ml_analyzer.py evaluate <test_csv> <profanity|compliance>")
            sys.exit(1)
        metrics = evaluate_on_test(sys.argv[2], task=sys.argv[3])
        print(json.dumps(metrics, indent=2))

    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)