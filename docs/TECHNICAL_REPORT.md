# Technical Report: Loan Collection Call Analysis

## 1. Executive Summary
We built an automated auditing system for Indian NBFC loan-collection call transcripts across **Task 1 (Profanity & Verbal Abuse — Agent vs. Customer separately)** and **Task 2 (RBI Privacy & Compliance Violation — disclosing financial details before valid KYC verification)**.

We implemented **three independent inference paths**—Rule-Based (`regex_new.py`), Decomposed Machine Learning (`ml_model.py`), and LLM (`llm_new.py`)—served through a single-page Streamlit app (`app.py`). ML training labels are derived from manual annotations (`ground_truth/manual_labels.json`), not from regex outputs.

On the in-distribution held-out test (`30` calls), all three methods achieved near-perfect scores, expected given the templated dataset. The more meaningful evaluation is our **25-call Out-of-Distribution Challenge Set** — **the Cascade B hybrid architecture (`Rule + ML Local → LLM Arbiter on Disagreements`) achieved `F1=1.000` on profanity and `F1=0.941` on compliance on completely unseen call patterns, while reducing LLM API costs by `60%`**.

---

## 2. Solution Architecture

```text
  [Conversation JSON / Multi-JSON / ZIP]
                    │
                    ▼
          [Streamlit UI: app.py]  ──► User picks Task + 1 of 3 Independent Paths
          ┌─────────┼─────────┐
          ▼         ▼         ▼
   [Rule-Based]  [Pure ML]  [LLM]
   regex_new.py  ml_model.py llm_new.py
    (1.33 ms)    (64.8 ms)   (890 ms)
          │         │         │
          └─────────┼─────────┘
                    ▼
     [Standardized JSON Output Schema]
  (Present/Not Present, Speaker, Line, Time,
   Confidence, Evidence, Excel/CSV/JSON Export)
```

- **Unified Output Contract:** Every method outputs `call_id`, `status` (`Clean`, `Flagged`, or `Error`), `speaker`, 1-based `line` number, `stime`/`etime` timestamps, matched `evidence`, and `confidence` (when available).
- **Resilient UI (`app.py`):** Caches ML models with `@st.cache_resource`, persists results in `st.session_state`, skips macOS `__MACOSX`/`._*` ZIP junk, surfaces failures explicitly as `ERROR`, and exports **Excel (`.xlsx`)**, **CSV**, and **JSON**.

---

## 3. Design Decisions

1. **Three Independent Inference Paths (Zero Fallback):** All three approaches are isolated (`ml_model.py` raises `FileNotFoundError` if `.joblib` weights are missing), ensuring a fair comparison.
2. **Split by Call, Not by Utterance:** All splits and cross-validation are grouped at the **call level** (and checked by **template cluster**).
3. **"Learn Perception, Hard-Code Logic" for ML Task 2:** An initial call-level ML classifier trained on 14 breach calls scored `0.429` recall (`0.600` F1). Decomposing Task 2 so ML predicts *utterance roles* while Python enforces *temporal order* raised held-out F1 to `1.000` and OOD F1 to `0.842`.
4. **Kind-Aware Identity Verification:** Name confirmation (*"Yes, speaking"*), agent-leaked IDs (*"Confirm ID ending with 4412"* → *"Yes, that is mine"*), and payment promises (*"I can pay 2000 by Friday"*) do **not** count as verification.
5. **Cost & Hallucination Control for the LLM:** Disabled Automatic Function Calling (`AutomaticFunctionCallingConfig(disable=True)`), merged both tasks into one prompt (`~513` input tokens/call, `$0.000421`/call), and enforced verbatim-quote grounding + order checks in Python.

---

## 4. Implementation Details

- **Rule-Based (`regex_new.py`):** Six profanity layers + `O(1)` hash-set lexicon (`916` words + leetspeak normalization) with negation, titled-name, and polite legal-notice guards, plus a kind-aware two-step KYC state machine. Latency: **`1.33 ms` mean / `1.67 ms` p95** (**117× speedup**).
- **Decomposed ML (`ml_model.py`):** `all-MiniLM-L6-v2` (384-d) + char n-gram TF-IDF (`char_wb`, 3–5 n-grams, max 800 features) → `LogisticRegression(C=0.5, class_weight="balanced")` across 3 utterance classifiers (`profanity_clf`, `compliance_clf`, `cust_verify_clf`) with train-only augmentations. Latency: **`64.81 ms` mean / `108.02 ms` p95**.
- **LLM (`llm_new.py`):** `gemini-3.5-flash-lite` (`temperature=0`, JSON mode, 15-RPM pacer + `429` retry). Prompt `v1 → v2` fixed name-only KYC false negatives (`CALL_0062`, `CALL_0065`) and excluded dry idioms. Latency: **`890 ms` mean / `1,310 ms` p95**.

---

## 5. Dataset Preparation Methodology

- **Manual Ground Truth (`ground_truth/manual_labels.json`):** 100 calls (`50` Clean, `15` Agent Profanity, `15` Customer Profanity, `21` Privacy Breach; `1` overlap `CALL_0062`).
- **Frozen 70/30 Stratified Split (`create_split.py`):** `splits/split_train.csv` (`70` calls) and `splits/split_test.csv` (`30` calls).
- **Near-Duplicate Audit (`eval_rigor.py`):** `86.7%` of `split_test` calls have cosine similarity `≥ 0.85` (mean `0.8979`, max `0.9987`) to `split_train` across `15` template clusters.
- **25-Call OOD Challenge Set (`challenge_set/build_challenge_set.py`):** `0.0%` similarity `≥ 0.85` (mean `0.6787`), testing ASR typos, spelled-out Hindi numbers, soft hints, split 2-turn DOBs, sarcasm, polite legal notices, reverse verification, and payment-amount distractors—scored **once with zero tuning**.

---

## 6. Experimental Results

### A. In-Distribution Held-Out Test (`30` Templated Calls)
- **Task 1A (`n=5`) & 1B (`n=4`):** Rule-Based, ML, and LLM all scored **`1.000` F1** (`McNemar p = 1.00`).
- **Task 2 (`n=7`):** Rule-Based **`1.000` F1**, Decomposed ML **`1.000` F1** (vs. `0.600` call-level ablation), LLM **`0.923` F1** (`1` FN: `CALL_0062`).
- *Note:* With only `4–7` positives in the held-out test, in-distribution `F1=1.000` carries wide 95% Wilson confidence intervals (`[0.51, 1.00]`) and should not be over-interpreted. The **25-call OOD Challenge Set (Section 6B)** is the more meaningful evaluation.

### B. Out-of-Distribution Challenge Set (`25` Hard Calls — Zero Tuning)

| Task | Method | Precision | Recall | F1 Score | FP / FN | Line Localization |
|---|---|---:|---:|---:|---|---|
| **1A · Agent Profanity** (`6` pos) | Rule-Based | `1.000` | `0.833` | `0.909` | 0 / 1 (`CALL_C014`) | `4/5` |
| | Decomposed ML | `1.000` | `0.500` | `0.667` | 0 / 3 (`C015,17,22`) | `2/3` |
| | **LLM** | **`1.000`** | **`1.000`** | **`1.000`** | **0 / 0** | **`5/6`** |
| **1B · Customer Profanity** (`6` pos) | **Rule-Based** | **`1.000`** | **`1.000`** | **`1.000`** | **0 / 0** | **`6/6`** |
| | Decomposed ML | `1.000` | `0.667` | `0.800` | 0 / 2 (`C018,23`) | `4/4` |
| | **LLM** | **`1.000`** | **`1.000`** | **`1.000`** | **0 / 0** | **`6/6`** |
| **2 · Privacy & Compliance** (`9` pos) | Rule-Based | `0.750` | `0.667` | `0.706` | 2 / 3 (`C008,09,10`) | `6/6` |
| | Decomposed ML | `0.800` | `0.889` | `0.842` | 2 / 1 (`C010`) | `8/8` |
| | **LLM** | **`0.818`** | **`1.000`** | **`0.900`** | **2 / 0** | **`8/9`** |

---

## 7. Comparative Analysis & Cascade Simulation

| Architecture | Latency (Mean / p95) | Cost / 1k Calls | OOD Agent Prof F1 | OOD Cust Prof F1 | OOD Compliance F1 |
|---|---|---:|---:|---:|---:|
| **Rule-Based Standalone** | **`1.33 ms` / `1.67 ms`** | **`$0.00`** | `0.909` | `1.000` | `0.706` |
| **Decomposed ML Standalone** | `64.81 ms` / `108.02 ms` | **`$0.00`** | `0.667` | `0.800` | `0.842` |
| **Full LLM Baseline** | `890 ms` / `1,310 ms` | `$0.421` | `1.000` | `1.000` | `0.900` |
| **Cascade B (Rule + ML Local → LLM on Disagreements)** | **`422.1 ms` (OOD) / `66.1 ms` (ID)** | **`$0.168` (OOD) / `$0.00` (ID)** | **`1.000`** | **`1.000`** | **`0.941`** |

---

## 8. Production Recommendation
- **Live In-Call Agent Assist (<100 ms):** Rule-Based (`1.3 ms`) + Decomposed ML (`65 ms`).
- **Post-Call Batch QA:** **Cascade B** (`Rule + ML` locally; LLM arbiter only on disagreements; human QA review).
- **Privacy & Rollout:** Run in **shadow mode** first; log QA overturns; use a **zero-data-retention enterprise API tier** with PII redaction or a **self-hosted open-source LLM** (`Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct`) inside the NBFC's VPC.

---

## 9. Limitations & Future Improvements
- **Limitations:** Small templated pool (`N=100`, `21` profanity utterances), **single-annotator** labeling (Cohen's $\kappa$ not measured), `2%` base-rate precision drop (`PPV@2%`), and adaptive re-scoring on `split_test.csv`.
- **Future Improvements:** Active learning with QA reviewer logs (`500+` calls), multilingual/Hinglish encoders (`google/muril-base-cased`, `BAAI/bge-m3`, `SetFit`), ONNX/INT8 quantization, and self-hosted LLM event extraction.
