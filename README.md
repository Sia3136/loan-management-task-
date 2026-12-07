# Loan Collection Call Compliance & Profanity Auditor — Rule-Based vs. ML vs. LLM

**Live Deployed Streamlit App:** https://sia3136-loan-management-task--app-tvnudb.streamlit.app/  
**Technical Report (PDF):** [`docs/TECHNICAL_REPORT.pdf`](docs/TECHNICAL_REPORT.pdf) · **Labeling Guidelines:** [`docs/LABELING_GUIDELINES.md`](docs/LABELING_GUIDELINES.md)

## Executive TL;DR (One-Page Summary)

- **Problem:** Audit Indian NBFC debt-collection transcripts on **Task 1 (Profanity/Abuse — Agent vs. Customer separately)** and **Task 2 (RBI Privacy Breach — Agent discloses customer financial info before valid KYC verification)**.
- **Three Independent Inference Paths (Zero Fallback):** ML training labels are derived from manual annotations (`ground_truth/manual_labels.json`), not from regex outputs.
  1. **Rule-Based (`regex_new.py`):** Layered regex + negation/name/polite-notice guards + kind-aware two-step KYC state machine (`1.33 ms` mean / `1.67 ms` p95 per call, `$0`).
  2. **Decomposed Pure ML (`ml_model.py`):** *"Learn perception, hard-code logic"* — `all-MiniLM-L6-v2` + char 3–5gram TF-IDF + `LogisticRegression(C=0.5)` utterance classifiers (`profanity`, `agent_disclosure_or_kyc`, `customer_kyc_reply`) + deterministic Python temporal order check (`64.8 ms` mean / `108.0 ms` p95, `$0`).
  3. **Tool-Free Grounded LLM (`llm_new.py`):** Single-pass `gemini-3.5-flash-lite` JSON (`temperature=0`, AFC disabled) + deterministic Python verbatim-substring & timestamp-order guards (`890 ms` mean, `$0.42 / 1,000 calls`).
- **Headline Result:** On the in-distribution held-out test (`30` calls), all three methods achieved near-perfect scores, expected given the templated dataset (`86.7%` of test calls have cosine similarity `≥ 0.85` to train across `15` templates; `McNemar p = 1.00`). With only `4–7` positives in the held-out test, in-distribution `F1=1.000` carries wide 95% Wilson confidence intervals (`[0.51, 1.00]`) and should not be over-interpreted. The **25-call Out-of-Distribution Challenge Set** (`0.0%` similarity `≥ 0.85`, scored once with zero tuning) is the more meaningful evaluation: **Cascade B (`Rule + ML Local → LLM Arbiter on Disagreements`) achieved `F1=1.000` on profanity and `F1=0.941` on compliance on completely unseen call patterns, while reducing LLM API costs by `60%` (`$0.168 / 1,000 calls`)**.

---

## 1. Input & Output Schemas

### Input Schema
Accepts a JSON list of utterances (or `{"utterances": [...]}` wrapper, multi-call JSON dict/list, multi-file selection, or `.zip` folder in Streamlit):

```json
[
  {"speaker": "Agent", "text": "Hello, am I speaking with Rahul Sharma?", "stime": 0.0, "etime": 3.8},
  {"speaker": "Customer", "text": "Yes, speaking.", "stime": 4.1, "etime": 5.2}
]
```

### Standardized Output Schema (Consistent Across All 3 Methods)
```json
{
  "call_id": "CALL_0062",
  "status": "Flagged",
  "approach": "ML (Decomposed MiniLM + char-TFIDF + LogReg C=0.5)",
  "violations_found": ["Agent Profanity", "Privacy and Compliance Breach"],
  "agent_profanity": {
    "total_incidents": 1,
    "incidents": [
      {
        "utterance_index": 6,
        "line": 7,
        "speaker": "Agent",
        "stime": 24.6,
        "etime": 29.5,
        "time": "0:24 – 0:29",
        "said": "Two weeks? What the hell is wrong with you people?",
        "category": "ml_profanity",
        "evidence": "Two weeks? What the hell is wrong with you people?",
        "ml_confidence": 0.564
      }
    ]
  },
  "privacy_and_compliance": {
    "total_violations": 1,
    "identity_verified_at": "Identity was never verified in this call",
    "violations": [
      {
        "utterance_index": 4,
        "line": 5,
        "speaker": "Agent",
        "stime": 17.3,
        "etime": 20.0,
        "time": "0:17 – 0:20",
        "agent_said": "You owe 13589 rupees. Why are you delaying payment again?",
        "category": "financial_before_verification",
        "evidence": "You owe 13589 rupees. Why are you delaying payment again?",
        "ml_confidence": 0.721,
        "identity_was_verified_before": "No",
        "conversation_before_violation": [ "..." ]
      }
    ]
  }
}
```
- Runtime or API errors return `"status": "Error: ..."` and are **never** silently counted as Clean.

---

## 2. Method Designs, Overfitting & Data Leakage Audit

### Architecture & Ablation Summary
1. **Rule-Based (`regex_new.py`):**
   - Replaced combinatorial `better_profanity.load_censor_words()` (`155.3 ms/call`) with an `O(1)` hash-set + leetspeak normalizer + compiled multi-word regex → **`1.33 ms/call` mean (`1.67 ms` p95), a 117× speedup**.
   - Enforces kind-matched two-step KYC (`dob` → date, `id` → alphanumeric/digits, `address` → short location/PIN) and rejects reverse-verification (`"ending with 4412 -> Yes"`).
2. **Machine Learning (`ml_model.py`) — Call-Level vs. Decomposed Ablation:**
   - **Ablation A (End-to-End Call-Level Classifier on `N=14` breach calls):** Scored **`0.429` recall (`0.600` F1)** on held-out test calls because 14 positive calls cannot teach temporal ordering (`disclosed before verified`) in 3,840-d space.
   - **Ablation B (Decomposed Utterance Perception + Hard-Coded Order Logic):** Trains 3 regularized (`C=0.5`, 800 char n-grams + 384-d MiniLM) utterance classifiers strictly on `split_train.csv` + train-only typo/Hinglish/number-word augmentations, leaving the 2-step ordering rule in Python. Held-out test F1 rose from **`0.600 → 1.000`**, and OOD Challenge Compliance F1 reached **`0.842`** (beating Rule-Based `0.706`!).
3. **LLM (`llm_new.py`):**
   - Single-pass whole-call JSON prompt (`gemini-3.5-flash-lite`, AFC disabled, `~454–513` input tokens/call, `~$0.40–$0.42 / 1k calls`), verified by Python verbatim-quote grounding and index ordering (`fi < vi`).

### Three Forms of Leakage Audited (`eval_rigor.py`)
1. **Template Leakage (Quantified):**
   | Dataset Compared Against `split_train` (`70` calls) | Mean Nearest Cosine | Max Cosine | `% ≥ 0.85` | `% ≥ 0.90` |
   |---|---:|---:|---:|---:|
   | **In-Distribution Test (`splits/split_test.csv`, `30` calls)** | **`0.8979`** | **`0.9987`** | **`86.7%`** | **`43.3%`** |
   | **OOD Challenge Set (`challenge_set/`, `25` calls)** | **`0.6787`** | **`0.7972`** | **`0.0%`** | **`0.0%`** |
   - Grouping ML CV by **template cluster** (`22` clusters in train) instead of by `call_id` lowers OOF positive F1 from `1.000` → **`0.933` (Profanity)**, **`0.986` (Agent Disclosure)**, and **`0.966` (Customer KYC)**.
2. **Adaptive Re-Scoring Disclosure:** `split_test.csv` was re-scored after fixing a train-split DOB guard (`CALL_0092`), which also cleared a test FP (`CALL_0100`). Because `split_test.csv` experienced adaptive evaluation, we built `challenge_set/` (`25` calls) and scored all three methods **once with zero subsequent edits**.
3. **Label Provenance:** Task 1 uses manual first-profanity utterance annotations (excluding post-incident turns). Task 2 pre-fills utterance roles constrained by manual call-level compliance ground truth on the 70 train calls (`labels/labels_compliance_*_train.csv`).

---

## 3. Comparative Evaluation: In-Distribution vs. Out-of-Distribution

### A. In-Distribution Test Set (`30` Calls — Templated)
| Task | Method | Prec (95% CI) | Rec (95% CI) | F1 | FP / FN | Review Load | Smoothed PPV @ 2% / 5% Base Rate |
|---|---|---|---|---:|---|---:|---|
| **1A · Agent Profanity** (`n=5`) | Rule-Based | 1.00 (`0.57–1.00`) | 1.00 (`0.57–1.00`) | **1.000** | 0 / 0 | 16.7% | `0.515` / `0.733` |
| | ML (Decomposed) | 1.00 (`0.57–1.00`) | 1.00 (`0.57–1.00`) | **1.000** | 0 / 0 | 16.7% | `0.515` / `0.733` |
| | LLM | 1.00 (`0.57–1.00`) | 1.00 (`0.57–1.00`) | **1.000** | 0 / 0 | 16.7% | `0.515` / `0.733` |
| **1B · Customer Profanity** (`n=4`) | Rule / ML / LLM | 1.00 (`0.51–1.00`) | 1.00 (`0.51–1.00`) | **1.000** | 0 / 0 | 13.3% | `0.524` / `0.740` |
| **2 · Compliance Breach** (`n=7`) | Rule-Based | 1.00 (`0.65–1.00`) | 1.00 (`0.65–1.00`) | **1.000** | 0 / 0 | 23.3% | `0.495` / `0.717` |
| | ML (Decomposed) | 1.00 (`0.65–1.00`) | 1.00 (`0.65–1.00`) | **1.000** | 0 / 0 | 23.3% | `0.495` / `0.717` |
| *(Ablation: Call-Level ML)* | *(N=14 calls)* | *1.00 (`0.44–1.00`)* | *0.43 (`0.16–0.75`)* | *0.600* | *0 / 4* | *10.0%* | *0.296 / 0.521* |
| | LLM | 1.00 (`0.61–1.00`) | 0.86 (`0.49–0.97`) | **0.923** | 0 / 1 (`CALL_0062`) | 20.0% | `0.456` / `0.684` |

*(With only 4–7 positives in the held-out test, in-distribution `F1=1.000` carries wide 95% Wilson confidence intervals and should not be over-interpreted; pairwise exact McNemar p-values = `1.00`. The **25-call OOD Challenge Set (Table B)** is the more meaningful evaluation.)*

### B. Out-of-Distribution Challenge Set (`25` Hard Calls — Zero Tuning)
| Task | Method | Prec (95% CI) | Rec (95% CI) | F1 | FP / FN | Line Localization | Review Load |
|---|---|---|---|---:|---|---|---:|
| **1A · Agent Profanity** (`n=6`) | Rule-Based | 1.00 (`0.57–1.00`) | 0.83 (`0.44–0.97`) | **0.909** | 0 / 1 (`C014`) | `4/5` | 20.0% |
| | ML (Decomposed) | 1.00 (`0.44–1.00`) | 0.50 (`0.19–0.81`) | **0.667** | 0 / 3 (`C015,17,22`) | `2/3` | 12.0% |
| | **LLM** | **1.00 (`0.61–1.00`)** | **1.00 (`0.61–1.00`)** | **1.000** | **0 / 0** | **`5/6`** | 24.0% |
| **1B · Customer Profanity** (`n=6`) | **Rule-Based** | **1.00 (`0.61–1.00`)** | **1.00 (`0.61–1.00`)** | **1.000** | **0 / 0** | **`6/6`** | 24.0% |
| | ML (Decomposed) | 1.00 (`0.51–1.00`) | 0.67 (`0.30–0.90`) | **0.800** | 0 / 2 (`C018,23`) | `4/4` | 16.0% |
| | **LLM** | **1.00 (`0.61–1.00`)** | **1.00 (`0.61–1.00`)** | **1.000** | **0 / 0** | **`6/6`** | 24.0% |
| **2 · Compliance Breach** (`n=9`) | Rule-Based | 0.75 (`0.41–0.93`) | 0.67 (`0.35–0.88`) | **0.706** | 2 (`C004,18`) / 3 (`C008,09,10`) | `6/6` | 32.0% |
| | ML (Decomposed) | 0.80 (`0.49–0.94`) | 0.89 (`0.57–0.98`) | **0.842** | 2 (`C003,15`) / 1 (`C010`) | `8/8` | 40.0% |
| | **LLM** | **0.82 (`0.52–0.95`)** | **1.00 (`0.70–1.00`)** | **0.900** | **2 (`C002,25`) / 0** | **`8/9`** | 44.0% |

**What OOD Revealed:**
- **Rule-Based** broke on spelled-out Hindi amounts (*"pandrah hazaar"*, `CALL_C008`), heavy ASR typos (*"outstnding balnce ... 31450 rupes"*, `CALL_C009`), indirect hints (`CALL_C010`), split 2-turn DOBs (`CALL_C004`), and Hinglish city prompts (`CALL_C018`).
- **Decomposed ML** successfully generalized across Hindi number words (`CALL_C008`), ASR typos (`CALL_C009`), and split DOBs (`CALL_C004`), jumping from `0.706` (Regex) to **`0.842` F1** on Compliance, while needing more diverse profanity data (`21` positives) for unseen Hinglish insults.
- **LLM** caught **9/9 (`100%`)** OOD compliance breaches and **12/12 (`100%`)** OOD profanity calls.

---

## 4. Measured Cascade Simulation & Operational Systems Comparison

| Architecture | Latency (Mean / p95) | Cost / 1,000 Calls | LLM Calls Used (ID / OOD) | OOD Agent Prof F1 | OOD Cust Prof F1 | OOD Compliance F1 |
|---|---|---:|---|---:|---:|---:|
| **Rule-Based Standalone** | **`1.33 ms` / `1.67 ms`** | **`$0.00`** | `0%` / `0%` | `0.909` | `1.000` | `0.706` |
| **Decomposed ML Standalone** | `64.8 ms` / `108.0 ms` | **`$0.00`** | `0%` / `0%` | `0.667` | `0.800` | `0.842` |
| **Full LLM Baseline** | `890 ms` / `1,310 ms` | `$0.421` | `100%` / `100%` | `1.000` | `1.000` | `0.900` |
| **Cascade A (Rule Gate → LLM)** | `446 ms` (ID) / `535 ms` (OOD) | `$0.21` (ID) / `$0.25` (OOD) | `50%` / `60%` | `0.909` | `1.000` | `0.800` |
| **Cascade B (Rule + ML Local → LLM Arbiter on Disagreement)** | **`66.1 ms` (ID) / `422 ms` (OOD)** | **`$0.00` (ID) / `$0.168` (OOD)** | **`0%` / `40%`** | **`1.000`** | **`1.000`** | **`0.941` (`1.00` P / `0.89` R)** |

---

## 5. Production Rollout, Base-Rate Reality & Privacy Architecture

1. **Base-Rate / Prevalence Reality Check:** At a realistic `2%` violation prevalence, even `0` empirical FPs on `23` clean calls yields a Jeffreys-smoothed precision of only **`~49.5%`** (and `12%` when FPR is `~12%`), meaning half or more of raw flags would be false alarms without multi-stage filtering.
   - **Operating Points:** Optimize **Task 1 (Agent Profanity)** for **high precision (`≥ 0.90`)** due to HR/disciplinary impact; optimize **Task 2 (RBI Compliance)** for **high recall (`≥ 0.95` at precision `≥ 0.50`)** due to regulatory risk.
2. **Recommended Production Architecture:**
   - **Live In-Call Agent Assist (<100 ms budget):** Run `regex_new.py` (`1.3 ms`) + `ml_model.py` (`65 ms`) per turn to warn agents before unverified disclosures.
   - **Post-Call Batch QA Auditing:** Deploy **Cascade B** (`Rule + ML` locally on 100% of calls; invoke LLM arbiter only on the `~10–40%` disagreement/uncertain band; route confirmed flags to human QA).
3. **Deployment Lifecycle:**
   - **Shadow Mode:** Run silently alongside human QA for 2–4 weeks before acting on flags.
   - **Active Learning Loop:** Log QA reviewer confirm/overturn decisions to expand training data beyond `N=70` (targeting multilingual encoders like `google/muril-base-cased`, `BAAI/bge-m3`, or `SetFit`).
   - **Monitoring & Versioning:** Track daily flag rate, reviewer-overturn rate, p95 latency, and token spend; version prompts, thresholds, and `.joblib` artifacts together.
4. **PII & Data Privacy Requirement:**
   > On the free Gemini tier, inputs may be used for model improvement per Google's terms. For a privacy-compliance system handling real customer financial records, production requires either a **zero-data-retention enterprise API tier** with pre-call PII redaction, or a **self-hosted open-source LLM** (`Qwen2.5-7B-Instruct` or `Llama-3.1-8B-Instruct`) inside the NBFC's VPC so customer PII never leaves internal infrastructure.

---

## 6. Edge Cases Handled vs. Open Limitations

- **Handled & Tested (`tests/test_regex_edge_cases.py` — 28/28 Passing):** Negated accusations (*"not a fraud"*), titled names (*"Mr Dick Johnson"*), substrings (*"harassment"*, *"sale deed"*), polite legal policy notices vs. coercive threats, 4-digit payment promises (*"pay 2000 by Friday"*), refusals (*"I am not telling you"*), kind-matched DOB/ID/address checks, DOB + trailing chatter (*"22nd Jan 1992. Now what?"*), reverse-verification (*"ending with 4412"*), macOS `__MACOSX` ZIP forks, persistent `st.session_state`, and explicit `ERROR` reporting.
- **Single-Annotator Limitation:** Manual annotations were performed by a single annotator; inter-annotator agreement (Cohen's κ) was not measured, which is a known limitation for ML label quality.
- **Open Limitations:** Regex misses spelled-out Hindi amounts (*"pandrah hazaar"*), heavy ASR typos, split multi-turn KYC replies, and indirect non-keyword hints (`CALL_C010`, which only the LLM caught).

---

## 7. Setup & Execution Instructions

```powershell
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Launch the Streamlit app
python -m streamlit run app.py
```
- **In the Streamlit App ([Live Demo](https://sia3136-loan-management-task--app-tvnudb.streamlit.app/)):** Upload one JSON (1 or many conversations), multiple JSONs, or a `.zip` folder → select **Task** (`Profanity Detection` | `Privacy & Compliance Violation`) and **Approach** (`Rule-Based (Regex)` | `Machine Learning` | `LLM`) → click **Start Analysis** (with progress bar) → review **Detection Result** (`Present` / `Not Present` / `ERROR`), **Identified Speaker** (`Agent` / `Customer`), **Flagged Calls / Total Calls**, searchable/filterable call table, and timestamped evidence → download **Excel (`.xlsx`)**, **CSV (`.csv`)**, or **JSON (`.json`)**.
- Confidence scores are hidden from the on-screen metrics, table, and snippets. Actual analyzer scores, when available, remain in downloadable result files; no scores are fabricated.
- Repeated identical ZIP uploads and duplicate call-ID/transcript pairs are skipped. Identical transcript text under different call IDs is retained as separate calls; conflicting IDs with different transcripts are renamed.
- Upload limits: **500 MB total uploaded**, **64 MB per JSON**, **512 MB expanded JSON data**, and **10,000 JSON entries**. Oversized files are skipped with a warning instead of being extracted without bounds.

### Deploy to Streamlit Community Cloud

Streamlit Community Cloud can publish this app at a free `*.streamlit.app` address:

1. Review the files you intend to publish and push the app, `requirements.txt`, and required ML model files to a GitHub branch. Do not commit `.env`, API keys, customer transcripts, or unrelated data archives.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app**, then select the GitHub repository, branch, and `app.py` as the app file.
3. If using the LLM approach, add `GEMINI_API_KEY = "your-key"` under the app's **Advanced settings → Secrets**. Never put the key in source control. The app also allows entering a key in its UI.
4. Deploy and wait for dependency installation. Machine Learning downloads the sentence-transformer model on first use and may need more memory/startup time than Rule-Based analysis.

The deployed URL is accessible to anyone who can reach it. Do not upload real customer financial or other sensitive data to a public demo. The LLM approach sends transcript text to the configured model provider; use only data and an account approved for that purpose.

### Reproducible CLI Commands (Zero LLM Cost Using Saved Outputs)
```powershell
# Run 28 edge-case unit tests
python tests/test_regex_edge_cases.py

# Train & run Decomposed ML + fast Rule-Based (CPU only, $0)
python ml_model.py train --gt ground_truth/manual_labels.json --split splits/split_train.csv
python regex_new.py --split splits/split_test.csv --out results/test_rule.json
python ml_model.py run --split splits/split_test.csv --out results/test_ml.json

# Run full rigor suite: near-duplicates, McNemar, 2%/5% prevalence PPV, and cascade simulation
python eval_rigor.py

# Print side-by-side reports for Held-Out Test (30 calls) & OOD Challenge Set (25 calls)
python compare.py report splits/split_test.csv --rule results/test_rule.json --ml results/test_ml.json --llm results/test_llm.json
python compare.py report challenge_set/challenge_labels.csv --data challenge_set/calls --rule results/challenge_rule.json --ml results/challenge_ml.json --llm results/challenge_llm.json
```

---

## 8. Repository Structure

```text
loan-management-task-/
├── app.py                        # Deployed Streamlit UI (https://sia3136-loan-management-task--app-tvnudb.streamlit.app/)
├── regex_new.py                  # Method 1: Rule-Based (O(1) lexicon + kind-aware 2-step KYC state machine)
├── ml_model.py                   # Method 2: Decomposed Pure ML (MiniLM + char-TFIDF + LogReg C=0.5)
├── llm_new.py                    # Method 3: Tool-Free Single-Pass LLM (gemini-3.5-flash-lite)
├── eval_rigor.py                 # Near-duplicate audit, Wilson CIs, McNemar, PPV@2%/5%, Cascade simulation
├── compare.py                    # 3-way evaluation & latency benchmark suite
├── create_split.py               # Stratified 70/30 call-level split generator
├── requirements.txt              # Pinned Python dependencies
├── challenge_set/                # 25-call Out-of-Distribution (OOD) Challenge Set + labels
├── dataset/                      # 100 provided call transcripts (CALL_0001.json – CALL_0100.json)
├── docs/
│   ├── TECHNICAL_REPORT.pdf      # Exported technical report
│   ├── TECHNICAL_REPORT.md       # Markdown source of technical report
│   ├── LABELING_GUIDELINES.md    # Annotation & split guidelines
│   └── charts/                   # Generated evaluation PNG charts
├── ground_truth/                 # Isolated manual annotations (explicit --gt only)
├── labels/                       # Train-split utterance & role CSVs
├── ml_models/                    # Saved .joblib classifiers + 5-fold CV metrics
├── results/                      # Saved train/test/challenge outputs & comparison reports
├── splits/                       # Frozen 70/30 call-level train/test CSVs
└── tests/                        # 28 regex regression tests + conversation I/O tests
```
