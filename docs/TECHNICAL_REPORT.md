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
   (1.33 ms)     (64.8 ms)  (890 ms)
          │         │         │
          └─────────┼─────────┘
                    ▼
     [Standardized JSON Output Schema]
  (Present/Not Present, Speaker, Line, Time,
   Confidence, Evidence, Excel/CSV/JSON Export)
```

- **Unified Output Contract:** Every method emits the same per-call JSON schema (`call_id`, `status` [`Clean`, `Flagged`, or `Error`], `speaker`, 1-based `line`, `stime`/`etime` timestamps, matched `evidence`, and `confidence` when available).
- **Resilient UI (`app.py`):** Uses `@st.cache_resource` to cache ML models, `st.session_state` so widget interactions never wipe outputs, macOS `__MACOSX`/`._*` ZIP fork skipping, explicit `ERROR` handling (never counting failed runs as Clean), and **Excel (`.xlsx`)**, **CSV**, and **JSON** exports.

---

## 3. Design Decisions

1. **Three Independent Inference Paths (Zero Fallback):** Earlier drafts silently fell back to regex when ML models were missing. All three paths are now strictly isolated (`ml_model.py` raises `FileNotFoundError` if `.joblib` models are absent).
2. **Call-Level & Template-Cluster Splitting:** Utterance-level splits leak the same call across train and test. All splits and CV are grouped by `call_id` and additionally audited by **template cluster**.
3. **"Learn Perception, Hard-Code Logic" for ML Task 2:** An initial call-level classifier trained on 14 breach calls scored `0.429` recall (`0.600` F1). Decomposing Task 2 so ML predicts *utterance roles* while Python enforces *temporal order* lifted held-out F1 to `1.000` and OOD F1 to `0.842`.
4. **Kind-Aware Identity Verification:** Mere name confirmation (*"Yes, speaking"*), agent-leaked digits (*"Confirm ID ending with 4412"* → *"Yes, that is mine"*), and payment amounts (*"I can pay 2000 by Friday"*) never count as KYC verification.
5. **Cost & Hallucination Control for LLM:** Disabled Automatic Function Calling (`AutomaticFunctionCallingConfig(disable=True)`), combined both tasks into one single-pass call (`~513` input tokens/call), and enforced verbatim-substring and timestamp-order checks in Python.

---

## 4. Implementation Details for Each Approach

### 4.1 Rule-Based (Regex) — `regex_new.py`
- **Task 1 (Profanity & Abuse):** Scans each utterance across six compiled layers: explicit profanity, word-bounded symbol-masked/leetspeak forms (`f**k`, `sh!t`, `id1ot`), RBI-prohibited coercive threats (police, FIR, home/workplace shaming), discriminatory phrases, personal insults, Hinglish abuse (`bewakoof`, `haramkhor`, `saala`), plus an `O(1)` hash-set lexicon (`916` words from `better_profanity`).
  - *False-Positive Guards:* Strips titled names (*"Mr Dick Johnson"*), checks pre-match negation (*"this is not a fraud"*), skips polite policy notices (*"legal action may be initiated as per policy"*), and prevents substring collisions (`"harassment"`, `"sale deed"`).
- **Task 2 (Compliance):** A two-step state machine sets `pending_verification` when the agent asks for DOB, ID/digits, or address (rejecting agent-leaked digits), then validates `customer_confirms()` by requested kind (`dob` → date, `id` → alphanumeric/digits, `address` → short location/PIN) while blocking refusals and payment promises.
- **Latency Optimization:** Replacing per-word `better_profanity.contains_profanity()` scans with an `O(1)` hash-set + leetspeak normalizer reduced mean latency from **`155.34 ms` to `1.33 ms/call`** (**117× speedup**).

---

### 4.2 Machine Learning — `ml_model.py`

#### Dataset Preparation
- **Manual Ground Truth (`ground_truth/manual_labels.json`):** All 100 calls were manually labeled (`50` Clean, `15` Agent Profanity, `15` Customer Profanity, `21` Compliance Breach, `1` overlap `CALL_0062`) following `docs/LABELING_GUIDELINES.md`.
- **Frozen Stratified Split (`create_split.py`):** Split by call into `splits/split_train.csv` (`70` calls: `35` Clean, `10` AgentProf, `11` CustProf, `14` Compliance) and `splits/split_test.csv` (`30` calls: `15` Clean, `5` AgentProf, `4` CustProf, `7` Compliance).
- **Utterance Supervision & Train-Only Augmentation:**
  - *Task 1:* Uses human-annotated first-profanity utterance labels; turns *after* the first annotated incident for a flagged speaker are excluded rather than assumed clean (`527` raw train utterances: `506` clean, `21` profane).
  - *Task 2:* Derives Agent (`315` turns) and Customer (`235` turns) role labels strictly on train calls constrained by manual call-level compliance truth.
  - *Augmentation:* Inside training folds only, adds ASR character-drop typos, Hinglish abuse/number-word examples (*"pandrah hazaar"*), polite legal notices, and payment-amount distractors.

#### Feature Engineering
- **Semantic Embeddings (384-d):** L2-normalized embeddings from `sentence-transformers/all-MiniLM-L6-v2` capture paraphrased financial disclosures and implicit insults.
- **Character N-Gram TF-IDF (800 features):** `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)` fitted strictly inside each CV fold to capture masked tokens (`f**k`, `id1ot`), ASR typos (`outstnding`), and Hinglish stems.

#### Model Selection
- **Three L2-Regularized `LogisticRegression(C=0.5, class_weight="balanced")` Classifiers:**
  1. `profanity_clf.joblib` — Utterance-level (`clean` vs `profane`).
  2. `compliance_clf.joblib` — Agent utterance role (`financial_disclosure` | `verification_question` | `neutral`).
  3. `cust_verify_clf.joblib` — Customer utterance role (`provides_verification` | `other`).
- *Why this stack:* Calibrated probabilities enable threshold tuning, zero API cost, fast CPU inference (`64.81 ms/call`), and `C=0.5` regularization limits overfitting on `N=70` calls. Deterministic Python code enforces the *"disclosure before valid KYC"* temporal sequence.

#### Training Methodology
- **5-Fold `StratifiedGroupKFold` (grouped by `call_id`):** Prevents same-call utterance leakage and tunes positive decision thresholds (`0.50` profanity, `0.35` financial disclosure, `0.575` customer KYC) via out-of-fold Precision-Recall curves.
- **Template-Cluster-Grouped CV (`22` train clusters, cosine `≥ 0.85`):** Verifies generalization when near-duplicate templates never appear in both train and validation folds (`0.933` profanity, `0.986` agent disclosure, `0.966` customer KYC OOF F1).

#### Evaluation Process
- Evaluated on both the **30-call In-Distribution Test Split** and the **25-call Out-of-Distribution Challenge Set** (`challenge_set/`), reporting positive-class Accuracy, Precision, Recall, F1, Confusion Matrices (`TP/FP/FN/TN`), 95% Wilson CIs, exact McNemar p-values, line localization, and prevalence-adjusted `PPV@2%/5%`.

---

### 4.3 Large Language Model (LLM) — `llm_new.py`

#### Model Used
- **`gemini-3.5-flash-lite`** via the `google-genai` SDK (`temperature=0`, `response_mime_type="application/json"`, Automatic Function Calling explicitly disabled).

#### Prompt Design (`v1` → `v2`)
- **`v1` Baseline:** Evaluated profanity per utterance and compliance whole-call, treating *"Am I speaking with X? → Yes"* as valid verification. On held-out test, `v1` missed `CALL_0062` (reverse verification) and `CALL_0065` (name-only confirmation).
- **`v2` Final (Single-Pass Grounded Prompt):** Sends the numbered transcript (`[idx] Speaker: text`) once per call for both tasks, explicitly distinguishes valid KYC (DOB/address/PAN/Aadhaar/OTP/ID supplied by customer) from name-only or agent-leaked digit prompts, excludes dry idioms (*"go fly a kite"*), and requires exact verbatim quotes. Python verifies every quote is a literal substring of the cited turn and checks `evidence_idx < verification_idx` deterministically.

#### Limitations
- **Higher Latency & Rate Limits:** `890 ms` mean (`1,310 ms` p95) on test; Free Tier is capped at `15 RPM` (handled via 4.2s pacing + `429` backoff).
- **Reverse-Verification Miss:** Under the compact zero-shot prompt, missed `CALL_0062` (agent stating digits `"ending with 4412"`) on `split_test.csv`, and produced 2 compliance FPs on the OOD set (`CALL_C002`, `CALL_C025`).
- **Data Privacy:** Sending raw transcripts to a hosted free-tier API exposes customer PII under provider terms.

#### Cost Considerations
- Measured on `30` test calls: `avg_tokens_in = 513`, `avg_tokens_out = 178`, **`$0.000421` per call (`$0.421` per 1,000 calls, `$42.13` per 100k calls)** at `$0.30/1M` input and `$1.50/1M` output pricing. Merging both tasks and disabling AFC cut input tokens by ~46% compared to separate calls.

#### Assumptions Made
- Transcripts contain reasonably accurate speaker diarization (`Agent` vs `Customer`).
- Unverified disclosure anywhere prior to valid KYC completion constitutes a compliance breach.
- Post-call batch auditing can tolerate `1–2 s` latency per call, whereas live agent assist requires `<100 ms`.

---

## 5. Dataset Preparation & Leakage Audit (`eval_rigor.py`)

- **Template Leakage Check:** Embedding all 100 calls reveals **`86.7%` of `split_test` calls have cosine similarity `≥ 0.85` (`43.3% ≥ 0.90`, mean `0.8979`, max `0.9987`)** to a `split_train` call across **`15` template clusters**.
- **Adaptive Re-Scoring Disclosure:** Fixing a train-split DOB false positive (`CALL_0092`) and re-scoring `split_test` also cleared `CALL_0100`. Because `split_test` experienced adaptive re-scoring, we authored an untouched **25-call OOD Challenge Set** (`0.0%` similarity `≥ 0.85`, mean `0.6787`) covering ASR typos, spelled-out Hindi numbers, soft hints, split 2-turn DOBs, sarcasm, polite legal notices, reverse verification, and payment distractors—scored **once with zero tuning**.

---

## 6. Experimental Results

### 6.1 In-Distribution Held-Out Test (`30` Templated Calls)

| Task | Approach | Accuracy | Precision | Recall | F1 Score | TP / FP / FN / TN |
|---|---|---:|---:|---:|---:|---|
| **1A · Agent Profanity** (`5` pos) | Rule-Based | `1.000` | `1.000` | `1.000` | `1.000` | 5 / 0 / 0 / 25 |
| | Decomposed ML | `1.000` | `1.000` | `1.000` | `1.000` | 5 / 0 / 0 / 25 |
| | LLM | `1.000` | `1.000` | `1.000` | `1.000` | 5 / 0 / 0 / 25 |
| **1B · Customer Profanity** (`4` pos) | Rule-Based | `1.000` | `1.000` | `1.000` | `1.000` | 4 / 0 / 0 / 26 |
| | Decomposed ML | `1.000` | `1.000` | `1.000` | `1.000` | 4 / 0 / 0 / 26 |
| | LLM | `1.000` | `1.000` | `1.000` | `1.000` | 4 / 0 / 0 / 26 |
| **2 · Privacy & Compliance** (`7` pos) | Rule-Based | `1.000` | `1.000` | `1.000` | `1.000` | 7 / 0 / 0 / 23 |
| | Decomposed ML | `1.000` | `1.000` | `1.000` | `1.000` | 7 / 0 / 0 / 23 |
| *(Ablation: Call-Level ML)* | *(N=14 breach calls)* | *`0.867`* | *`1.000`* | *`0.429`* | *`0.600`* | *3 / 0 / 4 / 23* |
| | LLM | `0.967` | `1.000` | `0.857` | `0.923` | 6 / 0 / 1 (`CALL_0062`) / 23 |

> **Statistical Note:** With only `4–7` positives in the held-out test, in-distribution `F1=1.000` carries wide 95% Wilson confidence intervals (`[0.51, 1.00]`; pairwise `McNemar p = 1.00`) and should not be over-interpreted. The **25-call OOD Challenge Set (Section 6.2)** is the more meaningful evaluation.

---

### 6.2 Out-of-Distribution Challenge Set (`25` Hard Calls — Zero Tuning)

| Task | Approach | Accuracy | Precision | Recall | F1 Score | TP / FP / FN / TN | Line Loc. |
|---|---|---:|---:|---:|---:|---|---|
| **1A · Agent Profanity** (`6` pos) | Rule-Based | `0.960` | `1.000` | `0.833` | `0.909` | 5 / 0 / 1 (`C014`) / 19 | `4/5` |
| | Decomposed ML | `0.880` | `1.000` | `0.500` | `0.667` | 3 / 0 / 3 (`C015,17,22`) / 19 | `2/3` |
| | **LLM** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **6 / 0 / 0 / 19** | **`5/6`** |
| **1B · Customer Profanity** (`6` pos) | **Rule-Based** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **6 / 0 / 0 / 19** | **`6/6`** |
| | Decomposed ML | `0.920` | `1.000` | `0.667` | `0.800` | 4 / 0 / 2 (`C018,23`) / 19 | `4/4` |
| | **LLM** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **6 / 0 / 0 / 19** | **`6/6`** |
| **2 · Privacy & Compliance** (`9` pos) | Rule-Based | `0.800` | `0.750` | `0.667` | `0.706` | 6 / 2 (`C004,18`) / 3 (`C008,09,10`) / 14 | `6/6` |
| | Decomposed ML | `0.880` | `0.800` | `0.889` | `0.842` | 8 / 2 (`C003,15`) / 1 (`C010`) / 14 | `8/8` |
| | **LLM** | **`0.920`** | **`0.818`** | **`1.000`** | **`0.900`** | **9 / 2 (`C002,25`) / 0 / 14** | **`8/9`** |

- **28/28 Regression Unit Tests** (`tests/test_regex_edge_cases.py`) pass.

---

## 7. Comparative Analysis Across Both Tasks

| Dimension | Rule-Based (`regex_new.py`) | Decomposed ML (`ml_model.py`) | LLM (`llm_new.py`) | Cascade B (`Rule+ML → LLM Arbiter`) |
|---|---|---|---|---|
| **In-Dist F1 (T1A / T1B / T2)** | `1.000 / 1.000 / 1.000` | `1.000 / 1.000 / 1.000` | `1.000 / 1.000 / 0.923` | **`1.000 / 1.000 / 1.000`** |
| **OOD F1 (T1A / T1B / T2)** | `0.909 / 1.000 / 0.706` | `0.667 / 0.800 / 0.842` | `1.000 / 1.000 / 0.900` | **`1.000 / 1.000 / 0.941`** |
| **OOD FP / FN (All Tasks)** | `2 FP` / `4 FN` | `2 FP` / `6 FN` | `2 FP` / `0 FN` | **`0 FP` / `1 FN`** |
| **Latency (Mean / p95)** | **`1.33 ms` / `1.67 ms`** | `64.81 ms` / `108.02 ms` | `890 ms` / `1,310 ms` | `66.1 ms` (ID) / `422.1 ms` (OOD) |
| **Cost per 1,000 Calls** | **`$0.00`** | **`$0.00`** | `$0.421` | **`$0.00` (ID) / `$0.168` (OOD)** |
| **Scalability** | Millions/day; live CPU | High throughput CPU/GPU | API-quota & I/O bound | High (LLM called on `0–40%`) |
| **Ease of Maintenance** | Easy per-phrase; fragile interactions | Retrains cleanly with new QA labels | Easiest policy edits via prompt | Modular stages, versioned |
| **Key Strength** | Zero cost, deterministic, strict KYC rules | Generalizes to typos & Hindi number words | Best on novel phrasing & soft hints | Highest OOD accuracy + `60%` cheaper |
| **Key Limitation** | Brittle to ASR typos, spelled numbers, soft hints | Weak on unseen Hinglish insults (`N=21` pos) | Latency, cost, external PII exposure | Requires maintaining two local models + LLM |

---

## 8. Production Recommendation

### Task-Specific Recommendations
1. **Task 1 — Profanity & Verbal Abuse Detection:**
   - **Recommended:** **Rule-Based (`regex_new.py`) + ML (`ml_model.py`) Consensus Gate, escalating only disagreements to LLM (`Cascade B`).**
   - *Justification:* False accusations against agents carry HR consequences, so **precision (`≥ 0.90`)** is critical. Cascade B achieved **`1.000` precision and `1.000` recall (`1.000` F1)** on both Agent and Customer profanity in our OOD test while cutting LLM calls by `60%`. For **live in-call agent assist (`<100 ms`)**, `regex_new.py` (`1.33 ms`) runs per utterance at zero cost.
2. **Task 2 — Privacy & Compliance Violation Detection:**
   - **Recommended:** **Cascade B (`Rule-Based + Decomposed ML` local screen → LLM Arbiter on disagreements) for Post-Call Batch QA**, and **`Rule-Based + Decomposed ML` for Live Agent Warnings.**
   - *Justification:* Missing an unverified disclosure creates RBI regulatory risk, so **recall (`≥ 0.95` at precision `≥ 0.50`)** is paramount. Neither Rule-Based (`0.667` OOD recall) nor small-`N` ML alone suffices on messy calls, while full LLM costs `$0.42/1k calls` and produces `2` OOD false positives. Cascade B achieved **`0.941` OOD F1 (`1.000` precision, `0.889` recall)** at **`60%` lower cost**.

### Rollout & Privacy Safeguards
- **Shadow Mode First:** Run silently alongside human QA for 2–4 weeks; log reviewer confirms/overturns and track flag rate, overturn rate, and p95 latency.
- **PII & Data Privacy:** On the free Gemini tier, inputs may be used for model improvement under Google's terms. For a privacy-compliance product handling real customer financial data, production requires either a **zero-data-retention enterprise API tier** with pre-call PII redaction, or a **self-hosted open-source LLM** (`Qwen2.5-7B-Instruct` or `Llama-3.1-8B-Instruct`) inside the NBFC's VPC so PII never leaves internal infrastructure.

---

## 9. Limitations

1. **Small & Templated Dataset (`N=100` calls):** Only `21` positive profanity utterances and `15` template clusters exist in the source dataset, restricting ML profanity recall (`0.667` OOD).
2. **Single-Annotator Limitation:** Manual annotations were done by a single annotator; inter-annotator agreement (Cohen's $\kappa$) was not measured, which is a known limitation for ML label quality.
3. **Low Base-Rate Precision (`PPV@2%`):** At a realistic `2%` production violation prevalence, even `0/23` empirical FPs (Jeffreys-smoothed) yield `~50%` precision, and `2/16` OOD compliance FPs drop `PPV@2%` to `~0.11`, requiring human QA review on flagged calls.
4. **Adaptive Re-Scoring on `split_test`:** Re-scoring `split_test.csv` after fixing `CALL_0092` leaves the untouched 25-call OOD Challenge Set as the unbiased generalization benchmark.

---

## 10. Future Improvements

1. **Active Learning & LLM Distillation:** Log human QA reviewer verdicts from shadow mode (and human-audited LLM labels) to grow training data from `70` calls to `500+` real calls, adding second-annotator Cohen's $\kappa$ validation.
2. **Hinglish-Native Encoders & Quantization:** Replace `all-MiniLM-L6-v2` with multilingual/Hinglish models (`BAAI/bge-m3`, `google/muril-base-cased`, `l3cube-pune/hing-bert`, or `SetFit` for few-shot) exported via ONNX/INT8.
3. **Decomposed Self-Hosted LLM:** Run a VPC-hosted `Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct` to extract structured per-turn events (including reverse-verification few-shot examples like `CALL_0062`) while Python enforces temporal KYC order.
4. **ASR Robustness & PII Redaction:** Add pre-inference PII masking (names, digits, balances) and speaker-diarization sanity checks for live production audio.
