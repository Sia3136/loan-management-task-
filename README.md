# Loan Collection Conversation Audit — Rule-Based vs. Machine Learning vs. LLM

An end-to-end NLP auditing system for Indian NBFC loan-collection call transcripts across two regulatory tasks:
1. **Task 1 — Profanity & Abusive Language Detection:** Independently identifies **Agent** and **Customer** profanity/abuse with exact utterance line numbers, timestamps, and matched evidence.
2. **Task 2 — Privacy & Compliance Violation Detection:** Detects whether the **Agent** discloses customer-specific financial details **before** completing valid KYC identity verification.

All three approaches (`regex_new.py`, `ml_model.py`, `llm_new.py`) are **strictly independent code paths with zero fallback between them**.

---

## 1. Input & Output Formats

### Input Format
Each conversation is a JSON array of utterance objects (also supports `{"utterances": [...]}` / `{"conversation": [...]}` / `{"transcript": [...]}` wrappers and `.zip` archives of `.json` files in the Streamlit UI):

```json
[
  {
    "speaker": "Agent",
    "text": "Hello, am I speaking with Rahul Sharma?",
    "stime": 0.0,
    "etime": 3.8
  },
  {
    "speaker": "Customer",
    "text": "Yes, speaking.",
    "stime": 4.1,
    "etime": 5.2
  }
]
```

### Standardized Output Format
Every approach returns the same call-level JSON schema:

```json
{
  "call_id": "CALL_0062",
  "status": "Flagged",
  "approach": "Rule-Based (v2)",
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
        "category": "explicit_profanity",
        "evidence": "What the hell"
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
        "evidence": "You owe, 13589 rupees",
        "identity_was_verified_before": "No",
        "conversation_before_violation": [ "..." ]
      }
    ]
  }
}
```
- ML adds `"ml_confidence"` per incident/breach and `"ml_breach_probability"`.
- LLM adds `"llm_confidence"`, `"reasoning"`, `"llm_usage"` (tokens, latency, USD cost), and `"rejected_ungrounded"`.
- API or runtime failures return `"status": "Error: ..."` and are **never** silently treated as `"Clean"`.

---

## 2. Methods Used, Why, Results & Overfitting Analysis

### Method 1 — Rule-Based (`regex_new.py`)
- **Format & Design:** Multi-layer compiled regexes (`explicit`, `symbol-masked`, `threatening`, `discriminatory`, `insults`, `hinglish_abuse` + `better-profanity` lexicon) with false-positive guards (negation awareness, titled-name stripping, polite legal-notice exclusion), paired with a **two-step KYC state machine** (`pending_verification` → `customer_confirms`, kind-matched to `dob`, `id`, or `address`, while rejecting reverse-verification where the Agent leaks ID digits).
- **Why:** Deterministic, zero marginal cost, auditable exact triggers, and enforces sequential order logic cleanly.
- **Result (30-call Test):** `1.000` F1 on Agent Profanity (`5/5`), `1.000` F1 on Customer Profanity (`4/4`), `1.000` F1 on Compliance (`7/7`).
- **Overfitting Assessment:** The `1.000` score reflects that the 100-call dataset is **synthetically generated from recurring templates** (similar sentence structures with swapped names/amounts). On real-world transcripts with ASR typos, slang, and novel phrasing, regex recall will drop.

### Method 2 — Pure Machine Learning (`ml_model.py`)
- **Format & Design:**
  - **Task 1 (Profanity — Utterance Level):** `sentence-transformers/all-MiniLM-L6-v2` (384-d embeddings) + character n-gram TF-IDF (`char_wb`, 3–5 n-grams, max 1,200 features) → `LogisticRegression(C=1.0, class_weight="balanced")`. Trained on human-annotated utterance labels (`527` utterances: `506` clean, `21` profane; utterances after the first annotated incident in a flagged call are excluded rather than assumed clean).
  - **Task 2 (Compliance — Call Level):** Positional MiniLM embeddings of the first 8 turns (`8 × 384` dims, preserving turn order) + pooled Agent/Customer embeddings + speaker-tagged char TF-IDF → `LogisticRegression(C=0.5, class_weight="balanced")`. Trained on `70` calls (`14` breach, `56` ok). Evidence turn is extracted via **occlusion** (the Agent turn whose masking lowers `P(breach)` the most).
- **Why:** Captures semantic paraphrases and masked/misspelled tokens without relying on regex rules; fast on CPU (`~82 ms/call` warmed).
- **Result (30-call Test):** `1.000` F1 on Agent Profanity (`5/5`) and Customer Profanity (`4/4`), but **`0.600` F1 (`0.429` recall, `4 FN`)** on Task 2 Compliance (`3/7` detected).
- **Overfitting Assessment:**
  - **Task 1** generalizes well on the synthetic templates (`0.977` 5-fold grouped CV F1, `1.000` test F1), though `21` positive utterances is small for open-domain generalization.
  - **Task 2** shows why honest manual supervision matters: with only `14` positive training calls, a call-level classifier cannot reliably learn the temporal rule *"financial disclosure before valid KYC"* (`1.000` train CV vs. `0.429` held-out test recall — **clear underfitting/variance on small `N`**).

### Method 3 — Large Language Model (`llm_new.py`)
- **Format & Design:** Single-pass whole-call prompt sent to `gemini-3.5-flash-lite` (`temperature=0`, JSON mode, Automatic Function Calling disabled to cut tool-calling overhead), followed by deterministic Python guards: (1) evidence must be a verbatim substring of the cited utterance, (2) speaker is taken from the transcript, and (3) verification-before-disclosure order is verified in code.
- **Why:** Understands conversational context, indirect disclosures, and unseen phrasing without training data.
- **Result (30-call Test):** `1.000` F1 on Agent Profanity (`5/5`), `1.000` F1 on Customer Profanity (`4/4`), **`0.923` F1 (`0.857` recall, `1 FN`: `CALL_0062`)** on Compliance.
- **Overfitting Assessment:** Zero training overfitting (zero-shot instructions); missed `CALL_0062` (reverse-verification edge case) because the compact prompt did not include a few-shot example of an agent leaking ID digits. Prompt was **not** edited after seeing test results.

---

## 3. Data Leakage Audit

1. **Previous Leakage (Fixed):**
   - Earlier ML versions used random utterance-level CV (leaking utterances from the same call across train/val) and trained on regex-generated labels (making ML copy the regex).
   - **Fix:** Frozen **70/30 call-level stratified split** (`splits/split_train.csv` = 70 calls, `splits/split_test.csv` = 30 calls). ML uses **5-fold `StratifiedGroupKFold` grouped by `call_id`**, fits TF-IDF inside each fold, and reads `ground_truth/manual_labels.json` only when explicitly passed via `--gt`.
2. **Honest Disclosure on Re-Scoring:**
   - All regex fixes were designed from `split_train.csv` errors and external edge-case review (`CALL_0092` train FP). After fixing `CALL_0092`, `split_test.csv` was re-scored (where `CALL_0100` FP also cleared without inspecting `CALL_0100`).
   - `llm_new.py` was never tuned on `split_test.csv`.

---

## 4. Comparative Analysis (Held-Out Test Set: `30` Calls)

> **Small-Sample Uncertainty Note:** With `n_pos = 5` (Agent), `4` (Customer), and `7` (Compliance), 95% Wilson confidence intervals are wide (e.g., `1.000` on `n=5` has CI `[0.566, 1.000]`). Treat this comparison alongside qualitative error behavior.

### Task 1A — Agent Profanity (`5` Positives, `25` Negatives) & Task 1B — Customer Profanity (`4` Positives, `26` Negatives)

| Approach | Accuracy | Precision | Recall | F1 | FP / FN | Mean Latency / Call | Cost / 100k Calls |
|---|---:|---:|---:|---:|---|---:|---:|
| **Rule-Based (`regex_new.py`)** | `1.000` | `1.000` | `1.000` | `1.000` | `0` / `0` | `~155 ms` (warmed) | `$0` (CPU) |
| **Pure ML (`ml_model.py`)** | `1.000` | `1.000` | `1.000` | `1.000` | `0` / `0` | `~82 ms` (warmed) | `$0` (CPU) |
| **LLM (`llm_new.py`)** | `1.000` | `1.000` | `1.000` | `1.000` | `0` / `0` | `890 ms` (`p95: 1.31 s`) | `~$42.13` |

### Task 2 — Privacy & Compliance Breach (`7` Positives, `23` Negatives)

| Approach | Accuracy | Precision | Recall | F1 | FP / FN | Mean Latency / Call | Cost / 100k Calls |
|---|---:|---:|---:|---:|---|---:|---:|
| **Rule-Based (`regex_new.py`)** | `1.000` | `1.000` | `1.000` | `1.000` | `0` / `0` | `~155 ms` (warmed) | `$0` (CPU) |
| **Pure ML (`ml_model.py`)** | `0.867` | `1.000` | `0.429` | `0.600` | `0` / `4` (`CALL_0005, 0059, 0062, 0065`) | `~82 ms` (warmed) | `$0` (CPU) |
| **LLM (`llm_new.py`)** | `0.967` | `1.000` | `0.857` | `0.923` | `0` / `1` (`CALL_0062`) | `890 ms` (`p95: 1.31 s`) | `~$42.13` |

### Qualitative Comparison

| Dimension | Rule-Based (`regex_new.py`) | Pure ML (`ml_model.py`) | LLM (`llm_new.py`) |
|---|---|---|---|
| **Scalability** | Linear, CPU-only, scales to millions of calls/day | High throughput on CPU/GPU batching (`~82 ms/call`) | Limited by API rate limits (15 RPM Free Tier) & network I/O |
| **Ease of Maintenance** | Easy to patch single phrases; harder as rules interact | Easy to retrain as new human labels arrive via active learning | Easiest to adapt to new policy rules via prompt edits |
| **Strengths** | Zero cost, deterministic, exact trigger auditability, strong sequential state tracking | Catches paraphrases & obfuscations; calibrated confidence scores; no API dependency | Understands nuance, sarcasm, and novel phrasing without labeled training data |
| **Limitations** | Brittle to unseen slang/ASR errors; requires manual pattern curation | Needs far more labeled calls for sequential compliance (`0.429` recall at `N=70`) | Highest latency & cost; external API PII exposure on free tiers |

---

## 5. Production Recommendations & Privacy

- **Task 1 (Profanity Detection):** **Rule-Based (`regex_new.py`) as Tier-1 filter + Pure ML (`ml_model.py`) for paraphrased abuse.** Rules catch explicit/Hinglish/masked abuse at `$0` cost, while ML generalizes to indirect insults once human-in-the-loop labeling scales beyond 500+ positive utterances.
- **Task 2 (Privacy & Compliance):** **Rule-Based state machine (`regex_new.py`) for deterministic KYC ordering + LLM (`llm_new.py`) for ambiguous/escalated calls.** Pure ML should **not** be deployed alone for Task 2 until 500+ diverse breach calls are annotated.
- **Critical PII & Data-Privacy Requirement:**
  > On the free Gemini tier, inputs may be used for model improvement under Google's terms. For a privacy-compliance product handling real customer financial data, production deployment requires either a **zero-data-retention enterprise API tier**, or a **locally hosted open-source LLM** (e.g., Llama 3, Mistral) with PII redaction so customer data never leaves the organization's infrastructure.

---

## 6. Edge Cases: Handled vs. Not Yet Handled

### Handled & Regression-Tested (`tests/test_regex_edge_cases.py` — 28/28 Passing)
- **Negated accusations:** *"This is not a fraud, sir."* → **Clean**
- **Personal names containing profanity substrings:** *"Mr Dick Johnson"* → **Clean**
- **Substrings inside normal words:** *"harassment"* (contains `ass`), *"sale deed"* (contains Hinglish `sale`) → **Clean**
- **Polite legal policy notices vs. coercive threats:** *"As per policy, legal action may be initiated..."* → **Clean**, whereas *"Pay today or I will take legal action against you"* → **Flagged**
- **Payment promises mistaken for 4-digit IDs:** *"I can pay 2000 by Friday"* → **Does NOT verify identity**
- **Refusals/deflections to address prompts:** *"I am not telling you"* / *"Why do you need that?"* → **Does NOT verify identity**
- **Kind-matched verification & chatter tolerance:** DOB prompts only accept dates (*"22nd January 1992. Now what?"* verifies), ID prompts only accept IDs/digits, and Agent-leaked IDs (*"Confirm your customer ID ending with 4412"*) do **not** verify.
- **Streamlit resilience:** Persistent `st.session_state`, explicit `ERROR` display (never silent Clean), and macOS `__MACOSX`/`._*` ZIP fork skipping.

### Not Yet Handled (Known Limitations)
- **Implicit/soft financial hints without keywords or numbers** (e.g., *"You know why I'm calling about last month's trouble"* without amounts/status words) can still slip past regex.
- **Multi-turn/split KYC answers** where a customer gives half a detail across two turns or corrects a typo in a follow-up turn.
- **Heavy code-switched Hinglish compliance phrases** (e.g., *"Aapka pandrah hazaar baaki hai"* with spelled-out Hindi numbers) are not yet covered by `regex_new.py` currency patterns.
- **Zero-shot LLM reverse-verification:** `llm_new.py` missed `CALL_0062` (agent stating digits) under the compact prompt.

---

## 7. Streamlit Application & Setup / Run Instructions

### Streamlit UI (`app.py` — Black, White & Purple Theme)
1. **Inputs:** Upload one or more `.json` files (or a `.zip`), or select a sample call from `dataset/`. Choose **Task** (`Full Call Audit`, `Profanity Detection`, `Privacy & Compliance Violation`) and **Approach** (`Rule-Based (Regex)`, `Machine Learning`, `LLM`).
2. **Outputs:** Displays **Present / Not Present** badge (or **ERROR** on failure), identified speaker(s) (**Agent / Customer**), max confidence score, per-call summary table, exact flagged snippets with line numbers & timestamps, and a color-highlighted full transcript.
3. **Exports:** One-click downloads for **Excel (`.xlsx`)**, **Summary CSV (`.csv`)**, and **Full JSON (`.json`)**.

### Setup & Execution Commands

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure Gemini API Key (only needed if running LLM)
# Add GEMINI_API_KEY=your_key_here to .env (or Streamlit Secrets)

# 3. Launch the Streamlit App
python -m streamlit run app.py
```

#### CLI Commands (Optional — Individual Methods & Evaluation)
```powershell
# Run edge-case regression tests (28 tests)
python tests/test_regex_edge_cases.py

# Run Rule-Based & Pure ML on held-out test split (no API cost)
python regex_new.py --split splits/split_test.csv --out results/test_rule.json
python ml_model.py train --gt ground_truth/manual_labels.json --split splits/split_train.csv
python ml_model.py run   --split splits/split_test.csv --out results/test_ml.json

# Compare saved results (uses existing results/test_llm.json without re-calling Gemini)
python compare.py report splits/split_test.csv --rule results/test_rule.json --ml results/test_ml.json --llm results/test_llm.json
```
