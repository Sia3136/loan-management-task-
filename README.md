# Loan Collection Conversation Audit — Rule-Based vs Pure ML vs LLM

Automated auditing system for Indian NBFC loan-collection transcripts across two tasks:
1. **Task 1 — Profanity & Verbal Abuse Detection** (distinguishing **Agent** vs **Customer** incidents with exact line numbers, timestamps, and matched evidence).
2. **Task 2 — Privacy & Compliance Violation Detection** (flagging **Agent** disclosures of customer-specific financial details prior to valid KYC identity verification).

All **three paths** (`regex_new.py`, `ML.PY`, `llm_new.py`) are **100% independent** with **zero fallback** between them.

---

## Project Structure

| File / Folder | Purpose |
|---|---|
| `app.py` | Streamlit UI (Black, White & Purple theme, single/multi-JSON & ZIP upload, Excel/CSV/JSON export) |
| `regex_new.py` | **Method 1 — Rule-Based:** Multi-layer regex (explicit, symbol-masked, Hinglish, threats, insults) + two-step KYC state machine |
| `ML.PY` | **Method 2 — Pure ML:** `all-MiniLM-L6-v2` embeddings + `char_wb` TF-IDF + `LogisticRegression` (3 classifiers, 5-fold `StratifiedGroupKFold`, zero regex fallback) |
| `llm_new.py` | **Method 3 — Cost-Optimized LLM:** Tool-free single-pass `gemini-3.5-flash-lite` structured JSON with verbatim grounding & order guard |
| `compare.py` | 3-way evaluation & latency/cost suite (separate Agent/Customer profanity & Compliance metrics + line/timestamp FP/FN traces) |
| `create_split.py` | Stratified 70/30 call-level train/test split generator (`splits/split_train.csv`, `splits/split_test.csv`) |
| `ml_models/` | Trained `.joblib` classifier bundles + 5-fold call-grouped CV metrics |
| `docs/LABELING_GUIDELINES.md` | One-page annotation & evaluation split guidelines |

---

## Setup & Installation

```powershell
pip install -r requirements.txt
```

- **Embedding Model (`ML.PY` / `app.py`):** First run downloads `all-MiniLM-L6-v2` (~80 MB) once and caches it locally (`@st.cache_resource` in Streamlit).
- **Gemini API Key (`llm_new.py` / `app.py`):**
  - **Local:** Put `GEMINI_API_KEY=your_key_here` in `.env` (git-ignored).
  - **Streamlit Cloud:** Set `GEMINI_API_KEY = "your_key_here"` in **App Settings → Secrets**.

---

## How to Run the Application & Individual Methods

### Option A — Streamlit Web App (Interactive + Multi-File + Excel/CSV/JSON Export)
```powershell
streamlit run app.py
```
1. Upload one or more conversation `.json` files (or a `.zip`), or choose a sample call from `dataset/`.
2. Select the **Task** (`Full Call Audit`, `Profanity Detection`, or `Privacy & Compliance Violation`) and **Method** (`Rule-Based (Regex)`, `Machine Learning`, or `LLM`).
3. Click **▶ Run Selected Method** to view the verdict, flagged lines, timestamps, and highlighted transcript, then download `.xlsx`, `.csv`, or `.json`.

### Option B — Run Each Method via CLI

1. **Rule-Based (`regex_new.py`):**
   ```powershell
   python regex_new.py --split splits/split_test.csv --out results/test_rule.json
   ```
2. **Pure Machine Learning (`ML.PY`):**
   ```powershell
   # Train strictly on 70% train split (required once before inference)
   python ML.PY train --split splits/split_train.csv

   # Run inference on held-out test split (or omit --split for all calls)
   python ML.PY run --split splits/split_test.csv --out results/test_ml.json
   ```
3. **LLM (`llm_new.py`):**
   ```powershell
   python llm_new.py --split splits/split_test.csv --out results/test_llm.json --workers 1
   ```
4. **Compare All 3 Methods + Latency Benchmark:**
   ```powershell
   python compare.py report splits/split_test.csv --rule results/test_rule.json --ml results/test_ml.json --llm results/test_llm.json
   python compare.py benchmark --data ./dataset --n 20
   ```
