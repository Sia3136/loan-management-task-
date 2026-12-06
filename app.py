"""
app.py - Streamlit UI for Loan Collection Call Auditing

Run:   streamlit run app.py

Expected files in the same folder:
    analyzer_v2.py   (rule-based, exposes analyze_call(call_id, utterances))
    ml_analyzer.py   (+ ml_models/*.joblib from `python ml_analyzer.py train`)
    llm_analyzer.py  (needs GEMINI_API_KEY)
"""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Call Audit - Profanity & Compliance", page_icon="📞", layout="wide")

TASKS = {"Profanity Detection": "profanity", "Privacy & Compliance Violation": "compliance"}
APPROACHES = ["Rule-Based (Regex)", "Machine Learning", "LLM"]

# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def parse_transcript(uploaded) -> list[dict]:
    """Accept a list of utterances or a dict wrapping one. Raises ValueError with a clear message."""
    try:
        raw = json.load(uploaded)
    except json.JSONDecodeError as e:
        raise ValueError(f"File is not valid JSON: {e}")
    if isinstance(raw, dict):
        for key in ("utterances", "conversation", "transcript", "messages"):
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
        else:
            raise ValueError("JSON is an object but has no 'utterances' list.")
    if not isinstance(raw, list) or not raw:
        raise ValueError("Transcript must be a non-empty list of utterances.")
    utts = []
    for u in raw:
        if not isinstance(u, dict):
            continue
        utts.append({
            "speaker": str(u.get("speaker", "Unknown")).strip().title(),
            "text": str(u.get("text", "")).strip(),
            "stime": u.get("stime"),
            "etime": u.get("etime"),
        })
    if not any(u["text"] for u in utts):
        raise ValueError("No utterance text found in the file.")
    return utts


# --------------------------------------------------------------------------
# Runners - each returns a result dict in the shared analyze_call() structure
# --------------------------------------------------------------------------

def run_rule(call_id, utts, task):
    from analyzer_v2 import analyze_call
    return analyze_call(call_id, utts)


def run_ml(call_id, utts, task, prof_thr, fin_thr):
    from ml_analyzer import analyze_call_ml
    return analyze_call_ml(call_id, utts, profanity_threshold=prof_thr, financial_threshold=fin_thr)


def run_llm(call_id, utts, task, version):
    """Only the selected task is sent to the LLM (saves cost/latency)."""
    import llm_analyzer as L
    result = {"call_id": call_id, "status": "Clean — No violations found"}
    if task == "profanity":
        agent, cust, rejected, usage = L.detect_profanity(utts, version)
        if agent:
            result["agent_profanity"] = {"total_incidents": len(agent), "incidents": agent}
        if cust:
            result["customer_profanity"] = {"total_incidents": len(cust), "incidents": cust}
    else:
        comp, rejected, usage = L.detect_compliance(utts, version)
        if comp:
            result["privacy_and_compliance"] = {
                "total_violations": 1,
                "identity_verified_at": comp["verified_at"] or "Identity was never verified in this call",
                "violations": [comp["violation"]],
            }
    if len(result) > 2:
        result["status"] = "Flagged"
    result["llm_usage"] = usage
    result["rejected_ungrounded"] = rejected
    return result


# --------------------------------------------------------------------------
# Normalise any approach's output into what the UI shows
# --------------------------------------------------------------------------

def _conf(item):
    for k in ("ml_confidence", "llm_confidence", "confidence"):
        v = item.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def extract(result: dict, task: str) -> dict:
    snippets = []
    if task == "profanity":
        for key, speaker in (("agent_profanity", "Agent"), ("customer_profanity", "Customer")):
            for inc in result.get(key, {}).get("incidents", []):
                snippets.append({"speaker": speaker, "time": inc.get("time", ""),
                                 "text": inc.get("said", ""), "confidence": _conf(inc),
                                 "evidence": inc.get("evidence"), "category": inc.get("category"),
                                 "reasoning": inc.get("reasoning"), "context": None})
    else:
        for v in result.get("privacy_and_compliance", {}).get("violations", []):
            snippets.append({"speaker": "Agent", "time": v.get("time", ""),
                             "text": v.get("agent_said", ""), "confidence": _conf(v),
                             "evidence": v.get("evidence"), "category": "financial info before verification",
                             "reasoning": v.get("reasoning"),
                             "context": v.get("conversation_before_violation")})
    confs = [s["confidence"] for s in snippets if s["confidence"] is not None]
    return {
        "present": bool(snippets),
        "speakers": sorted({s["speaker"] for s in snippets}),
        "confidence": max(confs) if confs else None,
        "snippets": snippets,
        "identity": result.get("privacy_and_compliance", {}).get("identity_verified_at"),
    }


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    task_label = st.selectbox("Detection task", list(TASKS))
    approach = st.selectbox("Detection approach", APPROACHES)
    task = TASKS[task_label]

    prof_thr, fin_thr, prompt_ver = 0.5, 0.5, "v2"
    if approach == "Machine Learning":
        st.caption("Raise a threshold to reduce false positives.")
        prof_thr = st.slider("Profanity threshold", 0.1, 0.95, 0.5, 0.05)
        fin_thr = st.slider("Financial-disclosure threshold", 0.1, 0.95, 0.5, 0.05)
    elif approach == "LLM":
        prompt_ver = st.radio("Prompt version", ["v2", "v1"], horizontal=True,
                              help="v2 = final prompt (few-shot, grounded evidence)")
        key = st.text_input("Gemini API key", type="password",
                            help="Or set GEMINI_API_KEY in env / Streamlit secrets")
        if key:
            os.environ["GEMINI_API_KEY"] = key
        elif not os.getenv("GEMINI_API_KEY"):
            try:
                os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
            except Exception:  # noqa: BLE001
                pass

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

st.title("📞 Loan Collection Call Audit")
st.write("Upload a conversation JSON, pick a task and an approach, then run the detection.")

uploaded = st.file_uploader("Conversation JSON file", type=["json"])

if uploaded is None:
    st.info("Waiting for a JSON file. Expected: a list of utterances with "
            "`speaker`, `text`, `stime`, `etime`.")
    st.stop()

try:
    utterances = parse_transcript(uploaded)
except ValueError as e:
    st.error(str(e))
    st.stop()

call_id = Path(uploaded.name).stem
st.caption(f"**{call_id}** · {len(utterances)} utterances · {task_label} · {approach}")

with st.expander("View full conversation"):
    st.dataframe(pd.DataFrame([{"Speaker": u["speaker"], "Time": f'{u["stime"]}–{u["etime"]}',
                                "Text": u["text"]} for u in utterances]),
                 use_container_width=True, hide_index=True)

if not st.button("Run detection", type="primary"):
    st.stop()

if approach == "LLM" and not os.getenv("GEMINI_API_KEY"):
    st.error("Enter a Gemini API key in the sidebar (or set GEMINI_API_KEY).")
    st.stop()

with st.spinner(f"Running {approach}..."):
    try:
        if approach.startswith("Rule"):
            result = run_rule(call_id, utterances, task)
        elif approach == "Machine Learning":
            result = run_ml(call_id, utterances, task, prof_thr, fin_thr)
        else:
            result = run_llm(call_id, utterances, task, prompt_ver)
    except ImportError as e:
        st.error(f"Could not load the {approach} module: {e}")
        st.stop()
    except Exception as e:  # noqa: BLE001
        st.error(f"{approach} failed: {e}")
        st.stop()

if str(result.get("status", "")).startswith("Error"):
    st.error(result["status"])
    st.stop()

out = extract(result, task)

# ---- Result banner --------------------------------------------------------
c1, c2, c3 = st.columns(3)
if out["present"]:
    c1.error("### 🚩 Present")
else:
    c1.success("### ✅ Not Present")
c2.metric("Identified speaker", ", ".join(out["speakers"]) if out["speakers"] else "—")
c3.metric("Confidence", f'{out["confidence"]:.0%}' if out["confidence"] is not None
          else ("N/A (rule-based)" if approach.startswith("Rule") else "—"))

if task == "compliance" and out["identity"]:
    st.caption(f"Identity verification: {out['identity']}")
if approach == "Machine Learning" and "fallback" in str(result.get("approach", "")).lower():
    st.warning("ML models are not trained yet - this ran on the rule-based fallback.")

# ---- Supporting snippets ----------------------------------------------------
if out["present"]:
    st.subheader(f"Supporting snippets ({len(out['snippets'])})")
    for i, s in enumerate(out["snippets"], 1):
        conf = f' · confidence {s["confidence"]:.0%}' if s["confidence"] is not None else ""
        with st.container(border=True):
            st.markdown(f"**#{i} · {s['speaker']} · {s['time']}**{conf}")
            st.markdown(f"> {s['text']}")
            if s.get("evidence"):
                st.markdown(f"**Evidence:** `{s['evidence']}`")
            if s.get("category"):
                st.markdown(f"**Category:** {s['category']}")
            if s.get("reasoning"):
                st.markdown(f"**Reasoning:** {s['reasoning']}")
            if s.get("context"):
                with st.expander("Conversation before this point"):
                    for c in s["context"]:
                        st.markdown(f"**{c['speaker']}** ({c['time']}): {c['said']}")
else:
    st.write("No supporting snippets - nothing was flagged for this task.")

# ---- LLM usage ---------------------------------------------------------------
if approach == "LLM" and "llm_usage" in result:
    u = result["llm_usage"]
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latency", f'{u["latency_s"]} s')
    m2.metric("Tokens in / out", f'{u["tokens_in"]} / {u["tokens_out"]}')
    m3.metric("Cost", f'${u["cost_usd"]:.5f}')
    m4.metric("Ungrounded outputs rejected", result.get("rejected_ungrounded", 0))

with st.expander("Raw result JSON"):
    st.json(result)
st.download_button("Download result JSON", json.dumps(result, indent=2, ensure_ascii=False),
                   file_name=f"{call_id}_{task}_{approach.split()[0].lower()}.json",
                   mime="application/json")
