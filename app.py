"""
app.py — Single-Page Loan Collection Call Audit UI (Charcoal, Lime & Paper)

Run:  python -m streamlit run app.py

Supports:
  • Single JSON file (1 conversation OR multiple conversations inside one JSON)
  • Multiple JSON files (e.g. selecting all files in a folder)
  • Zipped folder (.zip) containing JSON files (macOS __MACOSX / ._* skipped)
"""

import hashlib
import html
import io
import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from conversation_io import (
    MAX_JSON_FILES,
    MAX_JSON_FILE_BYTES,
    MAX_TOTAL_JSON_BYTES,
    MAX_TOTAL_UPLOAD_BYTES,
    MAX_UPLOAD_BYTES,
    load_uploaded_files,
)

load_dotenv()

st.set_page_config(
    page_title="Callguard · Conversation Audit",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Editorial Charcoal, Lime & Paper Theme ────────────────────────────────────
st.markdown(
    """
    <style>
    :root {
        --ink: #0b0d0b;
        --panel: #121512;
        --panel-raised: #1a1e19;
        --line: #323831;
        --lime: #d2ff3f;
        --lime-dim: #b6e52b;
        --paper: #f0f1e9;
        --text: #f5f6ef;
        --muted: #a3a99d;
        --dark-text: #171a15;
        --dark-muted: #62685e;
        --sans: Inter, "Helvetica Neue", Arial, sans-serif;
        --mono: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace;
    }
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        background: var(--ink) !important; color: var(--text) !important; font-family: var(--sans);
    }
    [data-testid="stHeader"] { background: transparent !important; }
    [data-testid="stSidebar"] { display: none !important; }
    [data-testid="stMainBlockContainer"] { max-width: 1500px; padding: 1.3rem 3.8vw 4rem; }
    [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
    .stMarkdown, .stText, label, h1, h2, h3, h4 { font-family: var(--sans); }
    .stSelectbox [role="group"] {
        background: var(--paper) !important; border: 1px solid #c8cbbf !important;
        border-radius: 2px !important; min-height: 46px;
    }
    .stSelectbox [role="combobox"] {
        background: transparent !important; color: var(--dark-text) !important;
        -webkit-text-fill-color: var(--dark-text) !important;
    }
    .stSelectbox [role="group"] button {
        background: transparent !important; border: 0 !important; color: var(--dark-text) !important;
    }
    .stSelectbox [role="group"]:focus-within {
        border-color: #8da821 !important; box-shadow:0 0 0 1px #8da821 !important;
    }
    [data-testid="stFileUploader"] {
        background: var(--paper) !important; border: 1px dashed #aeb3a4 !important;
        border-radius: 2px !important; padding: 13px !important;
    }
    [data-testid="stFileUploader"] * { color: var(--dark-text) !important; }
    [data-testid="stFileUploaderDropzone"] {
        background: var(--paper) !important; border:0 !important; min-height:105px;
    }
    [data-testid="stFileUploader"] button {
        background: var(--ink) !important; color: var(--paper) !important;
        border: 1px solid var(--ink) !important; border-radius: 2px !important;
    }
    [data-testid="stFileUploader"] button * { color: var(--paper) !important; }
    [data-testid="stFileChip"] {
        background: var(--paper) !important; border: 1px solid #c8cbbf !important;
        color: var(--dark-text) !important;
    }
    [data-testid="stFileChip"] * { color: var(--dark-text) !important; }
    [data-testid="stFileChipDeleteBtn"] button {
        background: transparent !important; border: 0 !important;
    }
    [data-testid="stFileChipDeleteBtn"] button * { color: var(--dark-text) !important; }
    [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span {
        color: var(--dark-muted) !important;
    }
    .topline {
        display:flex; align-items:center; justify-content:space-between; gap:16px;
        border-bottom:1px solid #30352e; padding:0 0 14px; margin-bottom:36px;
        color:var(--muted); font:500 .68rem/1.2 var(--mono); letter-spacing:.1em; text-transform:uppercase;
    }
    .brand { display:flex; align-items:center; gap:10px; color:var(--text); font:700 .84rem/1.2 var(--sans); letter-spacing:.07em; }
    .brand-mark {
        display:inline-flex; width:27px; height:27px; align-items:center; justify-content:center;
        border:1px solid var(--lime); border-radius:50%; color:var(--lime); font-size:.9rem;
    }
    .status-dot { display:inline-block; width:7px; height:7px; margin-right:8px; border-radius:50%; background:var(--lime); box-shadow:0 0 10px #d2ff3f99; }
    .hero-shell { position:relative; border-bottom:1px solid #30352e; padding:5px 0 25px; margin-bottom:33px; }
    .hero-grid { display:grid; grid-template-columns:minmax(0,1fr) 230px; gap:32px; align-items:end; }
    .hero-copy { max-width:900px; }
    .stMarkdown h1.hero-title {
        margin:15px 0 0; color:var(--text) !important; font:650 clamp(3.2rem,7.2vw,7.1rem)/.87 var(--sans);
        letter-spacing:-.075em; font-size:clamp(3.2rem,7.2vw,7.1rem) !important; line-height:.87 !important;
    }
    .hero-title em { color:var(--lime) !important; font-style:normal; }
    .hero-note { padding-bottom:8px; color:var(--muted) !important; font:400 .84rem/1.7 var(--sans); }
    .hero-note .pulse { color:var(--lime) !important; font:600 1.25rem/1 var(--mono); display:block; margin-bottom:14px; }
    .hero-strip {
        display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px 20px;
        margin-top:32px; padding:13px 0 0; border-top:1px solid #30352e;
        color:var(--muted); font:500 .62rem/1.5 var(--mono); letter-spacing:.12em; text-transform:uppercase;
    }
    .hero-strip b { color:var(--lime); font-weight:500; margin-right:8px; }
    .eyebrow, .section-kicker {
        color:var(--lime) !important; font:500 .67rem/1.4 var(--mono);
        letter-spacing:.13em; text-transform:uppercase;
    }
    .section-heading { margin:0 0 17px; }
    .stMarkdown h2.section-title {
        color:var(--text) !important; margin:8px 0 7px;
        font:550 clamp(1.7rem,3vw,2.4rem)/1.08 var(--sans); letter-spacing:-.045em;
    }
    .section-copy { color:var(--muted) !important; margin:0 0 16px; font:400 .88rem/1.6 var(--sans); }
    .setup-block { margin:28px 0 36px; }
    .ready-note {
        margin-top:12px; padding:11px 14px; background:#161b13; border-left:2px solid var(--lime);
        color:#d5e0c3 !important; font:500 .76rem/1.5 var(--mono);
    }
    .ready-note b { color:var(--lime); }
    .upload-hint { color:var(--dark-muted) !important; font:500 .66rem/1.4 var(--mono); letter-spacing:.06em; }
    .action-row { margin-top:13px; }
    .metric-card {
        background:var(--panel); border:1px solid var(--line);
        border-radius:2px; padding:16px 18px; min-height:97px;
    }
    .metric-label { color:var(--muted) !important; font:500 .64rem/1.4 var(--mono); text-transform:uppercase; letter-spacing:.11em; margin-bottom:11px; }
    .metric-value { color:var(--text) !important; font:650 1.2rem/1.3 var(--sans); letter-spacing:-.02em; }
    .metric-note { color:var(--muted) !important; font:400 .69rem/1.45 var(--sans); margin-top:8px; }
    .badge-present, .badge-clean, .badge-error {
        display:inline-flex; align-items:center; gap:7px; font-weight:700;
        padding:6px 12px; border-radius:2px; font-size:.86rem;
    }
    .badge-present { background:#dfff63; color:#1b2110 !important; border:1px solid var(--lime); }
    .badge-clean { background:#192119; color:#d3e2cf !important; border:1px solid #52634b; }
    .badge-error { background:#2b1d18; color:#ffd0bd !important; border:1px solid #995c43; }
    .snippet-card {
        background:var(--paper); border:1px solid #d5d7ce;
        border-left:3px solid #9dbb27; border-radius:2px;
        padding:15px 18px; margin-bottom:10px; color:var(--dark-text) !important;
    }
    .snippet-card p, .snippet-card span, .snippet-card b { color:var(--dark-text) !important; }
    .snippet-meta { color:#555d50 !important; font:500 .72rem/1.6 var(--mono); }
    .snippet-text { margin-top:9px; color:var(--dark-text) !important; font:500 1rem/1.55 var(--sans); }
    .snippet-evidence { margin-top:8px; color:#535b4d !important; font:400 .78rem/1.5 var(--sans); }
    .snippet-evidence code { color:#304c1c; background:#e2edca; border:1px solid #d0dfae; border-radius:2px; padding:2px 6px; }
    div.stButton > button[kind="primary"] {
        background:var(--lime) !important; color:#10130d !important;
        border:1px solid var(--lime) !important; font:650 .83rem/1.2 var(--sans) !important;
        border-radius:2px !important; min-height:48px; box-shadow:none !important;
        transition:filter .15s ease;
    }
    div.stButton > button[kind="primary"] * { color:#10130d !important; }
    div.stButton > button[kind="primary"]:hover { filter:brightness(1.08); }
    div.stButton > button:disabled { background:#32372f !important; border-color:#32372f !important; color:#9da398 !important; }
    div.stButton > button:disabled * { color:#9da398 !important; }
    div.stDownloadButton > button {
        background:transparent !important; color:var(--text) !important;
        border:1px solid #535a4e !important; font:500 .77rem/1.2 var(--mono) !important; border-radius:2px !important;
    }
    div.stDownloadButton > button * { color:var(--text) !important; }
    div.stDownloadButton > button:hover { border-color:var(--lime) !important; color:var(--lime) !important; }
    div[data-testid="stProgress"] > div > div { background:var(--lime) !important; }
    [data-testid="stDataFrame"] { border:1px solid #343a32; }
    hr { border-color:#30352e !important; }
    [data-testid="stAlert"] p { color:inherit !important; }
    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] { padding:1rem 1rem 2rem; }
        .hero-grid { grid-template-columns:1fr; gap:20px; }
        .hero-note { max-width:420px; }
        .hero-title { font-size:clamp(3.4rem,14vw,5.5rem); }
        .hero-strip { justify-content:flex-start; gap:10px 22px; }
        .topline { margin-bottom:25px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TASKS = {
    "Profanity Detection": "profanity",
    "Privacy & Compliance Violation": "compliance",
}
APPROACHES = ["Rule-Based (Regex)", "Machine Learning", "LLM"]


# ── Cached Loaders ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ML models (all-MiniLM-L6-v2 + classifiers)...")
def get_ml_module():
    import ml_model
    ml_model._get_embed_model()
    ml_model._load_bundles()
    return ml_model


@st.cache_resource(show_spinner="Loading Rule-Based engine...")
def get_rule_module():
    import regex_new
    return regex_new


# ── Runners (3 Independent Paths, Zero Fallback) ──────────────────────────────
def run_single(call_id, utts, approach, task):
    try:
        if approach == "Rule-Based (Regex)":
            return get_rule_module().analyze_call(call_id, utts)
        if approach == "Machine Learning":
            return get_ml_module().analyze_call_ml(call_id, utts)
        import llm_new as L
        res = {
            "call_id": call_id,
            "status": "Clean — No violations found",
            "approach": f"LLM ({L.MODEL})",
            "violations_found": [],
        }
        if task == "profanity":
            agent, cust, rej, usage = L.detect_profanity(utts)
            if agent:
                res["violations_found"].append("Agent Profanity")
                res["agent_profanity"] = {"total_incidents": len(agent), "incidents": agent}
            if cust:
                res["violations_found"].append("Customer Profanity")
                res["customer_profanity"] = {"total_incidents": len(cust), "incidents": cust}
        else:
            comp, rej, usage = L.detect_compliance(utts)
            if comp:
                res["violations_found"].append("Privacy and Compliance Breach")
                res["privacy_and_compliance"] = {
                    "total_violations": 1,
                    "identity_verified_at": comp["verified_at"] or "Identity was never verified in this call",
                    "violations": [comp["violation"]],
                }
        if res["violations_found"]:
            res["status"] = "Flagged"
        else:
            res.pop("violations_found", None)
        res["llm_usage"] = usage
        res["rejected_ungrounded"] = rej
        return res
    except Exception as e:  # noqa: BLE001
        return {"call_id": call_id, "status": f"Error: {type(e).__name__}: {e}", "approach": approach}


def is_error(res):
    return str(res.get("status", "")).startswith("Error")


def extract_snippets(result, task):
    snippets = []
    if is_error(result):
        return snippets
    if task == "profanity":
        for key, spk in (("agent_profanity", "Agent"), ("customer_profanity", "Customer")):
            for inc in result.get(key, {}).get("incidents", []):
                conf = inc.get("ml_confidence") if inc.get("ml_confidence") is not None else inc.get("llm_confidence")
                idx = inc.get("utterance_index")
                snippets.append({
                    "call_id": result["call_id"],
                    "speaker": spk,
                    "line": inc.get("line", (idx + 1) if isinstance(idx, int) else "—"),
                    "time": inc.get("time", ""),
                    "stime": inc.get("stime"),
                    "etime": inc.get("etime"),
                    "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                    "evidence": inc.get("evidence"),
                    "text": inc.get("said", ""),
                })
    else:
        for v in result.get("privacy_and_compliance", {}).get("violations", []):
            conf = v.get("ml_confidence") if v.get("ml_confidence") is not None else v.get("llm_confidence")
            idx = v.get("utterance_index")
            ev = v.get("evidence") or ", ".join(v.get("sensitive_information_shared", []))
            snippets.append({
                "call_id": result["call_id"],
                "speaker": "Agent",
                "line": v.get("line", (idx + 1) if isinstance(idx, int) else "—"),
                "time": v.get("time", ""),
                "stime": v.get("stime"),
                "etime": v.get("etime"),
                "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                "evidence": ev,
                "text": v.get("agent_said", v.get("said", "")),
            })
    return snippets


def build_summary_df(results, task):
    rows = []
    for r in results:
        if is_error(r):
            rows.append({
                "call_id": r["call_id"],
                "detection_result": "ERROR",
                "identified_speaker": "—",
                "confidence": None,
                "first_timestamp": None,
                "first_snippet": r["status"],
            })
            continue
        snips = extract_snippets(r, task)
        scores = [snippet["confidence"] for snippet in snips if snippet["confidence"] is not None]
        speakers = ", ".join(sorted({s["speaker"] for s in snips})) if snips else "—"
        rows.append({
            "call_id": r["call_id"],
            "detection_result": "Present" if snips else "Not Present",
            "identified_speaker": speakers,
            "confidence": max(scores) if scores else None,
            "first_timestamp": snips[0]["time"] if snips else None,
            "first_snippet": snips[0]["text"] if snips else None,
        })
    return pd.DataFrame(rows)


def to_excel_bytes(summary_df, lines_df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        summary_df.to_excel(w, index=False, sheet_name="Summary")
        lines_df.to_excel(w, index=False, sheet_name="Flagged_Snippets")
    return buf.getvalue()


# ── Single-Page UI ────────────────────────────────────────────────────────────
st.markdown(
    '<div class="topline"><div class="brand"><span class="brand-mark">◉</span> CALLGUARD <span style="color:#a3a99d;font-weight:450">/ CONVERSATION QA</span></div>'
    '<div><span class="status-dot"></span>TRANSCRIPT REVIEW / READY</div></div>'
    '<section class="hero-shell"><div class="hero-grid"><div class="hero-copy">'
    '<div class="eyebrow">01 &nbsp; CONVERSATION INTELLIGENCE</div>'
    '<h1 class="hero-title">Every call,<br><em>clearly heard.</em></h1></div>'
    '<div class="hero-note"><span class="pulse">⌁</span>Find the moment a conversation crossed the line—without scrubbing through every transcript.</div></div>'
    '<div class="hero-strip"><span><b>01</b> Upload transcripts</span><span><b>02</b> Choose detection</span>'
    '<span><b>03</b> Review evidence</span><span><b>04</b> Export results</span></div></section>',
    unsafe_allow_html=True,
)

# 1. File Upload
st.markdown('<div class="section-heading"><div class="section-kicker">02 &nbsp; YOUR INPUT</div>'
            '<h2 class="section-title">Bring the conversation into focus.</h2>'
            '<p class="section-copy">Choose individual JSON transcripts or one or more ZIP archives. A JSON can contain a single call or a batch.</p></div>',
            unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "DROP CONVERSATION FILES HERE",
    type=["json", "zip"],
    accept_multiple_files=True,
    help=(
        f"Up to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB per file and "
        f"{MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MB across this selection. "
        f"Each JSON is limited to {MAX_JSON_FILE_BYTES // (1024 * 1024)} MB; "
        f"expanded JSON is limited to {MAX_TOTAL_JSON_BYTES // (1024 * 1024)} MB total."
    ),
)

upload_signature = tuple(
    (
        uploaded_file.name,
        getattr(uploaded_file, "file_id", None)
        or hashlib.sha256(uploaded_file.getvalue()).hexdigest(),
        uploaded_file.size,
    )
    for uploaded_file in uploaded_files or []
)
if st.session_state.get("_upload_signature") != upload_signature:
    conversations, load_warnings = load_uploaded_files(uploaded_files)
    st.session_state["_upload_signature"] = upload_signature
    st.session_state["_uploaded_conversations"] = conversations
    st.session_state["_upload_warnings"] = load_warnings
else:
    conversations = st.session_state.get("_uploaded_conversations", [])
    load_warnings = st.session_state.get("_upload_warnings", [])
for w in load_warnings:
    st.warning(w)
if conversations:
    st.markdown(
        f'<div class="ready-note"><b>{len(conversations):,}</b> conversation(s) ready'
        f' &nbsp;·&nbsp; {len(uploaded_files or []):,} uploaded file(s)</div>',
        unsafe_allow_html=True,
    )
elif uploaded_files:
    st.warning("No valid conversations were found in the selected files.")
st.markdown(
    f'<div class="upload-hint">500 MB total upload &nbsp;·&nbsp; '
    f'{MAX_JSON_FILE_BYTES // (1024 * 1024)} MB / JSON &nbsp;·&nbsp; '
    f'{MAX_TOTAL_JSON_BYTES // (1024 * 1024)} MB expanded &nbsp;·&nbsp; '
    f'{MAX_JSON_FILES:,} JSON entries max &nbsp;·&nbsp; duplicate calls are skipped</div>',
    unsafe_allow_html=True,
)

# 2 & 3. Task & Approach Selection below uploader
st.markdown('<div class="section-heading" style="margin-top:34px"><div class="section-kicker">03 &nbsp; AUDIT SETTINGS</div>'
            '<h2 class="section-title">Set the lens.</h2>'
            '<p class="section-copy">Choose a review task and an independent detection approach.</p></div>',
            unsafe_allow_html=True)
col_t, col_a = st.columns(2)
with col_t:
    task_label = st.selectbox("DETECTION TASK", list(TASKS.keys()))
with col_a:
    approach = st.selectbox("DETECTION APPROACH", APPROACHES)

task = TASKS[task_label]

if approach == "LLM" and not os.getenv("GEMINI_API_KEY"):
    key_input = st.text_input("Gemini API Key (or set GEMINI_API_KEY in .env / Secrets)", type="password")
    if key_input:
        os.environ["GEMINI_API_KEY"] = key_input
    else:
        try:
            os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
        except Exception:  # noqa: BLE001
            pass

start_clicked = st.button(
    f"START AUDIT  →  {len(conversations):,} CONVERSATION(S)" if conversations else "START AUDIT  →  ADD A FILE FIRST",
    type="primary",
    use_container_width=True,
    disabled=(len(conversations) == 0),
)

if start_clicked:
    if approach == "LLM" and not os.getenv("GEMINI_API_KEY"):
        st.error("GEMINI_API_KEY is missing. Enter it above or in `.env`.")
    else:
        results = []
        bar = st.progress(0, text=f"Starting {approach}...")
        for i, (cid, utts) in enumerate(conversations, 1):
            results.append(run_single(cid, utts, approach, task))
            bar.progress(i / len(conversations), text=f"Processed {cid} ({i}/{len(conversations)})")
        bar.empty()
        st.session_state["audit"] = {
            "results": results,
            "task": task,
            "task_label": task_label,
            "approach": approach,
        }

audit = st.session_state.get("audit")
if audit is None:
    st.stop()

# ── Output Display ────────────────────────────────────────────────────────────
results = audit["results"]
a_task = audit["task"]
a_approach = audit["approach"]

errors = [r for r in results if is_error(r)]
ok_results = [r for r in results if not is_error(r)]
summary_df = build_summary_df(results, a_task)
all_snips = [s for r in ok_results for s in extract_snippets(r, a_task)]
lines_df = pd.DataFrame(all_snips) if all_snips else pd.DataFrame(
    columns=["call_id", "speaker", "line", "time", "stime", "etime", "confidence", "evidence", "text"]
)

st.divider()
st.subheader("Detection Output")
st.caption(f"Task: **{audit['task_label']}** · Approach: **{a_approach}** · Calls: **{len(results)}**")

if errors:
    st.error(f"{len(errors)} call(s) failed and are marked ERROR (never counted as Not Present).")

present_cnt = int((summary_df["detection_result"] == "Present").sum())
speaker_counts = {}
for snippet in all_snips:
    speaker_counts[snippet["speaker"]] = speaker_counts.get(snippet["speaker"], 0) + 1
speaker_summary = ", ".join(
    f"{html.escape(speaker)} ({count} snippets)"
    for speaker, count in sorted(speaker_counts.items())
)
confs = [s["confidence"] for s in all_snips if s["confidence"] is not None]

m1, m2, m3, m4 = st.columns(4)
with m1:
    if not ok_results:
        badge = '<span class="badge-error">⚠ ERROR</span>'
    elif present_cnt > 0:
        badge = '<span class="badge-present">🚩 Present</span>'
    else:
        badge = '<span class="badge-clean">✓ Not Present</span>'
    st.markdown(f'<div class="metric-card"><div class="metric-label">Detection Result</div>{badge}</div>', unsafe_allow_html=True)
with m2:
    spk_val = speaker_summary or "—"
    st.markdown(f'<div class="metric-card"><div class="metric-label">Identified Speaker</div><div class="metric-value">{spk_val}</div></div>', unsafe_allow_html=True)
with m3:
    if confs:
        conf_val = f"{max(confs):.0%}"
        if a_approach == "LLM":
            conf_note = f"Model-reported, not calibrated; {len(confs)} flagged snippet score(s)."
        else:
            conf_note = f"Highest classifier probability; {len(confs)} flagged snippet score(s)."
    elif a_approach == "Rule-Based (Regex)":
        conf_val = "Not available"
        conf_note = "Regex matching does not calculate probabilities."
    elif all_snips:
        conf_val = "Not returned"
        conf_note = "No valid scores were returned for flagged snippets."
    else:
        conf_val = "Not available"
        conf_note = "This analyzer does not score clean calls."
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Confidence Score</div>'
        f'<div class="metric-value">{conf_val}</div><div class="metric-note">{conf_note}</div></div>',
        unsafe_allow_html=True,
    )
with m4:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Flagged Calls / Total Calls</div>'
        f'<div class="metric-value">{present_cnt} / {len(results)}</div>'
        f'<div class="metric-note">{len(all_snips)} supporting snippets</div></div>',
        unsafe_allow_html=True,
    )

filter_cols = st.columns(3)
with filter_cols[0]:
    call_query = st.text_input("Search call ID", placeholder="e.g. CALL_0013")
with filter_cols[1]:
    result_filter = st.selectbox("Result filter", ["All", "Present", "Not Present", "ERROR"])
with filter_cols[2]:
    speaker_filter = st.selectbox("Speaker filter", ["All"] + sorted(speaker_counts))

filtered_summary = summary_df.copy()
if call_query:
    filtered_summary = filtered_summary[
        filtered_summary["call_id"].astype(str).str.contains(call_query, case=False, regex=False)
    ]
if result_filter != "All":
    filtered_summary = filtered_summary[filtered_summary["detection_result"] == result_filter]
if speaker_filter != "All":
    filtered_summary = filtered_summary[
        filtered_summary["identified_speaker"].astype(str).str.contains(speaker_filter, case=False, regex=False)
    ]
visible_call_ids = set(filtered_summary["call_id"].astype(str))
filtered_snips = [
    snippet for snippet in all_snips
    if str(snippet["call_id"]) in visible_call_ids
    and (speaker_filter == "All" or snippet["speaker"] == speaker_filter)
]
st.caption(
    f"Showing {len(filtered_summary):,} of {len(summary_df):,} calls and "
    f"{len(filtered_snips):,} of {len(all_snips):,} supporting snippets. "
    "Batch metrics above include all calls."
)
display_summary_df = summary_df.copy()
display_summary_df["confidence"] = display_summary_df["confidence"].map(
    lambda value: f"{value:.0%}" if pd.notna(value) else "Not available"
)
display_summary_df = display_summary_df.loc[filtered_summary.index]
st.dataframe(display_summary_df, use_container_width=True, hide_index=True)

if filtered_snips:
    st.markdown(f"#### Supporting Snippets & Timestamps · {len(filtered_snips)}")
    for i, s in enumerate(filtered_snips, 1):
        c_str = (
            f' · Score: <b>{s["confidence"]:.0%}</b>'
            if s["confidence"] is not None else " · Score: <b>Not available</b>"
        )
        call_id_html = html.escape(str(s["call_id"]))
        speaker_html = html.escape(str(s["speaker"]))
        time_html = html.escape(str(s["time"] or "—"))
        start_html = html.escape(str(s["stime"] if s["stime"] is not None else "—"))
        end_html = html.escape(str(s["etime"] if s["etime"] is not None else "—"))
        text_html = html.escape(str(s["text"] or ""))
        evidence_html = html.escape(str(s["evidence"] or "—"))
        st.markdown(
            f'<div class="snippet-card">'
            f'<div class="snippet-meta">#{i} · {call_id_html} · Line {html.escape(str(s["line"]))} · '
            f'Speaker: <b>{speaker_html}</b> · Time: <b>{time_html} ({start_html}s–{end_html}s)</b>{c_str}</div>'
            f'<div class="snippet-text">“{text_html}”</div>'
            f'<div class="snippet-evidence">Evidence: <code>{evidence_html}</code></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

# ── Downloads ─────────────────────────────────────────────────────────────────
st.divider()
st.markdown("#### Download Results")
stem = results[0]["call_id"] if len(results) == 1 else f"batch_{len(results)}_calls"
tag = a_approach.split()[0].lower()
d1, d2, d3 = st.columns(3)
d1.download_button("⬇ Excel (.xlsx)", to_excel_bytes(summary_df, lines_df), f"{stem}_{a_task}_{tag}.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
d2.download_button("⬇ CSV (.csv)", summary_df.to_csv(index=False), f"{stem}_{a_task}_{tag}.csv",
                   "text/csv", use_container_width=True)
d3.download_button("⬇ JSON (.json)", json.dumps(results if len(results) > 1 else results[0], indent=2, ensure_ascii=False),
                   f"{stem}_{a_task}_{tag}.json", "application/json", use_container_width=True)
