"""
app.py - Loan Collection Call Audit UI (Black, White & Purple theme)

Run:  python -m streamlit run app.py

  * Upload JSON file(s) or a ZIP of JSONs (or pick a call from ./dataset).
  * Choose a task and ONE of three independent methods: Rule-Based, ML, LLM.
  * Results live in st.session_state, so changing a widget never wipes them.
  * Failures are reported as ERROR - never silently shown as "Clean".
  * Export as Excel (.xlsx), CSV or JSON.
"""

import io
import json
import os
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Call Audit · Profanity & Compliance", page_icon="🟣", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0D0D12; color: #FFFFFF; }
    section[data-testid="stSidebar"] { background-color: #14141D !important; border-right: 1px solid #3B1D7A; }
    section[data-testid="stSidebar"] * { color: #F5F3FF !important; }
    .audit-header { background: linear-gradient(135deg, #14141E 0%, #2E1065 100%); border: 1px solid #7C3AED;
        border-radius: 14px; padding: 20px 26px; margin-bottom: 18px; }
    .audit-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; color: #FFFFFF; }
    .audit-header p { margin: 6px 0 0 0; color: #DDD6FE; font-size: 0.95rem; }
    .badge-present { display:inline-block; background:#7C3AED; color:#FFF; font-weight:700; padding:7px 16px;
        border-radius:999px; border:1px solid #C4B5FD; }
    .badge-clean { display:inline-block; background:#FFF; color:#0D0D12; font-weight:700; padding:7px 16px;
        border-radius:999px; border:2px solid #7C3AED; }
    .badge-error { display:inline-block; background:#000; color:#FFF; font-weight:700; padding:7px 16px;
        border-radius:999px; border:2px dashed #F5F3FF; }
    .metric-card { background:#161622; border:1px solid #3B1D7A; border-radius:12px; padding:14px 16px; min-height:88px; }
    .metric-label { color:#C4B5FD; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; margin-bottom:6px; }
    .metric-value { color:#FFF; font-size:1.2rem; font-weight:700; }
    .snippet-card { background:#161622; border-left:4px solid #8B5CF6; border:1px solid #2A2A3C;
        border-left:4px solid #8B5CF6; border-radius:10px; padding:14px 18px; margin-bottom:10px; }
    .utt-clean { background:#14141E; border:1px solid #232334; border-radius:8px; padding:10px 14px; margin-bottom:8px; color:#E5E7EB; }
    .utt-flagged { background:#261447; border:1px solid #A855F7; border-left:5px solid #A855F7; border-radius:8px;
        padding:10px 14px; margin-bottom:8px; color:#FFF; }
    div.stButton > button[kind="primary"] { background:#7C3AED !important; color:#FFF !important;
        border:1px solid #A78BFA !important; font-weight:600 !important; border-radius:8px !important; }
    div.stDownloadButton > button { background:#FFF !important; color:#0D0D12 !important;
        border:2px solid #7C3AED !important; font-weight:600 !important; border-radius:8px !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

TASKS = {
    "Full Call Audit (Both Tasks)": "both",
    "Profanity Detection": "profanity",
    "Privacy & Compliance Violation": "compliance",
}
APPROACHES = ["Rule-Based (Regex)", "Machine Learning", "LLM"]
NO_SAMPLE = "— None (use uploaded file) —"


# ------------------------------------------------------------------ cached loaders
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


# ------------------------------------------------------------------------ helpers
def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


def parse_json_payload(raw_obj, filename):
    if isinstance(raw_obj, dict):
        for key in ("utterances", "conversation", "transcript", "messages"):
            if isinstance(raw_obj.get(key), list):
                raw_obj = raw_obj[key]
                break
        else:
            raise ValueError("JSON object has no 'utterances' list.")
    if not isinstance(raw_obj, list) or not raw_obj:
        raise ValueError("Transcript must be a non-empty JSON list.")
    utts = []
    for u in raw_obj:
        if isinstance(u, dict):
            utts.append({"speaker": str(u.get("speaker", "Unknown")).strip().title(),
                         "text": str(u.get("text", "")).strip(),
                         "stime": u.get("stime"), "etime": u.get("etime")})
    if not any(u["text"] for u in utts):
        raise ValueError("No utterance text found.")
    return utts


def _is_zip_junk(name):
    """macOS zips add __MACOSX/ folders and '._file.json' resource forks that are not JSON."""
    parts = Path(name).parts
    return (not name.lower().endswith(".json") or name.endswith("/")
            or "__MACOSX" in parts or Path(name).name.startswith("."))


def load_conversations(uploaded_files, picked_sample):
    """Returns (conversations, warnings). One bad file never crashes the whole upload."""
    convos, warns = [], []

    def add(stem, raw_bytes, label):
        try:
            convos.append((stem, parse_json_payload(json.loads(raw_bytes.decode("utf-8-sig")), label)))
        except Exception as e:  # noqa: BLE001
            warns.append(f"{label}: skipped ({e})")

    if uploaded_files:
        for uf in uploaded_files:
            if uf.name.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(uf) as zf:
                        for info in sorted(zf.infolist(), key=lambda x: x.filename):
                            if info.is_dir() or _is_zip_junk(info.filename):
                                continue
                            add(Path(info.filename).stem, zf.read(info.filename), f"{uf.name}:{info.filename}")
                except zipfile.BadZipFile:
                    warns.append(f"{uf.name}: not a valid ZIP archive")
            else:
                add(Path(uf.name).stem, uf.read(), uf.name)
    elif picked_sample and picked_sample != NO_SAMPLE:
        p = Path("./dataset") / picked_sample
        add(p.stem, p.read_bytes(), p.name)
    return convos, warns


def error_result(call_id, approach, exc):
    return {"call_id": call_id, "status": f"Error: {type(exc).__name__}: {exc}", "approach": approach}


def run_single(call_id, utts, approach, task, prof_thr, fin_thr):
    """Never raises: any failure becomes an explicit Error result (not 'Clean')."""
    try:
        if approach == "Rule-Based (Regex)":
            return get_rule_module().analyze_call(call_id, utts)
        if approach == "Machine Learning":
            return get_ml_module().analyze_call_ml(call_id, utts, profanity_threshold=prof_thr,
                                                   financial_threshold=fin_thr)
        import llm_new as L
        if task == "both":
            return L.analyze_call_llm(call_id, utts)       # returns status "Error: ..." itself on failure
        res = {"call_id": call_id, "status": "Clean — No violations found",
               "approach": f"LLM ({L.MODEL})", "violations_found": []}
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
                    "violations": [comp["violation"]]}
        res["status"] = "Flagged" if res["violations_found"] else res["status"]
        if not res["violations_found"]:
            res.pop("violations_found")
        res["llm_usage"], res["rejected_ungrounded"] = usage, rej
        return res
    except Exception as e:  # noqa: BLE001
        return error_result(call_id, approach, e)


def is_error(res):
    return str(res.get("status", "")).startswith("Error")


def extract_snippets(result, task):
    snippets, flagged = [], {}
    if is_error(result):
        return snippets, flagged
    if task in ("profanity", "both"):
        for key, spk in (("agent_profanity", "Agent"), ("customer_profanity", "Customer")):
            for inc in result.get(key, {}).get("incidents", []):
                conf = inc.get("ml_confidence") if inc.get("ml_confidence") is not None else inc.get("llm_confidence")
                idx = inc.get("utterance_index")
                snippets.append({
                    "call_id": result["call_id"], "task_type": f"{spk} Profanity",
                    "line": inc.get("line", (idx + 1) if isinstance(idx, int) else "—"),
                    "utterance_index": idx, "speaker": spk, "time": inc.get("time", ""),
                    "stime": inc.get("stime"), "etime": inc.get("etime"),
                    "category": inc.get("category") or "profanity", "evidence": inc.get("evidence"),
                    "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                    "reasoning": inc.get("reasoning"), "text": inc.get("said", "")})
                if isinstance(idx, int):
                    flagged.setdefault(idx, []).append(f"{spk} Profanity")
    if task in ("compliance", "both"):
        for v in result.get("privacy_and_compliance", {}).get("violations", []):
            conf = v.get("ml_confidence") if v.get("ml_confidence") is not None else v.get("llm_confidence")
            idx = v.get("utterance_index")
            ev = v.get("evidence")
            if not ev:
                ev = ", ".join(v.get("sensitive_information_shared", []))
            snippets.append({
                "call_id": result["call_id"], "task_type": "Privacy & Compliance Breach",
                "line": v.get("line", (idx + 1) if isinstance(idx, int) else "—"),
                "utterance_index": idx, "speaker": "Agent", "time": v.get("time", ""),
                "stime": v.get("stime"), "etime": v.get("etime"),
                "category": v.get("category") or "financial_before_verification", "evidence": ev,
                "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                "reasoning": v.get("reasoning"), "text": v.get("agent_said", v.get("said", ""))})
            if isinstance(idx, int):
                flagged.setdefault(idx, []).append("Compliance Breach")
    return snippets, flagged


def build_summary_df(results, task):
    rows = []
    for r in results:
        if is_error(r):
            rows.append({"call_id": r["call_id"], "result": "ERROR (not analyzed)", "agent_profanity": "—",
                         "customer_profanity": "—", "compliance_breach": "—", "flagged_lines": None,
                         "max_confidence": None, "first_evidence": None, "first_timestamp": None,
                         "approach": r.get("approach", ""), "error": r["status"]})
            continue
        snips, _ = extract_snippets(r, task)
        confs = [s["confidence"] for s in snips if s["confidence"] is not None]
        use_p = task in ("profanity", "both")
        use_c = task in ("compliance", "both")
        rows.append({
            "call_id": r["call_id"],
            "result": "Present (Flagged)" if snips else "Not Present (Clean)",
            "agent_profanity": ("Yes" if "agent_profanity" in r else "No") if use_p else "—",
            "customer_profanity": ("Yes" if "customer_profanity" in r else "No") if use_p else "—",
            "compliance_breach": ("Yes" if "privacy_and_compliance" in r else "No") if use_c else "—",
            "flagged_lines": len(snips),
            "max_confidence": round(max(confs), 3) if confs else None,
            "first_evidence": snips[0]["evidence"] if snips else None,
            "first_timestamp": snips[0]["time"] if snips else None,
            "approach": r.get("approach", ""), "error": None})
    return pd.DataFrame(rows)


def to_excel_bytes(summary_df, lines_df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        summary_df.to_excel(w, index=False, sheet_name="Call_Summary")
        lines_df.to_excel(w, index=False, sheet_name="Flagged_Lines")
    return buf.getvalue()


LINE_COLS = ["call_id", "task_type", "line", "utterance_index", "speaker", "time", "stime", "etime",
             "category", "evidence", "confidence", "reasoning", "text"]


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## ⚙️ Audit Settings")
    task_label = st.selectbox("1. Detection Task", list(TASKS))
    approach = st.selectbox("2. Detection Method", APPROACHES)
    task = TASKS[task_label]
    prof_thr = fin_thr = None
    st.divider()
    if approach == "Rule-Based (Regex)":
        st.caption("Independent deterministic regex + two-step KYC state machine (`regex_new.py`).")
    elif approach == "Machine Learning":
        st.caption("Independent ML trained on manual labels (`ml_model.py`). No regex fallback.")
        if st.checkbox("Override CV-tuned thresholds", value=False):
            prof_thr = st.slider("Profanity threshold", 0.10, 0.95, 0.50, 0.05)
            fin_thr = st.slider("Compliance (call-level) threshold", 0.10, 0.95, 0.50, 0.05)
    else:
        st.caption("Independent single-pass Gemini Flash Lite (`llm_new.py`, tool-free, evidence-grounded).")
        key_input = st.text_input("Gemini API Key (optional if in .env / Secrets)", type="password")
        if key_input:
            os.environ["GEMINI_API_KEY"] = key_input
        elif not os.getenv("GEMINI_API_KEY"):
            try:
                os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
            except Exception:  # noqa: BLE001
                pass

# ------------------------------------------------------------------------------ main
st.markdown(
    '<div class="audit-header"><h1>🟣 Loan Collection Call Auditor</h1>'
    "<p>Upload conversation JSON(s) or ZIP · Pick Rule-Based, ML, or LLM · Export Excel / CSV / JSON</p></div>",
    unsafe_allow_html=True)

st.markdown("### 1 · Input Conversations")
c1, c2 = st.columns([2, 1])
with c1:
    uploaded_files = st.file_uploader("Upload one or more `.json` call files (or a `.zip` of JSONs)",
                                      type=["json", "zip"], accept_multiple_files=True)
with c2:
    samples = sorted(Path("./dataset").glob("*.json")) if Path("./dataset").exists() else []
    picked_sample = st.selectbox("Or choose a sample call from dataset/", [NO_SAMPLE] + [p.name for p in samples])

conversations, load_warnings = load_conversations(uploaded_files, picked_sample)
for w in load_warnings:
    st.warning(w)

run_clicked = False
if conversations:
    ci, cb = st.columns([3, 1])
    ci.caption(f"**Loaded calls:** `{len(conversations)}` · **Task:** `{task_label}` · **Method:** `{approach}`")
    run_clicked = cb.button("▶ Run Selected Method", type="primary", use_container_width=True)
else:
    st.info("Upload conversation JSON file(s) / ZIP above, or pick a sample call.")

# ---- compute once, store in session_state (survives every widget-triggered rerun) ----
if run_clicked:
    if approach == "LLM" and not os.getenv("GEMINI_API_KEY"):
        st.error("GEMINI_API_KEY is missing. Add it in the sidebar, `.env`, or Streamlit Secrets.")
    else:
        results, bar = [], st.progress(0, text=f"Running {approach}...")
        for i, (cid, utts) in enumerate(conversations, 1):
            results.append(run_single(cid, utts, approach, task, prof_thr, fin_thr))
            bar.progress(i / len(conversations), text=f"Analyzed {cid} ({i}/{len(conversations)})")
        bar.empty()
        st.session_state["audit"] = {
            "results": results, "task": task, "task_label": task_label, "approach": approach,
            "conversations": {cid: utts for cid, utts in conversations},
        }

audit = st.session_state.get("audit")

if audit is None:
    if len(conversations) == 1:
        cid, utts = conversations[0]
        with st.expander(f"Transcript Preview — {cid} ({len(utts)} utterances)", expanded=True):
            st.dataframe(pd.DataFrame([{"Line": i + 1, "Speaker": u["speaker"],
                                        "Time": fmt_range(u["stime"], u["etime"]), "Text": u["text"]}
                                       for i, u in enumerate(utts)]),
                         use_container_width=True, hide_index=True)
    st.stop()

# ----------------------------------------------------------------- render from state
results, a_task, a_approach = audit["results"], audit["task"], audit["approach"]
call_map = audit["conversations"]
errors = [r for r in results if is_error(r)]
ok_results = [r for r in results if not is_error(r)]

summary_df = build_summary_df(results, a_task)
all_snips = [s for r in ok_results for s in extract_snippets(r, a_task)[0]]
lines_df = pd.DataFrame(all_snips, columns=LINE_COLS) if all_snips else pd.DataFrame(columns=LINE_COLS)

st.divider()
st.markdown("### 2 · Detection Results & Values")
st.caption(f"Showing the last run: **{audit['task_label']}** · **{a_approach}** · {len(results)} call(s). "
           "Click **Run** again to refresh after changing inputs or settings.")

if errors:
    st.error(f"{len(errors)} of {len(results)} call(s) FAILED and were NOT analyzed. "
             "They are listed as ERROR below and are never counted as Clean.")
    for r in errors[:10]:
        st.code(f"{r['call_id']}: {r['status']}")
    if len(errors) > 10:
        st.caption(f"... and {len(errors) - 10} more (see the Summary Table).")

flagged_calls = int((summary_df["result"] == "Present (Flagged)").sum())
k1, k2, k3, k4 = st.columns(4)
with k1:
    if not ok_results:
        badge = '<span class="badge-error">⚠ ERROR</span>'
    elif flagged_calls:
        badge = '<span class="badge-present">🚩 PRESENT</span>'
    else:
        badge = '<span class="badge-clean">✓ NOT PRESENT</span>'
    st.markdown(f'<div class="metric-card"><div class="metric-label">Overall Status</div>{badge}</div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Flagged / Analyzed (Errors)</div>'
                f'<div class="metric-value">{flagged_calls} / {len(ok_results)} ({len(errors)})</div></div>', unsafe_allow_html=True)
with k3:
    ap = int((summary_df["agent_profanity"] == "Yes").sum())
    cp = int((summary_df["customer_profanity"] == "Yes").sum())
    st.markdown(f'<div class="metric-card"><div class="metric-label">Profanity (Agent / Cust)</div>'
                f'<div class="metric-value">{ap} / {cp}</div></div>', unsafe_allow_html=True)
with k4:
    co = int((summary_df["compliance_breach"] == "Yes").sum())
    st.markdown(f'<div class="metric-card"><div class="metric-label">Compliance Breaches</div>'
                f'<div class="metric-value">{co}</div></div>', unsafe_allow_html=True)

t_table, t_inspect, t_json = st.tabs(["Summary Table", f"Call Details & Transcript ({len(all_snips)} flagged lines)", "Raw JSON"])

with t_table:
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

with t_inspect:
    ids = [r["call_id"] for r in ok_results]
    if not ids:
        st.info("No successfully analyzed calls to inspect.")
    else:
        sel = st.selectbox("Inspect call", ids)
        sel_res = next(r for r in ok_results if r["call_id"] == sel)
        sel_utts = call_map[sel]
        sel_snips, fmap = extract_snippets(sel_res, a_task)
        if sel_snips:
            for i, s in enumerate(sel_snips, 1):
                conf = f" · Confidence: **{s['confidence']:.0%}**" if s["confidence"] is not None else ""
                st.markdown(
                    f'<div class="snippet-card"><div style="color:#C4B5FD;font-size:.85rem;font-weight:600;">'
                    f"#{i} · {s['task_type']} · Line {s['line']} [idx {s['utterance_index']}] · Speaker: "
                    f"<span style='color:#FFF'>{s['speaker']}</span> · Time: <span style='color:#FFF'>{s['time']} "
                    f"({s['stime']}s–{s['etime']}s)</span>{conf}</div>"
                    f'<div style="margin-top:8px;color:#FFF;">“{s["text"]}”</div>'
                    f'<div style="margin-top:6px;font-size:.85rem;color:#DDD6FE;"><b>Category:</b> <code>{s["category"]}</code>'
                    f" | <b>Evidence:</b> <code>{s['evidence'] or '—'}</code></div></div>",
                    unsafe_allow_html=True)
        else:
            st.success(f"`{sel}` is clean for **{audit['task_label']}**.")
        with st.expander("Full Highlighted Transcript", expanded=(len(ids) == 1)):
            for idx, u in enumerate(sel_utts):
                tags = fmap.get(idx)
                tag = (f" &nbsp;<span style='background:#7C3AED;color:#FFF;padding:2px 8px;border-radius:6px;"
                       f"font-size:.78rem;'>{' + '.join(tags)}</span>") if tags else ""
                st.markdown(
                    f'<div class="{"utt-flagged" if tags else "utt-clean"}"><span style="color:#C4B5FD;font-weight:600;">'
                    f"Line {idx + 1} [idx {idx}]</span> · <b>{u['speaker']}</b> · <span style='color:#A78BFA'>"
                    f"{fmt_range(u['stime'], u['etime'])} ({u['stime']}s–{u['etime']}s)</span>{tag}"
                    f'<div style="margin-top:4px;">{u["text"]}</div></div>', unsafe_allow_html=True)

with t_json:
    st.json(results if len(results) > 1 else results[0])

st.divider()
st.markdown("### 3 · Download Output Files")
stem = results[0]["call_id"] if len(results) == 1 else f"batch_{len(results)}_calls"
tag = a_approach.split()[0].lower()
d1, d2, d3 = st.columns(3)
d1.download_button("⬇ Excel (.xlsx)", to_excel_bytes(summary_df, lines_df), f"{stem}_{a_task}_{tag}.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
d2.download_button("⬇ Summary CSV (.csv)", summary_df.to_csv(index=False), f"{stem}_{a_task}_{tag}_summary.csv",
                   "text/csv", use_container_width=True)
d3.download_button("⬇ Full JSON (.json)", json.dumps(results if len(results) > 1 else results[0], indent=2, ensure_ascii=False),
                   f"{stem}_{a_task}_{tag}.json", "application/json", use_container_width=True)
