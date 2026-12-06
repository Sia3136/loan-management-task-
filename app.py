"""
app.py — Loan Collection Call Audit UI (Black, White & Purple Theme)

Features:
  • Upload one or multiple conversation JSON files (or a ZIP archive of JSONs),
    or pick a call from ./dataset.
  • Select Detection Task (Full Audit, Profanity Only, Compliance Only) and
    Method (Rule-Based Regex, Machine Learning, LLM) — 3 independent paths with
    zero fallback.
  • Displays call-level verdicts, highlighted transcript lines, timestamps,
    confidence scores, and exact evidence.
  • Export results directly as Excel (.xlsx), CSV (.csv), or JSON (.json).

Run:
    streamlit run app.py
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

st.set_page_config(
    page_title="Call Audit · Profanity & Compliance",
    page_icon="🟣",
    layout="wide",
)

# ── Black, White & Purple Wireframe CSS ───────────────────────────────────────
st.markdown(
    """
    <style>
    .stApp { background-color: #0D0D12; color: #FFFFFF; }
    section[data-testid="stSidebar"] {
        background-color: #14141D !important;
        border-right: 1px solid #3B1D7A;
    }
    section[data-testid="stSidebar"] * { color: #F5F3FF !important; }
    .audit-header {
        background: linear-gradient(135deg, #14141E 0%, #2E1065 100%);
        border: 1px solid #7C3AED;
        border-radius: 14px;
        padding: 20px 26px;
        margin-bottom: 18px;
    }
    .audit-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; color: #FFFFFF; }
    .audit-header p { margin: 6px 0 0 0; color: #DDD6FE; font-size: 0.95rem; }
    .badge-present {
        display: inline-block; background-color: #7C3AED; color: #FFFFFF;
        font-weight: 700; padding: 7px 16px; border-radius: 999px;
        font-size: 0.98rem; border: 1px solid #C4B5FD;
    }
    .badge-clean {
        display: inline-block; background-color: #FFFFFF; color: #0D0D12;
        font-weight: 700; padding: 7px 16px; border-radius: 999px;
        font-size: 0.98rem; border: 2px solid #7C3AED;
    }
    .metric-card {
        background-color: #161622; border: 1px solid #3B1D7A;
        border-radius: 12px; padding: 14px 16px; min-height: 88px;
    }
    .metric-label {
        color: #C4B5FD; font-size: 0.78rem; text-transform: uppercase;
        letter-spacing: 0.06em; margin-bottom: 6px;
    }
    .metric-value { color: #FFFFFF; font-size: 1.2rem; font-weight: 700; }
    .snippet-card {
        background-color: #161622; border-left: 4px solid #8B5CF6;
        border-top: 1px solid #2A2A3C; border-right: 1px solid #2A2A3C;
        border-bottom: 1px solid #2A2A3C; border-radius: 10px;
        padding: 14px 18px; margin-bottom: 10px;
    }
    .utt-clean {
        background-color: #14141E; border: 1px solid #232334;
        border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; color: #E5E7EB;
    }
    .utt-flagged {
        background-color: #261447; border: 1px solid #A855F7;
        border-left: 5px solid #A855F7; border-radius: 8px;
        padding: 10px 14px; margin-bottom: 8px; color: #FFFFFF;
    }
    div.stButton > button[kind="primary"] {
        background-color: #7C3AED !important; color: #FFFFFF !important;
        border: 1px solid #A78BFA !important; font-weight: 600 !important;
        border-radius: 8px !important;
    }
    div.stDownloadButton > button {
        background-color: #FFFFFF !important; color: #0D0D12 !important;
        border: 2px solid #7C3AED !important; font-weight: 600 !important;
        border-radius: 8px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TASKS = {
    "Full Call Audit (Both Tasks)": "both",
    "Profanity Detection": "profanity",
    "Privacy & Compliance Violation": "compliance",
}

APPROACHES = [
    "Rule-Based (Regex)",
    "Machine Learning",
    "LLM",
]


@st.cache_resource(show_spinner="Loading Pure ML models (all-MiniLM-L6-v2 + classifiers)...")
def get_ml_module():
    import ML as ml_mod
    ml_mod._get_embed_model()
    ml_mod._load_bundles()
    return ml_mod


@st.cache_resource(show_spinner="Loading Rule-Based engine...")
def get_rule_module():
    import regex_new
    return regex_new


def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


def parse_json_payload(raw_obj, filename: str) -> list[dict]:
    if isinstance(raw_obj, dict):
        for key in ("utterances", "conversation", "transcript", "messages"):
            if isinstance(raw_obj.get(key), list):
                raw_obj = raw_obj[key]
                break
        else:
            raise ValueError(f"{filename}: JSON object has no 'utterances' list.")
    if not isinstance(raw_obj, list) or not raw_obj:
        raise ValueError(f"{filename}: Transcript must be a non-empty JSON list.")
    utts = []
    for u in raw_obj:
        if not isinstance(u, dict):
            continue
        utts.append({
            "speaker": str(u.get("speaker", "Unknown")).strip().title(),
            "text": str(u.get("text", "")).strip(),
            "stime": u.get("stime"),
            "etime": u.get("etime"),
        })
    if not any(u["text"] for u in utts):
        raise ValueError(f"{filename}: No utterance text found.")
    return utts


def load_uploaded_conversations(uploaded_files, picked_sample) -> list[tuple[str, list[dict]]]:
    convos = []
    if uploaded_files:
        for uf in uploaded_files:
            name = uf.name
            if name.lower().endswith(".zip"):
                with zipfile.ZipFile(uf) as zf:
                    for info in sorted(zf.infolist(), key=lambda x: x.filename):
                        if info.is_dir() or not info.filename.lower().endswith(".json"):
                            continue
                        raw = json.loads(zf.read(info.filename).decode("utf-8"))
                        convos.append((Path(info.filename).stem, parse_json_payload(raw, info.filename)))
            else:
                raw = json.loads(uf.read().decode("utf-8"))
                convos.append((Path(name).stem, parse_json_payload(raw, name)))
    elif picked_sample and picked_sample != "— None (use uploaded file) —":
        p = Path("./dataset") / picked_sample
        raw = json.loads(p.read_text(encoding="utf-8"))
        convos.append((p.stem, parse_json_payload(raw, p.name)))
    return convos


def run_single(call_id: str, utts: list[dict], approach: str, task: str, prof_thr, fin_thr) -> dict:
    if approach == "Rule-Based (Regex)":
        return get_rule_module().analyze_call(call_id, utts)

    if approach == "Machine Learning":
        return get_ml_module().analyze_call_ml(
            call_id, utts, profanity_threshold=prof_thr, financial_threshold=fin_thr
        )

    import llm_new as L
    if task == "both":
        return L.analyze_call_llm(call_id, utts)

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


def extract_snippets(result: dict, task: str) -> tuple[list[dict], dict]:
    snippets = []
    flagged_indices = {}
    if task in ("profanity", "both"):
        for key, spk in (("agent_profanity", "Agent"), ("customer_profanity", "Customer")):
            for inc in result.get(key, {}).get("incidents", []):
                conf = inc.get("ml_confidence") if inc.get("ml_confidence") is not None else inc.get("llm_confidence")
                idx = inc.get("utterance_index")
                item = {
                    "call_id": result["call_id"],
                    "task_type": f"{spk} Profanity",
                    "line": inc.get("line", (idx + 1) if isinstance(idx, int) else "—"),
                    "utterance_index": idx,
                    "speaker": spk,
                    "time": inc.get("time", ""),
                    "stime": inc.get("stime"),
                    "etime": inc.get("etime"),
                    "category": inc.get("category") or "profanity",
                    "evidence": inc.get("evidence"),
                    "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                    "reasoning": inc.get("reasoning"),
                    "text": inc.get("said", ""),
                }
                snippets.append(item)
                if isinstance(idx, int):
                    flagged_indices.setdefault(idx, []).append(f"{spk} Profanity")

    if task in ("compliance", "both"):
        for v in result.get("privacy_and_compliance", {}).get("violations", []):
            conf = v.get("ml_confidence") if v.get("ml_confidence") is not None else v.get("llm_confidence")
            idx = v.get("utterance_index")
            item = {
                "call_id": result["call_id"],
                "task_type": "Privacy & Compliance Breach",
                "line": v.get("line", (idx + 1) if isinstance(idx, int) else "—"),
                "utterance_index": idx,
                "speaker": "Agent",
                "time": v.get("time", ""),
                "stime": v.get("stime"),
                "etime": v.get("etime"),
                "category": v.get("category") or "financial_before_verification",
                "evidence": v.get("evidence") or ", ".join(v.get("sensitive_information_shared", [])),
                "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                "reasoning": v.get("reasoning"),
                "text": v.get("agent_said", v.get("said", "")),
            }
            snippets.append(item)
            if isinstance(idx, int):
                flagged_indices.setdefault(idx, []).append("Compliance Breach")
    return snippets, flagged_indices


def build_summary_df(results: list[dict], task: str) -> pd.DataFrame:
    rows = []
    for r in results:
        snips, _ = extract_snippets(r, task)
        ap = int("agent_profanity" in r) if task in ("profanity", "both") else 0
        cp = int("customer_profanity" in r) if task in ("profanity", "both") else 0
        co = int("privacy_and_compliance" in r) if task in ("compliance", "both") else 0
        confs = [s["confidence"] for s in snips if s["confidence"] is not None]
        rows.append({
            "call_id": r["call_id"],
            "result": "Present (Flagged)" if snips else "Not Present (Clean)",
            "agent_profanity": "Yes" if ap else "No",
            "customer_profanity": "Yes" if cp else "No",
            "compliance_breach": "Yes" if co else "No",
            "flagged_lines": len(snips),
            "max_confidence": round(max(confs), 3) if confs else None,
            "first_evidence": snips[0]["evidence"] if snips else None,
            "first_timestamp": snips[0]["time"] if snips else None,
            "approach": r.get("approach", ""),
        })
    return pd.DataFrame(rows)


def to_excel_bytes(summary_df: pd.DataFrame, lines_df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="Call_Summary")
        lines_df.to_excel(writer, index=False, sheet_name="Flagged_Lines")
    return buf.getvalue()


# ── Sidebar Controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Audit Settings")
    task_label = st.selectbox("1. Detection Task", list(TASKS.keys()))
    approach = st.selectbox("2. Detection Method", APPROACHES)
    task = TASKS[task_label]

    prof_thr, fin_thr = None, None
    st.divider()
    if approach == "Rule-Based (Regex)":
        st.caption("Independent deterministic regex + two-step KYC state machine (`regex_new.py`).")
    elif approach == "Machine Learning":
        st.caption("Independent pure ML (`all-MiniLM-L6-v2` + char n-gram TF-IDF + LogReg, zero fallback).")
        if st.checkbox("Override CV-tuned thresholds", value=False):
            prof_thr = st.slider("Profanity threshold", 0.10, 0.95, 0.50, 0.05)
            fin_thr = st.slider("Financial disclosure threshold", 0.10, 0.95, 0.375, 0.05)
    elif approach == "LLM":
        st.caption("Independent single-pass Gemini Flash Lite (`llm_new.py`, tool-free, grounded).")
        key_input = st.text_input("Gemini API Key (optional if in .env / Secrets)", type="password")
        if key_input:
            os.environ["GEMINI_API_KEY"] = key_input
        elif not os.getenv("GEMINI_API_KEY"):
            try:
                os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
            except Exception:  # noqa: BLE001
                pass


# ── Main UI ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="audit-header">
        <h1>🟣 Loan Collection Call Auditor</h1>
        <p>Upload conversation JSON(s) or ZIP · Pick Rule-Based, ML, or LLM · Export Excel / CSV / JSON</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### 1 · Input Conversations")
in_col1, in_col2 = st.columns([2, 1])
with in_col1:
    uploaded_files = st.file_uploader(
        "Upload one or more `.json` call files (or a `.zip` containing JSONs)",
        type=["json", "zip"],
        accept_multiple_files=True,
    )
with in_col2:
    sample_files = sorted(Path("./dataset").glob("*.json")) if Path("./dataset").exists() else []
    sample_names = ["— None (use uploaded file) —"] + [p.name for p in sample_files]
    picked_sample = st.selectbox("Or choose a sample call from dataset/", sample_names)

try:
    conversations = load_uploaded_conversations(uploaded_files, picked_sample)
except Exception as err:  # noqa: BLE001
    st.error(f"Could not read input: {err}")
    st.stop()

if not conversations:
    st.info("Upload conversation JSON file(s) / ZIP on the left or pick a sample call on the right.")
    st.stop()

c_info, c_btn = st.columns([3, 1])
c_info.caption(
    f"**Loaded calls:** `{len(conversations)}` · **Task:** `{task_label}` · **Method:** `{approach}`"
)
run_clicked = c_btn.button("▶ Run Selected Method", type="primary", use_container_width=True)

if not run_clicked:
    if len(conversations) == 1:
        cid, utts = conversations[0]
        with st.expander(f"Transcript Preview — {cid} ({len(utts)} utterances)", expanded=True):
            st.dataframe(
                pd.DataFrame([
                    {"Line": i + 1, "Speaker": u["speaker"], "Time": fmt_range(u["stime"], u["etime"]), "Text": u["text"]}
                    for i, u in enumerate(utts)
                ]),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.write(f"Ready to analyze **{len(conversations)}** calls: " + ", ".join(c[0] for c in conversations[:10]) + ("..." if len(conversations) > 10 else ""))
    st.stop()

if approach == "LLM" and not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is missing. Add it in the sidebar, `.env`, or Streamlit Secrets.")
    st.stop()

all_results = []
all_snippets = []
progress = st.progress(0, text=f"Running {approach}...")

try:
    for idx, (cid, utts) in enumerate(conversations, 1):
        res = run_single(cid, utts, approach, task, prof_thr, fin_thr)
        all_results.append(res)
        snips, _ = extract_snippets(res, task)
        all_snippets.extend(snips)
        progress.progress(idx / len(conversations), text=f"Analyzed {cid} ({idx}/{len(conversations)})")
finally:
    progress.empty()

summary_df = build_summary_df(all_results, task)
lines_df = pd.DataFrame(all_snippets) if all_snippets else pd.DataFrame(
    columns=["call_id", "task_type", "line", "utterance_index", "speaker", "time", "stime", "etime", "category", "evidence", "confidence", "reasoning", "text"]
)

# ── Output Summary ────────────────────────────────────────────────────────────
st.divider()
st.markdown("### 2 · Detection Results & Values")

total_calls = len(all_results)
flagged_calls = int((summary_df["result"] == "Present (Flagged)").sum())

k1, k2, k3, k4 = st.columns(4)
with k1:
    badge = '<span class="badge-present">🚩 PRESENT</span>' if flagged_calls > 0 else '<span class="badge-clean">✓ NOT PRESENT</span>'
    st.markdown(f'<div class="metric-card"><div class="metric-label">Overall Status</div>{badge}</div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Calls Flagged / Total</div><div class="metric-value">{flagged_calls} / {total_calls}</div></div>', unsafe_allow_html=True)
with k3:
    ap_cnt = int((summary_df["agent_profanity"] == "Yes").sum())
    cp_cnt = int((summary_df["customer_profanity"] == "Yes").sum())
    st.markdown(f'<div class="metric-card"><div class="metric-label">Profanity (Agent / Cust)</div><div class="metric-value">{ap_cnt} / {cp_cnt}</div></div>', unsafe_allow_html=True)
with k4:
    co_cnt = int((summary_df["compliance_breach"] == "Yes").sum())
    st.markdown(f'<div class="metric-card"><div class="metric-label">Compliance Breaches</div><div class="metric-value">{co_cnt}</div></div>', unsafe_allow_html=True)

tab_table, tab_inspect, tab_json = st.tabs([
    "Summary Table",
    f"Call Details & Highlighted Transcript ({len(all_snippets)} flagged lines)",
    "Raw JSON",
])

with tab_table:
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

with tab_inspect:
    call_map = {cid: utts for cid, utts in conversations}
    selected_cid = st.selectbox("Inspect call", [r["call_id"] for r in all_results])
    sel_res = next(r for r in all_results if r["call_id"] == selected_cid)
    sel_utts = call_map[selected_cid]
    sel_snips, flagged_map = extract_snippets(sel_res, task)

    if sel_snips:
        for i, s in enumerate(sel_snips, 1):
            conf_str = f" · Confidence: **{s['confidence']:.0%}**" if s["confidence"] is not None else ""
            st.markdown(
                f"""
                <div class="snippet-card">
                    <div style="color:#C4B5FD; font-size:0.85rem; font-weight:600;">
                        #{i} · {s['task_type']} · Line {s['line']} [idx {s['utterance_index']}] ·
                        Speaker: <span style="color:#FFF;">{s['speaker']}</span> ·
                        Time: <span style="color:#FFF;">{s['time']} ({s['stime']}s–{s['etime']}s)</span>{conf_str}
                    </div>
                    <div style="margin-top:8px; font-size:1.0rem; color:#FFF;">“{s['text']}”</div>
                    <div style="margin-top:6px; font-size:0.85rem; color:#DDD6FE;">
                        <b>Category:</b> <code>{s['category']}</code> &nbsp;|&nbsp;
                        <b>Evidence:</b> <code>{s['evidence'] or '—'}</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.success(f"`{selected_cid}` is clean for **{task_label}**.")

    with st.expander("Full Highlighted Transcript", expanded=(len(conversations) == 1)):
        for idx, u in enumerate(sel_utts):
            tags = flagged_map.get(idx)
            cls = "utt-flagged" if tags else "utt-clean"
            tag_html = f" &nbsp; <span style='background:#7C3AED;color:#FFF;padding:2px 8px;border-radius:6px;font-size:0.78rem;'>{' + '.join(tags)}</span>" if tags else ""
            st.markdown(
                f"""
                <div class="{cls}">
                    <span style="color:#C4B5FD; font-weight:600;">Line {idx + 1} [idx {idx}]</span> ·
                    <b>{u['speaker']}</b> ·
                    <span style="color:#A78BFA;">{fmt_range(u['stime'], u['etime'])} ({u['stime']}s–{u['etime']}s)</span>{tag_html}
                    <div style="margin-top:4px;">{u['text']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_json:
    st.json(all_results if len(all_results) > 1 else all_results[0])

# ── Downloads (Excel, CSV, JSON) ──────────────────────────────────────────────
st.divider()
st.markdown("### 3 · Download Output Files")
d1, d2, d3 = st.columns(3)
stem = all_results[0]["call_id"] if len(all_results) == 1 else f"batch_{len(all_results)}_calls"
tag = approach.split()[0].lower()

with d1:
    st.download_button(
        "⬇ Download Excel (.xlsx)",
        data=to_excel_bytes(summary_df, lines_df),
        file_name=f"{stem}_{task}_{tag}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
with d2:
    st.download_button(
        "⬇ Download Summary CSV (.csv)",
        data=summary_df.to_csv(index=False),
        file_name=f"{stem}_{task}_{tag}_summary.csv",
        mime="text/csv",
        use_container_width=True,
    )
with d3:
    st.download_button(
        "⬇ Download Full JSON (.json)",
        data=json.dumps(all_results if len(all_results) > 1 else all_results[0], indent=2, ensure_ascii=False),
        file_name=f"{stem}_{task}_{tag}.json",
        mime="application/json",
        use_container_width=True,
    )
