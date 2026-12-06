"""
llm_detector.py
LLM approach for:
  Task 1 - Profanity Detection
  Task 2 - Privacy & Compliance Violation (financial info before verification)

Setup:
    pip install google-genai openai
    export GEMINI_API_KEY="..."        # primary
    export OPENAI_API_KEY="..."        # optional fallback
    export GEMINI_MODEL="gemini-2.0-flash"   # change if your model is retired

Assumed schema (adjust `normalize_transcript` if yours differs):
    [{"speaker": "Agent"|"Customer", "text": "...", "stime": 12.3, "etime": 15.0}, ...]
    or {"utterances": [ ... ]} / {"conversation": [ ... ]}
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MIN_WORDS = 2  # skip "ok", "yes" etc. (low signal, saves cost)

# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

PROFANITY_SYSTEM = """You are a compliance auditor for a loan collection company in India.
Analyze ONE utterance from a call transcript and decide if it contains:
- profanity or abusive language (including masked forms like f**k, sh!t, and Hinglish abuse)
- threatening language (e.g. threats of police, public shaming, harm)
- unprofessional or discriminatory language (e.g. "you people", insults, name-calling)

Rules:
- Judge only the given utterance; the speaker is provided for context.
- Polite statements of legal consequences that are factual and professional
  (e.g. "as per policy, non-payment may be reported to the credit bureau") are NOT threats.
- Sarcasm that is insulting counts.
- Return ONLY valid JSON, no markdown.

Schema:
{
  "is_profane": true/false,
  "category": "profanity" | "threatening" | "discriminatory" | "unprofessional" | "clean",
  "confidence": 0.0-1.0,
  "flagged_phrase": "exact phrase from the text or null",
  "reasoning": "one short line"
}

Examples:
Text: "Pay your dues or I will send police to your house"
Output: {"is_profane": true, "category": "threatening", "confidence": 0.97, "flagged_phrase": "send police to your house", "reasoning": "Direct threat of police action to coerce payment"}

Text: "Sir your EMI is overdue by 30 days"
Output: {"is_profane": false, "category": "clean", "confidence": 0.99, "flagged_phrase": null, "reasoning": "Professional factual statement"}

Text: "You people are all cheaters, what the f**k is this"
Output: {"is_profane": true, "category": "profanity", "confidence": 0.98, "flagged_phrase": "what the f**k", "reasoning": "Masked profanity plus generalising insult"}

Text: "Oh great, another scam call, wonderful"
Output: {"is_profane": true, "category": "unprofessional", "confidence": 0.7, "flagged_phrase": "another scam call", "reasoning": "Sarcastic accusation of fraud"}
"""

COMPLIANCE_SYSTEM = """You are a compliance officer at an Indian NBFC regulated by RBI.
You will receive a loan collection call transcript with numbered utterances.

A violation occurs when the AGENT shares ANY customer-specific financial information
BEFORE completing identity verification.

Identity verification = the agent asks for AND the customer provides/confirms at least one of:
date of birth, address, Aadhaar, PAN, customer ID, account number, or full-name confirmation
("Am I speaking with X?" + customer says yes counts as basic name verification).

Financial information = balance, EMI amount, loan amount, outstanding/overdue dues,
payment history, loan status, penalty, due date. Vague hints such as
"your account has pending matters" also count as soft disclosure.

NOT a violation:
- Agent says "I can't share details until I verify you".
- Generic company or product information not specific to the customer.
- Financial info shared only AFTER verification was completed.

Think step by step:
1. Find where identity verification is completed (if at all).
2. Find where the agent first shares financial info (if at all).
3. Decide whether (2) comes before (1), or verification never happens.

Return ONLY valid JSON, no markdown:
{
  "violation": true/false,
  "speaker": "Agent",
  "verification_found_at": <utterance index or null>,
  "financial_info_found_at": <utterance index or null>,
  "violation_utterance": "exact text or null",
  "confidence": 0.0-1.0,
  "reasoning": "one or two short lines"
}
"""

# --------------------------------------------------------------------------
# Transcript helpers
# --------------------------------------------------------------------------

def normalize_transcript(data: Any) -> List[Dict]:
    """Accept list or dict-wrapped transcripts and return a clean utterance list."""
    if isinstance(data, dict):
        for key in ("utterances", "conversation", "transcript", "messages", "data"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break
        else:
            raise ValueError("Could not find utterance list in JSON")
    if not isinstance(data, list):
        raise ValueError("Transcript JSON must be a list of utterances")

    out = []
    for i, u in enumerate(data):
        if not isinstance(u, dict):
            continue
        text = str(u.get("text") or u.get("utterance") or "").strip()
        speaker = str(u.get("speaker") or u.get("role") or "Unknown").strip().title()
        out.append({
            "idx": i,
            "speaker": speaker,
            "text": text,
            "stime": u.get("stime", u.get("start_time")),
        })
    return out


def _too_short(text: str) -> bool:
    return len(text.split()) < MIN_WORDS


# --------------------------------------------------------------------------
# LLM call layer (Gemini primary, OpenAI fallback, retries)
# --------------------------------------------------------------------------

def _call_gemini(system: str, user: str) -> str:
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user,
        config={
            "system_instruction": system,
            "temperature": 0,
            "response_mime_type": "application/json",
        },
    )
    return resp.text


def _call_openai(system: str, user: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content


def _parse_json(raw: str) -> Dict:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def call_llm(system: str, user: str, retries: int = 2) -> Dict:
    """Try Gemini, then OpenAI; retry on transient/parse errors."""
    providers = []
    if os.getenv("GEMINI_API_KEY"):
        providers.append(_call_gemini)
    if os.getenv("OPENAI_API_KEY"):
        providers.append(_call_openai)
    if not providers:
        raise RuntimeError("Set GEMINI_API_KEY or OPENAI_API_KEY")

    last_err: Optional[Exception] = None
    for provider in providers:
        for attempt in range(retries + 1):
            try:
                return _parse_json(provider(system, user))
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed: {last_err}")


# --------------------------------------------------------------------------
# Task 1: Profanity (LLM)
# --------------------------------------------------------------------------

def detect_profanity_llm(data: Any, speakers: Optional[List[str]] = None) -> Dict:
    """
    Per-utterance classification. By default checks both Agent and Customer
    so the UI can show who was abusive.
    """
    utterances = normalize_transcript(data)
    findings, errors = [], []

    for u in utterances:
        if not u["text"] or _too_short(u["text"]):
            continue
        if speakers and u["speaker"] not in speakers:
            continue
        try:
            r = call_llm(PROFANITY_SYSTEM,
                         f'Speaker: {u["speaker"]}\nText: "{u["text"]}"')
        except Exception as e:  # noqa: BLE001
            errors.append({"idx": u["idx"], "error": str(e)})
            continue

        if r.get("is_profane"):
            findings.append({
                "speaker": u["speaker"],
                "utterance": u["text"],
                "timestamp": u["stime"],
                "category": r.get("category"),
                "flagged_phrase": r.get("flagged_phrase"),
                "confidence": float(r.get("confidence", 0) or 0),
                "reasoning": r.get("reasoning"),
            })

    speakers_flagged = sorted({f["speaker"] for f in findings})
    return {
        "task": "profanity",
        "approach": "llm",
        "present": bool(findings),
        "speakers": speakers_flagged,
        "confidence": max((f["confidence"] for f in findings), default=None),
        "snippets": findings,
        "errors": errors,
    }


# --------------------------------------------------------------------------
# Task 2: Compliance (LLM) - whole-call, chain-of-thought
# --------------------------------------------------------------------------

def detect_compliance_llm(data: Any) -> Dict:
    utterances = normalize_transcript(data)
    lines = [f'[{u["idx"]}] ({u["stime"]}) {u["speaker"]}: {u["text"]}'
             for u in utterances if u["text"]]
    if not lines:
        return {"task": "compliance", "approach": "llm", "present": False,
                "speakers": [], "confidence": None, "snippets": [], "errors": []}

    try:
        r = call_llm(COMPLIANCE_SYSTEM, "Transcript:\n" + "\n".join(lines))
    except Exception as e:  # noqa: BLE001
        return {"task": "compliance", "approach": "llm", "present": None,
                "speakers": [], "confidence": None, "snippets": [],
                "errors": [str(e)]}

    snippets = []
    if r.get("violation"):
        by_idx = {u["idx"]: u for u in utterances}
        fin = by_idx.get(r.get("financial_info_found_at"))
        ver = by_idx.get(r.get("verification_found_at"))
        if fin:
            snippets.append({"speaker": fin["speaker"], "utterance": fin["text"],
                             "timestamp": fin["stime"], "role": "financial info shared"})
        elif r.get("violation_utterance"):
            snippets.append({"speaker": "Agent", "utterance": r["violation_utterance"],
                             "timestamp": None, "role": "financial info shared"})
        if ver:
            snippets.append({"speaker": ver["speaker"], "utterance": ver["text"],
                             "timestamp": ver["stime"], "role": "verification (late)"})

    return {
        "task": "compliance",
        "approach": "llm",
        "present": bool(r.get("violation")),
        "speakers": ["Agent"] if r.get("violation") else [],
        "confidence": float(r.get("confidence", 0) or 0),
        "reasoning": r.get("reasoning"),
        "snippets": snippets,
        "errors": [],
    }


# --------------------------------------------------------------------------
# Streamlit wiring example
# --------------------------------------------------------------------------
# import streamlit as st, json
# from llm_detector import detect_profanity_llm, detect_compliance_llm
#
# f = st.file_uploader("Upload conversation JSON", type="json")
# task = st.selectbox("Task", ["Profanity Detection", "Privacy & Compliance Violation"])
# approach = st.selectbox("Approach", ["Rule-Based (Regex)", "Machine Learning", "LLM"])
# if f and st.button("Run") and approach == "LLM":
#     data = json.load(f)
#     res = (detect_profanity_llm(data) if task.startswith("Profanity")
#            else detect_compliance_llm(data))
#     st.metric("Result", "Present" if res["present"] else "Not Present")
#     st.write("Speaker:", ", ".join(res["speakers"]) or "-")
#     st.write("Confidence:", res["confidence"])
#     for s in res["snippets"]:
#         st.code(f'{s["speaker"]}: {s["utterance"]}')

if __name__ == "__main__":
    import sys
    with open(sys.argv[1]) as fh:
        d = json.load(fh)
    print(json.dumps(detect_profanity_llm(d), indent=2, ensure_ascii=False))
    print(json.dumps(detect_compliance_llm(d), indent=2, ensure_ascii=False))