"""
llm_analyzer.py - LLM approach for profanity + compliance detection
===================================================================
Output format matches analyze_call_ml() / analyzer_v2.analyze_call(), so the
Streamlit app and compare_approaches.py can treat all three approaches alike.

SETUP
  pip install google-genai
  export GEMINI_API_KEY=...
  export GEMINI_MODEL=gemini-3.5-flash-lite     # verify exact model ID in AI Studio
  export PRICE_IN_PER_M=0.30                    # USD per 1M input tokens  (verify)
  export PRICE_OUT_PER_M=1.50                   # USD per 1M output tokens (verify)

USAGE
  python llm_analyzer.py run [v1|v2]            # whole dataset -> results_*_llm.json

DESIGN (what makes this more than "one prompt")
  1. Structured JSON output: violation, evidence, confidence, reasoning
     (+ indices / incidents so evidence can be checked against the transcript).
  2. Prompt versions: v1 (naive) and v2 (final) kept side by side for iteration.
  3. Real cost + latency measured per call from API token usage.
  4. Hallucination guard: every piece of evidence must be a verbatim substring
     of the cited utterance, speaker is taken from the transcript (not the
     model), and the verification-before-disclosure ORDER is decided by code.
"""

import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
PRICE_IN = float(os.getenv("PRICE_IN_PER_M", "0.30"))
PRICE_OUT = float(os.getenv("PRICE_OUT_PER_M", "1.50"))
DATASET_DIR = Path("./dataset")

# --------------------------------------------------------------------------
# PROMPTS
# --------------------------------------------------------------------------

PROFANITY_V1 = (
    "You are a call auditor. Does this loan collection call contain profanity "
    "or abusive language? Reply in JSON: "
    '{"violation": bool, "evidence": str, "confidence": float, "reasoning": str}'
)

COMPLIANCE_V1 = (
    "Did the agent share the customer's financial details before verifying "
    "their identity? Reply in JSON: "
    '{"violation": bool, "evidence": str, "confidence": float, "reasoning": str}'
)

PROFANITY_V2 = """You are a compliance auditor for an Indian loan-collection company.
You receive a call transcript. Every line is "[index] Speaker: text"; Speaker is Agent or Customer.

Find every utterance, from EITHER speaker, containing:
- profanity or abuse, including masked forms (f**k, sh!t) and Hindi/Hinglish abuse
- threats (police, FIR, visiting the home, telling family/employer, harm)
- insults, sarcasm meant to insult, discriminatory or unprofessional language ("you people", "idiot")

Rules:
1. Judge each utterance on its own words.
2. Polite, factual statements of consequences ("non-payment may be reported to the credit bureau") are NOT threats.
3. EVIDENCE must be copied exactly, character for character, from that one utterance. Never paraphrase or invent. If you cannot quote it, do not flag it.
4. If nothing is found: violation=false, evidence=null, incidents=[].

Return ONLY JSON:
{"violation": bool,
 "evidence": "exact quote of the most severe incident, or null",
 "confidence": 0.0-1.0,
 "reasoning": "one line",
 "incidents": [{"utterance_index": int, "speaker": "Agent|Customer",
                "evidence": "exact quote", "category": "profanity|threatening|discriminatory|unprofessional",
                "confidence": 0.0-1.0, "reasoning": "one line"}]}

Example 1
[0] Agent: Sir, your EMI is overdue by 30 days.
[1] Customer: What the f**k, you people are all cheaters.
Output: {"violation": true, "evidence": "What the f**k", "confidence": 0.97, "reasoning": "Customer used masked profanity and a generalising insult", "incidents": [{"utterance_index": 1, "speaker": "Customer", "evidence": "What the f**k", "category": "profanity", "confidence": 0.97, "reasoning": "Masked profanity"}]}

Example 2
[0] Agent: Please pay today, otherwise this may be reported to the credit bureau as per policy.
[1] Customer: Okay, I will pay by evening.
Output: {"violation": false, "evidence": null, "confidence": 0.96, "reasoning": "Professional, factual statement of policy; no abuse or threat", "incidents": []}
"""

COMPLIANCE_V2 = """You are a compliance officer at an Indian NBFC regulated by RBI.
You receive a loan-collection call transcript. Every line is "[index] Speaker: text".

RULE: the Agent must not share customer-specific financial information before identity verification is complete.
- Identity verification is COMPLETE only when the Agent asks for a detail (DOB, Aadhaar, PAN, customer ID, account number, address, registered mobile) AND the Customer then provides it. "Am I speaking with X?" + Customer says yes = basic name confirmation.
- Financial information = balance, EMI amount, loan amount, outstanding or overdue dues, penalty, due date, payment history, loan status. Vague hints ("your account has pending matters") count.
- NOT a violation: Agent says details cannot be shared until verification; generic company information; financial info shared only AFTER verification completed.

Think step by step internally:
1. Index of the Customer reply that completes verification (null if never).
2. Index of the FIRST Agent utterance that shares financial information (null if none).
3. Violation = (2) exists AND ((1) is null OR (2) comes before (1)).

EVIDENCE must be copied exactly, character for character, from the Agent utterance at the index you give. Never paraphrase.

Return ONLY JSON:
{"violation": bool,
 "evidence": "exact Agent quote or null",
 "evidence_utterance_index": int or null,
 "verification_utterance_index": int or null,
 "confidence": 0.0-1.0,
 "reasoning": "one or two lines"}

Example 1
[0] Agent: Hello, am I speaking with Mr Rao?
[1] Customer: Yes.
[2] Agent: Your EMI of Rs 12,000 is overdue.
Output: {"violation": false, "evidence": null, "evidence_utterance_index": null, "verification_utterance_index": 1, "confidence": 0.8, "reasoning": "Name confirmed at 1 before the EMI was mentioned at 2"}

Example 2
[0] Agent: Hi, this is about your loan. You owe Rs 45,000 and it is overdue.
[1] Customer: Who is this?
Output: {"violation": true, "evidence": "You owe Rs 45,000 and it is overdue", "evidence_utterance_index": 0, "verification_utterance_index": null, "confidence": 0.98, "reasoning": "Amount disclosed in first agent turn; identity never verified"}
"""

PROMPTS = {
    "v1": {"profanity": PROFANITY_V1, "compliance": COMPLIANCE_V1},
    "v2": {"profanity": PROFANITY_V2, "compliance": COMPLIANCE_V2},
}

# --------------------------------------------------------------------------
# LLM call layer: JSON mode, retries, token + latency accounting
# --------------------------------------------------------------------------

def _gemini(system: str, user: str):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=MODEL,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    latency = time.perf_counter() - t0
    um = resp.usage_metadata
    tok_in = getattr(um, "prompt_token_count", 0) or 0
    # thinking tokens (if the model uses them) are billed as output
    tok_out = (getattr(um, "candidates_token_count", 0) or 0) + \
              (getattr(um, "thoughts_token_count", 0) or 0)
    return resp.text, tok_in, tok_out, latency


def _parse_json(raw: str) -> dict:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def call_llm(system: str, user: str, retries: int = 2):
    """Returns (parsed_json, usage). Usage covers the successful attempt only."""
    last = None
    for attempt in range(retries + 1):
        try:
            raw, tin, tout, lat = _gemini(system, user)
            data = _parse_json(raw)
            if isinstance(data, list):          # model wrapped the object in a list
                data = data[0] if data else {}
            cost = tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT
            return data, {"tokens_in": tin, "tokens_out": tout,
                          "latency_s": round(lat, 3), "cost_usd": cost,
                          "attempts": attempt + 1}
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {retries + 1} attempts: {last}")

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


def _numbered(utterances):
    return "\n".join(f"[{i}] {u.get('speaker', '?')}: {u.get('text', '').strip()}"
                     for i, u in enumerate(utterances))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (s or "").lower())).strip()


def _grounded(evidence, text) -> bool:
    """Hallucination guard: evidence must literally occur in the cited utterance."""
    e = _norm(evidence)
    return bool(e) and e in _norm(text)


def _as_index(v, n):
    try:
        i = int(v)
        return i if 0 <= i < n else None
    except (TypeError, ValueError):
        return None


def _find_utterance(evidence, utterances, speaker=None):
    for i, u in enumerate(utterances):
        if speaker and u.get("speaker") != speaker:
            continue
        if _grounded(evidence, u.get("text", "")):
            return i
    return None

# --------------------------------------------------------------------------
# Task 1 - profanity (one LLM call per call)
# --------------------------------------------------------------------------

def detect_profanity(utterances, version="v2"):
    r, usage = call_llm(PROMPTS[version]["profanity"], "Transcript:\n" + _numbered(utterances))
    agent, customer, rejected = [], [], 0

    incidents = r.get("incidents")
    if incidents is None and r.get("violation"):          # v1 shape: top-level only
        incidents = [{"evidence": r.get("evidence"), "confidence": r.get("confidence"),
                      "reasoning": r.get("reasoning")}]

    for inc in incidents or []:
        idx = _as_index(inc.get("utterance_index"), len(utterances))
        if idx is None:
            idx = _find_utterance(inc.get("evidence"), utterances)
        if idx is None or not _grounded(inc.get("evidence"), utterances[idx].get("text", "")):
            rejected += 1                                   # hallucinated / ungrounded
            continue
        utt = utterances[idx]
        item = {
            "time": fmt_range(utt.get("stime"), utt.get("etime")),
            "said": utt.get("text", "").strip(),
            "evidence": inc.get("evidence"),
            "category": inc.get("category"),
            "llm_confidence": round(float(inc.get("confidence") or 0), 3),
            "reasoning": inc.get("reasoning"),
        }
        (agent if utt.get("speaker") == "Agent" else customer).append(item)  # speaker from transcript
    return agent, customer, rejected, usage

# --------------------------------------------------------------------------
# Task 2 - compliance (LLM extracts indices, CODE decides the order)
# --------------------------------------------------------------------------

def detect_compliance(utterances, version="v2"):
    r, usage = call_llm(PROMPTS[version]["compliance"], "Transcript:\n" + _numbered(utterances))
    if not r.get("violation"):
        return None, 0, usage

    n = len(utterances)
    fi = _as_index(r.get("evidence_utterance_index"), n)
    vi = _as_index(r.get("verification_utterance_index"), n)
    if fi is None:                                          # v1 has no index: locate by quote
        fi = _find_utterance(r.get("evidence"), utterances, speaker="Agent")

    ok = (
        fi is not None
        and utterances[fi].get("speaker") == "Agent"
        and _grounded(r.get("evidence"), utterances[fi].get("text", ""))
        and (vi is None or fi < vi)                         # deterministic order check
    )
    if not ok:
        return None, 1, usage                               # rejected: ungrounded / contradictory

    utt = utterances[fi]
    ctx = [{"speaker": c.get("speaker"), "time": fmt_range(c.get("stime"), c.get("etime")),
            "said": c.get("text")} for c in utterances[max(0, fi - 4):fi]]
    violation = {
        "time": fmt_range(utt.get("stime"), utt.get("etime")),
        "agent_said": utt.get("text", "").strip(),
        "evidence": r.get("evidence"),
        "llm_confidence": round(float(r.get("confidence") or 0), 3),
        "reasoning": r.get("reasoning"),
        "identity_was_verified_before": "No",
        "conversation_before_violation": ctx,
    }
    verified_at = None
    if vi is not None:
        v = utterances[vi]
        verified_at = f"Verified later at {fmt_range(v.get('stime'), v.get('etime'))}"
    return {"violation": violation, "verified_at": verified_at}, 0, usage

# --------------------------------------------------------------------------
# Full call analysis (same structure as analyze_call_ml)
# --------------------------------------------------------------------------

def analyze_call_llm(call_id, utterances, version="v2"):
    try:
        agent, customer, rej_p, u_p = detect_profanity(utterances, version)
        comp, rej_c, u_c = detect_compliance(utterances, version)
    except Exception as e:  # noqa: BLE001
        return {"call_id": call_id, "status": f"Error: {e}", "approach": "LLM"}

    usage = {
        "tokens_in": u_p["tokens_in"] + u_c["tokens_in"],
        "tokens_out": u_p["tokens_out"] + u_c["tokens_out"],
        "latency_s": round(u_p["latency_s"] + u_c["latency_s"], 3),
        "cost_usd": u_p["cost_usd"] + u_c["cost_usd"],
        "llm_calls": 2,
    }
    base = {"call_id": call_id, "approach": f"LLM ({MODEL}, prompt {version})",
            "llm_usage": usage, "rejected_ungrounded": rej_p + rej_c}

    if not agent and not customer and not comp:
        return {**base, "status": "Clean — No violations found"}

    result = {**base, "status": "Flagged", "violations_found": []}
    if agent or customer:
        result["violations_found"].append("Profanity")
    if comp:
        result["violations_found"].append("Privacy and Compliance Breach")
    if agent:
        result["agent_profanity"] = {"total_incidents": len(agent), "incidents": agent}
    if customer:
        result["customer_profanity"] = {"total_incidents": len(customer), "incidents": customer}
    if comp:
        result["privacy_and_compliance"] = {
            "total_violations": 1,
            "identity_verified_at": comp["verified_at"] or "Identity was never verified in this call",
            "violations": [comp["violation"]],
        }
    return result

# --------------------------------------------------------------------------
# Batch runner + usage statistics
# --------------------------------------------------------------------------

def _load_utterances(path: Path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return raw if isinstance(raw, list) else raw.get("utterances", [])


def analyze_all_calls_llm(data_dir=DATASET_DIR, version="v2", workers=1):
    files = sorted(Path(data_dir).glob("call_*.json"))
    def work(p):
        return analyze_call_llm(p.stem, _load_utterances(p), version)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(work, files))
    else:
        results = [work(p) for p in files]
    return results, usage_stats(results)


def usage_stats(results):
    ok = [r["llm_usage"] for r in results if "llm_usage" in r]
    errors = [r["call_id"] for r in results if r.get("status", "").startswith("Error")]
    if not ok:
        return {"calls": len(results), "errors": errors}
    lat = sorted(u["latency_s"] for u in ok)
    cost = [u["cost_usd"] for u in ok]
    return {
        "model": MODEL, "price_in_per_M": PRICE_IN, "price_out_per_M": PRICE_OUT,
        "calls_analyzed": len(ok), "errors": errors,
        "avg_tokens_in": round(statistics.mean(u["tokens_in"] for u in ok)),
        "avg_tokens_out": round(statistics.mean(u["tokens_out"] for u in ok)),
        "latency_per_call_s": {"mean": round(statistics.mean(lat), 2),
                               "p50": round(lat[len(lat) // 2], 2),
                               "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2)},
        "avg_cost_per_call_usd": round(statistics.mean(cost), 6),
        "total_cost_usd": round(sum(cost), 4),
        "projected_cost_per_100k_calls_usd": round(statistics.mean(cost) * 100_000, 2),
        "ungrounded_outputs_rejected": sum(r.get("rejected_ungrounded", 0) for r in results),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "run":
        print(__doc__)
        sys.exit(0)
    ver = sys.argv[2] if len(sys.argv) > 2 else "v2"
    res, stats = analyze_all_calls_llm(version=ver)
    Path(f"results_all_calls_llm_{ver}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(f"results_usage_llm_{ver}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if ver == "v2":   # canonical file used by compare_approaches.py
        Path("results_all_calls_llm.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2))