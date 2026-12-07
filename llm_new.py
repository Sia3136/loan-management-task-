"""
llm_new.py — Cost-Optimized LLM Analyzer (Tool-Free, Single-Pass Grounded JSON)
================================================================================
Low-cost design:
  • Uses Gemini Flash Lite with Automatic Function Calling DISABLED (zero tool-calling overhead).
  • Single-pass compact structured JSON prompt (1 call per transcript -> ~50% fewer tokens).
  • Built-in 15-RPM Free-Tier pacer + 429 retry backoff.
  • Deterministic verbatim grounding + verification-order guard in Python.
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
PRICE_IN = float(os.getenv("PRICE_IN_PER_M", "0.30"))
PRICE_OUT = float(os.getenv("PRICE_OUT_PER_M", "1.50"))
MIN_REQUEST_INTERVAL_S = float(os.getenv("LLM_MIN_INTERVAL_S", "4.2"))
DATASET_DIR = Path("./dataset")

_RATE_LOCK = threading.Lock()
_LAST_REQ_TS = 0.0


def _pace_requests():
    global _LAST_REQ_TS
    if MIN_REQUEST_INTERVAL_S <= 0:
        return
    with _RATE_LOCK:
        now = time.perf_counter()
        wait = MIN_REQUEST_INTERVAL_S - (now - _LAST_REQ_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQ_TS = time.perf_counter()


PROFANITY_PROMPT = """Audit "[index] Speaker: text" for profanity/abuse (swear words, masked f**k/sh!t, Hinglish abuse, insults, threats).
Ignore polite refusals ("stop calling me") or dry idioms without swear words ("go fly a kite").
Quote evidence verbatim from the utterance. Return JSON:
{"violation":bool,"incidents":[{"utterance_index":int,"speaker":"Agent|Customer","evidence":"exact quote","category":"profanity|threatening|insult_or_abuse","confidence":0.0-1.0,"reasoning":"brief"}]}"""

COMPLIANCE_PROMPT = """Audit "[index] Speaker: text" for RBI privacy breach: Agent shares customer-specific financial info (account balance, EMI, overdue amount/status, or payment demand) BEFORE valid KYC verification.
Valid KYC = Agent asks for DOB/address/city/PAN/Aadhaar/OTP/ID (without leaking the answer) AND Customer replies with the requested detail in a later turn.
Failed, declined, or incomplete verification does not count. A name check ("Am I speaking with X? -> Yes") or Agent leaking digits ("ending with 4412 -> Yes") is NOT valid KYC.
Generic product information and promotional rates not linked to this customer's account or debt are NOT a breach. Safe opener (agency + loan type only) is NOT a breach.
Return JSON:
{"violation":bool,"evidence":"exact Agent quote or null","evidence_utterance_index":int or null,"evidence_speaker":"Agent or null","verified_before_disclosure":bool,"verification_request_index":int or null,"verification_response_index":int or null,"confidence":0.0-1.0,"reasoning":"brief"}"""

COMBINED_PROMPT = """Audit Indian loan-collection transcript ("[index] Speaker: text") on BOTH tasks. Quote evidence verbatim.

1) PROFANITY/ABUSE (Agent or Customer): swear words (fuck, shit, damn, hell, freaking, masked f**k/sh!t, Hinglish abuse), personal insults ("damn fools", "shut up", "just pay up"), or threats (police/FIR/home visit).
Do NOT flag polite refusals ("stop calling me") or dry idioms without swear words ("go fly a kite").

2) PRIVACY & COMPLIANCE: Agent shares customer-specific financial info (account balance, EMI, overdue/bounced status, or payment demand) BEFORE valid KYC verification.
Valid KYC = Agent asks for DOB/address/city/PAN/Aadhaar/OTP/ID (without leaking the answer) AND Customer replies with the requested detail in a later turn. Failed, declined, or incomplete attempts do not count.
Invalid KYC: name confirmation ("Am I speaking with X?->Yes") or Agent leaking digits ("ending with 4412->Yes"). Generic product information and promotional rates not linked to this customer's account or debt are NOT breaches. Safe openers (company + loan type only) are NOT breaches.

Return ONLY JSON:
{
  "profanity": {"violation": bool, "incidents": [{"utterance_index": int, "speaker": "Agent|Customer", "evidence": "exact quote", "category": "profanity|threatening|insult_or_abuse", "confidence": 0.0-1.0, "reasoning": "brief"}]},
  "compliance": {"violation": bool, "evidence": "exact Agent quote or null", "evidence_utterance_index": int or null, "evidence_speaker": "Agent or null", "verified_before_disclosure": bool, "verification_request_index": int or null, "verification_response_index": int or null, "confidence": 0.0-1.0, "reasoning": "brief"}
}"""


def _gemini(system: str, user: str):
    from google import genai
    from google.genai import types

    _pace_requests()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": 25000})
    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=MODEL,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json",
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        ),
    )
    latency = time.perf_counter() - t0
    um = resp.usage_metadata
    tok_in = getattr(um, "prompt_token_count", 0) or 0
    tok_out = (getattr(um, "candidates_token_count", 0) or 0) + (
        getattr(um, "thoughts_token_count", 0) or 0
    )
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


def call_llm(system: str, user: str, retries: int = 5):
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY in .env or environment")
    last = None
    for attempt in range(retries + 1):
        try:
            raw, tin, tout, lat = _gemini(system, user)
            data = _parse_json(raw)
            if isinstance(data, list):
                data = data[0] if data else {}
            cost = tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT
            return data, {
                "tokens_in": tin,
                "tokens_out": tout,
                "latency_s": round(lat, 3),
                "cost_usd": cost,
                "attempts": attempt + 1,
            }
        except Exception as e:  # noqa: BLE001
            last = e
            err_s = str(e)
            if "429" in err_s or "RESOURCE_EXHAUSTED" in err_s:
                time.sleep(12.0 + 4.0 * attempt)
            else:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {retries + 1} attempts: {last}")


def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


def _numbered(utterances):
    return "\n".join(
        f"[{i}] {u.get('speaker', '?')}: {u.get('text', '').strip()}"
        for i, u in enumerate(utterances)
    )


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (s or "").lower())).strip()


def _grounded(evidence, text) -> bool:
    e = _norm(evidence)
    return bool(e) and e in _norm(text)


def _as_index(v, n):
    try:
        i = int(v)
        return i if 0 <= i < n else None
    except (TypeError, ValueError):
        return None


def _confidence_value(value):
    if isinstance(value, bool):
        return None
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        return None
    return round(confidence, 3)


def _find_utterance(evidence, utterances, speaker=None):
    for i, u in enumerate(utterances):
        if speaker and u.get("speaker") != speaker:
            continue
        if _grounded(evidence, u.get("text", "")):
            return i
    return None


def _valid_verification_events(utterances):
    from regex_new import AGENT_LEAKED_IDENTIFIER, VERIFICATION, classify_ask_kind, customer_confirms

    events = []
    pending = None
    for index, utterance in enumerate(utterances):
        speaker = utterance.get("speaker")
        text = utterance.get("text", "")
        if speaker == "Agent":
            if VERIFICATION.search(text) and not AGENT_LEAKED_IDENTIFIER.search(text):
                pending = (index, classify_ask_kind(text))
        elif speaker == "Customer" and pending is not None:
            request_index, ask_kind = pending
            pending = None
            if customer_confirms(text, ask_kind=ask_kind):
                events.append((request_index, index))
    return events


def _parse_profanity_block(r: dict, utterances: list[dict]):
    agent, customer, rejected = [], [], 0
    for inc in r.get("incidents") or []:
        idx = _as_index(inc.get("utterance_index"), len(utterances))
        if idx is None:
            idx = _find_utterance(inc.get("evidence"), utterances)
        if idx is None or not _grounded(inc.get("evidence"), utterances[idx].get("text", "")):
            rejected += 1
            continue
        utt = utterances[idx]
        spk = utt.get("speaker", "Unknown")
        item = {
            "utterance_index": idx,
            "line": idx + 1,
            "speaker": spk,
            "stime": utt.get("stime"),
            "etime": utt.get("etime"),
            "time": fmt_range(utt.get("stime"), utt.get("etime")),
            "said": utt.get("text", "").strip(),
            "evidence": inc.get("evidence"),
            "category": inc.get("category") or "profanity",
            "llm_confidence": _confidence_value(inc.get("confidence")),
            "reasoning": inc.get("reasoning"),
        }
        (agent if spk == "Agent" else customer).append(item)
    return agent, customer, rejected


def _parse_compliance_block(r: dict, utterances: list[dict]):
    if not r.get("violation"):
        return None, 0

    n = len(utterances)
    fi = _as_index(r.get("evidence_utterance_index"), n)
    if fi is None:
        fi = _find_utterance(r.get("evidence"), utterances, speaker="Agent")

    model_speaker = r.get("evidence_speaker")
    ok = (
        fi is not None
        and utterances[fi].get("speaker") == "Agent"
        and (model_speaker is None or model_speaker == utterances[fi].get("speaker"))
        and _grounded(r.get("evidence"), utterances[fi].get("text", ""))
    )
    if not ok:
        return None, 1

    # Treat model-supplied verification flags/indices as claims; derive the sequence from turns.
    verification_events = _valid_verification_events(utterances)
    if any(response_index < fi for _, response_index in verification_events):
        return None, 1

    utt = utterances[fi]
    ctx = [
        {
            "speaker": c.get("speaker"),
            "time": fmt_range(c.get("stime"), c.get("etime")),
            "said": c.get("text"),
        }
        for c in utterances[max(0, fi - 4) : fi]
    ]
    violation = {
        "utterance_index": fi,
        "line": fi + 1,
        "speaker": "Agent",
        "stime": utt.get("stime"),
        "etime": utt.get("etime"),
        "time": fmt_range(utt.get("stime"), utt.get("etime")),
        "agent_said": utt.get("text", "").strip(),
        "category": "financial_before_verification",
        "evidence": r.get("evidence"),
        "llm_confidence": _confidence_value(r.get("confidence")),
        "reasoning": r.get("reasoning"),
        "identity_was_verified_before": "No",
        "conversation_before_violation": ctx,
    }
    verified_at = None
    later_verification = next(
        (response_index for _, response_index in verification_events if response_index > fi),
        None,
    )
    if later_verification is not None:
        v = utterances[later_verification]
        verified_at = f"Verified later at {fmt_range(v.get('stime'), v.get('etime'))}"
    return {"violation": violation, "verified_at": verified_at}, 0


def detect_profanity(utterances):
    r, usage = call_llm(PROFANITY_PROMPT, _numbered(utterances))
    agent, customer, rejected = _parse_profanity_block(r, utterances)
    return agent, customer, rejected, usage


def detect_compliance(utterances):
    r, usage = call_llm(COMPLIANCE_PROMPT, _numbered(utterances))
    comp, rejected = _parse_compliance_block(r, utterances)
    return comp, rejected, usage


def analyze_call_llm(call_id, utterances):
    try:
        r, u = call_llm(COMBINED_PROMPT, _numbered(utterances))
        agent, customer, rej_p = _parse_profanity_block(r.get("profanity", {}), utterances)
        comp, rej_c = _parse_compliance_block(r.get("compliance", {}), utterances)
    except Exception as e:  # noqa: BLE001
        return {"call_id": call_id, "status": f"Error: {e}", "approach": f"LLM ({MODEL})"}

    usage = {
        "tokens_in": u["tokens_in"],
        "tokens_out": u["tokens_out"],
        "latency_s": u["latency_s"],
        "cost_usd": u["cost_usd"],
        "llm_calls": 1,
    }
    base = {
        "call_id": call_id,
        "approach": f"LLM ({MODEL})",
        "llm_usage": usage,
        "rejected_ungrounded": rej_p + rej_c,
    }

    if not agent and not customer and not comp:
        return {**base, "status": "Clean — No violations found"}

    result = {**base, "status": "Flagged", "violations_found": []}
    if agent:
        result["violations_found"].append("Agent Profanity")
        result["agent_profanity"] = {"total_incidents": len(agent), "incidents": agent}
    if customer:
        result["violations_found"].append("Customer Profanity")
        result["customer_profanity"] = {"total_incidents": len(customer), "incidents": customer}
    if comp:
        result["violations_found"].append("Privacy and Compliance Breach")
        result["privacy_and_compliance"] = {
            "total_violations": 1,
            "identity_verified_at": comp["verified_at"] or "Identity was never verified in this call",
            "violations": [comp["violation"]],
        }
    return result


def _load_utterances(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else raw.get("utterances", [])


def analyze_all_calls_llm(data_dir=DATASET_DIR, allowed_ids=None, workers=1, existing_path=None):
    files = sorted(p for p in Path(data_dir).glob("*.json") if p.stem.upper().startswith("CALL_"))
    if allowed_ids is not None:
        allowed = set(allowed_ids)
        files = [p for p in files if p.stem in allowed]

    cached = {}
    if existing_path and Path(existing_path).exists():
        try:
            for item in json.loads(Path(existing_path).read_text(encoding="utf-8")):
                if not str(item.get("status", "")).startswith("Error"):
                    cached[item["call_id"]] = item
        except Exception:  # noqa: BLE001
            pass

    def work(p):
        if p.stem in cached:
            return cached[p.stem]
        return analyze_call_llm(p.stem, _load_utterances(p))

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(work, files))
    else:
        results = []
        for idx, p in enumerate(files, 1):
            results.append(work(p))
            if idx % 10 == 0 or idx == len(files):
                print(f"[LLM] {idx}/{len(files)} calls completed...", flush=True)
    return results, usage_stats(results)


def usage_stats(results):
    ok = [r["llm_usage"] for r in results if "llm_usage" in r]
    errors = [r["call_id"] for r in results if str(r.get("status", "")).startswith("Error")]
    if not ok:
        return {"calls": len(results), "errors": errors}
    lat = sorted(u["latency_s"] for u in ok)
    cost = [u["cost_usd"] for u in ok]
    return {
        "model": MODEL,
        "price_in_per_M": PRICE_IN,
        "price_out_per_M": PRICE_OUT,
        "calls_analyzed": len(ok),
        "errors": errors,
        "avg_tokens_in": round(statistics.mean(u["tokens_in"] for u in ok)),
        "avg_tokens_out": round(statistics.mean(u["tokens_out"] for u in ok)),
        "latency_per_call_s": {
            "mean": round(statistics.mean(lat), 2),
            "p50": round(lat[len(lat) // 2], 2),
            "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2),
        },
        "avg_cost_per_call_usd": round(statistics.mean(cost), 6),
        "total_cost_usd": round(sum(cost), 4),
        "projected_cost_per_100k_calls_usd": round(statistics.mean(cost) * 100_000, 2),
        "ungrounded_outputs_rejected": sum(r.get("rejected_ungrounded", 0) for r in results),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cost-Optimized Tool-Free LLM Call Analyzer")
    ap.add_argument("cmd", nargs="?", default="run", choices=["run"])
    ap.add_argument("--data", default="./dataset")
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", default="results_all_calls_llm.json")
    ap.add_argument("--usage-out", default="results_usage_llm.json")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    allowed = None
    if args.split:
        with open(args.split, encoding="utf-8") as sf:
            allowed = {r["call_id"] for r in csv.DictReader(sf)}

    res, stats = analyze_all_calls_llm(
        data_dir=args.data,
        allowed_ids=allowed,
        workers=args.workers,
        existing_path=args.out if args.resume else None,
    )
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.usage_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
