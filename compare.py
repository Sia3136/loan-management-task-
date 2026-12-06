"""
compare.py — 3-Way Evaluation: Rule-Based (regex_new.py) vs Pure ML (ML.PY) vs LLM (llm_new.py)
================================================================================================
Scores ONLY calls in the provided split CSV (splits/split_train.csv or splits/split_test.csv).
Reports Agent Profanity, Customer Profanity, and Privacy & Compliance Breach separately with
positive-class Accuracy, Precision, Recall, F1, Confusion Matrix (TP/FP/FN/TN), and exact
line-level / timestamped error traces.

COMMANDS
  python compare.py report splits/split_test.csv \
      --rule results/test_rule.json --ml results/test_ml.json --llm results/test_llm.json
  python compare.py benchmark --data ./dataset --n 20
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path


def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


def load_gt(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        out = {}
        for r in csv.DictReader(f):
            out[r["call_id"]] = {
                "agent_profanity": int(r.get("agent_profanity", r.get("profanity", 0))),
                "customer_profanity": int(r.get("customer_profanity", 0)),
                "compliance": int(r.get("compliance", 0)),
            }
        return out


def preds_from_results(results: list[dict]) -> dict:
    out = {}
    for r in results:
        cid = r["call_id"]
        ap_inc = r.get("agent_profanity", {}).get("incidents", [])
        cp_inc = r.get("customer_profanity", {}).get("incidents", [])
        co_vio = r.get("privacy_and_compliance", {}).get("violations", [])
        out[cid] = {
            "agent_profanity": int("agent_profanity" in r and len(ap_inc) > 0),
            "customer_profanity": int("customer_profanity" in r and len(cp_inc) > 0),
            "compliance": int("privacy_and_compliance" in r and len(co_vio) > 0),
            "error": str(r.get("status", "")).startswith("Error"),
            "raw": r,
        }
    return out


def _extract_fp_details(raw_call: dict, task: str) -> list[dict]:
    details = []
    if task == "agent_profanity":
        for inc in raw_call.get("agent_profanity", {}).get("incidents", []):
            details.append({
                "utterance_index": inc.get("utterance_index"),
                "line": inc.get("line"),
                "time": inc.get("time"),
                "stime": inc.get("stime"),
                "etime": inc.get("etime"),
                "speaker": "Agent",
                "text": inc.get("said", ""),
                "reason": inc.get("evidence") or inc.get("category") or "flagged_profane",
            })
    elif task == "customer_profanity":
        for inc in raw_call.get("customer_profanity", {}).get("incidents", []):
            details.append({
                "utterance_index": inc.get("utterance_index"),
                "line": inc.get("line"),
                "time": inc.get("time"),
                "stime": inc.get("stime"),
                "etime": inc.get("etime"),
                "speaker": "Customer",
                "text": inc.get("said", ""),
                "reason": inc.get("evidence") or inc.get("category") or "flagged_profane",
            })
    elif task == "compliance":
        for v in raw_call.get("privacy_and_compliance", {}).get("violations", []):
            details.append({
                "utterance_index": v.get("utterance_index"),
                "line": v.get("line"),
                "time": v.get("time"),
                "stime": v.get("stime"),
                "etime": v.get("etime"),
                "speaker": "Agent",
                "text": v.get("agent_said", v.get("said", "")),
                "reason": v.get("evidence") or v.get("sensitive_information_shared") or "financial_before_verification",
            })
    return details


def _extract_fn_hint(cid: str, task: str, data_dir: Path) -> list[dict]:
    p = data_dir / f"{cid}.json"
    if not p.exists():
        matches = [f for f in data_dir.glob("*.json") if f.stem.upper() == cid.upper()]
        if not matches:
            return []
        p = matches[0]
    raw = json.loads(p.read_text(encoding="utf-8"))
    utts = raw if isinstance(raw, list) else raw.get("utterances", [])
    target_speaker = "Customer" if task == "customer_profanity" else "Agent"
    out = []
    for idx, u in enumerate(utts):
        if u.get("speaker") == target_speaker:
            out.append({
                "utterance_index": idx,
                "line": idx + 1,
                "time": fmt_range(u.get("stime"), u.get("etime")),
                "stime": u.get("stime"),
                "etime": u.get("etime"),
                "speaker": u.get("speaker"),
                "text": u.get("text", ""),
            })
    return out


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n (honest uncertainty on tiny test sets)."""
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def prf(gt: dict, pred: dict, task: str, data_dir: Path) -> dict:
    tp = fp = fn = tn = 0
    fp_ids, fn_ids, errors = [], [], 0
    error_traces = []

    for cid, g in sorted(gt.items()):
        p = pred.get(cid)
        if p is None or p["error"]:
            errors += 1
            continue
        y, yhat = g[task], p[task]
        if y and yhat:
            tp += 1
        elif not y and yhat:
            fp += 1
            fp_ids.append(cid)
            error_traces.append({
                "call_id": cid,
                "error_kind": "False Positive (FP)",
                "task": task,
                "where": _extract_fp_details(p["raw"], task),
            })
        elif y and not yhat:
            fn += 1
            fn_ids.append(cid)
            error_traces.append({
                "call_id": cid,
                "error_kind": "False Negative (FN)",
                "task": task,
                "where": _extract_fn_hint(cid, task, data_dir),
            })
        else:
            tn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    n = tp + fp + fn + tn
    return {
        "n": n,
        "errors": errors,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "accuracy": round((tp + tn) / n, 3) if n else 0.0,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "precision_ci95": wilson_ci(tp, tp + fp),
        "recall_ci95": wilson_ci(tp, tp + fn),
        "fp_calls": fp_ids,
        "fn_calls": fn_ids,
        "error_traces": error_traces,
    }


def print_table(title: str, rows: dict, show_traces: bool = True):
    print(f"\n{'=' * 78}")
    print(title)
    print(f"{'=' * 78}")
    print(f"{'Approach':<16}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}{'Err':>5}")
    print("-" * 78)
    for name, m in rows.items():
        print(
            f"{name:<16}{m['accuracy']:>7.3f}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}"
            f"{m['TP']:>5}{m['FP']:>5}{m['FN']:>5}{m['TN']:>5}{m['errors']:>5}"
        )
    for name, m in rows.items():
        print(f"  [{name}] 95% Wilson CI -> recall {m['recall_ci95']} (n_pos={m['TP'] + m['FN']}), "
              f"precision {m['precision_ci95']} (n_pred_pos={m['TP'] + m['FP']})")
    if show_traces:
        for name, m in rows.items():
            if not m["error_traces"]:
                print(f"  [{name}] 0 errors (FP=[], FN=[])")
                continue
            print(f"  [{name}] FP={m['fp_calls']} | FN={m['fn_calls']}")
            for tr in m["error_traces"]:
                print(f"    -> {tr['call_id']} | {tr['error_kind']}:")
                for w in tr["where"][:3]:
                    ln = f"line {w['line']} [idx {w['utterance_index']}]" if w.get("line") is not None else "line ?"
                    tm = f"{w.get('time', '?')} ({w.get('stime')}s–{w.get('etime')}s)"
                    rsn = f" | trigger={w['reason']}" if "reason" in w else ""
                    print(f"       {ln} @ {tm} ({w.get('speaker')}): \"{w.get('text')}\"{rsn}")


def cmd_report(a):
    gt = load_gt(a.gt)
    data_dir = Path(a.data)
    candidates = [
        ("Rule-Based", a.rule),
        ("ML", a.ml),
        ("LLM", a.llm),
    ]
    preds = {}
    for name, p in candidates:
        if p and Path(p).exists():
            preds[name] = preds_from_results(json.loads(Path(p).read_text(encoding="utf-8")))

    summary = {}
    tasks = [
        ("agent_profanity", "TASK 1A — AGENT PROFANITY (Call Level)"),
        ("customer_profanity", "TASK 1B — CUSTOMER PROFANITY (Call Level)"),
        ("compliance", "TASK 2 — PRIVACY & COMPLIANCE BREACH (Call Level)"),
    ]
    for task, title in tasks:
        rows = {name: prf(gt, pr, task, data_dir) for name, pr in preds.items()}
        summary[task] = rows
        print_table(title, rows, show_traces=not a.no_traces)

    out_path = Path(a.out)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved comparison report -> {out_path}")


def cmd_benchmark(a):
    files = sorted(
        p for p in Path(a.data).glob("*.json")
        if p.stem.upper().startswith("CALL_")
    )[: a.n]
    calls = []
    for p in files:
        raw = json.loads(p.read_text(encoding="utf-8"))
        calls.append((p.stem, raw if isinstance(raw, list) else raw.get("utterances", [])))

    fns = {}
    import regex_new as r_mod
    fns["Rule-Based"] = r_mod.analyze_call

    import ml_model as ml_mod
    fns["ML"] = ml_mod.analyze_call_ml
    if calls:
        ml_mod.analyze_call_ml(*calls[0])  # warm-up

    print(f"\nLatency per call (both tasks), {len(calls)} calls:")
    for name, fn in fns.items():
        times = []
        for cid, utts in calls:
            t0 = time.perf_counter()
            fn(cid, utts)
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        p95_idx = min(len(times) - 1, int(len(times) * 0.95))
        print(f"  {name:<12} mean={statistics.mean(times):8.2f} ms   p95={times[p95_idx]:8.2f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("report")
    r.add_argument("gt", help="Split CSV path (e.g. splits/split_test.csv)")
    r.add_argument("--data", default="./dataset", help="Dataset directory for FN line lookup")
    r.add_argument("--rule", default="results/test_rule.json", help="Rule-Based (regex_new.py) JSON")
    r.add_argument("--ml", default="results/test_ml.json", help="Pure ML (ML.PY) JSON")
    r.add_argument("--llm", default="results/test_llm.json", help="LLM (llm_new.py) JSON")
    r.add_argument("--out", default="results/comparison_test.json", help="Output JSON path")
    r.add_argument("--no-traces", action="store_true", help="Suppress line-level error traces")
    r.set_defaults(fn=cmd_report)

    b = sub.add_parser("benchmark")
    b.add_argument("--data", default="./dataset")
    b.add_argument("--n", type=int, default=20)
    b.set_defaults(fn=cmd_benchmark)

    args = ap.parse_args()
    args.fn(args)
