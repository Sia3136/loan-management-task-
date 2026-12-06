"""
compare_approaches.py - compare Rule-Based vs ML vs LLM on both tasks
=====================================================================
Needs a CALL-LEVEL ground truth CSV (annotate independently, see note below):

    call_id,profanity,compliance
    call_0001,1,0
    call_0002,0,1
    ...

COMMANDS
  python compare_approaches.py report ground_truth.csv \
        --rule results_all_calls.json --ml results_all_calls_ml.json --llm results_all_calls_llm.json
  python compare_approaches.py benchmark                # latency of rule / ML (LLM latency is in its usage file)
  python compare_approaches.py iterate ground_truth.csv # prompt v1 vs v2 on the same calls

NOTE ON FAIRNESS: the ML labels were bootstrapped from the rule-based output, and
the rule-based/ML systems were developed while looking at these calls. Score
everything against ground truth that YOU annotated by reading the calls,
ideally on calls not used for training the ML models.
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path


def load_gt(path):
    with open(path, encoding="utf-8") as f:
        return {r["call_id"]: {"profanity": int(r["profanity"]), "compliance": int(r["compliance"])}
                for r in csv.DictReader(f)}


def preds_from_results(results):
    out = {}
    for r in results:
        out[r["call_id"]] = {
            "profanity": int("agent_profanity" in r or "customer_profanity" in r),
            "compliance": int("privacy_and_compliance" in r),
            "error": r.get("status", "").startswith("Error"),
        }
    return out


def prf(gt, pred, task):
    tp = fp = fn = tn = 0
    fp_ids, fn_ids, errors = [], [], 0
    for cid, g in gt.items():
        p = pred.get(cid)
        if p is None or p["error"]:
            errors += 1
            continue
        y, yhat = g[task], p[task]
        if y and yhat: tp += 1
        elif not y and yhat: fp += 1; fp_ids.append(cid)
        elif y and not yhat: fn += 1; fn_ids.append(cid)
        else: tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = tp + fp + fn + tn
    return {"n": n, "errors": errors, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": round((tp + tn) / n, 3) if n else 0.0,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "fp_calls": fp_ids, "fn_calls": fn_ids}


def print_table(title, rows):
    print(f"\n{title}")
    print(f"{'Approach':<12}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'FP':>5}{'FN':>5}{'Err':>5}")
    for name, m in rows.items():
        print(f"{name:<12}{m['accuracy']:>7}{m['precision']:>7}{m['recall']:>7}{m['f1']:>7}"
              f"{m['FP']:>5}{m['FN']:>5}{m['errors']:>5}")
    for name, m in rows.items():
        print(f"  {name}: FP calls={m['fp_calls']}  FN calls={m['fn_calls']}")


def cmd_report(a):
    gt = load_gt(a.gt)
    files = {"Rule-Based": a.rule, "ML": a.ml, "LLM": a.llm}
    preds = {}
    for name, p in files.items():
        if p and Path(p).exists():
            preds[name] = preds_from_results(json.loads(Path(p).read_text(encoding="utf-8")))
    summary = {}
    for task, title in (("profanity", "TASK 1 - PROFANITY (call level)"),
                        ("compliance", "TASK 2 - COMPLIANCE (call level)")):
        rows = {name: prf(gt, pr, task) for name, pr in preds.items()}
        summary[task] = rows
        print_table(title, rows)
    Path("comparison_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved comparison_results.json")


def cmd_benchmark(a):
    files = sorted(Path(a.data).glob("call_*.json"))[: a.n]
    calls = []
    for p in files:
        raw = json.loads(p.read_text(encoding="utf-8"))
        calls.append((p.stem, raw if isinstance(raw, list) else raw.get("utterances", [])))
    fns = {}
    try:
        from analyzer_v2 import analyze_call
        fns["Rule-Based"] = analyze_call
    except ImportError:
        print("analyzer_v2 not importable - skipping rule-based timing")
    try:
        from ml_analyzer import analyze_call_ml
        fns["ML"] = analyze_call_ml
        analyze_call_ml(*calls[0])            # warm-up: loads embedding model + classifiers
    except ImportError:
        print("ml_analyzer not importable - skipping ML timing")
    print(f"\nLatency per call (both tasks), {len(calls)} calls")
    for name, fn in fns.items():
        times = []
        for cid, utts in calls:
            t0 = time.perf_counter()
            fn(cid, utts)
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        print(f"  {name:<11} mean={statistics.mean(times):8.1f} ms   "
              f"p95={times[min(len(times) - 1, int(len(times) * .95))]:8.1f} ms")
    print("  LLM         -> see latency_per_call_s in results_usage_llm_v2.json")


def cmd_iterate(a):
    from llm_analyzer import analyze_all_calls_llm
    gt = load_gt(a.gt)
    print("Running prompt v1 and v2 on the same calls (this calls the API twice per call)...")
    for ver in ("v1", "v2"):
        res, stats = analyze_all_calls_llm(a.data, version=ver, workers=a.workers)
        Path(f"results_all_calls_llm_{ver}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        preds = preds_from_results(res)
        rows = {f"LLM {ver}": prf(gt, preds, t) for t in ("profanity", "compliance")}
        for task in ("profanity", "compliance"):
            print_table(f"{task.upper()} - prompt {ver}", {f"LLM {ver}": prf(gt, preds, task)})
        print(f"  ungrounded (hallucinated) outputs rejected: {stats.get('ungrounded_outputs_rejected')}")
        print(f"  avg cost/call: ${stats.get('avg_cost_per_call_usd')}   latency: {stats.get('latency_per_call_s')}")
    print("\nOpen the FP/FN call lists above, read those calls, and write what v1 got wrong "
          "and how the v2 changes fixed it. Use the real call IDs as evidence in your report.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report"); r.add_argument("gt")
    r.add_argument("--rule", default="results_all_calls.json")
    r.add_argument("--ml", default="results_all_calls_ml.json")
    r.add_argument("--llm", default="results_all_calls_llm.json")
    r.set_defaults(fn=cmd_report)
    b = sub.add_parser("benchmark"); b.add_argument("--data", default="./dataset"); b.add_argument("--n", type=int, default=20)
    b.set_defaults(fn=cmd_benchmark)
    i = sub.add_parser("iterate"); i.add_argument("gt"); i.add_argument("--data", default="./dataset")
    i.add_argument("--workers", type=int, default=1)
    i.set_defaults(fn=cmd_iterate)
    args = ap.parse_args()
    args.fn(args)
