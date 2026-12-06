"""
create_split.py — Create a frozen 70/30 stratified call-level split.

NOTE: Ground truth path MUST be passed explicitly via --gt so no model or
analyzer script automatically reads ground_truth/.

Usage:
    python create_split.py --gt ground_truth/manual_labels.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser(description="Create frozen 70/30 stratified train/test split.")
    ap.add_argument("--gt", required=True, help="Path to manual_labels.json")
    ap.add_argument("--out-dir", default="splits", help="Output directory for split CSVs")
    ap.add_argument("--test-size", type=float, default=0.30, help="Held-out test fraction (default 0.30)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    raw = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    calls = raw["calls"]

    rows = []
    strata = []
    for c in calls:
        ap_flag = int(bool(c["agent_profanity"]))
        cp_flag = int(bool(c["customer_profanity"]))
        co_flag = int(bool(c["privacy_compliance_breach"]))
        rows.append({
            "call_id": c["call_id"],
            "agent_profanity": ap_flag,
            "customer_profanity": cp_flag,
            "compliance": co_flag,
        })
        # 4-way primary stratum so rare multi-label overlap (n=1) doesn't break stratification
        if ap_flag:
            strata.append("agent_prof")
        elif cp_flag:
            strata.append("cust_prof")
        elif co_flag:
            strata.append("compliance")
        else:
            strata.append("clean")

    df = pd.DataFrame(rows)
    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        stratify=strata,
        random_state=args.seed,
    )
    train_df = train_df.sort_values("call_id").reset_index(drop=True)
    test_df = test_df.sort_values("call_id").reset_index(drop=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "split_train.csv"
    test_path = out_dir / "split_test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    for name, part in (("TRAIN (70%)", train_df), ("TEST (30%)", test_df)):
        clean_n = int(((part["agent_profanity"] == 0) & (part["customer_profanity"] == 0) & (part["compliance"] == 0)).sum())
        print(f"{name}: {len(part)} calls | Clean={clean_n}, "
              f"AgentProf={int(part['agent_profanity'].sum())}, "
              f"CustProf={int(part['customer_profanity'].sum())}, "
              f"Compliance={int(part['compliance'].sum())}")
    print(f"Saved frozen splits -> {train_path} and {test_path}")


if __name__ == "__main__":
    main()
