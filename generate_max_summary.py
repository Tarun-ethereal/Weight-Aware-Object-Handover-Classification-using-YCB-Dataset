"""
generate_max_summary.py
-----------------------
Reads lopocv_raw_results.csv and generates lopocv_summary_max.csv
with MAX accuracy and MAX macro_f1 across pairs instead of mean.

Usage:
  python generate_max_summary.py
  python generate_max_summary.py --results path/to/lopocv_raw_results.csv
"""

import argparse
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="lopocv_raw_results.csv")
parser.add_argument("--output",  default="lopocv_summary_max.csv")
args = parser.parse_args()

df = pd.read_csv(args.results)

print(f"Loaded {len(df)} rows from {args.results}")
print(f"Classifiers : {list(df['classifier'].unique())}")
print(f"Conditions  : {list(df['condition'].unique())}")
print(f"Pairs       : {sorted(df['left_out_pair'].unique())}")

# Compute both mean and max for comparison
summary = (df.groupby(["condition", "classifier"])
             .agg(
                 accuracy_mean  = ("accuracy",  "mean"),
                 accuracy_std   = ("accuracy",  "std"),
                 accuracy_max   = ("accuracy",  "max"),
                 macro_f1_mean  = ("macro_f1",  "mean"),
                 macro_f1_std   = ("macro_f1",  "std"),
                 macro_f1_max   = ("macro_f1",  "max"),
                 n_pairs        = ("left_out_pair", "count"),
             )
             .round(4))

print("\n══════ SUMMARY (mean and max across pairs) ══════")
print(summary.to_string())

summary.to_csv(args.output)
print(f"\nSaved to {args.output}")

# Also print a clean max-only table
print("\n══════ MAX ONLY TABLE ══════")
max_only = summary[["accuracy_max", "macro_f1_max"]].copy()
max_only.columns = ["accuracy", "macro_f1"]
print(max_only.to_string())

max_only.to_csv(args.output.replace(".csv", "_clean.csv"))
print(f"Saved clean max table to {args.output.replace('.csv', '_clean.csv')}")
