#!/usr/bin/env python
"""Aggregate ``run_simulation.py`` output into the layout of paper Table 1.

Each cell is mean +- SD across dataset-level means (seeds are averaged within a dataset first).
"""
import argparse
import pandas as pd

ROWS = [("pooled_bt", "Pooled BT"), ("bayesian_cj", "Bayesian-CJ"), ("hodgerank", "HodgeRank"),
        ("crowd_bt", "Crowd-BT"), ("dawid_skene_bt", "Dawid-Skene+BT"), ("ja_bt", "JA-BT"),
        ("parsimonious_meh", "Parsimonious MEH"), ("cluster_bt", "Cluster-BT"),
        ("mixture_bt_em", "Mixture-BT-EM"), ("hja", "HJA"), ("odyse", "ODySE (ours)")]
REG = ["feature_visible", "minority_contamination", "sparse_coverage", "item_space"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    per = df.groupby(["method", "dataset", "regime"])[["worst_tau", "global_tau"]].mean().reset_index()
    avg = per.groupby(["method", "dataset"])[["worst_tau", "global_tau"]].mean().reset_index()
    fmt = lambda s: f"{s.mean():.3f}±{s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"
    print(f"{'method':<18}{'mean worst':>13}" + "".join(f"{r[:13]:>15}" for r in REG) + f"{'global':>13}")
    for key, name in ROWS:
        if key not in set(df.method):
            continue
        line = f"{name:<18}{fmt(avg[avg.method == key].worst_tau):>13}"
        for r in REG:
            line += f"{fmt(per[(per.method == key) & (per.regime == r)].worst_tau):>15}"
        line += f"{fmt(avg[avg.method == key].global_tau):>13}"
        print(line)


if __name__ == "__main__":
    main()
