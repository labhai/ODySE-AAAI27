#!/usr/bin/env python
"""Reproduce the human-study comparison (paper Table 2, Table 3).

    python scripts/run_human_study.py --data data/human_study --out results/human_study.json

Uses the anonymised release in data/human_study (55 raters x 180 judgments over 120 PARA images).
"""
import argparse
import json
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run without installing

from odyse.human.study import METHODS, N_SPLITS, aggregate, load_study, run_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/human_study")
    ap.add_argument("--splits", type=int, default=N_SPLITS)
    ap.add_argument("--bootstraps", type=int, default=5000)
    ap.add_argument("--recompute-reliability", action="store_true",
                    help="recompute w_n from the release (no timestamps: fatigue term uses file order)")
    ap.add_argument("--out", default="results/human_study.json")
    a = ap.parse_args()
    data = load_study(a.data)
    print(f"{len(data.raters)} raters, {len(data.events)} responses, "
          f"{sum(not e.tie for e in data.events)} decisive")
    splits = []
    for s in range(a.splits):
        print(f"split {s + 1}/{a.splits}", flush=True)
        splits.append(run_split(data, s, recompute_reliability=a.recompute_reliability))
    res = aggregate(splits, n_boot=a.bootstraps)
    print(f"\n{'model':<14}{'cohort NLL':>12}{'worst-20% NLL':>15}{'macro NLL':>12}{'macro Brier':>13}")
    for m in METHODS:
        r = res["models"][m]
        print(f"{m:<14}{r['cohort_nll']:>12.4f}{r['worst20_nll']:>15.4f}{r['macro_nll']:>12.4f}{r['macro_brier']:>13.4f}")
    print("\nGain of ODySE M_ref over Bayesian-CJ (positive = ODySE better), 95% rater-bootstrap CI")
    for k, v in res["gain_vs_bayesian_cj"].items():
        print(f"  {k:<13}{v['gain']:+.4f}  [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    print("\nConsensus-miss recall / consensus-aligned retention (high-opposition cohort)")
    for m in METHODS:
        c = res["consensus_miss"][m]
        print(f"  {m:<14}recovered {c['recovered']}/{c['misses']}  recall {c['recall']:.3f}  retention {c['retention']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("saved", a.out)


if __name__ == "__main__":
    main()
