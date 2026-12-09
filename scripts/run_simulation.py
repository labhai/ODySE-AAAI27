#!/usr/bin/env python
"""Controlled simulation (paper Sec. 5.1 / Table 1).

Runs ODySE and the ten baselines on six image pools x four disagreement regimes x seeds.

    python scripts/run_simulation.py --data-root data/processed --workers 16 \
        --out results/simulation.csv

Use ``--synthetic`` to run on purely synthetic item geometry (no dataset download needed).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker

import argparse
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run without installing

import pandas as pd

from odyse.baselines import BASELINES
from odyse.dgp import DGPConfig, RealGeometryConfig, generate_real_geometry_world, generate_world
from odyse.evaluation import evaluate
from odyse.odyse import fit_odyse

DATASETS = ["para", "koniq", "livec", "fiqs", "deepdrid", "ldct"]
# regime name in the paper -> (generator regime, contamination flag)
REGIMES = {
    "feature_visible": "rich_only",
    "minority_contamination": "coherent_minority_contamination",
    "sparse_coverage": "sparse_mixed",
    "item_space": "fully_unobserved",
}
SEEDS = list(range(100, 110))
METHODS = ["odyse", *BASELINES]

BASE = DGPConfig(n_items=300, n_raters=200, comparisons_per_rater=150, base_dim=16, rich_dim=512,
                 groups=4, group_proportions=(0.10, 0.30, 0.30, 0.30), alpha=1.6, regime="rich_only",
                 contamination=0.15, common_fraction=0.20, sparse_coverage=0.35,
                 individual_scale=0.60, knn_k=20, seed=0)

ARGS = None


def make_world(dataset: str, regime: str, seed: int):
    gen = "rich_only" if regime == "coherent_minority_contamination" else regime
    cont = BASE.contamination if regime == "coherent_minority_contamination" else 0.0
    cfg = replace(BASE, regime=gen, seed=seed, contamination=cont)
    if ARGS.synthetic:
        return generate_world(replace(cfg, rich_dim=64))
    return generate_real_geometry_world(
        cfg, RealGeometryConfig(dataset=dataset, n_items=300, seed=seed,
                                root=ARGS.data_root, rich_dim=64))


def work(task):
    dataset, regime, seed = task
    world = make_world(dataset, regime, seed)
    rows = []
    for name in ARGS.methods:
        try:
            res = fit_odyse(world, rank=4) if name == "odyse" else BASELINES[name](world, 4)
            m = evaluate(world, res["population_theta"], res["group_theta"], res.get("responsibilities"))
            rows.append({"dataset": dataset, "regime": regime, "seed": seed, "method": name,
                         "global_tau": m["global_tau"], "worst_tau": m["worst_tau"],
                         "selected_model": res.get("selected_model", ""),
                         "selected_groups": int(res.get("selected_groups", 1))})
        except Exception as exc:                      # keep going; record the failure
            rows.append({"dataset": dataset, "regime": regime, "seed": seed, "method": name,
                         "global_tau": float("nan"), "worst_tau": float("nan"),
                         "error": str(exc)[:160]})
    return rows


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data/processed")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES), choices=list(REGIMES))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--synthetic", action="store_true", help="synthetic item geometry (no data needed)")
    ap.add_argument("--out", default="results/simulation.csv")
    ARGS = ap.parse_args()

    tasks = [(d, REGIMES[r], s) for d in ARGS.datasets for r in ARGS.regimes for s in ARGS.seeds]
    print(f"{len(tasks)} worlds x {len(ARGS.methods)} methods", flush=True)
    if ARGS.workers > 1:
        with Pool(ARGS.workers) as pool:
            out = pool.map(work, tasks)
    else:
        out = [work(t) for t in tasks]
    df = pd.DataFrame([r for rows in out for r in rows])
    inv = {v: k for k, v in REGIMES.items()}
    df["regime"] = df["regime"].map(inv)
    Path(ARGS.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ARGS.out, index=False)
    print(df.groupby("method")[["worst_tau", "global_tau"]].mean().sort_values("worst_tau", ascending=False).round(3))
    print("saved", ARGS.out)


if __name__ == "__main__":
    main()
