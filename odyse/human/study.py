"""Human preference study (paper Sec. 5.2 / Table 2): held-out prediction for raters underserved
by consensus.

Estimators (all fitted on the same training responses; the acquisition arm is ignored):
  * Bayesian-CJ   : MAP Bradley-Terry shared ranking
  * Human MEH     : deployed Mixed-Effects HodgeRank (K discovered clusters, full per-cluster residual)
  * M_ref (ODySE) : reliability-weighted shared anchor + per-prototype feature residual
                    (Eq. 3-5; flexible-family selection omitted, as in the paper)

Every estimator receives the *same* training-only calibration (Supp. Eq. S18): a global inverse
temperature, then a per-rater (inverse temperature, presentation-side) pair with an L2 penalty.
Held-out units are rater x canonical-pair, so repeated responses to a pair stay in one fold.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from odyse.baselines.estimators import fit_bt_mle
from odyse.models.clustering import cluster_annotators
from odyse.models.multi_annotator import MultiAnnotatorBT, Observations, compute_reliability
from odyse.models.rwbt_residual import ReliabilityWeightedResidualBT, RWBTResidualConfig
from odyse.models.schemas import LabelEvent
from odyse.util import sigmoid

METHODS = ("Bayesian-CJ", "Human MEH", "ODySE M_ref")
N_SPLITS = 8
CALIBRATION_L2 = 3.0
TAIL_FRACTION = 0.20
N_PROTOTYPES = 4


# ----------------------------------------------------------------------------- data
@dataclass
class StudyData:
    events: list            # LabelEvent-compatible rows (+ extra attributes)
    features: np.ndarray    # (n_items, 16) CLIP-PCA features
    n_items: int
    raters: list            # anonymous rater indices (sorted)
    saved_weights: dict | None = None   # {(split, rater): effective_weight} from the original run


def load_study(root: str | Path) -> StudyData:
    """Load the anonymised study release: 55 raters, 120 images, 9,900 responses."""
    root = Path(root)
    labels = pd.read_csv(root / "study_labels.csv")
    detail = pd.read_csv(root / "label_row_details.csv")
    feats = pd.read_csv(root / "clip_pca16_features.csv")
    features = feats[[c for c in feats.columns if c.startswith("z")]].to_numpy(float)
    assert len(labels) == len(detail)
    events = []
    for k, (lab, det) in enumerate(zip(labels.itertuples(index=False), detail.itertuples(index=False))):
        label = str(det.source_label)                      # 'i' | 'j' | 'tie'
        ev = LabelEvent(
            event_id=str(k), annotator_id=str(int(lab.rater)), pair_id=str(int(lab.pair)),
            item_i=str(int(det.source_item_i)), item_j=str(int(det.source_item_j)),
            order_shown="ij" if int(det.source_side) == 1 else "ji",
            label=label, label_numeric=float(det.source_y),
            response_time_ms=int(det.response_time_ms))
        ev.rater = int(lab.rater)
        ev.ii, ev.jj = int(det.source_item_i), int(det.source_item_j)
        ev.tie = label in ("tie", "unsure")
        ev.y = 1.0 if ev.label_numeric > 0.5 else 0.0
        ev.side = 1.0 if ev.order_shown == "ij" else -1.0
        ev.canonical_pair = (min(ev.ii, ev.jj), max(ev.ii, ev.jj))
        ev.row = k
        events.append(ev)
    saved = None
    wf = root / "reliability_weights.csv"
    if wf.exists():
        w = pd.read_csv(wf)
        saved = {(int(r.split), int(r.rater)): float(r.effective_weight) for r in w.itertuples(index=False)}
    return StudyData(events, features, features.shape[0], sorted({e.rater for e in events}), saved)


def partition(events, seed):
    """Hold out 20% of each rater's canonical pairs (>=1). Used for the outer split (seed s)."""
    rng = np.random.default_rng(seed)
    by = defaultdict(dict)
    for e in events:
        by[e.rater].setdefault(e.canonical_pair, None)
    held = set()
    for a, pairs in by.items():
        p = list(pairs)
        rng.shuffle(p)
        held.update((a, x) for x in p[:max(1, int(.2 * len(p)))])
    train = [e for e in events if (e.rater, e.canonical_pair) not in held]
    test = [e for e in events if (e.rater, e.canonical_pair) in held]
    return train, test


# ------------------------------------------------------------------------ calibration
def _fit_global_temperature(scores, labels):
    def obj(b):
        p = np.clip(sigmoid(b[0] * scores), 1e-6, 1 - 1e-6)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))
    return float(minimize(obj, [2.0], method="Nelder-Mead").x[0])


def _fit_participant_controls(scores, sides, labels, beta0):
    def obj(par):
        p = np.clip(sigmoid(par[0] * scores + par[1] * sides), 1e-6, 1 - 1e-6)
        nll = -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))
        return nll + CALIBRATION_L2 * ((par[0] - beta0) ** 2 + par[1] ** 2) / max(len(scores), 1)
    return minimize(obj, [beta0, 0.0], method="Nelder-Mead").x


def _hodge_scores(ii, jj, y, n_items, l2=1.0):
    if len(y) == 0:
        return np.zeros(n_items)
    x = np.zeros((len(y), n_items))
    x[np.arange(len(y)), ii] = 1.0
    x[np.arange(len(y)), jj] = -1.0
    theta = np.linalg.solve(x.T @ x + l2 * np.eye(n_items), x.T @ y)
    return theta - theta.mean()


# --------------------------------------------------------------------------- one split
def run_split(data: StudyData, seed: int, k: int = N_PROTOTYPES, recompute_reliability: bool = False):
    """Fit the three estimators on the outer-training fold and score the held-out decisive responses.

    Reliability weights w_n (Supp. S2.1) come from the saved per-rater diagnostics of the original
    run when available. The anonymised release has no timestamps, so the chronological *fatigue*
    term cannot be recomputed exactly (``recompute_reliability=True`` uses file order instead;
    the other five diagnostics are reproduced to machine precision).

    Returns (per_rater, cohort_ids, held_records, group_info).
    """
    events, features, n_items = data.events, data.features, data.n_items
    raters = data.raters
    ridx = {a: i for i, a in enumerate(raters)}
    n_r, d = len(raters), features.shape[1]
    train, test = partition(events, seed)
    held = [e for e in test if not e.tie]
    dtrain = [e for e in train if not e.tie]
    item_index = {str(i): i for i in range(n_items)}
    rater_index = {str(a): ridx[a] for a in raters}

    # --- ODySE M_ref: reliability-weighted anchor + prototype feature residuals
    if data.saved_weights is not None and not recompute_reliability:
        reliability = {str(a): data.saved_weights[(seed, a)] for a in raters}
    else:
        reliability = {str(a): compute_reliability(str(a), train).effective_weight for a in raters}
    obs = Observations.from_events(train, item_index, rater_index, features,
                                   weights=reliability, include_ties=True)
    pre = MultiAnnotatorBT(n_items, n_r, d, tie_mode="soft", max_iter=120).fit(obs)
    clusters = cluster_annotators(pre.u, n_clusters=min(k, n_r), seed=0).labels
    kk = int(min(k, n_r))
    odyse = ReliabilityWeightedResidualBT(
        n_items, n_r, d, n_clusters=kk, config=RWBTResidualConfig(adaptive_residual=True)).fit(obs, clusters)

    ii = np.array([e.ii for e in dtrain]); jj = np.array([e.jj for e in dtrain])
    yy = np.array([e.y for e in dtrain]); aa = np.array([ridx[e.rater] for e in dtrain])
    signed = 2.0 * yy - 1.0

    # --- Bayesian-CJ (MAP-BT) and its leave-one-rater-out population reference
    bayes = fit_bt_mle(ii, jj, yy, n_items, l2=1.0)
    loo = {a: fit_bt_mle(ii[aa != ridx[a]], jj[aa != ridx[a]], yy[aa != ridx[a]], n_items, l2=1.0)
           for a in raters}

    # --- deployed Mixed-Effects HodgeRank (global potential + per-cluster full residual)
    hodge = _hodge_scores(ii, jj, signed, n_items)
    x = np.zeros((len(signed), n_items))
    x[np.arange(len(signed)), ii] = 1.0
    x[np.arange(len(signed)), jj] = -1.0
    resid = signed - x @ hodge
    hodge_group = np.tile(hodge, (kk, 1))
    for c in range(kk):
        m = clusters[aa] == c
        if m.sum() < 5:
            continue
        hodge_group[c] = hodge + _hodge_scores(ii[m], jj[m], resid[m], n_items, l2=2.0)

    def raw(method, a, i, j):
        if method == "Bayesian-CJ":
            return bayes[i] - bayes[j]
        if method == "Human MEH":
            c = clusters[ridx[a]]
            return hodge_group[c, i] - hodge_group[c, j]
        return odyse.theta[i] - odyse.theta[j] + odyse.u[ridx[a]] @ (features[i] - features[j])

    # --- training-only opposition count C_a (Eq. 2) and the high-opposition cohort
    info = {}
    for a in raters:
        dec = [e for e in train if e.rater == a and not e.tie]
        contrary = sum(e.y != float(loo[a][e.ii] - loo[a][e.jj] >= 0) for e in dec)
        info[a] = (int(contrary), contrary / max(1, len(dec)))
    n_cohort = int(math.ceil(TAIL_FRACTION * len(raters)))
    cohort = set(sorted(raters, key=lambda a: info[a], reverse=True)[:n_cohort])

    # --- calibration, then held-out scoring
    ctrl = {}
    for m in METHODS:
        s_all = np.array([raw(m, e.rater, e.ii, e.jj) for e in dtrain])
        y_all = np.array([e.y for e in dtrain])
        b0 = _fit_global_temperature(s_all, y_all)
        ctrl[m] = {}
        for a in raters:
            tr = [e for e in dtrain if e.rater == a]
            if len(tr) < 8:
                ctrl[m][a] = (b0, 0.0)
                continue
            ctrl[m][a] = tuple(_fit_participant_controls(
                np.array([raw(m, a, e.ii, e.jj) for e in tr]),
                np.array([e.side for e in tr]), np.array([e.y for e in tr]), b0))

    per_rater = {m: {} for m in METHODS}
    records = {m: defaultdict(list) for m in METHODS}   # (p, y, consensus_contrary) per rater
    for a in raters:
        h = [e for e in held if e.rater == a]
        if len(h) < 4:
            continue
        y = np.array([e.y for e in h])
        contrary = np.array([e.y != float(loo[a][e.ii] - loo[a][e.jj] >= 0) for e in h])
        for m in METHODS:
            beta, side = ctrl[m][a]
            p = np.array([np.clip(sigmoid(beta * raw(m, a, e.ii, e.jj) + side * e.side), 1e-6, 1 - 1e-6)
                          for e in h])
            nll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            per_rater[m][a] = {"nll": float(nll.mean()), "brier": float(np.mean((p - y) ** 2))}
            records[m][a] = list(zip(p.tolist(), y.tolist(), contrary.tolist()))
    return per_rater, cohort, records, info


# --------------------------------------------------------------------------- aggregation
def upper_cvar(values, fraction=TAIL_FRACTION):
    v = np.asarray(values, float)
    k = max(1, int(math.ceil(fraction * len(v))))
    return float(np.mean(np.sort(v)[-k:]))


def aggregate(split_results, n_boot=5000, seed=20260820):
    """Rater-macro / worst-20% / high-opposition-cohort metrics and paired bootstrap gains
    of ODySE M_ref over Bayesian-CJ (resampling raters)."""
    raters = sorted(set.intersection(*[set(sr[0][m]) for sr in split_results for m in METHODS]))
    out = {"n_raters": len(raters), "models": {}}
    macro = {m: {mt: np.array([np.mean([sr[0][m][a][mt] for sr in split_results]) for a in raters])
                 for mt in ("nll", "brier")} for m in METHODS}
    # cohort cells: (split, rater) in the training-defined cohort
    cell = {m: {a: [sr[0][m][a]["nll"] for sr in split_results if a in sr[1]] for a in raters}
            for m in METHODS}
    for m in METHODS:
        cells = [v for a in raters for v in cell[m][a]]
        out["models"][m] = {
            "cohort_nll": float(np.mean(cells)),
            "worst20_nll": upper_cvar(macro[m]["nll"]),
            "macro_nll": float(macro[m]["nll"].mean()),
            "macro_brier": float(macro[m]["brier"].mean())}
    rng = np.random.default_rng(seed)
    base, ours = "Bayesian-CJ", "ODySE M_ref"
    draws = {"cohort_nll": [], "worst20_nll": [], "macro_nll": [], "macro_brier": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(raters), len(raters))
        picked = [raters[i] for i in idx]
        def cohort_mean(m):
            c = [v for a in picked for v in cell[m][a]]
            return np.mean(c) if c else np.nan
        draws["cohort_nll"].append(cohort_mean(base) - cohort_mean(ours))
        ix = np.asarray(idx)
        draws["worst20_nll"].append(upper_cvar(macro[base]["nll"][ix]) - upper_cvar(macro[ours]["nll"][ix]))
        draws["macro_nll"].append(float((macro[base]["nll"][ix] - macro[ours]["nll"][ix]).mean()))
        draws["macro_brier"].append(float((macro[base]["brier"][ix] - macro[ours]["brier"][ix]).mean()))
    out["gain_vs_bayesian_cj"] = {
        k: {"gain": out["models"][base][k] - out["models"][ours][k],
            "ci95": [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]}
        for k, v in draws.items()}
    # consensus-miss recall / consensus-aligned retention in the cohort (Table 3), threshold .5
    out["consensus_miss"] = {}
    for m in METHODS:
        miss = rec = aligned = kept = 0
        for sr in split_results:
            for a in sr[1]:
                if a not in sr[2][m]:
                    continue
                for p, y, c in sr[2][m][a]:
                    pred = float(p >= .5)
                    if c:
                        miss += 1
                        rec += int(pred == y)
                    else:
                        aligned += 1
                        kept += int(pred == y)
        out["consensus_miss"][m] = {"misses": miss, "recovered": rec,
                                    "recall": rec / max(1, miss), "retention": kept / max(1, aligned)}
    return out
