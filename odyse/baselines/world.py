"""Adapters that run each estimator on a :class:`SimulationWorld` (label-free, "unknown track").

Every method is fitted on the *fit* raters (rater partitions R0/R1) and *fit* edges
(edge partitions E0/E1) only. Ground-truth groups are never read. Each adapter returns

    {"population_theta", "group_theta" (K x N), "responsibilities" (A x K or None),
     "selected_rank", "selected_groups", "gate_accepted"}
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso

from odyse.models.bt import BradleyTerry, PairwiseData
from odyse.types import SimulationWorld
from .estimators import (
    fit_bt_mle, fit_cluster_bt, fit_crowd_bt, fit_dawid_skene_bt, fit_hja_two_step,
    fit_ja_bt, fit_mixture_bt_em,
)


class _Event:
    __slots__ = ("item_i", "item_j", "annotator_id", "label_numeric")

    def __init__(self, i: int, j: int, a: int, y: float):
        self.item_i, self.item_j, self.annotator_id, self.label_numeric = i, j, a, y


class _Dataset:
    def __init__(self, n_items: int, n_annotators: int):
        self.n_items = n_items
        self.n_annotators = n_annotators

    def item_index(self):
        return {i: i for i in range(self.n_items)}

    def annotator_index(self):
        return {a: a for a in range(self.n_annotators)}


def _build(world: SimulationWorld):
    cmp = world.comparisons
    mask = (world.rater_split[cmp.rater] < 2) & (cmp.split < 2)
    obs = cmp.subset(mask)
    fit_raters = np.flatnonzero(world.rater_split < 2)
    remap = np.full(len(world.rater_group), -1, int)
    remap[fit_raters] = np.arange(len(fit_raters))
    ds = _Dataset(len(world.theta0), len(fit_raters))
    events = [_Event(int(i), int(j), int(remap[a]), float(y))
              for i, j, a, y in zip(obs.i, obs.j, obs.rater, obs.y)]
    return ds, events, fit_raters


def _single(theta):
    theta = np.asarray(theta, float)
    return {"population_theta": theta, "group_theta": theta[None, :], "responsibilities": None,
            "selected_rank": 0, "selected_groups": 1, "gate_accepted": False}


def _group_result(world, fn, rank, fit_raters):
    ds, events, _ = _build(world)
    kwargs = {"r": max(1, rank)} if fn is fit_hja_two_step else {}
    pop, groups, meta = fn(ds, events, {}, seed=int(world.metadata["seed"]), **kwargs)
    if groups is None:
        groups = np.asarray(pop)[None, :]
    resp = None
    raw_resp, labels = meta.get("responsibilities"), meta.get("labels")
    if raw_resp is not None:
        small = np.asarray(raw_resp, float)
        resp = np.zeros((len(world.rater_group), small.shape[1]))
        resp[fit_raters] = small
    elif labels is not None:
        labels = np.asarray(labels, int)
        resp = np.zeros((len(world.rater_group), int(labels.max()) + 1))
        resp[fit_raters, labels] = 1.0
    return {"population_theta": np.asarray(pop), "group_theta": np.asarray(groups),
            "responsibilities": resp, "selected_rank": int(meta.get("r", 0)),
            "selected_groups": int(groups.shape[0]), "gate_accepted": groups.shape[0] > 1}


# ------------------------------------------------------------------ shared-ranking baselines
def fit_pooled(world, rank=4):
    cmp = world.comparisons
    raters = np.flatnonzero(world.rater_split < 2)
    obs = cmp.subset(np.isin(cmp.rater, raters) & (cmp.split < 2))
    n = len(world.theta0)
    theta = BradleyTerry(n, l2=1.0).fit(PairwiseData(obs.i, obs.j, obs.y, np.ones(len(obs)), n)).theta
    return _single(theta)


def fit_bayesian_cj(world, rank=4):
    """Bayesian-CJ as an estimator = MAP Bradley-Terry with a Gaussian prior (shared ranking)."""
    ds, events, _ = _build(world)
    ii = np.array([e.item_i for e in events]); jj = np.array([e.item_j for e in events])
    yy = np.array([e.label_numeric for e in events])
    return _single(fit_bt_mle(ii, jj, yy, ds.n_items, l2=1.0))


def fit_hodgerank(world, rank=4):
    """Plain HodgeRank: global least-squares potential only (shared ranking)."""
    ds, events, _ = _build(world)
    ii = np.array([e.item_i for e in events]); jj = np.array([e.item_j for e in events])
    yy = np.array([e.label_numeric for e in events])
    m = len(yy)
    if m == 0:
        return _single(np.zeros(ds.n_items))
    y = 2.0 * yy - 1.0
    X = np.zeros((m, ds.n_items)); X[np.arange(m), ii] = 1.0; X[np.arange(m), jj] = -1.0
    theta = np.linalg.solve(X.T @ X + 1.0 * np.eye(ds.n_items), X.T @ y)
    return _single(theta - theta.mean())


# ------------------------------------------------------------------ reliability-aware baselines
def fit_crowd_bt_world(world, rank=4):
    ds, events, _ = _build(world)
    return _single(fit_crowd_bt(ds, events, {}))


def fit_dawid_skene_bt_world(world, rank=4):
    ds, events, _ = _build(world)
    return _single(fit_dawid_skene_bt(ds, events, {}))


def fit_ja_bt_world(world, rank=4):
    ds, events, _ = _build(world)
    theta, _g, _m = fit_ja_bt(ds, events, {}, seed=int(world.metadata.get("seed", 0)))
    return _single(theta)


# ------------------------------------------------------------------ heterogeneity-aware baselines
def fit_cluster_bt_world(world, rank=4):
    return _group_result(world, fit_cluster_bt, rank, np.flatnonzero(world.rater_split < 2))


def fit_mixture_bt_em_world(world, rank=4):
    return _group_result(world, fit_mixture_bt_em, rank, np.flatnonzero(world.rater_split < 2))


def fit_hja_world(world, rank=4):
    """HJA (two-step SVD variant: consensus + judge sensitivity + residual disagreement)."""
    return _group_result(world, fit_hja_two_step, rank, np.flatnonzero(world.rater_split < 2))


# Parsimonious Mixed-Effects HodgeRank (Xu et al., ACM MM 2016 / TPAMI 2019): common HodgeRank
# potential + SPARSE per-annotator deviations fitted by Lasso; the sparsity level is chosen per
# world by held-out decisive log-loss along a 3-point path. Group output = mean per-annotator
# potential over K=4 clusters discovered from net-win profiles (so it is evaluated like the others).
_PMEH_ALPHA_GRID = (0.001, 0.005, 0.02)


def _incidence(i_idx, j_idx, n_items):
    m = len(i_idx)
    X = np.zeros((m, n_items)); X[np.arange(m), i_idx] = 1.0; X[np.arange(m), j_idx] = -1.0
    return X


def _fit_per_annotator(ii, jj, aa, y, theta, N, A, alpha):
    per_ann = np.tile(theta, (A, 1))
    for a in range(A):
        idx = np.flatnonzero(aa == a)
        if len(idx) < 3:
            continue  # too few comparisons: stay at the common model (sparsity)
        Xa = _incidence(ii[idx], jj[idx], N)
        ra = y[idx] - Xa @ theta
        gamma = Lasso(alpha=alpha, fit_intercept=False, max_iter=800, tol=1e-3).fit(Xa, ra).coef_
        per_ann[a] = theta + (gamma - gamma.mean())
    return per_ann


def fit_parsimonious_meh(world, rank=4):
    ds, events, _ = _build(world)
    N, A = ds.n_items, ds.n_annotators
    ii = np.array([e.item_i for e in events]); jj = np.array([e.item_j for e in events])
    aa = np.array([e.annotator_id for e in events])
    yy = np.array([e.label_numeric for e in events], float)
    m = len(yy)
    if m == 0:
        return _single(np.zeros(N))
    y = 2.0 * yy - 1.0
    Xg = _incidence(ii, jj, N)
    theta = np.linalg.solve(Xg.T @ Xg + 1.0 * np.eye(N), Xg.T @ y)
    theta = theta - theta.mean()
    rng = np.random.default_rng(int(world.metadata.get("seed", 0)))
    val = rng.random(m) < 0.2
    tr = ~val
    best_alpha, best_ll = _PMEH_ALPHA_GRID[0], -np.inf
    for alpha in _PMEH_ALPHA_GRID:
        pa = _fit_per_annotator(ii[tr], jj[tr], aa[tr], y[tr], theta, N, A, alpha)
        d = pa[aa[val], ii[val]] - pa[aa[val], jj[val]]
        p = 1.0 / (1.0 + np.exp(-np.clip(4.0 * d, -30, 30)))
        yv = yy[val]
        ll = np.mean(yv * np.log(np.clip(p, 1e-6, 1)) + (1 - yv) * np.log(np.clip(1 - p, 1e-6, 1)))
        if ll > best_ll:
            best_ll, best_alpha = ll, alpha
    per_ann = _fit_per_annotator(ii, jj, aa, y, theta, N, A, best_alpha)
    netwin = np.zeros((A, N))
    for e in events:
        s = 2 * e.label_numeric - 1
        netwin[e.annotator_id, e.item_i] += s; netwin[e.annotator_id, e.item_j] -= s
    K = int(min(4, max(1, A)))
    if A >= 2 and K >= 2:
        labels = KMeans(n_clusters=K, n_init=5, random_state=0).fit_predict(netwin)
    else:
        labels = np.zeros(A, int)
    nK = int(labels.max()) + 1
    group_theta = np.zeros((nK, N))
    for c in range(nK):
        mem = np.flatnonzero(labels == c)
        group_theta[c] = per_ann[mem].mean(0) if len(mem) else theta
    resp = np.zeros((len(world.rater_group), nK))
    fit_raters = np.flatnonzero(world.rater_split < 2)
    resp[fit_raters, labels] = 1.0
    return {"population_theta": theta, "group_theta": group_theta, "responsibilities": resp,
            "selected_rank": 0, "selected_groups": nK, "gate_accepted": nK > 1}


# Names follow the rows of Table 1.
BASELINES = {
    "pooled_bt": fit_pooled,
    "bayesian_cj": fit_bayesian_cj,
    "hodgerank": fit_hodgerank,
    "crowd_bt": fit_crowd_bt_world,
    "dawid_skene_bt": fit_dawid_skene_bt_world,
    "ja_bt": fit_ja_bt_world,
    "parsimonious_meh": fit_parsimonious_meh,
    "cluster_bt": fit_cluster_bt_world,
    "mixture_bt_em": fit_mixture_bt_em_world,
    "hja": fit_hja_world,
}
