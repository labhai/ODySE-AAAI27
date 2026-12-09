"""Estimators used as baselines and as flexible candidates (paper Sec. 2 / Table 1).

All estimators consume a list of pairwise events and fit on TRAINING data only; ground-truth
groups are never used. They are verbatim ports of the implementations behind Table 1:

  Bayesian-CJ / Pooled BT : MAP Bradley-Terry
  Crowd-BT                : reliability-reweighted BT (Chen et al., WSDM 2013)
  Dawid-Skene + BT        : tie-aware confusion-matrix EM coupled to BT (Dawid & Skene, 1979)
  JA-BT                   : judge-aware BT, discrimination parameters only (Xu et al., ICML 2026)
  Cluster-BT              : net-win clustering + per-cluster BT
  Mixture-BT-EM           : rater-level mixture of BT rankings fitted by EM
  HJA (two-step)          : SVD consensus + judge-sensitivity + residual-disagreement clustering
"""
from __future__ import annotations
from typing import Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from odyse.models.bt import BradleyTerry, PairwiseData
from odyse.util import sigmoid


def _events_to_arrays(ds, events):
    iidx = ds.item_index()
    aidx = ds.annotator_index()
    ii, jj, yy, aa = [], [], [], []
    for ev in events:
        if ev.item_i not in iidx or ev.item_j not in iidx or ev.annotator_id not in aidx:
            continue
        ii.append(iidx[ev.item_i]); jj.append(iidx[ev.item_j])
        yy.append(float(ev.label_numeric)); aa.append(aidx[ev.annotator_id])
    return (np.asarray(ii, dtype=int), np.asarray(jj, dtype=int),
            np.asarray(yy, dtype=float), np.asarray(aa, dtype=int))


# ----------------------------------------------------------------- shared utils
def _center(x):
    return x - np.mean(x)


def fit_bt_mle(ii, jj, yy, n_items, weights=None, l2=1e-3, max_iter=400) -> np.ndarray:
    """Centered BT item scores; supports observation weights."""
    if len(ii) == 0:
        return np.zeros(n_items)
    w = np.ones_like(yy, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    return BradleyTerry(n_items, l2=l2, max_iter=max_iter).fit(
        PairwiseData(np.asarray(ii, int), np.asarray(jj, int), np.asarray(yy, float), w, n_items)).theta


def choose_kmeans_by_silhouette(X, k_min=2, k_max=6, seed=0):
    """Return (labels, K). Standardize, n_init=20, avoid empty clusters; K=1 fallback."""
    A = X.shape[0]
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    k_max = min(k_max, A - 1)
    if A < 2 or k_max < 2:
        return np.zeros(A, int), 1
    best = None
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xs)
        if len(set(km.labels_.tolist())) < k:
            continue
        try:
            s = float(silhouette_score(Xs, km.labels_))
        except Exception:
            continue
        if best is None or s > best[0]:
            best = (s, k, km.labels_)
    if best is None:
        return np.zeros(A, int), 1
    return best[2], best[1]


# ----------------------------------------------------------------- JA-BT (D)
def fit_ja_bt(ds, events, cfg, seed=0):
    """P(i>j|a)=sigmoid(gamma_a (theta_i - theta_j)); reliability only, single ranking."""
    import torch
    ii, jj, yy, aa = _events_to_arrays(ds, events)
    N, A = ds.n_items, ds.n_annotators
    if len(ii) == 0:
        return np.zeros(N), None, {"gamma": []}
    torch.manual_seed(seed)
    i = torch.tensor(ii); j = torch.tensor(jj); y = torch.tensor(yy, dtype=torch.float); a = torch.tensor(aa)
    rt = torch.zeros(N, requires_grad=True); rlg = torch.zeros(A, requires_grad=True)
    opt = torch.optim.Adam([rt, rlg], lr=0.03)
    prev = 1e18
    for ep in range(2000):
        opt.zero_grad()
        th = rt - rt.mean(); g = torch.exp(rlg); g = g / g.mean().detach()
        logit = g[a] * (th[i] - th[j])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="sum")
        loss = loss + 1e-4 * (th ** 2).sum() + 1e-3 * (torch.log(g) ** 2).sum()
        loss.backward(); opt.step()
        cur = float(loss.item())
        if ep > 50 and abs(prev - cur) / (abs(prev) + 1e-9) < 1e-6:
            break
        prev = cur
    th = (rt - rt.mean()).detach().numpy()
    gamma = (torch.exp(rlg) / torch.exp(rlg).mean()).detach().numpy()
    return _center(th), None, {"gamma": gamma.tolist()}


# ----------------------------------------------------------------- Cluster-BT (B)
def fit_cluster_bt(ds, events, cfg, seed=0, alpha=2.0, min_labels=100, shrink_tau=200.0):
    ii, jj, yy, aa = _events_to_arrays(ds, events)
    N, A = ds.n_items, ds.n_annotators
    theta_pop = fit_bt_mle(ii, jj, yy, N, l2=1e-3)
    if len(ii) == 0:
        return theta_pop, None, {"K": 1}
    wins = np.zeros((A, N)); losses = np.zeros((A, N)); exp = np.zeros((A, N))
    for i, j, y, a in zip(ii, jj, yy, aa):
        wins[a, i] += y; losses[a, i] += (1 - y)
        wins[a, j] += (1 - y); losses[a, j] += y
        exp[a, i] += 1; exp[a, j] += 1
    netwin = (wins - losses) / (exp + alpha)              # smoothed net-win
    netwin = np.nan_to_num(netwin, nan=0.0)
    netwin = netwin - netwin.mean(axis=1, keepdims=True)  # row-center
    labels, K = choose_kmeans_by_silhouette(netwin, k_min=2, k_max=min(6, A - 1), seed=seed)
    if K < 2:
        return theta_pop, None, {"K": 1, "netwin_alpha": alpha}
    disc = []
    for c in range(K):
        ann_c = np.where(labels == c)[0]
        rowmask = np.isin(aa, ann_c)
        n_c = int(rowmask.sum())
        if n_c < min_labels:
            tc_raw = fit_bt_mle(ii[rowmask], jj[rowmask], yy[rowmask], N, l2=5.0) if n_c > 0 else theta_pop.copy()
            tc = (n_c / (n_c + shrink_tau)) * tc_raw + (shrink_tau / (n_c + shrink_tau)) * theta_pop
        else:
            tc = fit_bt_mle(ii[rowmask], jj[rowmask], yy[rowmask], N, l2=1e-3)
        disc.append(_center(tc))
    return theta_pop, np.stack(disc), {"K": K, "cluster_sizes": np.bincount(labels, minlength=K).tolist(),
                                       "netwin_alpha": alpha, "labels": labels.tolist()}


# ----------------------------------------------------------------- Mixture-BT-EM (C)
def fit_mixture_bt_em(ds, events, cfg, seed=0, max_iter=50, tol=1e-5, alpha_pi=1.1):
    ii, jj, yy, aa = _events_to_arrays(ds, events)
    N, A = ds.n_items, ds.n_annotators
    theta_pop0 = fit_bt_mle(ii, jj, yy, N, l2=1e-3)
    base_pop, base_disc, base_meta = fit_cluster_bt(ds, events, cfg, seed=seed)
    K = base_meta.get("K", 1)
    if K < 2 or base_disc is None or len(ii) == 0:
        return theta_pop0, None, {"K": 1}
    theta = base_disc.copy()                                  # (K,N)
    q = np.zeros((A, K))
    for a in range(A):
        q[a, int(base_meta["labels"][a])] = 1.0
    pi = q.mean(0) + 1e-3; pi /= pi.sum()
    # per-annotator row masks
    rows_of = [np.where(aa == a)[0] for a in range(A)]
    prev_ll = -1e18
    for _ in range(max_iter):
        # E-step
        logresp = np.log(pi + 1e-9)[None, :].repeat(A, 0)
        for a in range(A):
            r = rows_of[a]
            if len(r) == 0:
                continue
            di = ii[r]; dj = jj[r]; dy = yy[r]
            for c in range(K):
                d = theta[c][di] - theta[c][dj]; p = 1.0 / (1.0 + np.exp(-d))
                logresp[a, c] += (dy * np.log(p + 1e-12) + (1 - dy) * np.log(1 - p + 1e-12)).sum()
        ll = float(np.logaddexp.reduce(logresp, axis=1).sum())
        m = logresp.max(1, keepdims=True)
        q = np.exp(logresp - m); q /= q.sum(1, keepdims=True)
        # M-step
        pi = (q.sum(0) + alpha_pi - 1) / (A + K * (alpha_pi - 1))
        for c in range(K):
            w = q[aa, c]
            theta[c] = fit_bt_mle(ii, jj, yy, N, weights=w, l2=1e-3)
        if abs(ll - prev_ll) < tol * (abs(prev_ll) + 1e-9):
            break
        prev_ll = ll
    theta_pop = (pi[:, None] * theta).sum(0)
    keep = pi >= 0.05
    disc = theta[keep] if keep.sum() >= 2 else None
    if disc is None:
        q_out = np.ones((A, 1)); labels_out = np.zeros(A, int)
    else:
        q_out = q[:, keep]
        q_out = q_out / np.maximum(q_out.sum(1, keepdims=True), 1e-12)
        labels_out = q_out.argmax(1)
    return _center(theta_pop), disc, {"K": 1 if disc is None else len(disc), "pi": pi.tolist(),
                                      "cluster_sizes": np.bincount(labels_out, minlength=q_out.shape[1]).tolist(),
                                      "labels": labels_out.tolist(), "responsibilities": q_out.tolist()}


def fit_hja_two_step(ds, events, cfg, seed=0, r=2):
    """SVD fallback: per-annotator ridge BT -> consensus -> residual SVD -> cluster L."""
    ii, jj, yy, aa = _events_to_arrays(ds, events)
    N, A = ds.n_items, ds.n_annotators
    if len(ii) == 0:
        return np.zeros(N), None, {"r": 0}
    S_ind = np.zeros((A, N))
    for a in range(A):
        m = (aa == a)
        S_ind[a] = fit_bt_mle(ii[m], jj[m], yy[m], N, l2=2.0) if m.sum() > 0 else np.zeros(N)
        S_ind[a] -= S_ind[a].mean()
    theta = S_ind.mean(0); theta = _center(theta)
    denom = max(theta @ theta, 1e-8)
    gamma = (S_ind @ theta) / denom
    R = S_ind - gamma[:, None] * theta[None, :]
    U, s, Wt = np.linalg.svd(R, full_matrices=False)
    r = min(r, len(s))
    L = U[:, :r] * np.sqrt(s[:r] + 1e-12)
    if r < 1:
        return theta, None, {"r": 0}
    labels, K = choose_kmeans_by_silhouette(L, k_min=2, k_max=min(6, A - 1), seed=seed)
    if K < 2:
        return theta, None, {"r": r, "K": 1}
    disc = np.stack([_center(S_ind[labels == c].mean(0)) for c in range(K)])
    return theta, disc, {
        "r": r,
        "K": K,
        "cluster_sizes": np.bincount(labels, minlength=K).tolist(),
        # Required by behavioral relation metrics (DIC/BAE-R).  These labels
        # are discovered from training responses only; they are not GT groups.
        "labels": labels,
    }


def _bt_theta(ds, ii, jj, yy, weight, cfg) -> np.ndarray:
    data = PairwiseData(ii, jj, yy, np.asarray(weight, dtype=float), ds.n_items)
    return BradleyTerry(
        ds.n_items,
        l2=cfg.get("model", {}).get("l2_theta", 1.0),
        max_iter=cfg.get("model", {}).get("max_iter", 200),
    ).fit(data).theta


def fit_crowd_bt(ds, events, cfg, n_iter: int = 6) -> np.ndarray:
    ii, jj, yy, aa = _events_to_arrays(ds, events)
    if len(yy) == 0:
        return np.zeros(ds.n_items)
    rel = np.ones(ds.n_annotators, dtype=float)
    theta = np.zeros(ds.n_items)
    for _ in range(n_iter):
        theta = _bt_theta(ds, ii, jj, yy, rel[aa], cfg)
        pred = sigmoid(theta[ii] - theta[jj])
        agree = yy * pred + (1.0 - yy) * (1.0 - pred)
        for a in range(ds.n_annotators):
            mask = aa == a
            if mask.any():
                # Crowd-BT-style judge reliability: downweight near-random workers,
                # but do not fully remove sparse annotators.
                rel[a] = 0.1 + 1.9 * float(np.clip((agree[mask].mean() - 0.5) * 2.0, 0.0, 1.0))
    return theta


def fit_dawid_skene_bt(ds, events, cfg, n_iter: int = 12) -> np.ndarray:
    """Tie-aware pairwise Dawid-Skene: a full 3x3 per-annotator confusion matrix
    (true {j>i, tie, i>j} x observed) estimated by EM, coupled to a Bradley-Terry
    ranking prior. Generalises ``fit_em_annotator_flip_bt`` (DS one-coin / symmetric
    flip) to capture annotator direction bias and tie miscalibration -- the Dawid-Skene
    confusion-matrix aggregator reviewed in Ibrahim et al., "Learning From Crowdsourced
    Noisy Labels: A Signal Processing Perspective" (IEEE SPM 2024). Single-ground-truth
    aggregation: legitimate subgroup disagreement is treated as annotator noise.
    """
    ii, jj, yy, aa = _events_to_arrays(ds, events)
    if len(yy) == 0:
        return np.zeros(ds.n_items)
    E = len(yy)
    # observed class: 0 = j>i (y=0), 1 = tie (y=0.5), 2 = i>j (y=1)
    obs = np.where(yy == 1.0, 2, np.where(yy == 0.0, 0, 1)).astype(int)

    # group events by canonical pair (i, j)
    key_to_p: Dict[Tuple[int, int], int] = {}
    pi_list, pj_list = [], []
    ev_pair = np.empty(E, dtype=int)
    for e in range(E):
        k = (int(ii[e]), int(jj[e]))
        if k not in key_to_p:
            key_to_p[k] = len(pi_list)
            pi_list.append(k[0]); pj_list.append(k[1])
        ev_pair[e] = key_to_p[k]
    pi = np.asarray(pi_list); pj = np.asarray(pj_list); P = len(pi)
    pair_counts = np.bincount(ev_pair, minlength=P).astype(float)

    n_ann = ds.n_annotators
    # confusion matrices: (n_ann, true=3, observed=3), diagonally dominant init
    C = np.tile((0.6 * np.eye(3) + 0.2)[None], (n_ann, 1, 1))
    C /= C.sum(axis=2, keepdims=True)
    theta = np.zeros(ds.n_items)
    tie_prior = 0.10
    ks = np.tile(np.arange(3), E)
    rows = np.repeat(aa, 3)
    cols = np.repeat(obs, 3)

    for _ in range(n_iter):
        # 3-way prior over latent comparison from BT theta: [j>i, tie, i>j]
        p_i = sigmoid(theta[pi] - theta[pj])
        prior = np.stack([(1 - tie_prior) * (1 - p_i),
                          tie_prior * np.ones(P),
                          (1 - tie_prior) * p_i], axis=1)
        # E-step: posterior over latent class per pair
        logpost = np.log(prior + 1e-12)
        cterm = C[aa[:, None], np.arange(3)[None, :], obs[:, None]]   # (E, 3) = C_a[k, observed]
        np.add.at(logpost, ev_pair, np.log(cterm + 1e-12))
        logpost -= logpost.max(axis=1, keepdims=True)
        post = np.exp(logpost); post /= post.sum(axis=1, keepdims=True)   # (P, 3)

        # M-step: confusion matrices (soft counts) with Dirichlet smoothing
        Cnew = np.full((n_ann, 3, 3), 0.5)
        np.add.at(Cnew, (rows, ks, cols), post[ev_pair].ravel())
        C = Cnew / Cnew.sum(axis=2, keepdims=True)
        tie_prior = float(np.clip(post[:, 1].mean(), 0.02, 0.5))

        # M-step: BT ranking on the posterior-expected direction (tie -> 0.5)
        y_dir = post[:, 2] + 0.5 * post[:, 1]
        theta = _bt_theta(ds, pi, pj, y_dir, pair_counts, cfg)
    return theta
