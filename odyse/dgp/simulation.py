"""Paired-world DGPs from the APR-RWBT preregistration.

One call materializes every random quantity, including response uniforms and
train/validation/test assignments. Candidate methods therefore consume exactly
the same world rather than regenerating observations independently.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from sklearn.neighbors import NearestNeighbors

from odyse.models.bt import BradleyTerry, PairwiseData
from odyse.util import sigmoid
from odyse.types import Comparisons, SimulationWorld


@dataclass(frozen=True)
class DGPConfig:
    n_items: int = 120
    n_raters: int = 120
    comparisons_per_rater: int = 60
    base_dim: int = 8
    rich_dim: int = 32
    groups: int = 4
    group_proportions: tuple[float, ...] = (.10, .30, .30, .30)
    alpha: float = 1.2
    regime: str = "rich_only"
    partial_rho: float = .5
    contamination: float = .15
    common_fraction: float = .20
    sparse_coverage: float = .35
    individual_scale: float = .60
    knn_k: int = 20
    seed: int = 0


def _standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float) - np.mean(x, axis=0, keepdims=True)
    sd = np.std(x, axis=0, keepdims=True)
    keep = sd.ravel() > 1e-10
    return x[:, keep] / sd[:, keep]


def residualize_bank(z0: np.ndarray, rich: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(z0)), z0])
    coef, *_ = np.linalg.lstsq(design, rich, rcond=None)
    return _standardize(rich - design @ coef)


def _weighted_residuals(raw: np.ndarray, pi: np.ndarray, alpha: float) -> np.ndarray:
    raw = raw - np.sum(pi[:, None] * raw, axis=0, keepdims=True)
    scale = np.sqrt(np.sum(pi * np.var(raw, axis=1)))
    return alpha * raw / max(scale, 1e-12)


def _nullspace_residual(design: np.ndarray, raw: np.ndarray) -> np.ndarray:
    x = np.column_stack([np.ones(len(design)), design])
    coef, *_ = np.linalg.lstsq(x, raw, rcond=None)
    return raw - x @ coef


def _candidate_graph(z0: np.ndarray, rng: np.random.Generator, k: int) -> np.ndarray:
    n = len(z0); all_pairs = np.asarray(list(combinations(range(n), 2)), int)
    nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(z0)
    ids = nn.kneighbors(return_distance=False)
    knn = {tuple(sorted((i, int(j)))) for i in range(n) for j in ids[i] if i != j}
    target = min(len(all_pairs), max(n - 1, int(len(knn) / .6)))
    n_knn = min(len(knn), int(.6 * target)); n_global = int(.3 * target)
    knn_arr = np.asarray(sorted(knn), int)
    chosen = [*knn_arr[rng.choice(len(knn_arr), n_knn, replace=False)]] if n_knn else []
    used = {tuple(x) for x in chosen}
    remaining = np.asarray([x for x in all_pairs if tuple(x) not in used])
    if len(remaining):
        chosen.extend(remaining[rng.choice(len(remaining), min(n_global, len(remaining)), replace=False)])
    # Deterministic spanning-chain bridges ensure connectivity without using H.
    chosen.extend(np.column_stack([np.arange(n - 1), np.arange(1, n)]))
    return np.unique(np.asarray(chosen, int), axis=0)


def _assign_counts(n: int, proportions: np.ndarray) -> np.ndarray:
    raw = n * proportions / proportions.sum(); out = np.floor(raw).astype(int)
    out[np.argsort(-(raw - out))[:n - out.sum()]] += 1
    return out


def _oracle_population(group_theta: np.ndarray, pi: np.ndarray) -> np.ndarray:
    pairs = np.asarray(list(combinations(range(group_theta.shape[1]), 2)), int)
    p = np.sum(pi[:, None] * sigmoid(group_theta[:, pairs[:, 0]] - group_theta[:, pairs[:, 1]]), axis=0)
    data = PairwiseData(pairs[:, 0], pairs[:, 1], p, np.ones(len(p)), group_theta.shape[1])
    return BradleyTerry(group_theta.shape[1], l2=1e-6).fit(data).theta


def generate_world(cfg: DGPConfig, *,
                   geometry: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                   source_metadata: dict | None = None) -> SimulationWorld:
    if cfg.n_items < 4:
        raise ValueError("n_items must be at least 4")
    if cfg.n_raters < 3:
        raise ValueError("n_raters must be at least 3")
    if cfg.comparisons_per_rater < 3:
        raise ValueError("comparisons_per_rater must be at least 3")
    if not 0 <= cfg.contamination < 1:
        raise ValueError("contamination must be in [0, 1)")
    if not 0 <= cfg.common_fraction <= 1:
        raise ValueError("common_fraction must be in [0, 1]")
    if not 0 < cfg.sparse_coverage <= 1:
        raise ValueError("sparse_coverage must be in (0, 1]")
    if cfg.individual_scale < 0:
        raise ValueError("individual_scale must be non-negative")
    if cfg.alpha < 0:
        raise ValueError("alpha must be non-negative")
    rng = np.random.default_rng(cfg.seed)
    n, c = cfg.n_items, cfg.groups
    if len(cfg.group_proportions) != c:
        raise ValueError("group_proportions must have one entry per genuine group")
    if geometry is None:
        z0 = _standardize(rng.normal(size=(n, cfg.base_dim)))
        extra = rng.normal(size=(n, max(1, cfg.rich_dim - z0.shape[1])))
        rich = _standardize(np.column_stack([z0, extra]))
        theta0 = _standardize(
            (z0 @ rng.normal(size=z0.shape[1]) + .3 * rng.normal(size=n))[:, None]
        ).ravel()
    else:
        z0_raw, rich_raw, theta0_raw = geometry
        if len(z0_raw) != n or len(rich_raw) != n or len(theta0_raw) != n:
            raise ValueError("real geometry rows must equal cfg.n_items")
        z0 = _standardize(np.asarray(z0_raw, float))
        rich = _standardize(np.asarray(rich_raw, float))
        theta0 = _standardize(np.asarray(theta0_raw, float)[:, None]).ravel()
    hperp = residualize_bank(z0, rich)
    pi = np.asarray(cfg.group_proportions, float); pi /= pi.sum()

    zraw = np.stack([z0 @ rng.normal(size=z0.shape[1]) for _ in range(c)])
    hcoef = rng.normal(size=(hperp.shape[1], c))
    hraw = (hperp @ hcoef).T
    nonlinear = np.column_stack([rich, rich[:, :4] * np.roll(rich[:, :4], 1, axis=1),
                                 np.sin(rich[:, :8] @ rng.normal(size=(min(8, rich.shape[1]), 8)))])
    nonlinear_only = np.stack([_nullspace_residual(np.column_stack([z0, rich]),
                                                   nonlinear @ rng.normal(size=nonlinear.shape[1]))
                               for _ in range(c)])
    # A shared group-level latent matrix. After weighted group centering its
    # rank is at most C-1, but its item directions are outside all observed
    # feature banks. This is the target of the orthogonal low-rank candidate.
    observed = np.column_stack([z0, rich, nonlinear])
    latent_raw = np.stack([_nullspace_residual(observed, rng.normal(size=n))
                           for _ in range(c)])
    if cfg.regime in {"no_divergence", "matched_iid"}:
        raw = np.zeros((c, n)); true_basis = np.empty((hperp.shape[1], 0))
    elif cfg.regime == "base_visible":
        raw = zraw; true_basis = np.empty((hperp.shape[1], 0))
    elif cfg.regime in {"rich_only", "sparse_mixed"}:
        raw = hraw; true_basis = np.linalg.qr(hcoef)[0][:, :min(c - 1, hcoef.shape[1])]
    elif cfg.regime == "stable_idiosyncratic":
        # No shared group direction: individual utilities are generated below.
        raw = np.zeros((c, n))
        true_basis = np.empty((hperp.shape[1], 0))
    elif cfg.regime == "partial":
        rho = float(np.clip(cfg.partial_rho, 0, 1))
        raw = np.sqrt(rho) * zraw / (zraw.std(axis=1, keepdims=True) + 1e-12)
        raw += np.sqrt(1-rho) * hraw / (hraw.std(axis=1, keepdims=True) + 1e-12)
        true_basis = np.linalg.qr(hcoef)[0][:, :min(c - 1, hcoef.shape[1])]
    elif cfg.regime == "mixed_expressibility":
        # rho=1 is fully feature-expressible; rho=0 is fully feature-orthogonal.
        rho = float(np.clip(cfg.partial_rho, 0, 1))
        feature_part = hraw / (hraw.std(axis=1, keepdims=True) + 1e-12)
        latent_part = latent_raw / (latent_raw.std(axis=1, keepdims=True) + 1e-12)
        raw = np.sqrt(rho) * feature_part + np.sqrt(1-rho) * latent_part
        true_basis = (np.linalg.qr(hcoef)[0][:, :min(c - 1, hcoef.shape[1])]
                      if rho > 0 else np.empty((hperp.shape[1], 0)))
    elif cfg.regime == "nonlinear_rich":
        raw = nonlinear_only; true_basis = np.empty((hperp.shape[1], 0))
    elif cfg.regime == "fully_unobserved":
        raw = latent_raw
        true_basis = np.empty((hperp.shape[1], 0))
    else:
        raise ValueError(f"unknown regime: {cfg.regime}")
    delta = _weighted_residuals(
        raw, pi,
        0.0 if cfg.regime in {"no_divergence", "matched_iid", "stable_idiosyncratic"} else cfg.alpha,
    )
    group_theta = theta0[None, :] + delta

    n_junk = int(round(cfg.n_raters * cfg.contamination)); n_genuine = cfg.n_raters - n_junk
    labels = np.repeat(np.arange(c), _assign_counts(n_genuine, pi))
    rng.shuffle(labels); rater_group = np.concatenate([labels, -np.ones(n_junk, int)])
    genuine = rater_group >= 0
    rater_split = np.empty(cfg.n_raters, int)
    for kind in range(c + 1):
        ids = np.flatnonzero(rater_group == (kind if kind < c else -1)); rng.shuffle(ids)
        cuts = (int(.6 * len(ids)), int(.8 * len(ids)))
        rater_split[ids[:cuts[0]]] = 0; rater_split[ids[cuts[0]:cuts[1]]] = 1; rater_split[ids[cuts[1]:]] = 2

    graph = _candidate_graph(z0, rng, cfg.knn_k)
    b = cfg.comparisons_per_rater; common_n = min(len(graph), int(round(b * cfg.common_fraction)))
    anchors = graph[rng.choice(len(graph), common_n, replace=False)]
    beta = np.exp(rng.normal(0, .25, cfg.n_raters)); rows = []
    # Preserve the exact stable per-rater utility used to draw responses so an
    # independent post-fit response panel can target the same DGP without
    # reconstructing hidden random state or reusing an internal selection split.
    rater_theta = np.tile(theta0, (cfg.n_raters, 1))
    idio = rng.normal(size=(cfg.n_raters, hperp.shape[1])) \
        if cfg.regime in {"stable_idiosyncratic", "sparse_mixed"} else None
    for a in range(cfg.n_raters):
        available = graph
        local_anchors = anchors
        if cfg.regime == "sparse_mixed":
            # Each rater sees only a subset of items: a genuine sparse mixed-effect cell.
            seen_n = max(4, int(round(cfg.sparse_coverage * n)))
            seen = np.zeros(n, bool)
            seen[rng.choice(n, min(n, seen_n), replace=False)] = True
            available = graph[seen[graph[:, 0]] & seen[graph[:, 1]]]
            local_anchors = anchors[seen[anchors[:, 0]] & seen[anchors[:, 1]]]
            if len(available) < 3:
                available = graph
                local_anchors = anchors
        take_common = min(len(local_anchors), common_n, b)
        anchor_idx = rng.choice(len(local_anchors), take_common, replace=False) if take_common else []
        chosen_anchors = local_anchors[anchor_idx] if take_common else np.empty((0, 2), int)
        used = {tuple(x) for x in chosen_anchors}
        remaining = np.asarray([x for x in available if tuple(x) not in used], int)
        rest_n = min(len(remaining), b - take_common)
        rest = remaining[rng.choice(len(remaining), rest_n, replace=False)] if rest_n else np.empty((0, 2), int)
        pairs = np.vstack([chosen_anchors, rest])
        side = rng.integers(0, 2, len(pairs)); u = rng.random(len(pairs))
        if genuine[a]:
            utility = group_theta[rater_group[a]].copy()
            if idio is not None:
                rr = hperp @ idio[a]
                rr = rr / (rr.std() + 1e-12)
                if cfg.regime == "stable_idiosyncratic":
                    utility = theta0 + cfg.alpha * rr
                else:
                    utility = utility + cfg.individual_scale * rr
            rater_theta[a] = utility
            p = sigmoid(beta[a] * (utility[pairs[:, 0]] - utility[pairs[:, 1]]))
            if cfg.regime == "matched_iid":
                p = .5 + .35 * (p - .5)
            y = (u < p).astype(float)
        else:
            junk_type = (a - n_genuine) % 3
            if junk_type == 0: y = (u < .5).astype(float)
            elif junk_type == 1: y = (u < np.where(side == 0, .9, .1)).astype(float)
            else:
                clean = u < sigmoid(theta0[pairs[:, 0]] - theta0[pairs[:, 1]])
                y = np.logical_xor(clean, rng.random(len(pairs)) < .35).astype(float)
        edge_split = rng.choice(3, len(pairs), p=[.6, .2, .2])
        rows.extend(zip(pairs[:, 0], pairs[:, 1], y, np.repeat(a, len(pairs)), side, edge_split))
    arr = np.asarray(rows, float)
    comparisons = Comparisons(arr[:, 0].astype(int), arr[:, 1].astype(int), arr[:, 2],
                              arr[:, 3].astype(int), arr[:, 4].astype(int), arr[:, 5].astype(int))
    return SimulationWorld(z0, rich, hperp, theta0, group_theta,
                           _oracle_population(group_theta, pi), rater_group, genuine,
                           rater_split, comparisons, true_basis,
                           {"seed": cfg.seed, "regime": cfg.regime, "alpha": cfg.alpha,
                            "group_proportions": pi.tolist(), "graph_edges": len(graph),
                            "n_items": cfg.n_items, "n_raters": cfg.n_raters,
                            "comparisons_per_rater": cfg.comparisons_per_rater,
                            "contamination": cfg.contamination,
                            "common_fraction": cfg.common_fraction,
                            "sparse_coverage": cfg.sparse_coverage,
                            "individual_scale": cfg.individual_scale,
                            "partial_rho": cfg.partial_rho,
                            **(source_metadata or {})},
                           rater_theta=rater_theta, rater_beta=beta)
