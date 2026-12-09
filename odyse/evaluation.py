"""Recovery / fidelity metrics (paper Sec. 3.2, Eq. 1-2).

``evaluate`` reports, for a returned population ranking and K component rankings:

* ``global_tau``  - Kendall tau between the estimated and the true population ranking.
* ``worst_tau``   - Eq. (1): Hungarian one-to-one matching of components to planted groups
  (maximising summed Kendall tau), then the minimum over groups.
  Implementation note: a planted group left UNMATCHED (fewer components than groups) is scored
  by the estimator's *population* ranking instead of being dropped, so the minimum is always
  taken over all planted groups. A single shared ranking is therefore scored against every group.
* ``average_group_tau`` / ``cvar20_tau`` - mean and worst-20% mean of the per-group taus.
Ground-truth rankings are used only here, never during fitting.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import kendalltau
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from odyse.types import SimulationWorld


def _tau(a, b) -> float:
    value = kendalltau(a, b).statistic
    return float(0 if np.isnan(value) else value)


def _matched_group_taus(predicted: np.ndarray, truth: np.ndarray,
                        fallback: np.ndarray) -> list[float]:
    """Evaluation-only permutation matching; fitted models never see truth."""
    scores = np.asarray([[_tau(predicted[k], truth[c]) for k in range(len(predicted))]
                         for c in range(len(truth))])
    rows, cols = linear_sum_assignment(-scores)
    matched = {int(c): float(scores[c, k]) for c, k in zip(rows, cols)}
    return [matched.get(c, _tau(fallback, truth[c])) for c in range(len(truth))]


def evaluate(world: SimulationWorld, population_theta: np.ndarray, group_theta: np.ndarray,
             responsibilities: np.ndarray | None = None) -> dict:
    taus = _matched_group_taus(group_theta, world.group_theta, population_theta)
    out = {"global_tau": _tau(population_theta, world.population_theta),
           "global_theta0_tau": _tau(population_theta, world.theta0),
           "worst_tau": min(taus) if taus else np.nan,
           "average_group_tau": float(np.mean(taus)) if taus else np.nan,
           "cvar20_tau": float(np.mean(sorted(taus)[:max(1, int(np.ceil(.2*len(taus))))])) if taus else np.nan}
    if responsibilities is not None and responsibilities.shape[1] > 1:
        ids = np.flatnonzero((world.rater_split < 2) & world.genuine)
        truth = world.rater_group[ids]
        predicted = responsibilities[ids].argmax(1)
        out["group_ari"] = adjusted_rand_score(truth, predicted)
        out["group_nmi"] = normalized_mutual_info_score(truth, predicted)
        counts = np.bincount(truth)
        minority = int(np.argmin(counts))
        candidates = np.unique(predicted)
        cluster = max(candidates, key=lambda k: np.sum((predicted == k) & (truth == minority)))
        tp = np.sum((predicted == cluster) & (truth == minority))
        out["minority_precision"] = float(tp / max(1, np.sum(predicted == cluster)))
        out["minority_recall"] = float(tp / max(1, np.sum(truth == minority)))
    else:
        out.update(group_ari=0.0, group_nmi=0.0,
                   minority_precision=0.0, minority_recall=0.0)
    return out


def constrained_worst_recovery(rows: list[dict], tolerance: float = .01) -> float:
    pooled = next(r for r in rows if r["method"] == "pooled")["global_tau"]
    eligible = [r["worst_tau"] for r in rows if r["global_tau"] >= pooled-tolerance and np.isfinite(r["worst_tau"])]
    return float(max(eligible)) if eligible else float("nan")

