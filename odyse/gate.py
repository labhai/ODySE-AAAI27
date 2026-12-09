"""Bootstrap evidence gate for flexible candidates (paper Sec. 4.2, Eq. 7; Supp. S2.3).

For a candidate f and every fit rater with reserved audit comparisons (edge partition E2)

    delta_{a,f} = NLL_a(M_ref) - NLL_a(f)            (positive favours the candidate)
    Delta_f     = mean_a delta_{a,f}                 (rater-macro validation gain)

Raters are resampled (300 draws) and the 5th percentile of the resampled ``Delta_f`` is the
one-sided lower confidence bound LCB_.05. A candidate is eligible only if LCB_.05 > 0; the eligible
candidate with the largest ``Delta_f`` is selected, otherwise ``M_ref`` is returned unchanged.
The gate guarantees neither group-wise non-degradation nor simultaneous coverage (see paper).
"""
from __future__ import annotations

import numpy as np

from odyse.flexible.orthogonal_latent import _heldout_rater_losses
from odyse.types import SimulationWorld


def audit_candidate(world: SimulationWorld, base_raters: np.ndarray, base_loss: np.ndarray,
                    group_theta: np.ndarray, responsibilities: np.ndarray | None, seed: int,
                    reps: int = 300, alpha: float = .05, worst_cluster_tol: float = -.01,
                    require_stratum: bool = False) -> dict:
    """Held-out audit of one candidate against ``M_ref``.

    ``require_stratum=False`` is the canonical (LCB-only) gate used for all headline results.
    ``require_stratum=True`` adds the optional "subgroup-consistency" requirement that every
    discovered stratum has mean gain >= ``worst_cluster_tol`` (Table S5 ablation only).
    """
    raters, loss = _heldout_rater_losses(world, group_theta, responsibilities)
    if not (np.array_equal(base_raters, raters) and len(base_loss) >= 4):
        return {"passed": False, "reason": "insufficient_heldout",
                "mean_gain": float("-inf"), "lcb": float("-inf"),
                "worst_cluster_gain": float("-inf")}
    gains = base_loss - loss
    rng = np.random.default_rng(seed + 7919)
    boots = np.asarray([rng.choice(gains, len(gains), replace=True).mean() for _ in range(reps)])
    lcb = float(np.quantile(boots, alpha))
    if responsibilities is not None and responsibilities.shape[1] > 1:
        labels = responsibilities[raters].argmax(1)
    else:
        labels = np.zeros(len(raters), int)
    cluster_gains = [float(gains[labels == c].mean()) for c in np.unique(labels)]
    worst_cluster_gain = min(cluster_gains) if cluster_gains else float("-inf")
    passed = lcb > 0 and ((not require_stratum) or worst_cluster_gain >= worst_cluster_tol)
    return {"passed": bool(passed), "reason": "audit_passed" if passed else "audit_rejected",
            "mean_gain": float(gains.mean()), "lcb": lcb,
            "worst_cluster_gain": worst_cluster_gain, "n_clusters": int(len(cluster_gains))}
