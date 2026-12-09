"""Feature-conditioned prototype-residual reference ``M_ref`` (paper Sec. 4.1, Eqs. 3-5; Supp. S2.1).

    theta_c = theta + Z v_c          (r_c = 0)
    d_cij   = (theta_i - theta_j) + (z_i - z_j)^T v_c

1. An auxiliary multi-annotator BT fit gives regularised rater directions ``u_a``.
2. Euclidean k-means on the raw ``u_a`` (no unit-normalisation; intercept / temperature /
   position coefficients are excluded) discovers ``K`` prototypes from TRAINING judgments only.
3. The shared BT anchor ``theta`` is refit and centred, then held fixed while one ridge residual
   ``v_c`` is solved per prototype; the ridge precision lambda_c is set by a Laplace-evidence
   (empirical-Bayes) fixed point, so weakly supported residuals shrink to the anchor.
4. A prototype with fewer than ``max(5, d/2)`` supporting comparisons keeps a zero residual.
"""
from __future__ import annotations

import numpy as np

from odyse.models.clustering import cluster_annotators
from odyse.models.multi_annotator import MultiAnnotatorBT, Observations
from odyse.models.rwbt_residual import ReliabilityWeightedResidualBT, RWBTResidualConfig
from odyse.types import SimulationWorld


def fit_reference(world: SimulationWorld, n_prototypes: int = 4, adaptive: bool = True) -> dict:
    """Fit ``M_ref`` on the fit raters / fit edges of a simulated world (uniform weights, w_n = 1)."""
    cmp = world.comparisons
    mask = (world.rater_split[cmp.rater] < 2) & (cmp.split < 2)
    obs_c = cmp.subset(mask)
    fit_raters = np.flatnonzero(world.rater_split < 2)
    remap = np.full(len(world.rater_group), -1, int)
    remap[fit_raters] = np.arange(len(fit_raters))
    ann = remap[obs_c.rater]
    keep = ann >= 0
    ii, jj, aa, yy, side = obs_c.i[keep], obs_c.j[keep], ann[keep], obs_c.y[keep], obs_c.side[keep]
    N = len(world.theta0)
    A = len(fit_raters)
    F = np.asarray(world.rich, float)
    D = F.shape[1]
    obs = Observations(idx_i=ii, idx_j=jj, ann_idx=aa, y=yy.astype(float),
                       pos=side.astype(float), weight=np.ones(len(yy)),
                       features=F, n_items=N, n_annotators=A)
    K = int(min(max(1, n_prototypes), A))
    if K >= 2:
        pre = MultiAnnotatorBT(N, A, D, max_iter=120).fit(obs)
        labels = cluster_annotators(pre.u, n_clusters=K).labels
    else:
        labels, K = np.zeros(A, int), 1
    model = ReliabilityWeightedResidualBT(
        N, A, D, n_clusters=K, config=RWBTResidualConfig(adaptive_residual=adaptive)).fit(obs, labels)
    group_theta = model.theta[None, :] + model.cluster_residual @ F.T      # (K, N)
    resp = np.zeros((len(world.rater_group), K))
    resp[fit_raters, labels] = 1.0
    return {"population_theta": model.theta, "group_theta": group_theta, "responsibilities": resp,
            "selected_rank": D, "selected_groups": K, "gate_accepted": K > 1,
            "selected_model": "feature_reference"}
