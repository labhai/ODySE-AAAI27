"""ODySE: prototype residuals around a shared anchor + evidence-gated flexible candidates
(paper Algorithm 1)."""
from __future__ import annotations

import numpy as np

from odyse.baselines.world import fit_cluster_bt_world, fit_mixture_bt_em_world
from odyse.flexible.orthogonal_latent import (
    OrthogonalLatent, OrthogonalLatentConfig, _heldout_rater_losses,
)
from odyse.gate import audit_candidate
from odyse.reference import fit_reference
from odyse.types import SimulationWorld

FLEXIBLE_FAMILIES = ("orthogonal_latent", "cluster_bt", "mixture_bt_em")


def fit_odyse(world: SimulationWorld, rank: int = 4, n_prototypes: int = 4,
              require_stratum: bool = False, return_audits: bool = False) -> dict:
    """Fit ODySE on a simulated world using training / audit data only.

    1. Fit ``M_ref`` (feature-conditioned prototype residuals).
    2. Fit the flexible families: orthogonal item-space, Cluster-BT, Mixture-BT-EM.
    3. Audit each on reserved edges (E2); keep those with LCB_.05(Delta_f) > 0.
    4. Return the eligible family with the largest Delta_f, else ``M_ref`` exactly.
    """
    seed = int(world.metadata["seed"])
    cr = max(1, int(rank))
    ref = fit_reference(world, n_prototypes=n_prototypes, adaptive=True)
    base_raters, base_loss = _heldout_rater_losses(world, ref["group_theta"], ref["responsibilities"])

    cands = []
    latent = OrthogonalLatent(OrthogonalLatentConfig(ranks=tuple(range(0, cr + 1)), seed=seed)).fit(world)
    if latent.selected_rank > 0:
        cands.append(("orthogonal_latent", {
            "population_theta": latent.population_theta, "group_theta": latent.group_theta,
            "responsibilities": latent.responsibilities, "selected_rank": latent.selected_rank,
            "selected_groups": latent.selected_groups}))
    cands.append(("cluster_bt", fit_cluster_bt_world(world, cr)))
    cands.append(("mixture_bt_em", fit_mixture_bt_em_world(world, cr)))

    audits, best = {}, None
    for name, res in cands:
        au = audit_candidate(world, base_raters, base_loss, res["group_theta"],
                             res.get("responsibilities"), seed, require_stratum=require_stratum)
        audits[name] = au
        if au["passed"] and (best is None or au["mean_gain"] > best[0]):
            best = (au["mean_gain"], name, res)

    if best is not None:
        _, name, res = best
        out = {"population_theta": res["population_theta"], "group_theta": res["group_theta"],
               "responsibilities": res.get("responsibilities"),
               "selected_rank": res.get("selected_rank", 0),
               "selected_groups": res.get("selected_groups", len(res["group_theta"])),
               "gate_accepted": True, "selected_model": name}
    else:
        out = dict(ref)
        out["selected_model"] = "feature_reference"
    if return_audits:
        out["audits"] = audits
    return out
