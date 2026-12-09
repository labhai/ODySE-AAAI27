# Paper ↔ code map

Every hyper-parameter stated in the paper / supplement, and where it is set. "S" = supplementary section.

## Reference model `M_ref` (Sec. 4.1, S2.1)

| Paper | Value | Code |
|---|---|---|
| Auxiliary BT penalties `λ_θ = λ_ann` | 1 | `MultiAnnotatorBT(l2_theta=1, l2_annotator=1)` — `odyse/models/multi_annotator.py` |
| Auxiliary L-BFGS-B iterations | ≤ 120 | `MultiAnnotatorBT(max_iter=120)` — `odyse/reference.py`, `odyse/human/study.py` |
| Prototype count `K` | 4 (ablated 1, 2, 8) | `fit_reference(n_prototypes=4)` |
| k-means on raw `u_a` | k-means++, 10 restarts, seed 0 | `cluster_annotators` — `odyse/models/clustering.py` |
| Shared-BT anchor ℓ2 | 1 | `RWBTResidualConfig.l2_theta` — `odyse/models/rwbt_residual.py` |
| Residual solver | L-BFGS-B, ≤ 200 it. | `RWBTResidualConfig.max_iter` |
| EB precision `λ_c` | init 2, ≤ 8 steps, clip [1e-3, 1e4], stop if \|Δ log λ\| < 1e-2 | `_fit_cluster_residual` |
| Zero-residual fallback | < max(5, d/2) comparisons | `ReliabilityWeightedResidualBT.fit` |

## Flexible candidates and gate (Sec. 4.2, S2.2–S2.3)

| Paper | Value | Code |
|---|---|---|
| Orthogonal candidate ranks `r` | {0,…,4} | `OrthogonalLatentConfig.ranks` |
| Internal component counts `K⊥` | {1,2,3,4,6} | `OrthogonalLatentConfig.group_counts` |
| `λ_θ, λ_coord, λ_logβ, λ_V` | 1, 2, 2, .25 | `theta_l2, coordinate_l2, temperature_l2, latent_item_l2` |
| Alternating updates / L-BFGS-B caps | 3 / 120, 80 | `outer_iterations, item_maxiter, coordinate_maxiter` |
| Cluster-BT | K ∈ {2..6} by silhouette, 20 restarts; ridge 1e-3; < 100 labels → ridge 5, shrinkage 200 | `fit_cluster_bt` — `odyse/baselines/estimators.py` |
| Mixture-BT-EM | init from Cluster-BT, `α_π = 1.1`, ridge 1e-3, ≤ 50 EM it., tol 1e-5, drop weight < .05 | `fit_mixture_bt_em` |
| Gate | 300 rater-bootstrap draws, LCB = 5th percentile, eligible iff LCB > 0, pick largest `Δ_f`, else `M_ref` | `audit_candidate` — `odyse/gate.py`; `fit_odyse` — `odyse/odyse.py` |
| Audit edges | `E2` of fit raters | `_heldout_rater_losses` — `odyse/flexible/orthogonal_latent.py` |
| "LCB + subgroup consistency" variant (Table S5) | stratum gain ≥ −.01 | `fit_odyse(require_stratum=True)` |

## Simulation (Sec. 5.1, S3.1)

| Paper | Value | Code |
|---|---|---|
| Items / raters / comparisons per rater | 300 / 200 / 150 | `scripts/run_simulation.py::BASE` |
| Group proportions, deviation scale | 10/30/30/30 %, 1.6 | `group_proportions`, `alpha` |
| Rater / edge partitions | independent 60/20/20 | `generate_world` (`rater_split`, `edge_split`) |
| Common anchor pairs | 20 % of each budget | `common_fraction` |
| Feature-visible / contamination / sparse / item-space | `rich_only` / `rich_only`+15 % contaminants / `sparse_mixed` / `fully_unobserved` | `REGIMES` in `scripts/run_simulation.py` |
| Contaminants | 30 raters: fair coin / fixed-side (.9/.1) / shared ranking flipped w.p. .35 | `generate_world` (`junk_type`) |
| Sparse coverage / idiosyncratic scale | 35 % of items / κ = .60 | `sparse_coverage`, `individual_scale` |
| Seeds | 100–109 | `SEEDS` |
| Rich bank | OpenCLIP ViT-B/32 → PCA-64, residualised against the 16-d base | `RealGeometryConfig(rich_dim=64)`, `residualize_bank` |

## Human study (Sec. 5.2, S4)

| Paper | Code |
|---|---|
| 8 repeated 80/20 splits over rater × canonical pair | `partition` — `odyse/human/study.py` |
| Opposition count `C_a` (Eq. 2), top-20 % cohort | `run_split` (leave-one-rater-out Bayesian-CJ) |
| Calibration (Eq. S18): global slope, per-rater slope + side, penalty 3, Nelder–Mead, < 8 decisive → global | `_fit_global_temperature`, `_fit_participant_controls` |
| Cohort NLL, worst-20 % NLL, rater-macro NLL / Brier | `aggregate` |
| Consensus-miss recall / retention (Table 3, threshold .5) | `aggregate()["consensus_miss"]` |

Table 4 (Tie/Unsure propensity model) and Table S-series sensitivity analyses are not part of this release.
