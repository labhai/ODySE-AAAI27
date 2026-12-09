"""Orthogonal item-space candidate (paper Sec. 4.1 "Flexible candidates and orthogonality"; Supp. S2.2).

Feature plus orthogonal low-rank residual model for pluralistic ranking.

The fitted score matrix is

    S[a, i] = theta[i] + H[i] @ u[a] + V[i] @ q[a],   H.T @ V = 0.

Rank zero is the nested feature-only model.  Positive latent ranks are accepted
only from response-held-out evidence; simulation truth is never consulted.
The implementation deliberately uses NumPy/SciPy so the core experiment does
not depend on the optional PyTorch extra.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from odyse.types import Comparisons, SimulationWorld
from odyse.models.bt import BradleyTerry, PairwiseData
from odyse.util import sigmoid


@dataclass(frozen=True)
class OrthogonalLatentConfig:
    ranks: tuple[int, ...] = (0, 1, 2, 3, 4)
    group_counts: tuple[int, ...] = (1, 2, 3, 4, 6)
    outer_iterations: int = 3
    item_maxiter: int = 120
    coordinate_maxiter: int = 80
    coordinate_l2: float = 2.0
    temperature_l2: float = 2.0
    theta_l2: float = 1.0
    latent_item_l2: float = .25
    minimum_nll_gain: float = .002
    minimum_consequence: float = .01
    minimum_subspace_similarity: float = .10
    bootstrap_reps: int = 200
    gate_alpha: float = .05
    seed: int = 0


@dataclass
class OrthogonalLatentResult:
    population_theta: np.ndarray
    group_theta: np.ndarray
    responsibilities: np.ndarray
    selected_rank: int
    selected_groups: int
    feature_coordinates: np.ndarray
    latent_coordinates: np.ndarray
    latent_basis: np.ndarray
    reliability: np.ndarray
    gate: dict


@dataclass
class _State:
    theta: np.ndarray
    u: np.ndarray
    q: np.ndarray
    v: np.ndarray
    log_beta: np.ndarray


def _pairwise_data(obs: Comparisons, n_items: int) -> PairwiseData:
    return PairwiseData(obs.i, obs.j, obs.y, np.ones(len(obs)), n_items)


def _nll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _feature_q(h: np.ndarray) -> np.ndarray:
    """Orthonormal span of the intercept and observed feature bank."""
    design = np.column_stack([np.ones(len(h)), h])
    q, r = np.linalg.qr(design, mode="reduced")
    keep = np.abs(np.diag(r)) > 1e-10
    return q[:, keep]


def _project_orthogonal(x: np.ndarray, feature_q: np.ndarray) -> np.ndarray:
    if x.shape[1] == 0:
        return x
    return x - feature_q @ (feature_q.T @ x)


def _subspace_similarity(left: np.ndarray, right: np.ndarray, rank: int) -> float:
    if rank == 0:
        return 1.0
    if left.shape[1] < rank or right.shape[1] < rank:
        return 0.0
    ql = np.linalg.qr(left[:, :rank], mode="reduced")[0]
    qr = np.linalg.qr(right[:, :rank], mode="reduced")[0]
    return float(np.linalg.norm(ql.T @ qr, "fro") ** 2 / rank)


def _scores(obs: Comparisons, state: _State, h: np.ndarray) -> np.ndarray:
    delta = state.theta[obs.i] - state.theta[obs.j]
    delta += np.sum((h[obs.i] - h[obs.j]) * state.u[obs.rater], axis=1)
    if state.v.shape[1]:
        delta += np.sum((state.v[obs.i] - state.v[obs.j]) * state.q[obs.rater], axis=1)
    return np.exp(np.clip(state.log_beta[obs.rater], -2.0, 2.0)) * delta


def _fit_raters(obs: Comparisons, state: _State, h: np.ndarray,
                fit_raters: np.ndarray, cfg: OrthogonalLatentConfig) -> None:
    basis = np.column_stack([h, state.v])
    d = h.shape[1]
    for a in fit_raters:
        m = obs.rater == a
        if m.sum() < max(4, basis.shape[1] // 2):
            continue
        x = basis[obs.i[m]] - basis[obs.j[m]]
        base = state.theta[obs.i[m]] - state.theta[obs.j[m]]
        y = obs.y[m]
        initial = np.r_[state.u[a], state.q[a], state.log_beta[a]]

        def fg(par: np.ndarray) -> tuple[float, np.ndarray]:
            coord, log_beta = par[:-1], float(par[-1])
            beta = float(np.exp(np.clip(log_beta, -2.0, 2.0)))
            raw = base + x @ coord
            p = sigmoid(beta * raw)
            residual = p - y
            loss = float(_nll(y, p).sum())
            loss += .5 * cfg.coordinate_l2 * float(coord @ coord)
            loss += .5 * cfg.temperature_l2 * log_beta * log_beta
            grad_coord = beta * (x.T @ residual) + cfg.coordinate_l2 * coord
            grad_beta = float(np.sum(residual * beta * raw) + cfg.temperature_l2 * log_beta)
            return loss, np.r_[grad_coord, grad_beta]

        fitted = minimize(fg, initial, jac=True, method="L-BFGS-B",
                          bounds=[(None, None)] * basis.shape[1] + [(-2.0, 2.0)],
                          options={"maxiter": cfg.coordinate_maxiter}).x
        state.u[a] = fitted[:d]
        state.q[a] = fitted[d:-1]
        state.log_beta[a] = fitted[-1]


def _fit_items(obs: Comparisons, state: _State, h: np.ndarray,
               feature_q: np.ndarray, cfg: OrthogonalLatentConfig) -> None:
    n, rank = len(state.theta), state.v.shape[1]
    fixed_feature = np.sum((h[obs.i] - h[obs.j]) * state.u[obs.rater], axis=1)
    beta = np.exp(np.clip(state.log_beta[obs.rater], -2.0, 2.0))
    latent_coord = state.q[obs.rater]
    initial = np.r_[state.theta, state.v.ravel()]

    def fg(par: np.ndarray) -> tuple[float, np.ndarray]:
        theta_raw = par[:n]
        theta = theta_raw - theta_raw.mean()
        if rank:
            v_raw = par[n:].reshape(n, rank)
            v = _project_orthogonal(v_raw, feature_q)
            latent = np.sum((v[obs.i] - v[obs.j]) * latent_coord, axis=1)
        else:
            v_raw = v = np.empty((n, 0))
            latent = 0.0
        raw = theta[obs.i] - theta[obs.j] + fixed_feature + latent
        p = sigmoid(beta * raw)
        residual = beta * (p - obs.y)
        loss = float(_nll(obs.y, p).sum() + .5 * cfg.theta_l2 * (theta @ theta))
        grad_theta = np.zeros(n)
        np.add.at(grad_theta, obs.i, residual)
        np.add.at(grad_theta, obs.j, -residual)
        grad_theta += cfg.theta_l2 * theta
        grad_theta -= grad_theta.mean()
        if not rank:
            return loss, grad_theta
        loss += .5 * cfg.latent_item_l2 * float(v_raw.ravel() @ v_raw.ravel())
        grad_v = np.zeros((n, rank))
        contribution = residual[:, None] * latent_coord
        np.add.at(grad_v, obs.i, contribution)
        np.add.at(grad_v, obs.j, -contribution)
        # v=P_perp v_raw, hence dL/dv_raw=P_perp dL/dv.
        grad_v = _project_orthogonal(grad_v, feature_q)
        grad_v += cfg.latent_item_l2 * v_raw
        return loss, np.r_[grad_theta, grad_v.ravel()]

    fitted = minimize(fg, initial, jac=True, method="L-BFGS-B",
                      options={"maxiter": cfg.item_maxiter}).x
    state.theta = fitted[:n] - fitted[:n].mean()
    if rank:
        state.v = _project_orthogonal(fitted[n:].reshape(n, rank), feature_q)


def _residual_matrix(obs: Comparisons, state: _State, h: np.ndarray,
                     raters: np.ndarray, n_items: int) -> np.ndarray:
    """Rater-by-item residual score used only for spectral initialization/stability."""
    out = np.zeros((len(raters), n_items))
    count = np.zeros_like(out)
    row = np.full(state.u.shape[0], -1, int)
    row[raters] = np.arange(len(raters))
    p = sigmoid(_scores(obs, state, h))
    residual = obs.y - p
    rr = row[obs.rater]
    np.add.at(out, (rr, obs.i), residual)
    np.add.at(out, (rr, obs.j), -residual)
    np.add.at(count, (rr, obs.i), 1.0)
    np.add.at(count, (rr, obs.j), 1.0)
    out /= np.sqrt(count + 1.0)
    out -= out.mean(axis=1, keepdims=True)
    return out


def _spectral_basis(scores: np.ndarray, feature_q: np.ndarray, rank: int) -> np.ndarray:
    if rank == 0 or min(scores.shape) < 2:
        return np.empty((scores.shape[1], 0))
    _, _, vt = np.linalg.svd(scores, full_matrices=False)
    v = _project_orthogonal(vt[:rank].T, feature_q)
    q = np.linalg.qr(v, mode="reduced")[0]
    # Unit item-scale gives rater coordinates a stable regularization scale.
    return np.sqrt(len(v)) * q[:, :rank]


def _fit_model(obs: Comparisons, h: np.ndarray, n_raters: int, rank: int,
               fit_raters: np.ndarray, cfg: OrthogonalLatentConfig,
               initial: _State | None = None) -> _State:
    n_items = len(h)
    feature_q = _feature_q(h)
    if initial is None:
        theta = BradleyTerry(n_items, l2=cfg.theta_l2).fit(_pairwise_data(obs, n_items)).theta
        state = _State(theta, np.zeros((n_raters, h.shape[1])),
                       np.zeros((n_raters, rank)), np.empty((n_items, rank)),
                       np.zeros(n_raters))
        state.v = np.empty((n_items, 0))
        for _ in range(cfg.outer_iterations):
            _fit_raters(obs, state, h, fit_raters, cfg)
            _fit_items(obs, state, h, feature_q, cfg)
        if rank:
            residual = _residual_matrix(obs, state, h, fit_raters, n_items)
            state.q = np.zeros((n_raters, rank))
            state.v = _spectral_basis(residual, feature_q, rank)
    else:
        state = _State(initial.theta.copy(), initial.u.copy(),
                       np.zeros((n_raters, rank)), np.empty((n_items, rank)),
                       initial.log_beta.copy())
        residual = _residual_matrix(obs, initial, h, fit_raters, n_items)
        state.v = _spectral_basis(residual, feature_q, rank)
    for _ in range(cfg.outer_iterations if rank else 0):
        _fit_raters(obs, state, h, fit_raters, cfg)
        _fit_items(obs, state, h, feature_q, cfg)
    return state


def _per_rater_group_gain(obs: Comparisons, baseline_theta: np.ndarray,
                          baseline_assignments: np.ndarray, group_theta: np.ndarray,
                          assignments: np.ndarray, raters: np.ndarray) -> np.ndarray:
    """Held-out gain between nested shared-cell predictors."""
    base_group = baseline_assignments[obs.rater]
    base_delta = baseline_theta[base_group, obs.i] - baseline_theta[base_group, obs.j]
    base_loss = _nll(obs.y, sigmoid(base_delta))
    group = assignments[obs.rater]
    delta = group_theta[group, obs.i] - group_theta[group, obs.j]
    candidate_loss = _nll(obs.y, sigmoid(delta))
    gains = []
    for a in raters:
        m = obs.rater == a
        if m.any():
            gains.append(float(base_loss[m].mean() - candidate_loss[m].mean()))
    return np.asarray(gains)


def _group_consequence(obs: Comparisons, baseline_theta: np.ndarray,
                       baseline_assignments: np.ndarray, group_theta: np.ndarray,
                       assignments: np.ndarray) -> float:
    if not len(obs):
        return 0.0
    base_group = baseline_assignments[obs.rater]
    base = baseline_theta[base_group, obs.i] - baseline_theta[base_group, obs.j]
    group = assignments[obs.rater]
    candidate = group_theta[group, obs.i] - group_theta[group, obs.j]
    return float(np.mean(np.sign(base) != np.sign(candidate)))


def _discover_groups(state: _State, fit_raters: np.ndarray,
                     group_counts: tuple[int, ...], seed: int) -> tuple[np.ndarray, int]:
    if state.q.shape[1]:
        # Once a latent rank has passed the gate, cluster the orthogonal block
        # alone. Noisy feature coordinates can otherwise mask a clean latent cell.
        x = state.q[fit_raters]
        x = (x - x.mean(0)) / (x.std(0) + 1e-6)
        models = []
        for k in sorted(set(group_counts)):
            if not 2 <= k <= max(1, len(fit_raters) // 4):
                continue
            km = KMeans(k, n_init=20, random_state=seed).fit(x)
            if len(np.unique(km.labels_)) < 2:
                continue
            models.append((silhouette_score(x, km.labels_), k, km.labels_))
        if not models:
            return np.ones((len(fit_raters), 1)), 1
        _, k, labels = max(models, key=lambda row: row[0])
        resp = np.zeros((len(fit_raters), k))
        resp[np.arange(len(fit_raters)), labels] = 1.0
        return resp, int(k)

    # Rank-zero discovery remains conservative: K=1 competes by BIC.
    embedding = state.u[fit_raters]
    sd = embedding.std(axis=0)
    embedding = embedding[:, sd > 1e-6]
    if embedding.shape[1] == 0 or len(fit_raters) < 6:
        return np.ones((len(fit_raters), 1)), 1
    embedding = (embedding - embedding.mean(0)) / (embedding.std(0) + 1e-6)
    components = min(8, embedding.shape[1], len(fit_raters) - 1)
    x = PCA(n_components=components, random_state=seed).fit_transform(embedding)
    models = []
    for k in sorted(set(group_counts)):
        if not 1 <= k <= max(1, len(fit_raters) // 4):
            continue
        gm = GaussianMixture(k, covariance_type="diag", reg_covar=1e-3,
                             n_init=3, random_state=seed).fit(x)
        models.append((gm.bic(x), k, gm))
    if not models:
        return np.ones((len(fit_raters), 1)), 1
    _, k, gm = min(models, key=lambda row: row[0])
    return gm.predict_proba(x), int(k)


def _group_scores(state: _State, h: np.ndarray, fit_raters: np.ndarray,
                  small_resp: np.ndarray) -> np.ndarray:
    k = small_resp.shape[1]
    out = np.zeros((k, len(h)))
    for c in range(k):
        weights = small_resp[:, c]
        denom = max(float(weights.sum()), 1e-9)
        mean_u = (weights[:, None] * state.u[fit_raters]).sum(0) / denom
        out[c] = state.theta + h @ mean_u
        if state.q.shape[1]:
            mean_q = (weights[:, None] * state.q[fit_raters]).sum(0) / denom
            out[c] += state.v @ mean_q
        out[c] -= out[c].mean()
    return out


def _refit_group_scores(obs: Comparisons, population_theta: np.ndarray,
                        fit_raters: np.ndarray, small_resp: np.ndarray,
                        n_items: int, shrink_tau: float = 200.0) -> np.ndarray:
    """Debias discovered cells with BT, shrinking sparse cells to consensus."""
    assignments = np.full(int(obs.rater.max()) + 1 if len(obs) else 0, -1, int)
    if len(assignments):
        assignments[fit_raters] = small_resp.argmax(1)
    groups = []
    for c in range(small_resp.shape[1]):
        mask = assignments[obs.rater] == c
        count = int(mask.sum())
        if count:
            raw = BradleyTerry(n_items, l2=2.0).fit(
                _pairwise_data(obs.subset(mask), n_items)).theta
            weight = count / (count + shrink_tau)
            theta = weight * raw + (1.0 - weight) * population_theta
        else:
            theta = population_theta.copy()
        groups.append(theta - theta.mean())
    return np.stack(groups)


class OrthogonalLatent:
    def __init__(self, config: OrthogonalLatentConfig | None = None):
        self.config = config or OrthogonalLatentConfig()

    def fit(self, world: SimulationWorld) -> OrthogonalLatentResult:
        cfg, cmp, h = self.config, world.comparisons, world.rich_perp
        fit_raters = np.flatnonzero(world.rater_split < 2)
        selection_fit = cmp.subset(np.isin(cmp.rater, fit_raters) & (cmp.split == 0))
        selection_eval = cmp.subset(np.isin(cmp.rater, fit_raters) & (cmp.split == 1))
        base = _fit_model(selection_fit, h, len(world.rater_split), 0, fit_raters, cfg)
        feature_q = _feature_q(h)
        residual = _residual_matrix(selection_fit, base, h, fit_raters, len(h))
        base_resp, _ = _discover_groups(base, fit_raters, cfg.group_counts, cfg.seed)
        base_groups = _refit_group_scores(
            selection_fit, base.theta, fit_raters, base_resp, len(h))
        base_assignments = np.zeros(len(world.rater_split), int)
        base_assignments[fit_raters] = base_resp.argmax(1)
        gate = {"accepted": False, "reason": "rank_zero", "candidates": []}
        selected_rank, selected_state, best_gain = 0, base, -np.inf
        positive_ranks = [r for r in sorted(set(cfg.ranks)) if r > 0]
        max_rank = max(0, min(len(h) - feature_q.shape[1], len(fit_raters) - 1))
        for requested_rank in positive_ranks:
            rank = min(requested_rank, max_rank)
            if rank < 1 or any(row["rank"] == rank for row in gate["candidates"]):
                continue
            candidate = _fit_model(selection_fit, h, len(world.rater_split), rank,
                                   fit_raters, cfg, initial=base)
            candidate_resp, _ = _discover_groups(
                candidate, fit_raters, cfg.group_counts, cfg.seed)
            candidate_groups = _refit_group_scores(
                selection_fit, candidate.theta, fit_raters, candidate_resp, len(h))
            assignments = np.zeros(len(world.rater_split), int)
            assignments[fit_raters] = candidate_resp.argmax(1)
            gains = _per_rater_group_gain(
                selection_eval, base_groups, base_assignments, candidate_groups,
                assignments, fit_raters)
            rng = np.random.default_rng(cfg.seed + 1009 * rank)
            boots = np.asarray([rng.choice(gains, len(gains), replace=True).mean()
                                for _ in range(cfg.bootstrap_reps)]) if len(gains) else np.asarray([-np.inf])
            adjusted_alpha = cfg.gate_alpha / max(1, len(positive_ranks))
            lcb = float(np.quantile(boots, adjusted_alpha))
            mean_gain = float(gains.mean()) if len(gains) else -np.inf
            left = _spectral_basis(residual[::2], feature_q, rank)
            right = _spectral_basis(residual[1::2], feature_q, rank)
            similarity = _subspace_similarity(left, right, rank)
            consequence = _group_consequence(
                selection_eval, base_groups, base_assignments, candidate_groups, assignments)
            passed = (mean_gain >= cfg.minimum_nll_gain and lcb > 0 and
                      similarity >= cfg.minimum_subspace_similarity and
                      consequence >= cfg.minimum_consequence)
            gate["candidates"].append({
                "rank": rank, "nll_gain": mean_gain, "nll_gain_lcb": lcb,
                "subspace_similarity": similarity, "rank_consequence": consequence,
                "passed": bool(passed),
            })
            if passed and mean_gain > best_gain:
                selected_rank, selected_state, best_gain = rank, candidate, mean_gain
        gate["accepted"] = selected_rank > 0
        gate["reason"] = "latent_evidence_passed" if selected_rank else "latent_gate_rejected"

        # Refit the selected nested model on train+validation edges.  Split 2 is
        # reserved for the final label-free audit and is never used here.
        final_obs = cmp.subset(np.isin(cmp.rater, fit_raters) & (cmp.split < 2))
        final_base = _fit_model(final_obs, h, len(world.rater_split), 0, fit_raters, cfg)
        final = (final_base if selected_rank == 0 else
                 _fit_model(final_obs, h, len(world.rater_split), selected_rank,
                            fit_raters, cfg, initial=final_base))
        small_resp, k = _discover_groups(final, fit_raters, cfg.group_counts, cfg.seed)
        resp = np.zeros((len(world.rater_split), k))
        resp[fit_raters] = small_resp
        group_theta = _refit_group_scores(
            final_obs, final.theta, fit_raters, small_resp, len(h))
        return OrthogonalLatentResult(
            final.theta, group_theta, resp, selected_rank, k,
            final.u, final.q, final.v, np.exp(np.clip(final.log_beta, -2.0, 2.0)), gate,
        )


def _heldout_rater_losses(world: SimulationWorld, group_theta: np.ndarray,
                           responsibilities: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    cmp = world.comparisons
    raters, losses = [], []
    for a in np.flatnonzero(world.rater_split < 2):
        m = (cmp.rater == a) & (cmp.split == 2)
        if not m.any():
            continue
        if responsibilities is None or responsibilities.shape[1] < 2:
            group = 0
        else:
            group = min(int(responsibilities[a].argmax()), len(group_theta) - 1)
        delta = group_theta[group, cmp.i[m]] - group_theta[group, cmp.j[m]]
        losses.append(float(_nll(cmp.y[m], sigmoid(delta)).mean()))
        raters.append(a)
    return np.asarray(raters, int), np.asarray(losses)
