"""Reliability-weighted BT backbone + residual subgroup model.

This model is designed for the regime where a reliability-weighted population BT is a
strong estimator of the global ranking, but we still need subgroup-specific residuals
for pluralistic routing/certification.

Stage 1:
    fit theta_pop with weighted Bradley-Terry.

Stage 2:
    hold theta_pop fixed and fit one residual direction v_c per annotator cluster:

        P_c(i > j) = sigmoid(theta_i - theta_j + v_c . (z_i - z_j))

The class intentionally exposes the small subset of the MultiAnnotatorBT interface
used by certificates/routing: ``theta``, ``u``, ``beta``, ``b``,
``population_prob()``, ``annotator_prob()``, and ``cluster_theta()``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.optimize import minimize

from .bt import BradleyTerry, PairwiseData
from .clustering import ClusterAssignment
from .multi_annotator import Observations
from ..util import sigmoid


@dataclass
class RWBTResidualConfig:
    l2_theta: float = 1.0
    l2_residual: float = 2.0
    max_iter: int = 200
    # Empirical-Bayes adaptive residual shrinkage. When True, each cluster's residual
    # ridge strength lambda_v is ESTIMATED from data (Laplace evidence fixed point)
    # instead of fixed at l2_residual -- so a cluster with no real subgroup signal
    # shrinks v_c -> 0 (recovering the single-oracle ranking) while a genuinely
    # divergent cluster keeps a small lambda. Adds NO new exposed hyperparameter.
    adaptive_residual: bool = False


class ReliabilityWeightedResidualBT:
    def __init__(
        self,
        n_items: int,
        n_annotators: int,
        feature_dim: int,
        n_clusters: int,
        config: Optional[RWBTResidualConfig] = None,
    ):
        self.n_items = n_items
        self.n_annotators = n_annotators
        self.dim = feature_dim
        self.n_clusters = max(1, int(n_clusters))
        self.config = config or RWBTResidualConfig()

        self.theta = np.zeros(n_items)
        self.cluster_residual = np.zeros((self.n_clusters, feature_dim))
        self.annotator_cluster = np.zeros(n_annotators, dtype=int)
        self.u = np.zeros((n_annotators, feature_dim))
        self.b = np.zeros(n_annotators)
        self.rho = np.zeros(n_annotators)
        self.log_beta = np.zeros(n_annotators)

    @property
    def beta(self) -> np.ndarray:
        return np.exp(self.log_beta)

    def fit(
        self,
        data: Observations,
        annotator_cluster: np.ndarray,
        residual_mask: Optional[np.ndarray] = None,
    ) -> "ReliabilityWeightedResidualBT":
        if len(data) == 0:
            return self
        self.annotator_cluster = np.asarray(annotator_cluster, dtype=int)
        self.annotator_cluster = np.clip(self.annotator_cluster, 0, self.n_clusters - 1)

        pop_data = PairwiseData(
            idx_i=data.idx_i,
            idx_j=data.idx_j,
            y=data.y,
            weight=data.weight,
            n_items=self.n_items,
        )
        bt = BradleyTerry(
            self.n_items,
            l2=self.config.l2_theta,
            max_iter=self.config.max_iter,
        ).fit(pop_data)
        self.theta = bt.theta.copy()

        if residual_mask is None:
            residual_mask = np.ones(len(data), dtype=bool)
        residual_mask = np.asarray(residual_mask, dtype=bool)

        for c in range(self.n_clusters):
            mask = (self.annotator_cluster[data.ann_idx] == c) & residual_mask
            if mask.sum() < max(5, self.dim // 2):
                continue
            self.cluster_residual[c] = self._fit_cluster_residual(data, mask)

        self.u = self.cluster_residual[self.annotator_cluster]
        # Reliability already appears in the observation weights; keep beta neutral so
        # certificates interpret disagreement as preference residual, not duplicate noise.
        self.log_beta = np.zeros(self.n_annotators)
        self.b = np.zeros(self.n_annotators)
        self.rho = np.zeros(self.n_annotators)
        return self

    def _solve_v(self, zdiff, base, y, w, l2: float) -> np.ndarray:
        """Ridge-penalised logistic residual fit at a given lambda (l2)."""
        def obj_grad(v):
            logit = base + zdiff @ v
            p = sigmoid(logit)
            eps = 1e-12
            ll = w * (y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            loss = -float(np.sum(ll)) + 0.5 * l2 * float(v @ v)
            grad = zdiff.T @ (w * (p - y)) + l2 * v
            return loss, grad

        res = minimize(obj_grad, x0=np.zeros(self.dim), jac=True,
                       method="L-BFGS-B", options={"maxiter": self.config.max_iter})
        return np.asarray(res.x, dtype=float)

    def _fit_cluster_residual(self, data: Observations, mask: np.ndarray) -> np.ndarray:
        idx_i = data.idx_i[mask]
        idx_j = data.idx_j[mask]
        y = data.y[mask]
        w = data.weight[mask]
        zdiff = data.features[idx_i] - data.features[idx_j]
        base = self.theta[idx_i] - self.theta[idx_j]

        if not self.config.adaptive_residual:
            return self._solve_v(zdiff, base, y, w, self.config.l2_residual)

        # Empirical-Bayes (Laplace evidence) fixed point for the ridge strength.
        # Prior v ~ N(0, alpha^{-1} I), lambda = alpha. Iterate:
        #   v* = argmin BCE + lambda/2 ||v||^2
        #   H  = data Hessian at v* = sum_n w_n p_n(1-p_n) zdiff_n zdiff_n^T
        #   gamma = sum_k s_k/(s_k+lambda)   (effective d.o.f., s_k = eig(H))
        #   lambda <- gamma / (||v*||^2)
        # No data signal => ||v*||^2 -> 0 => lambda -> large => v_c shrinks to 0.
        lam = float(self.config.l2_residual)
        v = np.zeros(self.dim)
        for _ in range(8):
            v = self._solve_v(zdiff, base, y, w, lam)
            p = sigmoid(base + zdiff @ v)
            wn = w * p * (1.0 - p)
            H = zdiff.T @ (wn[:, None] * zdiff)
            s = np.clip(np.linalg.eigvalsh(H), 0.0, None)
            gamma = float(np.sum(s / (s + lam)))
            vnorm2 = float(v @ v) + 1e-8
            lam_new = float(np.clip(gamma / vnorm2, 1e-3, 1e4))
            if abs(np.log(lam_new) - np.log(lam)) < 1e-2:
                lam = lam_new
                break
            lam = lam_new
        return self._solve_v(zdiff, base, y, w, lam)

    def cluster_assignment(self) -> ClusterAssignment:
        return ClusterAssignment(
            labels=self.annotator_cluster.copy(),
            centroids=self.cluster_residual.copy(),
            n_clusters=self.n_clusters,
        )

    def population_prob(self, i: int, j: int) -> float:
        return float(sigmoid(self.theta[i] - self.theta[j]))

    def annotator_prob(
        self,
        a: int,
        i: int,
        j: int,
        features: Optional[np.ndarray] = None,
        pos: float = 0.0,
    ) -> float:
        s = self.theta[i] - self.theta[j]
        if features is not None:
            s += self.u[a] @ (features[i] - features[j])
        return float(sigmoid(s))

    def cluster_theta(self, features: np.ndarray, cluster_u: np.ndarray) -> np.ndarray:
        return self.theta + features @ cluster_u

    def ranking(self) -> np.ndarray:
        return np.argsort(-self.theta)


def declared_cluster_indices(cluster_ids: List[Optional[str]], cluster_names: List[str]) -> np.ndarray:
    """Map declared cluster strings to stable integer ids; unknowns go to 0."""
    index = {name: k for k, name in enumerate(cluster_names)}
    return np.asarray([index.get(cid, 0) for cid in cluster_ids], dtype=int)
