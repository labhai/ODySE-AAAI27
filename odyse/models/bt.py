"""Bradley-Terry latent-utility ranking model (population-level baseline).

Fits per-item utilities ``theta`` from pairwise comparisons via regularized maximum
likelihood (L-BFGS with analytic gradient). Soft labels in [0, 1] are supported so
ties (0.5) and pseudo-label confidences can be used directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import minimize

from ..util import sigmoid


@dataclass
class PairwiseData:
    """Vectorized pairwise observations over item indices [0, n_items)."""

    idx_i: np.ndarray   # (m,) int
    idx_j: np.ndarray   # (m,) int
    y: np.ndarray       # (m,) float in [0,1]; 1 => i preferred
    weight: np.ndarray  # (m,) float >= 0
    n_items: int

    @classmethod
    def from_lists(cls, idx_i, idx_j, y, n_items, weight=None) -> "PairwiseData":
        idx_i = np.asarray(idx_i, dtype=int)
        idx_j = np.asarray(idx_j, dtype=int)
        y = np.asarray(y, dtype=float)
        if weight is None:
            weight = np.ones_like(y, dtype=float)
        weight = np.asarray(weight, dtype=float)
        return cls(idx_i=idx_i, idx_j=idx_j, y=y, weight=weight, n_items=int(n_items))

    def __len__(self) -> int:
        return int(self.idx_i.shape[0])


class BradleyTerry:
    def __init__(self, n_items: int, l2: float = 1.0, max_iter: int = 200):
        self.n_items = n_items
        self.l2 = l2
        self.max_iter = max_iter
        self.theta = np.zeros(n_items)

    # ----- objective -----
    def _nll(self, theta: np.ndarray, data: PairwiseData) -> float:
        d = theta[data.idx_i] - theta[data.idx_j]
        p = sigmoid(d)
        eps = 1e-12
        ll = data.weight * (data.y * np.log(p + eps) + (1 - data.y) * np.log(1 - p + eps))
        reg = 0.5 * self.l2 * np.sum(theta**2)
        return float(-np.sum(ll) + reg)

    def _grad(self, theta: np.ndarray, data: PairwiseData) -> np.ndarray:
        d = theta[data.idx_i] - theta[data.idx_j]
        p = sigmoid(d)
        # d(-ll)/d(d) = weight * (p - y)
        g_d = data.weight * (p - data.y)
        grad = np.zeros_like(theta)
        np.add.at(grad, data.idx_i, g_d)
        np.add.at(grad, data.idx_j, -g_d)
        grad += self.l2 * theta
        return grad

    def nll(self, data: PairwiseData, theta: Optional[np.ndarray] = None) -> float:
        return self._nll(self.theta if theta is None else theta, data)

    # ----- fitting -----
    def fit(self, data: PairwiseData, theta0: Optional[np.ndarray] = None) -> "BradleyTerry":
        if len(data) == 0:
            self.theta = np.zeros(self.n_items)
            return self
        x0 = self.theta.copy() if theta0 is None else theta0.copy()
        res = minimize(
            fun=lambda t: self._nll(t, data),
            x0=x0,
            jac=lambda t: self._grad(t, data),
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        theta = res.x
        # fix gauge: center utilities
        self.theta = theta - theta.mean()
        return self

    # ----- inference -----
    def prob_i_over_j(self, i: int, j: int) -> float:
        return float(sigmoid(self.theta[i] - self.theta[j]))

    def prob_matrix_pairs(self, idx_i: np.ndarray, idx_j: np.ndarray) -> np.ndarray:
        return sigmoid(self.theta[idx_i] - self.theta[idx_j])

    def ranking(self) -> np.ndarray:
        """Item indices sorted by descending utility."""
        return np.argsort(-self.theta)
