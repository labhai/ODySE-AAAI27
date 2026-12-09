from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Comparisons:
    i: np.ndarray
    j: np.ndarray
    y: np.ndarray
    rater: np.ndarray
    side: np.ndarray
    split: np.ndarray

    def subset(self, mask: np.ndarray) -> "Comparisons":
        return Comparisons(*(np.asarray(x)[mask] for x in (
            self.i, self.j, self.y, self.rater, self.side, self.split)))

    def __len__(self) -> int:
        return len(self.y)


@dataclass(frozen=True)
class SimulationWorld:
    z0: np.ndarray
    rich: np.ndarray
    rich_perp: np.ndarray
    theta0: np.ndarray
    group_theta: np.ndarray
    population_theta: np.ndarray
    rater_group: np.ndarray
    genuine: np.ndarray
    rater_split: np.ndarray
    comparisons: Comparisons
    true_basis: np.ndarray
    metadata: dict
    rater_theta: np.ndarray | None = None
    rater_beta: np.ndarray | None = None
