"""Annotator clustering into preference subgroups.

Clusters are recovered from the learned annotator preference directions ``u_a``
(plus optionally severity/position params). Cold-start annotators with too few
labels keep their declared/demographic cluster if available, else fall back to the
nearest learned centroid. This is what makes "subgroup ranking" possible without
hard-coding demographics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sklearn.cluster import KMeans


@dataclass
class ClusterAssignment:
    labels: np.ndarray         # (n_annotators,) int cluster index
    centroids: np.ndarray      # (n_clusters, dim) mean u per cluster
    n_clusters: int

    def cluster_u(self, c: int) -> np.ndarray:
        return self.centroids[c]


def cluster_annotators(
    u: np.ndarray,
    n_clusters: int = 4,
    seed: int = 0,
    min_clusters: int = 1,
) -> ClusterAssignment:
    """KMeans over annotator preference vectors. Robust to tiny populations."""
    n = u.shape[0]
    k = int(max(min_clusters, min(n_clusters, n)))
    if n == 0:
        return ClusterAssignment(np.zeros(0, int), np.zeros((0, u.shape[1])), 0)
    if k == 1:
        return ClusterAssignment(np.zeros(n, int), u.mean(axis=0, keepdims=True), 1)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(u)
    return ClusterAssignment(labels=labels, centroids=km.cluster_centers_, n_clusters=k)


def assign_known_clusters(cluster_ids: List[Optional[str]]) -> ClusterAssignment:
    """Build an assignment from pre-declared cluster ids (e.g. DICES rater groups)."""
    uniq = sorted({c for c in cluster_ids if c is not None})
    index = {c: k for k, c in enumerate(uniq)}
    labels = np.array([index.get(c, 0) for c in cluster_ids], dtype=int)
    return ClusterAssignment(labels=labels, centroids=np.zeros((len(uniq), 1)), n_clusters=max(1, len(uniq)))
