"""Multi-annotator Bradley-Terry model + annotator reliability audit.

Model (per observation of pair (i, j) labelled by annotator a, shown in order ``pos``):

    P(y = "i preferred") = sigmoid(
        beta_a * [ (theta_i - theta_j) + u_a . (z_i - z_j) + b_a ] + rho_a * pos
    )

where
    theta_i  population-level latent utility,
    z_i      item feature/rubric vector,
    u_a      annotator preference direction (captures legitimate subgroup taste),
    beta_a   annotator consistency / inverse noise (>0),
    b_a      annotator severity/leniency,
    rho_a    annotator position bias,
    pos      +1 if i shown left ("ij"), -1 if i shown right ("ji").

Fitted by regularized MLE (L-BFGS, analytic gradient). Subgroup structure is then
recovered by clustering the learned ``u_a`` (see models/clustering.py).

The reliability audit deliberately does NOT use "disagreement with the
majority" as an error signal: it estimates noise from self-consistency, anchor-pair
accuracy, transitivity, position bias, tie calibration and fatigue.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import minimize

from .schemas import LabelEvent, ReliabilityVector
from ..util import sigmoid


@dataclass
class Observations:
    idx_i: np.ndarray      # (m,) canonical item-i index of the pair
    idx_j: np.ndarray      # (m,)
    ann_idx: np.ndarray    # (m,)
    y: np.ndarray          # (m,) float in [0,1]; 1 => i preferred (order-independent)
    pos: np.ndarray        # (m,) +1 if shown "ij" else -1
    weight: np.ndarray     # (m,)
    features: np.ndarray   # (n_items, dim)
    n_items: int
    n_annotators: int

    @property
    def dim(self) -> int:
        return self.features.shape[1]

    def __len__(self) -> int:
        return int(self.idx_i.shape[0])

    @classmethod
    def from_events(
        cls,
        events: List[LabelEvent],
        item_index: Dict[str, int],
        annotator_index: Dict[str, int],
        features: np.ndarray,
        weights: Optional[Dict[str, float]] = None,
        include_ties: bool = True,
    ) -> "Observations":
        ii, jj, aa, yy, pp, ww = [], [], [], [], [], []
        for ev in events:
            if ev.item_i not in item_index or ev.item_j not in item_index:
                continue
            if ev.annotator_id not in annotator_index:
                continue
            if not include_ties and ev.label in ("tie", "unsure"):
                continue
            ii.append(item_index[ev.item_i])
            jj.append(item_index[ev.item_j])
            aa.append(annotator_index[ev.annotator_id])
            yy.append(ev.label_numeric)
            pp.append(1.0 if ev.order_shown == "ij" else -1.0)
            w = 1.0
            if weights is not None:
                w = float(weights.get(ev.annotator_id, 1.0))
            ww.append(w)
        return cls(
            idx_i=np.asarray(ii, int),
            idx_j=np.asarray(jj, int),
            ann_idx=np.asarray(aa, int),
            y=np.asarray(yy, float),
            pos=np.asarray(pp, float),
            weight=np.asarray(ww, float),
            features=features,
            n_items=len(item_index),
            n_annotators=len(annotator_index),
        )


class MultiAnnotatorBT:
    def __init__(
        self,
        n_items: int,
        n_annotators: int,
        feature_dim: int,
        l2_theta: float = 1.0,
        l2_annotator: float = 1.0,
        max_iter: int = 200,
        tie_mode: str = "soft",
        nu_init: float = 0.3,
        l2_nu: float = 0.1,
    ):
        self.n_items = n_items
        self.n_annotators = n_annotators
        self.dim = feature_dim
        self.l2_theta = l2_theta
        self.l2_annotator = l2_annotator
        self.max_iter = max_iter
        # tie handling: "soft" = current y=0.5 BCE label (drops no info but ad-hoc);
        # "davidson" = principled Davidson tie model with a learned global tie
        # propensity nu (ties get explicit probability mass near indifference).
        self.tie_mode = tie_mode
        self.l2_nu = float(l2_nu)
        self.log_nu = float(np.log(max(nu_init, 1e-6)))

        self.theta = np.zeros(n_items)
        self.u = np.zeros((n_annotators, feature_dim))
        self.log_beta = np.zeros(n_annotators)   # beta = exp(log_beta), prior at 1
        self.b = np.zeros(n_annotators)
        self.rho = np.zeros(n_annotators)

    # ----- (un)packing -----
    def _pack(self) -> np.ndarray:
        parts = [self.theta, self.u.ravel(), self.log_beta, self.b, self.rho]
        if self.tie_mode == "davidson":
            parts.append(np.array([self.log_nu]))
        return np.concatenate(parts)

    def _unpack(self, x: np.ndarray):
        n, A, D = self.n_items, self.n_annotators, self.dim
        o = 0
        theta = x[o:o + n]; o += n
        u = x[o:o + A * D].reshape(A, D); o += A * D
        log_beta = x[o:o + A]; o += A
        b = x[o:o + A]; o += A
        rho = x[o:o + A]; o += A
        log_nu = float(x[o]) if self.tie_mode == "davidson" else self.log_nu
        return theta, u, log_beta, b, rho, log_nu

    @property
    def beta(self) -> np.ndarray:
        return np.exp(self.log_beta)

    # ----- objective + gradient -----
    def _logit_terms(self, theta, u, log_beta, b, rho, data: Observations):
        beta = np.exp(np.clip(log_beta, -10, 10))
        zdiff = data.features[data.idx_i] - data.features[data.idx_j]   # (m, D)
        u_a = u[data.ann_idx]                                            # (m, D)
        s = (theta[data.idx_i] - theta[data.idx_j]
             + np.einsum("md,md->m", u_a, zdiff)
             + b[data.ann_idx])
        beta_a = beta[data.ann_idx]
        logit = beta_a * s + rho[data.ann_idx] * data.pos
        return logit, s, beta_a, zdiff

    def _nll_grad(self, x: np.ndarray, data: Observations):
        theta, u, log_beta, b, rho, log_nu = self._unpack(x)
        logit, s, beta_a, zdiff = self._logit_terms(theta, u, log_beta, b, rho, data)
        eps = 1e-12
        w = data.weight
        reg = (0.5 * self.l2_theta * np.sum(theta**2)
               + 0.5 * self.l2_annotator * (np.sum(u**2) + np.sum(log_beta**2)
                                            + np.sum(b**2) + np.sum(rho**2)))
        g_nu = None
        if self.tie_mode == "davidson":
            # Davidson tie model on the annotator-frame score difference d = logit:
            #   P(i>j)=e^{d/2}/Z, P(j>i)=e^{-d/2}/Z, P(tie)=nu/Z, Z=e^{d/2}+e^{-d/2}+nu.
            d = np.clip(logit, -60.0, 60.0)
            a = np.exp(d / 2.0); bb = np.exp(-d / 2.0)
            nu = np.exp(np.clip(log_nu, -20.0, 20.0))
            Z = a + bb + nu
            Pt = nu / Z
            iwin = (data.y > 0.75).astype(float)
            jwin = (data.y < 0.25).astype(float)
            tie = 1.0 - iwin - jwin
            chosen = iwin * (a / Z) + jwin * (bb / Z) + tie * Pt
            ll = w * np.log(chosen + eps)
            reg += 0.5 * self.l2_nu * log_nu ** 2
            nll = -np.sum(ll) + reg
            g = w * ((a - bb) / (2.0 * Z) - 0.5 * iwin + 0.5 * jwin)   # dNLL/dlogit
            g_nu = float(np.sum(w * (Pt - tie)) + self.l2_nu * log_nu)
        else:
            p = sigmoid(logit)
            ll = w * (data.y * np.log(p + eps) + (1 - data.y) * np.log(1 - p + eps))
            nll = -np.sum(ll) + reg
            g = w * (p - data.y)                   # dNLL/dlogit  (m,)

        # gradients (shared: g is dNLL/dlogit in both tie modes)
        g_theta = np.zeros_like(theta)
        np.add.at(g_theta, data.idx_i, g * beta_a)
        np.add.at(g_theta, data.idx_j, -g * beta_a)
        g_theta += self.l2_theta * theta

        g_u = np.zeros_like(u)
        contrib = (g * beta_a)[:, None] * zdiff    # (m, D)
        np.add.at(g_u, data.ann_idx, contrib)
        g_u += self.l2_annotator * u

        g_logbeta = np.zeros_like(log_beta)
        np.add.at(g_logbeta, data.ann_idx, g * s * beta_a)  # d logit/d log_beta = s*beta
        g_logbeta += self.l2_annotator * log_beta

        g_b = np.zeros_like(b)
        np.add.at(g_b, data.ann_idx, g * beta_a)
        g_b += self.l2_annotator * b

        g_rho = np.zeros_like(rho)
        np.add.at(g_rho, data.ann_idx, g * data.pos)
        g_rho += self.l2_annotator * rho

        parts = [g_theta, g_u.ravel(), g_logbeta, g_b, g_rho]
        if self.tie_mode == "davidson":
            parts.append(np.array([g_nu]))
        return float(nll), np.concatenate(parts)

    def fit(self, data: Observations) -> "MultiAnnotatorBT":
        if len(data) == 0:
            return self
        x0 = self._pack()
        res = minimize(
            fun=lambda x: self._nll_grad(x, data),
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        theta, u, log_beta, b, rho, log_nu = self._unpack(res.x)
        self.theta = theta - theta.mean()
        self.u = u
        self.log_beta = log_beta
        self.b = b
        self.rho = rho
        self.log_nu = log_nu
        return self

    @property
    def nu(self) -> float:
        """Learned global tie propensity (davidson mode); 0 => pure Bradley-Terry."""
        return float(np.exp(self.log_nu)) if self.tie_mode == "davidson" else 0.0

    # ----- inference -----
    def population_prob(self, i: int, j: int) -> float:
        return float(sigmoid(self.theta[i] - self.theta[j]))

    def annotator_prob(
        self, a: int, i: int, j: int, features: Optional[np.ndarray] = None, pos: float = 0.0
    ) -> float:
        s = self.theta[i] - self.theta[j]
        if features is not None:
            s += self.u[a] @ (features[i] - features[j])
        return float(sigmoid(self.beta[a] * (s + self.b[a]) + self.rho[a] * pos))

    def cluster_theta(self, features: np.ndarray, cluster_u: np.ndarray) -> np.ndarray:
        """Per-cluster utility theta_i + u_c . z_i for a cluster preference vector."""
        return self.theta + features @ cluster_u

    def ranking(self) -> np.ndarray:
        return np.argsort(-self.theta)


# ----------------------------------------------------------------------------
# Annotator reliability audit
# ----------------------------------------------------------------------------

def _slope(t: np.ndarray, y: np.ndarray) -> float:
    if len(t) < 2 or np.std(t) < 1e-9:
        return 0.0
    t = (t - t.mean())
    denom = np.sum(t * t)
    if denom < 1e-12:
        return 0.0
    return float(np.sum(t * (y - y.mean())) / denom)


def compute_reliability(
    annotator_id: str,
    events: List[LabelEvent],
    anchor_truth: Optional[Dict[str, str]] = None,
    tie_epsilon_frac: float = 0.1,
    lambda_rt: float = 0.001,
) -> ReliabilityVector:
    """Compute a ReliabilityVector for one annotator from their label events.

    anchor_truth maps pair_id -> correct choice ("i"/"j") for near-unanimous anchors.
    """
    ev = [e for e in events if e.annotator_id == annotator_id]
    rv = ReliabilityVector()
    if not ev:
        return rv

    # order events chronologically (timestamp string sorts lexically if ISO)
    ev = sorted(ev, key=lambda e: e.timestamp or "")

    # --- repeat inconsistency: same (annotator,pair) labelled differently ---
    by_pair: Dict[str, List[LabelEvent]] = {}
    for e in ev:
        by_pair.setdefault(e.pair_id, []).append(e)
    repeats, inconsistent = 0, 0
    for plist in by_pair.values():
        if len(plist) < 2:
            continue
        # normalize choice to canonical i/j (account for display order? label already canonical)
        choices = [e.label for e in plist]
        for k in range(1, len(choices)):
            repeats += 1
            if choices[k] != choices[0]:
                inconsistent += 1
    rv.repeat_inconsistency = inconsistent / repeats if repeats else 0.0

    # --- anchor error: accuracy on near-unanimous easy pairs ---
    if anchor_truth:
        n_anchor, wrong = 0, 0
        for e in ev:
            if e.pair_id in anchor_truth and e.label in ("i", "j"):
                n_anchor += 1
                if e.label != anchor_truth[e.pair_id]:
                    wrong += 1
        rv.anchor_error = wrong / n_anchor if n_anchor else 0.0

    # --- position bias: P(left chosen) - 0.5 ---
    left_choices = []
    for e in ev:
        if e.label in ("i", "j"):
            # left item is i when order "ij", else j
            left_is_i = e.order_shown == "ij"
            chose_left = (e.label == "i") == left_is_i
            left_choices.append(1.0 if chose_left else 0.0)
    rv.position_bias = float(np.mean(left_choices) - 0.5) if left_choices else 0.0

    # --- cycle violation: fraction of sampled triples forming preference cycles ---
    rv.cycle_violation = _cycle_violation_rate(ev)

    # --- tie miscalibration: deviation of tie rate from a calibrated expectation ---
    n_tie = sum(1 for e in ev if e.label in ("tie", "unsure"))
    p_tie = n_tie / len(ev)
    # expected tie rate proxy: fraction of pairs that are genuinely close is unknown
    # offline; use overall tie rate vs a small baseline -> miscalibration magnitude.
    rv.tie_miscalibration = abs(p_tie - tie_epsilon_frac)

    # --- fatigue: trend of inconsistency / response time over the session ---
    times = np.arange(len(ev), dtype=float)
    rts = np.array([e.response_time_ms or 0 for e in ev], dtype=float)
    # rolling "agreement-with-own-mode" as a stability signal
    inconsistency_series = _running_self_inconsistency(ev)
    rv.fatigue_score = _slope(times, inconsistency_series) + lambda_rt * _slope(times, rts)

    # --- effective weight: clipped composite of the diagnostics ---
    penalty = (
        2.0 * rv.repeat_inconsistency
        + 2.0 * rv.anchor_error
        + 1.5 * rv.cycle_violation
        + 1.0 * abs(rv.position_bias)
        + 0.5 * rv.tie_miscalibration
        + 1.0 * max(0.0, rv.fatigue_score)
    )
    rv.effective_weight = float(np.clip(1.0 - 0.5 * penalty, 0.05, 1.0))
    return rv


def _cycle_violation_rate(ev: List[LabelEvent], max_triples: int = 200) -> float:
    """Fraction of sampled item triples (a,b,c) that form a preference cycle."""
    pref: Dict[tuple, str] = {}
    for e in ev:
        if e.label == "i":
            pref[(e.item_i, e.item_j)] = "win"
            pref[(e.item_j, e.item_i)] = "lose"
        elif e.label == "j":
            pref[(e.item_j, e.item_i)] = "win"
            pref[(e.item_i, e.item_j)] = "lose"
    items = sorted({i for pair in pref for i in pair})
    if len(items) < 3:
        return 0.0
    rng = np.random.default_rng(12345)
    n_check, n_cycle = 0, 0
    for _ in range(min(max_triples, len(items) ** 3)):
        a, b, c = rng.choice(len(items), size=3, replace=False)
        a, b, c = items[a], items[b], items[c]
        ab, bc, ca = pref.get((a, b)), pref.get((b, c)), pref.get((c, a))
        if ab and bc and ca:
            n_check += 1
            if ab == bc == ca == "win":  # a>b>c>a
                n_cycle += 1
    return n_cycle / n_check if n_check else 0.0


def _running_self_inconsistency(ev: List[LabelEvent]) -> np.ndarray:
    """A per-event instability proxy: 1 if this label flips a prior label of same pair."""
    seen: Dict[str, str] = {}
    series = []
    for e in ev:
        prev = seen.get(e.pair_id)
        series.append(1.0 if (prev is not None and prev != e.label) else 0.0)
        seen[e.pair_id] = e.label
    return np.asarray(series, dtype=float)
