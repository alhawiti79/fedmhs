"""Class-conditional (Mondrian) split conformal prediction for binary screening.

Fitted locally at each site on a held-out calibration split; thresholds and
calibration scores never leave the site.

Guarantee (exchangeability within a site): for each class y,
    P( y in C(x) | Y = y ) >= 1 - alpha.
For y = 1 this bounds the share of true positives that receive the set {0}
alone (a "missed case") at alpha.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class MondrianConformal:
    alpha: float = 0.10
    qhat: np.ndarray | None = None  # shape (2,)

    def fit(self, p1_cal: np.ndarray, y_cal: np.ndarray) -> "MondrianConformal":
        p1_cal = np.asarray(p1_cal, dtype=float)
        y_cal = np.asarray(y_cal, dtype=int)
        probs = np.stack([1.0 - p1_cal, p1_cal], axis=1)
        qhat = np.empty(2)
        for y in (0, 1):
            scores = np.sort(1.0 - probs[y_cal == y, y])
            n = len(scores)
            if n == 0:
                raise ValueError(f"no calibration samples of class {y}")
            k = math.ceil((n + 1) * (1 - self.alpha))
            # k > n means the quantile is +inf: the class is always included.
            qhat[y] = np.inf if k > n else scores[k - 1]
        self.qhat = qhat
        return self

    def predict_sets(self, p1: np.ndarray) -> np.ndarray:
        """Boolean array (n, 2): column y is True if y is in the prediction set."""
        if self.qhat is None:
            raise RuntimeError("call fit first")
        p1 = np.asarray(p1, dtype=float)
        probs = np.stack([1.0 - p1, p1], axis=1)
        return (1.0 - probs) <= self.qhat[None, :]

    @staticmethod
    def route(sets: np.ndarray) -> np.ndarray:
        """0 = low risk ({0}), 1 = flagged ({1}), 2 = qualified review ({0,1} or empty)."""
        has0, has1 = sets[:, 0], sets[:, 1]
        out = np.full(len(sets), 2, dtype=int)
        out[has0 & ~has1] = 0
        out[has1 & ~has0] = 1
        return out


def conformal_report(sets: np.ndarray, y: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    routes = MondrianConformal.route(sets)
    pos, neg = y == 1, y == 0
    return {
        "coverage_pos": float(sets[pos, 1].mean()) if pos.any() else float("nan"),
        "coverage_neg": float(sets[neg, 0].mean()) if neg.any() else float("nan"),
        # missed case = true positive routed as low risk
        "missed_case_rate": float((routes[pos] == 0).mean()) if pos.any() else float("nan"),
        "review_rate": float((routes == 2).mean()),
        "flag_rate": float((routes == 1).mean()),
    }


def alpha_min(n_class: int) -> float:
    """Smallest alpha for which a class with n_class calibration points gets a finite threshold."""
    return 1.0 / (n_class + 1)


@dataclass
class FederatedMondrianConformal:
    """Class-conditional conformal thresholds calibrated on the POOLED calibration splits of all
    sites, released through a differentially private score histogram.

    Protocol (per class y):
      1. Each site bins its calibration scores s_y = 1 - p_y on [0, 1] into n_bins bins and adds
         Gaussian noise N(0, tau^2 / S) to every bin count (distributed noise; after secure
         aggregation the pooled histogram carries N(0, tau^2) per bin).
      2. The server takes the cumulative noisy counts C_k and picks the smallest bin k with
             C_k - z * tau * sqrt(k)  >=  ceil((n_cal + 1)(1 - alpha)),
         where n_cal is the pooled class count. With public_counts=True (default) n_cal is the true
         count: per-class calibration sizes are treated as public metadata, like the label
         distributions that corpora publish. With public_counts=False, n_cal = n_hat + z*tau*sqrt(M)
         from the noisy total, which needs far more calibration data (see min_pooled_n).
         z = Phi^{-1}(1 - beta / E), E = number of one-sided noise events (M, or M + 1).
      3. qhat_y = upper edge of bin k (inf if no bin qualifies).
    Guarantee: with probability >= 1 - beta over the DP noise, qhat_y is at least the exact
    pooled conformal quantile, so P(y in C(x) | Y = y) >= 1 - alpha for a test point exchangeable
    with the POOLED calibration population. NOT a per-site guarantee.

    Privacy: one participant changes one bin count by 1 (L2 sensitivity 1): Gaussian mechanism
    with noise multiplier tau. Calibration participants never enter training, so this composes in
    PARALLEL with the training budget. tau = 0 disables noise (exact pooled conformal, no DP).
    """

    alpha: float = 0.10
    n_bins: int = 20
    tau: float = 1.0
    beta: float = 0.05
    seed: int = 0
    public_counts: bool = True
    qhat: np.ndarray | None = None

    def _z(self) -> float:
        from scipy.stats import norm
        events = self.n_bins + (0 if self.public_counts else 1)
        return float(norm.ppf(1 - self.beta / events)) if self.tau > 0 else 0.0

    def fit(self, site_data: dict[str, tuple[np.ndarray, np.ndarray]]) -> "FederatedMondrianConformal":
        """site_data[site] = (p1_cal, y_cal)."""
        rng = np.random.default_rng(self.seed)
        S, M = len(site_data), self.n_bins
        edges = np.linspace(0.0, 1.0, M + 1)
        z = self._z()
        k_idx = np.arange(1, M + 1)
        qhat = np.empty(2)
        self.n_pooled = {}
        for y in (0, 1):
            pooled, n_true = np.zeros(M), 0
            for p1, yy in site_data.values():
                p1, yy = np.asarray(p1, float), np.asarray(yy, int)
                py = p1 if y == 1 else 1.0 - p1
                scores = 1.0 - py[yy == y]
                n_true += len(scores)
                h, _ = np.histogram(np.clip(scores, 0, 1), bins=edges)
                if self.tau > 0:
                    h = h + rng.normal(0.0, self.tau / np.sqrt(S), M)
                pooled += h  # in deployment this sum comes from secure aggregation
            C = np.cumsum(pooled)
            n_cal = n_true if self.public_counts else C[-1] + z * self.tau * np.sqrt(M)
            need = np.ceil((n_cal + 1) * (1 - self.alpha))
            ok = C - z * self.tau * np.sqrt(k_idx) >= need
            qhat[y] = edges[int(np.argmax(ok)) + 1] if ok.any() else np.inf
            self.n_pooled[y] = n_true
        self.qhat = qhat
        return self

    def predict_sets(self, p1: np.ndarray) -> np.ndarray:
        if self.qhat is None:
            raise RuntimeError("call fit first")
        p1 = np.asarray(p1, dtype=float)
        probs = np.stack([1.0 - p1, p1], axis=1)
        return (1.0 - probs) <= self.qhat[None, :]

    def epsilon(self, delta: float) -> float:
        """(eps, delta) of releasing the class histograms (parallel across classes)."""
        from .privacy.accountant import epsilon as _eps

        return float("inf") if self.tau <= 0 else _eps(1.0, self.tau, 1, delta)

    def min_pooled_n(self) -> float:
        """Necessary pooled class size for a finite threshold (evaluated at the last bin, k = M):
        n * alpha - (1 - alpha) >= z * tau * sqrt(M)                      (public counts)
        n * alpha >= (1 - alpha)(z * tau * sqrt(M) + 1) + z * tau * sqrt(M)  (private counts)."""
        m = self._z() * self.tau * np.sqrt(self.n_bins)
        if self.public_counts:
            return (m + 1 - self.alpha) / self.alpha
        return ((1 - self.alpha) * (m + 1) + m) / self.alpha


def hybrid_mode(n_pos_cal: int, alpha: float) -> str:
    """'local' when the site's own calibration positives support alpha, else 'federated'."""
    return "local" if alpha >= alpha_min(n_pos_cal) else "federated"


def threshold_routing_baseline(mu: np.ndarray, sigma: np.ndarray, risk_thr: float = 0.7, unc_thr: float = 0.2) -> np.ndarray:
    """Routing rule of PP-XMDA (Sec. 3.10): review if sigma > unc_thr, flag if mu > risk_thr.

    Note PP-XMDA is ambiguous between sigma and sigma^2; pass whichever you test.
    Returns routes in the same coding as MondrianConformal.route.
    """
    routes = np.where(mu > risk_thr, 1, 0)
    routes = np.where(sigma > unc_thr, 2, routes)
    return routes
