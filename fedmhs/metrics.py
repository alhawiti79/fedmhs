"""Metrics and statistics for FedMHS (NumPy only).

- screening: macro-F1, AUC-ROC, sensitivity at fixed specificity, ECE
- severity: MAE, RMSE, concordance correlation coefficient (CCC)
- participant-level bootstrap confidence intervals
- DeLong test for two correlated AUCs (fast algorithm of Sun & Xu, 2014)
- Holm correction
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def macro_f1(y: np.ndarray, p1: np.ndarray, thr: float = 0.5) -> float:
    return float(f1_score(y, (p1 >= thr).astype(int), average="macro"))


def auc(y: np.ndarray, p1: np.ndarray) -> float:
    return float(roc_auc_score(y, p1))


def sensitivity_at_specificity(y: np.ndarray, p1: np.ndarray, spec: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y, p1)
    ok = fpr <= 1.0 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(y: np.ndarray, p1: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error of the positive-class probability (equal-width bins)."""
    y = np.asarray(y, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p1, bins[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p1[m].mean())
    return float(total)


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def ccc(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    my, mh = y.mean(), yhat.mean()
    vy, vh = y.var(), yhat.var()
    cov = np.mean((y - my) * (yhat - mh))
    return float(2 * cov / (vy + vh + (my - mh) ** 2))


def tune_threshold(y_cal: np.ndarray, p1_cal: np.ndarray) -> float:
    """Decision threshold maximising macro-F1 on the site's calibration split (site-local).

    Needed because DP clipping caps each participant's gradient, which cancels the effect of
    class weighting and shifts predicted probabilities; ranking (AUC) is unaffected.
    Falls back to 0.5 if the calibration split has one class.
    """
    y_cal, p1_cal = np.asarray(y_cal), np.asarray(p1_cal)
    if len(np.unique(y_cal)) < 2:
        return 0.5
    cands = np.unique(np.concatenate([p1_cal, [0.5]]))
    scores = [macro_f1(y_cal, p1_cal, t) for t in cands]
    return float(cands[int(np.argmax(scores))])


def screening_metrics(y: np.ndarray, p1: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    return {
        "macro_f1": macro_f1(y, p1, thr),
        "macro_f1_at_0.5": macro_f1(y, p1, 0.5),
        "auc": auc(y, p1),
        "sens_at_90spec": sensitivity_at_specificity(y, p1, 0.90),
        "ece": ece(y, p1),
    }


def bootstrap_ci(
    metric: Callable[..., float],
    *arrays: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    stratify: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Participant-level percentile bootstrap. Each row of `arrays` is one participant.

    Returns (point estimate, lower, upper). Resamples that fail (e.g. one class only
    for AUC) are skipped; pass `stratify=y` to resample within classes.
    """
    rng = np.random.default_rng(seed)
    arrays = tuple(np.asarray(a) for a in arrays)
    n = len(arrays[0])
    point = metric(*arrays)
    vals = []
    if stratify is not None:
        groups = [np.flatnonzero(stratify == g) for g in np.unique(stratify)]
    for _ in range(n_boot):
        if stratify is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        try:
            vals.append(metric(*(a[idx] for a in arrays)))
        except ValueError:
            continue
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


# ---------- DeLong ----------

def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def _fast_delong(preds_sorted: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """preds_sorted: (k, n) with the m positives first."""
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(preds_sorted[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, float]:
    """Two-sided DeLong test for AUC(a) vs AUC(b) on the same participants."""
    y = np.asarray(y, dtype=int)
    order = np.argsort(-y, kind="stable")  # positives first
    m = int(y.sum())
    preds = np.vstack([np.asarray(p_a)[order], np.asarray(p_b)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z), "p": float(p)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj
