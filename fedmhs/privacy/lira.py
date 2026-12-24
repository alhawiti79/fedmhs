"""Likelihood-ratio membership inference (LiRA; Carlini et al., IEEE S&P 2022).

Framework-agnostic: you supply, for every target participant, the model's
confidence on that participant from many shadow models, and whether the
participant was IN each shadow model's training set.

Confidence is the probability the model assigns to the participant's TRUE
label (participant-level, i.e. after averaging segment logits). It is mapped to
phi = log(p / (1 - p)), which is close to Gaussian.

Reported, as in the paper's Section 5.4: AUC and TPR at FPR = 0.1% and 1%.
The "attack success rate" metric of PP-XMDA is deliberately not computed.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

EPS = 1e-6


def logit_conf(p_true: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p_true, float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def lira_scores(
    shadow_conf: np.ndarray,
    shadow_in: np.ndarray,
    target_conf: np.ndarray,
    online: bool = True,
    global_variance: bool = True,
) -> np.ndarray:
    """Membership scores (higher = more likely member).

    shadow_conf: (n_shadow, n_targets) true-label probabilities from shadow models
    shadow_in:   (n_shadow, n_targets) bool, target was in that shadow's training set
    target_conf: (n_targets,) true-label probability under the attacked model
    online: use IN and OUT Gaussians (needs IN shadows); else offline (OUT only, one-sided)
    global_variance: pool variances across targets (recommended with < 64 shadows)
    """
    phi = logit_conf(shadow_conf)
    phi_t = logit_conf(target_conf)
    shadow_in = np.asarray(shadow_in, bool)

    def masked_stats(mask):
        cnt = mask.sum(axis=0)
        mean = np.where(cnt > 0, (phi * mask).sum(0) / np.maximum(cnt, 1), np.nan)
        var = np.where(cnt > 1, ((phi - mean) ** 2 * mask).sum(0) / np.maximum(cnt - 1, 1), np.nan)
        return mean, var

    mu_in, var_in = masked_stats(shadow_in)
    mu_out, var_out = masked_stats(~shadow_in)
    if global_variance:
        var_in = np.full_like(mu_in, np.nanmean(var_in))
        var_out = np.full_like(mu_out, np.nanmean(var_out))
    sd_in, sd_out = np.sqrt(var_in) + EPS, np.sqrt(var_out) + EPS

    if online:
        return stats.norm.logpdf(phi_t, mu_in, sd_in) - stats.norm.logpdf(phi_t, mu_out, sd_out)
    # offline: how far above the OUT distribution the target sits
    return stats.norm.logcdf(phi_t, mu_out, sd_out)


def tpr_at_fpr(is_member: np.ndarray, scores: np.ndarray, fpr_target: float) -> float:
    fpr, tpr, _ = roc_curve(is_member, scores)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def lira_report(is_member: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    is_member = np.asarray(is_member, int)
    return {
        "auc": float(roc_auc_score(is_member, scores)),
        "tpr_at_0.1pct_fpr": tpr_at_fpr(is_member, scores, 1e-3),
        "tpr_at_1pct_fpr": tpr_at_fpr(is_member, scores, 1e-2),
        "n_members": int(is_member.sum()),
        "n_nonmembers": int((1 - is_member).sum()),
    }


def shadow_splits(n_participants: int, n_shadow: int, seed: int = 0) -> np.ndarray:
    """(n_shadow, n_participants) bool: each participant is IN exactly half of the shadows."""
    rng = np.random.default_rng(seed)
    keep = np.zeros((n_shadow, n_participants), bool)
    for j in range(n_participants):
        keep[rng.permutation(n_shadow)[: n_shadow // 2], j] = True
    return keep
