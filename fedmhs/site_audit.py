"""Site-fingerprint audit (Sec. 5.7): does the federated model learn *which site* a participant
came from instead of depression-related signal?

Sites differ in prevalence (the synthetic and real consortia alike), so a model that encodes
site identity can score well on pooled data without screening anyone. Two questions:

1. Decodability - can a linear probe recover the site from the shared representation z, once the
   trivial cue (which modalities a site collects) is removed by restricting every site to the
   modalities they all share?
2. Shortcut - how much of the pooled AUC survives when site is controlled for? We report
   pooled AUC, the site-prior AUC (score = the site's training prevalence; pure shortcut),
   the stratified AUC (n-weighted mean of within-site AUCs) and a within-site label-permutation
   test: permuting labels inside each site keeps every site's prevalence, so the permuted AUCs
   are what site information alone can buy.
"""
from __future__ import annotations

import numpy as np

from fedmhs.metrics import auc
from fedmhs.privacy.probes import attribute_inference


def site_decodability(z_by_site: dict[str, np.ndarray], seed: int = 0) -> dict:
    """Cross-validated linear probe for site identity on representations z."""
    names = sorted(z_by_site)
    z = np.concatenate([z_by_site[s] for s in names])
    lab = np.concatenate([np.full(len(z_by_site[s]), i) for i, s in enumerate(names)])
    folds = int(min(5, np.bincount(lab).min()))
    if len(names) < 2 or folds < 2:
        return {"error": "need >= 2 sites with >= 2 participants each"}
    rep = attribute_inference(z, lab, seed=seed, folds=folds)
    rep["sites"] = names
    return rep


def shortcut_test(scores: dict[str, tuple[np.ndarray, np.ndarray]], train_prev: dict[str, float],
                  n_perm: int = 1000, seed: int = 0) -> dict:
    """scores: site -> (y, p1) on its test split. train_prev: site -> training prevalence."""
    names = [s for s in sorted(scores) if len(np.unique(scores[s][0])) == 2]
    if len(names) < 2:
        return {"error": "need >= 2 sites with both classes in the test split"}
    y = np.concatenate([scores[s][0] for s in names]).astype(int)
    p = np.concatenate([scores[s][1] for s in names]).astype(float)
    site = np.concatenate([np.full(len(scores[s][0]), i) for i, s in enumerate(names)])
    prior = np.array([train_prev[names[i]] for i in site], dtype=float)

    within = {s: auc(scores[s][0], scores[s][1]) for s in names}
    n = np.array([len(scores[s][0]) for s in names], dtype=float)
    stratified = float(np.dot(n, [within[s] for s in names]) / n.sum())
    pooled = auc(y, p)

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    idx = [np.flatnonzero(site == i) for i in range(len(names))]
    for b in range(n_perm):
        yp = y.copy()
        for ix in idx:
            yp[ix] = rng.permutation(y[ix])
        null[b] = auc(yp, p)
    return {
        "sites": names,
        "pooled_auc": float(pooled),
        "site_prior_auc": float(auc(y, prior)),
        "stratified_auc": stratified,
        "within_site_auc": {s: float(v) for s, v in within.items()},
        "shortcut_gap": float(pooled - stratified),
        "perm_null_mean": float(null.mean()),
        "perm_null_95": float(np.quantile(null, 0.95)),
        "perm_p": float((1 + np.sum(null >= pooled)) / (1 + n_perm)),
    }
