"""Representation attacks (NumPy / scikit-learn): speaker re-identification and attribute inference.

Both use the fused representation z (one vector per SEGMENT for re-identification,
one per participant for attributes) exported by the trained model.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def speaker_reid(z_segments: np.ndarray, speaker_ids: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Linear probe: can segments be matched to their speaker? Half of each speaker's
    segments train the probe, the other half test it. Speakers with < 2 segments are dropped."""
    rng = np.random.default_rng(seed)
    z_segments, speaker_ids = np.asarray(z_segments), np.asarray(speaker_ids)
    tr, te = [], []
    for s in np.unique(speaker_ids):
        idx = rng.permutation(np.flatnonzero(speaker_ids == s))
        if len(idx) < 2:
            continue
        h = len(idx) // 2
        tr.extend(idx[:h]); te.extend(idx[h:])
    tr, te = np.array(tr), np.array(te)
    sc = StandardScaler().fit(z_segments[tr])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(z_segments[tr]), speaker_ids[tr])
    acc = float((clf.predict(sc.transform(z_segments[te])) == speaker_ids[te]).mean())
    return {"top1_acc": acc, "chance": 1.0 / len(np.unique(speaker_ids[tr])), "n_speakers": int(len(np.unique(speaker_ids[tr])))}


def attribute_inference(z: np.ndarray, attr: np.ndarray, seed: int = 0, folds: int = 5) -> dict[str, float]:
    """Cross-validated linear probe for a protected attribute; balanced accuracy vs majority rate."""
    z, attr = np.asarray(z), np.asarray(attr)
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    preds = np.empty_like(attr)
    for tr, te in skf.split(z, attr):
        sc = StandardScaler().fit(z[tr])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(z[tr]), attr[tr])
        preds[te] = clf.predict(sc.transform(z[te]))
    _, counts = np.unique(attr, return_counts=True)
    return {"balanced_acc": float(balanced_accuracy_score(attr, preds)),
            "chance_balanced": 1.0 / len(counts),
            "majority_rate": float(counts.max() / counts.sum())}
