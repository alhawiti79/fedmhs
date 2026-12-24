"""Silence audit on a speech corpus: does the non-speech part of a recording predict the label?

For each speaker's full recording, frames (25 ms, hop 10 ms) are split by energy into
"silence" (the quietest frames) and "speech" (the loudest). From each part we take the
mean and standard deviation of 40 log-mel bands plus the frame-energy level, and a
cross-validated logistic regression predicts the diagnosis from (a) silence only and
(b) speech only. Silence carries no depression-related speech, so a silence-only AUC well
above 0.5 points to a recording-condition shortcut (room, microphone, session protocol)
that differs between patients and controls (cf. the site audit, Sec. 5.7, and [60]).

    python scripts/silence_audit.py --root data/androids/Androids-Corpus/Interview-Task/audio \
        --out results/silence_audit_androids.json

Labels come from the HC/PT sub-folders. Repeated stratified 5-fold CV (10 repeats); AUC with
a speaker-level bootstrap 95% CI and a label-permutation p-value (silence only).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def frames_logmel(wav: np.ndarray, sr: int = 16000, n_mels: int = 40):
    import librosa
    S = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=400, hop_length=160, n_mels=n_mels, power=2.0)
    logmel = np.log(S + 1e-10).T                       # (frames, n_mels)
    energy = np.log((S.sum(0) + 1e-10))                # (frames,)
    return logmel, energy


def part_features(logmel, energy, mask):
    x = logmel[mask]
    return np.concatenate([x.mean(0), x.std(0), [energy[mask].mean(), energy[mask].std()]])


def speaker_features(path, sil_q=0.15, sp_q=0.50, min_frames=50):
    import librosa
    wav, sr = librosa.load(path, sr=16000, mono=True)
    logmel, energy = frames_logmel(wav, sr)
    lo, hi = np.quantile(energy, sil_q), np.quantile(energy, sp_q)
    sil, sp = energy <= lo, energy >= hi
    if sil.sum() < min_frames or sp.sum() < min_frames:
        return None
    return part_features(logmel, energy, sil), part_features(logmel, energy, sp), float(len(wav) / sr)


def cv_auc(X, y, repeats=10, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    scores = np.zeros((repeats, len(y)))
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
            clf.fit(X[tr], y[tr])
            scores[r, te] = clf.predict_proba(X[te])[:, 1]
    p = scores.mean(0)
    return float(roc_auc_score(y, p)), p


def boot_ci(y, p, n=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with HC/ and PT/ sub-folders of .wav files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()

    rows = []
    for label, sub in ((0, "HC"), (1, "PT")):
        d = os.path.join(args.root, sub)
        for f in sorted(os.listdir(d)):
            if f.endswith(".wav") and not f.startswith("._"):
                r = speaker_features(os.path.join(d, f))
                if r is not None:
                    rows.append((f, label, *r))
    names = [r[0] for r in rows]
    y = np.array([r[1] for r in rows])
    Xs, Xp = np.stack([r[2] for r in rows]), np.stack([r[3] for r in rows])
    dur = np.array([r[4] for r in rows])
    out = {"n": int(len(y)), "n_pos": int(y.sum())}
    for name, X in (("silence_only", Xs), ("speech_only", Xp), ("duration_only", dur[:, None])):
        a, p = cv_auc(X, y)
        out[name] = {"auc": a, "ci95": boot_ci(y, p)}
    # permutation test for silence only (labels shuffled, same CV)
    rng = np.random.default_rng(1)
    null = [cv_auc(Xs, rng.permutation(y), repeats=2)[0] for _ in range(args.n_perm)]
    out["silence_only"]["perm_p"] = float((1 + np.sum(np.array(null) >= out["silence_only"]["auc"])) / (1 + len(null)))
    out["silence_only"]["perm_null_95"] = float(np.quantile(null, 0.95))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
