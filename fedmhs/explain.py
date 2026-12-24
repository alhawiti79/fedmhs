"""Symptom-level explanation and faithfulness (PyTorch; features mode).

- segment_ig: Integrated Gradients of a participant-level target (binary logit or one
  item score) w.r.t. each segment's input features; one score per segment, per modality.
- leave_one_modality_out: change in p(y=1) when a modality is removed at inference.
- roar_mask: remove the top-k% attributed segments (ROAR, Hooker et al. 2019); retrain on
  the masked data with the same training script and compare with random removal.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from .models import to_device


def _target(out, target):
    if target == "bin":
        return out["logit"].mean()
    if target == "sev":
        return out["sev"].mean()
    return out["items"].mean(0)[int(target)]  # target = item index


def segment_ig(model, participant, device, target="bin", steps: int = 32, modalities=None) -> dict[str, np.ndarray]:
    """Returns {modality: (n_segments,) attribution} with a zero baseline.

    Attribution of a segment = sum over its features of IG (signed); completeness means
    the sum over all segments and modalities approximates f(x) - f(0).
    """
    model.eval()
    segs = [to_device(s, device) for s in participant.segments]
    mods = modalities or sorted({m for s in segs for m in s})
    out = {}
    for m in mods:
        idx = [i for i, s in enumerate(segs) if m in s and torch.is_tensor(s[m])]
        if not idx:
            continue
        xs = [segs[i][m] for i in idx]
        total = [torch.zeros_like(x) for x in xs]
        for a in torch.linspace(1.0 / steps, 1.0, steps):
            scaled = [(a * x).requires_grad_(True) for x in xs]
            s2 = [dict(s) for s in segs]
            for j, i in enumerate(idx):
                s2[i][m] = scaled[j]
            y = _target(model(s2), target)
            grads = torch.autograd.grad(y, scaled)
            for j, g in enumerate(grads):
                total[j] += g / steps
        attr = np.zeros(len(segs))
        for j, i in enumerate(idx):
            attr[i] = float((xs[j] * total[j]).sum())
        out[m] = attr
    return out


@torch.no_grad()
def leave_one_modality_out(model, participant, device) -> dict[str, float]:
    model.eval()
    segs = [to_device(s, device) for s in participant.segments]
    base = torch.sigmoid(model(segs)["logit"].mean()).item()
    mods = sorted({m for s in segs for m in s})
    res = {}
    for m in mods:
        reduced = [{k: v for k, v in s.items() if k != m} for s in segs]
        reduced = [s for s in reduced if s]
        if not reduced:
            continue
        res[m] = base - torch.sigmoid(model(reduced)["logit"].mean()).item()
    return res


def roar_mask(participants, attributions: list[dict[str, np.ndarray]], frac: float, random: bool = False,
              seed: int = 0):
    """Copy of participants with the top-`frac` segments (by |attribution| summed over modalities) removed.

    Removal drops the segment entirely; at least one segment per participant is kept.
    random=True removes the same number of segments at random (the ROAR control).
    """
    rng = np.random.default_rng(seed)
    out = []
    for p, attr in zip(participants, attributions):
        n = len(p.segments)
        k = min(int(round(frac * n)), n - 1)
        if k <= 0:
            out.append(p)
            continue
        if random:
            drop = set(rng.choice(n, k, replace=False).tolist())
        else:
            score = sum(np.abs(v) for v in attr.values()) if attr else np.zeros(n)
            drop = set(np.argsort(-score)[:k].tolist())
        q = copy.copy(p)
        q.segments = [s for i, s in enumerate(p.segments) if i not in drop]
        out.append(q)
    return out
