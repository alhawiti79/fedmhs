"""PyTorch check (run where torch is installed, e.g. Colab):
batched per-participant clipped gradient sums == the exact loop, and the speed-up.

    python tests/test_torch_grads.py
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedmhs.data import synthetic_consortium
from fedmhs.fl.client import DPConfig, dp_noisy_grad_sums, trainable_names
from fedmhs.models import FeatureEncoder, FedMHSModel, batch_participant_losses, participant_loss


def build(dims, dropout=0.0, n_items=0):
    encs = {m: FeatureEncoder(d, 64, 2, 4, 8, dropout=dropout) for m, d in dims.items()}
    model = FedMHSModel(encs, 64, 2, 4, n_items, dropout=dropout, modality_dropout=0.0)
    model.head_bin[2].p = 0.0
    return model


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    site = synthetic_consortium(seed=0, n=120)[2]  # daic-like: 3 modalities, items
    dims = {m: site.splits["train"][0].segments[0][m].shape[1] for m in site.modalities}
    model = build(dims, n_items=site.n_items).to(dev)
    names = trainable_names(model, site.modalities)
    parts = site.splits["train"][:16]
    lam = {"sev": 0.5, "item": 0.5, "align": 0.1}
    zero_noise = {n: 0.0 for n in names}
    gen = torch.Generator().manual_seed(0)

    # 1. losses: batched forward == one-by-one
    model.eval()
    with torch.no_grad():
        lb = batch_participant_losses(model, parts, site.sev_max, lam, 1.0, dev, train=False)
        ll = torch.stack([participant_loss(model, p, site.sev_max, lam, 1.0, dev, train=False) for p in parts])
    d_loss = (lb - ll).abs().max().item()
    print(f"max |loss batched - loss loop| = {d_loss:.2e}")

    # 2. clipped gradient sums: batched == loop (clip active)
    res = {}
    for batched in (False, True):
        dp = DPConfig(sigma=0.0, clip=0.05, expected_batch=16, batched_grads=batched, grad_chunk=8)
        sums, info = dp_noisy_grad_sums(model, parts, names, zero_noise, dp, site.sev_max, lam, 1.0, dev, gen)
        res[batched] = (sums, info)
    diff = max((res[True][0][n] - res[False][0][n]).abs().max().item() for n in names)
    scale = max(res[False][0][n].abs().max().item() for n in names)
    print(f"max |grad sum batched - loop| = {diff:.2e} (scale {scale:.2e}); "
          f"median norms {res[False][1]['median_grad_norm']:.4f} vs {res[True][1]['median_grad_norm']:.4f}")

    # 3. timing (32 participants, with dropout on, as in training)
    model = build(dims, dropout=0.1, n_items=site.n_items).to(dev)
    parts = site.splits["train"][:32] if len(site.splits["train"]) >= 32 else site.splits["train"]
    for batched in (False, True):
        dp = DPConfig(sigma=1.0, clip=1.0, expected_batch=32, batched_grads=batched, grad_chunk=16)
        dp_noisy_grad_sums(model, parts[:4], names, zero_noise, dp, site.sev_max, lam, 1.0, dev, gen)  # warm-up
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(3):
            dp_noisy_grad_sums(model, parts, names, zero_noise, dp, site.sev_max, lam, 1.0, dev, gen)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        print(f"{'batched' if batched else 'loop   '}: {(time.time() - t) / 3:.3f} s per DP step ({len(parts)} participants)")

    ok = d_loss < 1e-4 and diff <= 1e-4 * max(scale, 1e-6) + 1e-6
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
