"""Simulated secure aggregation with pairwise masking over Z_{2^32}.

Each site quantises its (already noised) update with a common scale, adds
pairwise masks that cancel in the sum, and sends the masked integer vector.
The server can recover ONLY the sum. Arithmetic is exact modular arithmetic,
so masks cancel exactly (no floating-point residue).

This simulates the protocol's output for experiments; it is not a
cryptographic implementation (no key agreement, no dropout recovery).
For deployment use a vetted library.
"""
from __future__ import annotations

import numpy as np

MOD_BITS = 32
MOD = 1 << MOD_BITS


def quantize(x: np.ndarray, scale: float) -> np.ndarray:
    """Float -> Z_{2^32} (two's-complement style). Values must satisfy |x*scale| < 2^31 / n_sites."""
    q = np.rint(np.asarray(x, np.float64) * scale).astype(np.int64)
    return np.mod(q, MOD).astype(np.uint64)


def dequantize(v: np.ndarray, scale: float) -> np.ndarray:
    v = np.asarray(v, np.int64)
    v = np.where(v >= MOD // 2, v - MOD, v)
    return v.astype(np.float64) / scale


def _pair_mask(seed_i: int, seed_j: int, round_idx: int, size: int) -> np.ndarray:
    rng = np.random.default_rng([min(seed_i, seed_j), max(seed_i, seed_j), round_idx])
    return rng.integers(0, MOD, size=size, dtype=np.uint64)


def mask_update(q_update: np.ndarray, site_idx: int, site_seeds: list[int], round_idx: int) -> np.ndarray:
    """Add +mask for every partner with larger index, -mask for smaller (mod 2^32)."""
    out = q_update.astype(np.uint64).copy()
    for j, sj in enumerate(site_seeds):
        if j == site_idx:
            continue
        m = _pair_mask(site_seeds[site_idx], sj, round_idx, out.size).reshape(out.shape)
        out = (out + m) % MOD if j > site_idx else (out + (MOD - m)) % MOD
    return out


def aggregate(masked: list[np.ndarray]) -> np.ndarray:
    total = np.zeros_like(masked[0], dtype=np.uint64)
    for m in masked:
        total = (total + m) % MOD
    return total


def secure_sum(updates: list[np.ndarray], scale: float, round_idx: int, site_seeds: list[int]) -> np.ndarray:
    """End-to-end: quantise, mask, aggregate, dequantise. Returns the float sum."""
    masked = [
        mask_update(quantize(u, scale), i, site_seeds, round_idx) for i, u in enumerate(updates)
    ]
    return dequantize(aggregate(masked), scale)
