"""Modality-aware aggregation and distributed-DP noise sizing (array-library agnostic).

Parameters are named; a name -> block rule assigns each shared parameter to a
modality block ('text', 'audio', 'visual') or to the fusion block ('fusion').
Site s contributes to block m only if m is in its modality set.

Distributed-DP noise. Each participant's clipped gradient (norm <= C over ALL
parameters the site trains) appears in the aggregate of every block it touches.
For the server's view of block m to carry Gaussian noise of variance sigma^2 C^2
per coordinate, each of the |S_m| contributing sites adds variance
sigma^2 C^2 / |S_m| on that block. Personal (never-sent) parameters get the full
sigma^2 C^2 locally. See `noise_std_per_param`.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping

BLOCKS = ("text", "audio", "visual", "fusion")


def default_block_of(name: str) -> str:
    """Map a parameter name to its block. Matches the naming in models.py."""
    for m in ("text", "audio", "visual"):
        if name.startswith(f"enc.{m}.") or name.startswith(f"proj.{m}."):
            return m
    return "fusion"


def default_is_personal(name: str) -> bool:
    """Personal (site-local) parameters: normalisation layers and instrument heads."""
    return ("norm" in name) or name.startswith(("head_sev.", "head_item.", "head_cat."))


def contributing_sites(site_modalities: Mapping[str, set[str]]) -> dict[str, list[str]]:
    out = {b: [] for b in BLOCKS}
    for s, mods in site_modalities.items():
        for b in BLOCKS:
            if b == "fusion" or b in mods:
                out[b].append(s)
    return out


def noise_std_per_param(
    param_names: list[str],
    site: str,
    site_modalities: Mapping[str, set[str]],
    sigma: float,
    clip: float,
    block_of: Callable[[str], str] = default_block_of,
    is_personal: Callable[[str], bool] = default_is_personal,
    sigma_personal: float | None = None,
) -> dict[str, float]:
    """Std of the Gaussian noise site `site` adds to each parameter's summed gradient.

    0.0 for shared parameters of a block the site does not hold (not trained, not sent).
    Personal parameters never leave the site, so they may use the site's own multiplier
    sigma_personal <= sigma (the one that meets the target epsilon at this site's sampling rate);
    the site's guarantee is then set by sigma_personal, the smallest multiplier on any coordinate.
    """
    sp = sigma if sigma_personal is None else sigma_personal
    contrib = contributing_sites(site_modalities)
    out = {}
    for n in param_names:
        if is_personal(n):
            out[n] = sp * clip
            continue
        b = block_of(n)
        if site not in contrib[b]:
            out[n] = 0.0
        else:
            out[n] = sigma * clip / math.sqrt(len(contrib[b]))
    return out


def modality_aware_average(
    noisy_sums: Mapping[str, Mapping[str, object]],
    site_modalities: Mapping[str, set[str]],
    expected_batch: float,
    block_of: Callable[[str], str] = default_block_of,
) -> dict[str, object]:
    """Average the (securely summed) noisy gradient sums per block.

    noisy_sums[site][param] = sum_u clip(g_u) + Z_s for the params that site sends.
    All sites use the same expected batch size B (q_s = B / N_s), so the global
    gradient estimate for block m is  (sum_s noisy_sums[s]) / (B * |S_m|).
    In a real run the per-param sum over sites comes from secure aggregation.
    """
    contrib = contributing_sites(site_modalities)
    names = set()
    for d in noisy_sums.values():
        names.update(d.keys())
    out = {}
    for n in names:
        b = block_of(n)
        senders = [s for s in contrib[b] if n in noisy_sums[s]]
        if not senders:
            continue
        total = None
        for s in senders:
            total = noisy_sums[s][n] if total is None else total + noisy_sums[s][n]
        out[n] = total / (expected_batch * len(senders))
    return out
