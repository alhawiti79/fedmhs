"""Renyi-DP accountant for the Poisson-subsampled Gaussian mechanism.

Implements the integer-order bound of Mironov, Talwar & Zhang (2019),
"Renyi Differential Privacy of the Sampled Gaussian Mechanism", and the
RDP -> (eps, delta) conversion of Balle et al. (2020) / Canonne et al. (2020),
the same conversion used by Opacus and TF-Privacy.

Pure NumPy/SciPy so it can be tested without PyTorch.

Usage in FedMHS: every federated round is ONE noisy step at every site
(distributed-DP mode). Participant u at site s is sampled with rate q_s, so its
privacy loss after T rounds is T * rdp(q_s, sigma). Report max over sites.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from scipy.special import gammaln, logsumexp

DEFAULT_ORDERS: tuple[int, ...] = tuple(range(2, 65)) + (80, 96, 128, 160, 192, 256)


def _log_binom(n: int, k: int) -> float:
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def rdp_sampled_gaussian(q: float, sigma: float, order: int) -> float:
    """RDP of one step of the Poisson-sampled Gaussian mechanism at integer order.

    q: sampling probability, sigma: noise multiplier (std / clipping norm).
    """
    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("this accountant supports integer orders >= 2")
    if sigma <= 0:
        return math.inf
    if q == 0:
        return 0.0
    if q >= 1.0:
        return order / (2.0 * sigma**2)
    # log A_alpha = logsumexp_i [ log C(a,i) + i log q + (a-i) log(1-q) + (i^2 - i)/(2 sigma^2) ]
    i = np.arange(order + 1)
    terms = (
        np.array([_log_binom(order, int(k)) for k in i])
        + i * math.log(q)
        + (order - i) * math.log1p(-q)
        + (i * i - i) / (2.0 * sigma**2)
    )
    return float(logsumexp(terms) / (order - 1))


def compute_rdp(q: float, sigma: float, steps: int, orders: Sequence[int] = DEFAULT_ORDERS) -> np.ndarray:
    return np.array([steps * rdp_sampled_gaussian(q, sigma, a) for a in orders])


def rdp_to_eps(rdp: Iterable[float], orders: Sequence[int], delta: float) -> tuple[float, int]:
    """Tightest (eps, best_order) for the given RDP curve and delta."""
    rdp = np.asarray(list(rdp), dtype=float)
    orders_a = np.asarray(orders, dtype=float)
    eps = (
        rdp
        + np.log((orders_a - 1) / orders_a)
        - (math.log(delta) + np.log(orders_a)) / (orders_a - 1)
    )
    eps = np.where(np.isnan(eps), np.inf, eps)
    k = int(np.argmin(eps))
    return float(max(eps[k], 0.0)), int(orders_a[k])


def epsilon(q: float, sigma: float, steps: int, delta: float, orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    return rdp_to_eps(compute_rdp(q, sigma, steps, orders), orders, delta)[0]


def sigma_for_epsilon(
    target_eps: float,
    q: float,
    steps: int,
    delta: float,
    lo: float = 0.3,
    hi: float = 200.0,
    tol: float = 1e-3,
) -> float:
    """Smallest noise multiplier reaching target_eps (bisection; eps is decreasing in sigma)."""
    if epsilon(q, hi, steps, delta) > target_eps:
        raise ValueError("target epsilon not reachable with sigma <= hi")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if epsilon(q, mid, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def site_epsilons(
    sampling_rates: dict[str, float], sigma: float, steps: int, delta: float
) -> dict[str, float]:
    """Participant-level epsilon per site; report the maximum as the guarantee."""
    return {s: epsilon(q, sigma, steps, delta) for s, q in sampling_rates.items()}
