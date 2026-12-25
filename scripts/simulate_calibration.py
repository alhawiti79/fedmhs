"""Check the private pooled calibration rule (Section 4.4) on synthetic scores.

Coverage is computed exactly from the score distribution at the chosen bin edge,
so only the draw of calibration scores and noise is random. No participant data are used.
A threshold is "useful" when it lies below the last bin edge: at the last edge nobody is cleared.
"""
import math
from statistics import NormalDist
import numpy as np

M, BETA, DRAWS = 20, 0.05, 20000
k = np.arange(1, M + 1)
z = lambda m: NormalDist().inv_cdf(1 - BETA / m)

def beta_cdf(a, b, x):
    n = a + b - 1
    return sum(math.comb(n, j) * x**j * (1 - x)**(n - j) for j in range(a, n + 1))

CDF = {name: np.array([beta_cdf(a, b, e) for e in k / M])
       for name, (a, b) in {"Beta(2,5)": (2, 5), "Beta(5,2)": (5, 2), "uniform": (1, 1)}.items()}

def run(name, n, tau, alpha, rule, seed=11):
    """Return coverage, share of finite thresholds, share of useful thresholds."""
    g = np.random.default_rng([seed, n, int(round(alpha * 100)), tau, len(name)])
    F = CDF[name]; p = np.diff(np.r_[0, F]); p /= p.sum()
    T = g.multinomial(n, p, DRAWS).cumsum(1)
    C = T + tau * g.standard_normal((DRAWS, M)).cumsum(1)
    if rule == "public":
        ok = C - z(M) * tau * np.sqrt(k) >= math.ceil((n + 1) * (1 - alpha) - 1e-9)
    elif rule == "private":
        zz = z(M + 1)
        ok = C - zz * tau * np.sqrt(k) >= np.ceil((C[:, -1:] + zz * tau * math.sqrt(M) + 1) * (1 - alpha))
    else:  # no noise correction
        ok = C >= np.ceil((C[:, -1:] + 1) * (1 - alpha))
    hit = ok.any(1)
    return np.where(hit, F[ok.argmax(1)], 1.0).mean(), hit.mean(), ok[:, :-1].any(1).mean()

def size_for(name, tau, alpha, target=0.9, cap=20000):
    lo, hi = 5, cap
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if run(name, mid, tau, alpha, "public")[2] >= target: hi = mid
        else: lo = mid
    return hi

if __name__ == "__main__":
    for rule in ("private", "public", "uncorrected"):
        gap = [(run(d, n, t, a, rule)[0] - (1 - a), d, n, t, a) for d in CDF
               for n in (25, 50, 100, 135, 200, 400, 800) for t in (1, 2) for a in (.05, .1, .2)]
        print(rule, "combinations", len(gap), "below target", sum(g[0] < 0 for g in gap), "worst", min(gap))
    for a in (.05, .1, .2):
        n = math.ceil((z(M) * math.sqrt(M) + 1 - a) / a)
        print("alpha", a, "formula", n, {d: (round(run(d, n, 1, a, "public")[2], 3), size_for(d, 1, a)) for d in CDF})
