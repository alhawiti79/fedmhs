"""Recompute the ten-split numbers of the paper (Tables 1, 2, 4, 5, 6) from results/ten_splits.

    python scripts/paper_tables.py

No corpus is needed: the JSON files hold aggregate metrics only.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from fedmhs.privacy.accountant import epsilon  # noqa: E402

EPS, SITES = ("inf", "8", "4"), ("androids", "eatd")
R = {e: [json.load(open(os.path.join(ROOT, "results", "ten_splits", f"e{e}_split{i}.json"))) for i in range(10)]
     for e in EPS}
TEST_TRAIN = {"androids": 18 / 69, "eatd": 25 / 97}


def ms(a):
    return f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}"


def corrected_t(d, ratio):
    """Two-sided p of the corrected resampled t-test (Nadeau and Bengio 2003)."""
    t = np.mean(d) / (np.std(d, ddof=1) * np.sqrt(1 / len(d) + ratio))
    return 2 * stats.t.sf(abs(t), len(d) - 1)


def auc(e, s, m="global"):
    return np.array([r["sites"][s][m]["screening"]["auc"] for r in R[e]])


print("Table 1: epsilon by observer")
for e in ("8", "4"):
    sig, q = R[e][0]["sigma"], R[e][0]["sampling_rates"]
    print(f"  target {e}: sigma {sig:.3f} | outsider {epsilon(max(q.values()), sig, 200, 1e-5):.2f} | "
          + " | ".join(f"partner about {s} {epsilon(q[s], sig / np.sqrt(2), 200, 1e-5):.2f}" for s in SITES))

print("\nTable 2: pooled positives needed (public class sizes)")
for tau in (0.5, 1, 2, 3):
    w = stats.norm.ppf(1 - 0.05 / 20) * tau * np.sqrt(20)
    print(f"  tau {tau}: eps {epsilon(1.0, tau, 1, 1e-5):.1f} (add/remove), {epsilon(1.0, tau / np.sqrt(2), 1, 1e-5):.1f} "
          f"(replace) | " + ", ".join(f"alpha {a}: {int(np.ceil((w + 1 - a) / a))}" for a in (0.05, 0.1, 0.2)))

print("\nTable 4: screening")
for m in ("global", "ditto"):
    for s in SITES:
        for e in EPS:
            f1 = [r["sites"][s][m]["screening"]["macro_f1"] for r in R[e]]
            print(f"  {m:6s} {s:8s} eps {e:3s} AUC {ms(auc(e, s, m))}  F1 {ms(f1)}")
for s in SITES:
    for e in ("8", "4"):
        d = auc(e, s) - auc("inf", s)
        print(f"  {s} eps {e} vs none: {d.mean():+.3f}, p = {corrected_t(d, TEST_TRAIN[s]):.3f}")
    for e in EPS:
        print(f"  {s} eps {e} vs chance: p = {corrected_t(auc(e, s) - 0.5, TEST_TRAIN[s]):.3f}")

print("\nTable 5: site audit")
for e in EPS:
    A = [r["site_audit"] for r in R[e]]
    print(f"  eps {e}: probe {ms([a['decodability_deployed']['balanced_acc'] for a in A])}, "
          f"audio only {ms([a['decodability_controlled']['balanced_acc'] for a in A])}, "
          + ", ".join(f"{k} {ms([a['shortcut'][k] for a in A])}" for k in ("pooled_auc", "stratified_auc", "perm_null_95"))
          + f", p < 0.05 in {sum(a['shortcut']['perm_p'] < 0.05 for a in A)} of 10")

print("\nTable 6: conformal referral, shared model")
for s in SITES:
    for e in EPS:
        S = [r["sites"][s]["global"] for r in R[e]]
        for a in ("0.1", "0.2"):
            miss = sum(round(x["conformal"][a]["missed_case_rate"] * x["n_test_pos"]) for x in S)
            print(f"  {s:8s} eps {e:3s} alpha {a}: missed {miss} of {sum(x['n_test_pos'] for x in S)}, "
                  f"review {np.mean([x['conformal'][a]['review_rate'] for x in S]):.3f}")
