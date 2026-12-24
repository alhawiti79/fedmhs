"""Tests for the NumPy core (run: python -m pytest -q tests/ or python tests/test_core.py)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedmhs.conformal import MondrianConformal, conformal_report
from fedmhs.fl.aggregation import (contributing_sites, modality_aware_average,
                                      noise_std_per_param)
from fedmhs.fl.secagg import secure_sum
from fedmhs.metrics import (auc, bootstrap_ci, ccc, delong_test, ece, holm,
                               macro_f1)
from fedmhs.privacy.accountant import (DEFAULT_ORDERS, compute_rdp, epsilon,
                                          rdp_sampled_gaussian, sigma_for_epsilon)
from fedmhs.privacy.lira import lira_report, lira_scores, shadow_splits

SITES = {"mmda": {"text", "audio", "visual"}, "mmpsy": {"text", "audio"}, "daic": {"text", "audio", "visual"}}


# ---------- accountant ----------

def test_rdp_full_batch_closed_form():
    for a in (2, 8, 32):
        assert math.isclose(rdp_sampled_gaussian(1.0, 2.0, a), a / 8.0)


def test_rdp_subsampling_amplifies():
    assert rdp_sampled_gaussian(0.01, 1.0, 8) < rdp_sampled_gaussian(1.0, 1.0, 8)


def test_rdp_small_q_matches_known_asymptotic():
    # Second-order expansion of A_a for small q: RDP ~= a q^2 (exp(1/sigma^2) - 1) / 2
    q, s, a = 1e-3, 4.0, 4
    approx = a * q * q * (math.exp(1 / s**2) - 1) / 2
    assert math.isclose(rdp_sampled_gaussian(q, s, a), approx, rel_tol=1e-3)


def test_eps_monotone():
    e1 = epsilon(0.01, 1.0, 1000, 1e-5)
    e2 = epsilon(0.01, 2.0, 1000, 1e-5)
    e3 = epsilon(0.01, 2.0, 4000, 1e-5)
    assert e2 < e1 and e2 < e3


def test_sigma_search_hits_target():
    s = sigma_for_epsilon(4.0, q=16 / 700, steps=2000, delta=1e-5)
    assert epsilon(16 / 700, s, 2000, 1e-5) <= 4.0 + 1e-6
    assert epsilon(16 / 700, s * 0.97, 2000, 1e-5) > 4.0


def test_compute_rdp_shape():
    assert compute_rdp(0.1, 1.0, 10).shape == (len(DEFAULT_ORDERS),)


# ---------- conformal ----------

def _simulate(n, rng, sep=1.2):
    y = rng.integers(0, 2, n)
    logit = rng.normal(0, 1, n) + sep * (2 * y - 1)
    return 1 / (1 + np.exp(-logit)), y


def test_mondrian_class_conditional_coverage():
    rng = np.random.default_rng(0)
    alpha = 0.1
    cov_pos, missed = [], []
    for _ in range(200):
        p_cal, y_cal = _simulate(300, rng)
        p_te, y_te = _simulate(2000, rng)
        cp = MondrianConformal(alpha).fit(p_cal, y_cal)
        r = conformal_report(cp.predict_sets(p_te), y_te)
        cov_pos.append(r["coverage_pos"])
        missed.append(r["missed_case_rate"])
    assert np.mean(cov_pos) >= 1 - alpha - 0.005
    assert np.mean(missed) <= alpha + 0.005


def test_small_calibration_gives_full_sets():
    cp = MondrianConformal(0.05).fit(np.array([0.2, 0.8, 0.9]), np.array([0, 1, 1]))
    assert np.isinf(cp.qhat).all()  # n_y too small -> always include class


def test_federated_conformal_coverage_and_small_site():
    from fedmhs.conformal import FederatedMondrianConformal, alpha_min, hybrid_mode
    rng = np.random.default_rng(8)
    alpha, cov_exact, cov_dp, inf_local = 0.05, [], [], 0
    for rep in range(150):
        sites = {f"s{k}": _simulate(n, rng) for k, n in enumerate((300, 200, 25))}  # last site: ~12 positives < 19
        p_te, y_te = _simulate(3000, rng)
        exact = FederatedMondrianConformal(alpha, n_bins=400, tau=0.0).fit(sites)
        dp = FederatedMondrianConformal(alpha, n_bins=20, tau=1.0, seed=rep).fit(sites)
        cov_exact.append(conformal_report(exact.predict_sets(p_te), y_te)["coverage_pos"])
        cov_dp.append(conformal_report(dp.predict_sets(p_te), y_te)["coverage_pos"])
        small_p, small_y = sites["s2"]
        inf_local += np.isinf(MondrianConformal(alpha).fit(small_p, small_y).qhat[1])
    assert np.mean(cov_exact) >= 1 - alpha - 0.005
    assert np.mean(cov_dp) >= np.mean(cov_exact) - 1e-9 and min(cov_dp) >= 1 - alpha - 0.02
    assert inf_local > 100  # the 25-participant site alone cannot reach alpha = 0.05
    assert hybrid_mode(10, 0.05) == "federated" and hybrid_mode(30, 0.05) == "local"
    assert math.isclose(alpha_min(19), 0.05)
    assert FederatedMondrianConformal(tau=3.0).epsilon(1e-5) < 2.0


def test_federated_conformal_feasibility_bound():
    from fedmhs.conformal import FederatedMondrianConformal as F
    rng = np.random.default_rng(9)
    f = F(0.10, n_bins=20, tau=1.0)
    n_min = f.min_pooled_n()
    assert 100 < n_min < 200                                     # ~135 pooled positives at alpha = 0.1
    assert F(0.10, n_bins=20, tau=1.0, public_counts=False).min_pooled_n() > n_min
    assert F(0.10, n_bins=20, tau=3.0).min_pooled_n() > 2.5 * n_min
    small = {"a": _simulate(60, rng)}                            # ~30 positives: below the bound
    assert np.isinf(F(0.10, n_bins=20, tau=1.0).fit(small).qhat[1])
    big = {"a": _simulate(1200, rng), "b": _simulate(800, rng)}  # ~1000 positives: above it
    assert np.isfinite(F(0.10, n_bins=20, tau=1.0).fit(big).qhat[1])


# ---------- metrics ----------

def test_metrics_basic():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert math.isclose(auc(y, p), 0.75)
    assert 0 <= macro_f1(y, p) <= 1
    assert math.isclose(ccc(np.arange(5.0), np.arange(5.0)), 1.0)
    assert ece(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0


def test_tune_threshold_recovers_shifted_probs():
    from fedmhs.metrics import tune_threshold
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.15 + 0.2 * y + rng.normal(0, 0.05, 400), 0, 1)  # all below 0.5, well ranked
    assert macro_f1(y, p) < 0.5
    t = tune_threshold(y, p)
    assert macro_f1(y, p, t) > 0.9


def test_delong_identical_and_different():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    good = y + rng.normal(0, 0.6, 400)
    bad = y + rng.normal(0, 3.0, 400)
    same = delong_test(y, good, good)
    assert same["p"] > 0.99 or same["z"] == 0.0
    assert delong_test(y, good, bad)["p"] < 0.01


def test_delong_auc_matches_sklearn():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    a = y + rng.normal(0, 1, 200)
    b = y + rng.normal(0, 1.5, 200)
    r = delong_test(y, a, b)
    assert math.isclose(r["auc_a"], auc(y, a), rel_tol=1e-9)
    assert math.isclose(r["auc_b"], auc(y, b), rel_tol=1e-9)


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    p = np.clip(0.5 + 0.3 * (2 * y - 1) + rng.normal(0, 0.2, 300), 0, 1)
    pt, lo, hi = bootstrap_ci(auc, y, p, n_boot=300, stratify=y)
    assert lo <= pt <= hi


def test_holm_monotone():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06


# ---------- LiRA ----------

def test_lira_detects_overfit_and_not_random():
    rng = np.random.default_rng(4)
    n_t, n_sh = 400, 32
    keep = shadow_splits(n_t, n_sh, seed=1)
    base = rng.normal(0.0, 1.0, n_t)

    def conf(is_in, gap):
        phi = base + gap * is_in + rng.normal(0, 0.3, is_in.shape)
        return 1 / (1 + np.exp(-phi))

    member = rng.integers(0, 2, n_t).astype(bool)
    leaky = lira_report(member, lira_scores(conf(keep, 1.5), keep, conf(member, 1.5)))
    private = lira_report(member, lira_scores(conf(keep, 0.0), keep, conf(member, 0.0)))
    assert leaky["auc"] > 0.9
    assert 0.4 < private["auc"] < 0.6


def test_shadow_split_balanced():
    keep = shadow_splits(50, 16)
    assert (keep.sum(0) == 8).all()


# ---------- secure aggregation ----------

def test_secure_sum_exact_and_masked():
    rng = np.random.default_rng(5)
    ups = [rng.normal(0, 1, 1000) for _ in range(3)]
    scale = 2.0**16
    s = secure_sum(ups, scale, round_idx=7, site_seeds=[11, 22, 33])
    assert np.max(np.abs(s - sum(ups))) < 3 / scale


# ---------- aggregation / distributed noise ----------

def test_contributing_sites():
    c = contributing_sites(SITES)
    assert c["visual"] == ["mmda", "daic"] and len(c["fusion"]) == 3 and len(c["text"]) == 3


def test_distributed_noise_sums_to_full_variance():
    names = ["enc.visual.w", "enc.text.w", "fusion.w", "norm_f.w", "head_sev.w"]
    sigma, clip = 1.3, 0.7
    var_visual = sum(noise_std_per_param(names, s, SITES, sigma, clip)["enc.visual.w"] ** 2 for s in SITES)
    var_text = sum(noise_std_per_param(names, s, SITES, sigma, clip)["enc.text.w"] ** 2 for s in SITES)
    assert math.isclose(var_visual, (sigma * clip) ** 2)
    assert math.isclose(var_text, (sigma * clip) ** 2)
    assert noise_std_per_param(names, "mmpsy", SITES, sigma, clip)["enc.visual.w"] == 0.0
    assert noise_std_per_param(names, "mmpsy", SITES, sigma, clip)["head_sev.w"] == sigma * clip


def test_modality_aware_average():
    sums = {
        "mmda": {"enc.visual.w": np.array([4.0]), "fusion.w": np.array([3.0])},
        "mmpsy": {"fusion.w": np.array([6.0])},
        "daic": {"enc.visual.w": np.array([8.0]), "fusion.w": np.array([9.0])},
    }
    avg = modality_aware_average(sums, SITES, expected_batch=2.0)
    assert avg["enc.visual.w"][0] == (4 + 8) / (2 * 2)
    assert avg["fusion.w"][0] == (3 + 6 + 9) / (2 * 3)


# ---------- representation probes ----------

def test_probes_detect_leak_and_chance():
    from fedmhs.privacy.probes import attribute_inference, speaker_reid
    rng = np.random.default_rng(6)
    spk = np.repeat(np.arange(30), 6)
    leaky = rng.normal(0, 1, (30, 16))[spk] + rng.normal(0, 0.3, (180, 16))
    assert speaker_reid(leaky, spk)["top1_acc"] > 0.9
    assert speaker_reid(rng.normal(0, 1, (180, 16)), spk)["top1_acc"] < 0.2
    attr = rng.integers(0, 2, 300)
    z = np.c_[2.0 * attr + rng.normal(0, 1, 300), rng.normal(0, 1, (300, 5))]
    assert attribute_inference(z, attr)["balanced_acc"] > 0.75
    assert attribute_inference(rng.normal(0, 1, (300, 6)), attr)["balanced_acc"] < 0.65


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("ok", f.__name__)
    print(f"{len(fns)} tests passed")


# ---------------------------------------------------------------- site-fingerprint audit
def test_site_audit_detects_pure_shortcut():
    from fedmhs.site_audit import shortcut_test
    rng = np.random.default_rng(0)
    scores, prev = {}, {}
    for s, pi in [("a", 0.6), ("b", 0.3), ("c", 0.1)]:
        y = (rng.random(200) < pi).astype(int)
        y[:2] = [0, 1]
        scores[s] = (y, np.full(200, pi) + rng.normal(0, 1e-3, 200))  # score knows only the site
        prev[s] = pi
    r = shortcut_test(scores, prev, n_perm=200)
    assert r["pooled_auc"] > 0.65            # looks good pooled ...
    assert abs(r["stratified_auc"] - 0.5) < 0.1  # ... but screens nobody within a site
    assert r["perm_p"] > 0.05                 # and is no better than site information alone


def test_site_audit_real_signal_passes():
    from fedmhs.site_audit import shortcut_test
    rng = np.random.default_rng(1)
    scores, prev = {}, {}
    for s, pi in [("a", 0.5), ("b", 0.2)]:
        y = (rng.random(300) < pi).astype(int)
        scores[s] = (y, 1 / (1 + np.exp(-(2.5 * y - 1 + rng.normal(0, 1, 300)))))
        prev[s] = pi
    r = shortcut_test(scores, prev, n_perm=200)
    assert r["stratified_auc"] > 0.85 and r["perm_p"] < 0.01


def test_site_decodability():
    from fedmhs.site_audit import site_decodability
    rng = np.random.default_rng(2)
    sep = site_decodability({"a": rng.normal(0, 1, (60, 8)) + 3, "b": rng.normal(0, 1, (60, 8))})
    same = site_decodability({"a": rng.normal(0, 1, (60, 8)), "b": rng.normal(0, 1, (60, 8))})
    assert sep["balanced_acc"] > 0.95 and same["balanced_acc"] < 0.7


def test_personal_sigma_per_site():
    from fedmhs.fl.aggregation import noise_std_per_param
    mods = {"a": {"text"}, "b": {"text"}}
    names = ["enc.text.w", "head_cat.weight"]
    std = noise_std_per_param(names, "a", mods, sigma=4.0, clip=1.0, sigma_personal=1.5)
    assert abs(std["head_cat.weight"] - 1.5) < 1e-9          # personal: site's own multiplier
    assert abs(std["enc.text.w"] - 4.0 / 2 ** 0.5) < 1e-9    # shared: global, split over 2 contributors
    from fedmhs.privacy.accountant import epsilon, sigma_for_epsilon
    e = epsilon(0.5, 4.0, 100, 1e-5)
    s_small = sigma_for_epsilon(e, 0.05, 100, 1e-5)
    assert s_small < 4.0 and abs(epsilon(0.05, s_small, 100, 1e-5) - e) < 0.05 * e
