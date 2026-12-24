"""Train and evaluate FedMHS (modality-heterogeneous federation, participant-level distributed DP).

    python scripts/train_federated.py --config configs/default.yaml               # synthetic smoke test
    python scripts/train_federated.py --config configs/default.yaml --data real   # features from extract_features.py
    python scripts/train_federated.py --config configs/default.yaml --target-eps 4 --seed 1

Writes results/<run_name>/results.json with, per site and per model (global-track, Ditto):
screening metrics with participant-level bootstrap CIs, severity/item metrics, conformal
report at each alpha, the PP-XMDA threshold-routing baseline, subgroup metrics, attribute
inference, and the participant-level epsilon of every site.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedmhs.conformal import (FederatedMondrianConformal, MondrianConformal, alpha_min, conformal_report,
                                  hybrid_mode, threshold_routing_baseline)
from fedmhs.data import (PHQ9_CATEGORIES, Site, assign_splits, load_category_site, load_site_features, standardize_site,
                         synthetic_category_site, synthetic_consortium, synthetic_site)
from fedmhs.fl.aggregation import default_block_of, modality_aware_average
from fedmhs.fl.client import DPConfig, SiteClient
from fedmhs.fl.secagg import secure_sum
from fedmhs.metrics import (auc, bootstrap_ci, ccc, mae, macro_f1, rmse, screening_metrics, tune_threshold,
                               sensitivity_at_specificity)
from fedmhs.models import build_model, predict_participants
from fedmhs.privacy.accountant import epsilon, sigma_for_epsilon
from fedmhs.privacy.probes import attribute_inference
from fedmhs.site_audit import shortcut_test, site_decodability


def _load_real(cfg, s):
    if s.get("task") == "symptom_category":
        site = load_category_site(cfg["data_root"], s["name"])
    else:
        site = load_site_features(cfg["data_root"], s["name"], set(s["modalities"]), s["instrument"],
                                  silence_center=cfg.get("silence_center", False))
    seed = cfg.get("split_seed")
    if seed is not None:  # repeated splits: redraw the stratified participant-level split
        parts = [p for sp in site.splits.values() for p in sp]
        lab = np.array([p.y_cat if site.task == "symptom_category" else p.y_bin for p in parts])
        split_of = assign_splits([p.pid for p in parts], lab, seed=int(seed))
        site.splits = {k: [p for p in parts if split_of[p.pid] == k] for k in site.splits}
    return site


def load_sites(cfg, data_mode, seed):
    if data_mode == "synthetic":
        return synthetic_consortium(seed=seed, n=cfg["synthetic"]["n_participants"],
                                    include_arabic=cfg["synthetic"].get("include_arabic", False))
    if data_mode == "available":
        # every enabled real site whose features exist on disk; no synthetic stand-ins
        enabled = [s for s in cfg["sites"] if s.get("enabled", True)]
        real = [s for s in enabled if os.path.isfile(os.path.join(cfg["data_root"], s["name"], "labels.csv"))]
        if not real:
            raise SystemExit(f"no site features under {cfg['data_root']}")
        sites = [_load_real(cfg, s) for s in real]
        for s in sites:
            standardize_site(s)
        print("available real sites:", [s["name"] for s in real],
              "| missing:", [s["name"] for s in enabled if s not in real])
        return sites
    if data_mode == "mixed":
        # pipeline check before every corpus is licensed: real sites whose features exist on disk,
        # synthetic stand-ins (same modalities, instrument and feature dims) for the rest.
        # Mixed runs are for testing only and are never reported as results.
        enabled = [s for s in cfg["sites"] if s.get("enabled", True)]
        real = [s for s in enabled if os.path.isdir(os.path.join(cfg["data_root"], s["name"]))]
        sites = [_load_real(cfg, s) for s in real]
        for s in sites:
            standardize_site(s)
        dims = modality_dims(sites)
        n = cfg["synthetic"]["n_participants"]
        for k, s in enumerate(x for x in enabled if x not in real):
            if s.get("task") == "symptom_category":
                sites.append(synthetic_category_site(s["name"], n=3 * n, dim=dims.get("text", 32), seed=seed + 10 + k))
            else:
                d = {m: dims.get(m, {"text": 32, "audio": 24, "visual": 16}[m]) for m in ("text", "audio", "visual")}
                sites.append(synthetic_site(s["name"], set(s["modalities"]), s["instrument"], n, dims=d,
                                            n_items=8 if s["instrument"] == "PHQ8" else 0, seed=seed + 10 + k))
        print("mixed consortium: real", [s["name"] for s in real], "synthetic",
              [s["name"] for s in enabled if s not in real])
        return sites
    sites = [_load_real(cfg, s) for s in cfg["sites"] if s.get("enabled", True)]
    for s in sites:
        standardize_site(s)
    return sites


def modality_dims(sites):
    dims = {}
    for site in sites:
        for p in site.splits["train"]:
            for seg in p.segments:
                for m, x in seg.items():
                    if hasattr(x, "shape") and len(x.shape) == 2:
                        dims[m] = int(x.shape[1])
    return dims


def flat(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().double().numpy().ravel()


def drop_modality(participants, m):
    """Copies of participants with modality m removed from every segment (site-level exclusion)."""
    out = []
    for p in participants:
        segs = [{k: v for k, v in s.items() if k != m} for s in p.segments]
        segs = [s for s in segs if s]
        if segs:
            q = copy.copy(p)
            q.segments = segs
            out.append(q)
    return out


def missing_modality_eval(model, site, device, thr=0.5):
    """F1/AUC on the test split with each subset of modalities removed at inference (Sec. 5.5)."""
    from itertools import combinations
    mods = sorted(site.modalities)
    res = {}
    for k in range(1, len(mods)):
        for removed in combinations(mods, k):
            parts = site.splits["test"]
            for m in removed:
                parts = drop_modality(parts, m)
            y = np.array([p.y_bin for p in parts])
            if len(np.unique(y)) < 2:
                continue
            p1 = predict_participants(model, parts, device)["p1"]
            kept = "+".join(m for m in mods if m not in removed)
            res[f"only_{kept}"] = {"n": int(len(y)), "macro_f1": macro_f1(y, p1, thr), "auc": auc(y, p1)}
    return res


def evaluate_site(model, site, device, alphas, mc_samples, n_boot, missing_modality=False):
    cal = predict_participants(model, site.splits["cal"], device)
    te = predict_participants(model, site.splits["test"], device, mc_samples=mc_samples)
    y_cal = np.array([p.y_bin for p in site.splits["cal"]])
    y = np.array([p.y_bin for p in site.splits["test"]])
    res = {"n_test": int(len(y)), "n_test_pos": int(y.sum())}
    # per-participant predictions, for DeLong / paired bootstrap across methods in summarize.py
    res["test_preds"] = {p.pid: {"y": int(p.y_bin), "p1": float(te["p1"][i])}
                         for i, p in enumerate(site.splits["test"])}
    # decision threshold tuned on the site's calibration split (DP shifts probabilities)
    thr = tune_threshold(y_cal, cal["p1"])
    n_pos, n_neg = int(y_cal.sum()), int(len(y_cal) - y_cal.sum())
    res["threshold"] = thr
    res["calibration_split"] = {"n_pos": n_pos, "n_neg": n_neg,
                                # smallest alpha for which class-conditional sets can be non-trivial
                                "alpha_min_pos": 1.0 / (n_pos + 1) if n_pos else 1.0,
                                "alpha_min_neg": 1.0 / (n_neg + 1) if n_neg else 1.0}
    if missing_modality and len(site.modalities) > 1:
        res["missing_modality"] = missing_modality_eval(model, site, device, thr)
    if len(np.unique(y)) < 2:
        res["warning"] = "test split has one class only; screening metrics skipped"
    else:
        res["screening"] = screening_metrics(y, te["p1"], thr)
    if len(np.unique(y)) == 2:
        res["ci95"] = {
            "auc": bootstrap_ci(auc, y, te["p1"], n_boot=n_boot, stratify=y),
            "macro_f1": bootstrap_ci(lambda a, b: macro_f1(a, b, thr), y, te["p1"], n_boot=n_boot, stratify=y),
            "sens_at_90spec": bootstrap_ci(sensitivity_at_specificity, y, te["p1"], n_boot=n_boot, stratify=y),
        }
    sev = np.array([p.y_sev for p in site.splits["test"]])
    if np.isfinite(sev).all():  # sites with a diagnosis only (e.g. Androids) have no severity score
        res["severity"] = {"mae": mae(sev, te["sev"]), "rmse": rmse(sev, te["sev"]), "ccc": ccc(sev, te["sev"])}
    if site.n_items and te["items"][0] is not None:
        yi = np.stack([p.y_items for p in site.splits["test"]])
        pi = np.stack(te["items"])
        from scipy.stats import spearmanr
        res["items"] = {f"item_{j + 1}": {"mae": mae(yi[:, j], pi[:, j]),
                                         "spearman": float(spearmanr(yi[:, j], pi[:, j])[0])}
                        for j in range(yi.shape[1])}
    res["conformal"] = {}
    for a in alphas:
        try:
            cp = MondrianConformal(a).fit(cal["p1"], y_cal)
            res["conformal"][str(a)] = conformal_report(cp.predict_sets(te["p1"]), y)
        except ValueError as e:
            res["conformal"][str(a)] = {"error": str(e)}
    if "mc_sd" in te:
        routes = threshold_routing_baseline(te["p1"], te["mc_sd"])
        pos = y == 1
        res["ppxmda_threshold_routing"] = {
            "missed_case_rate": float((routes[pos] == 0).mean()) if pos.any() else float("nan"),
            "review_rate": float((routes == 2).mean()),
        }
    # subgroups (source-provided demographics only)
    groups = {}
    for key in sorted({k for p in site.splits["test"] for k in p.demographics}):
        vals = np.array([p.demographics.get(key, "NA") for p in site.splits["test"]])
        for v in np.unique(vals):
            m = vals == v
            if m.sum() >= 10 and len(np.unique(y[m])) == 2:
                fnr = float(((te["p1"][m] < thr) & (y[m] == 1)).sum() / max((y[m] == 1).sum(), 1))
                groups[f"{key}={v}"] = {"n": int(m.sum()), "macro_f1": macro_f1(y[m], te["p1"][m], thr),
                                        "fnr": fnr, **{k2: v2 for k2, v2 in screening_metrics(y[m], te["p1"][m]).items()
                                                       if k2 == "ece"}}
        if len(np.unique(vals)) > 1 and min(np.unique(vals, return_counts=True)[1]) >= 5:
            try:
                res.setdefault("attribute_inference", {})[key] = attribute_inference(te["z"], vals)
            except ValueError:
                pass
    res["subgroups"] = groups
    return res


def category_macro_f1(y, probs):
    from sklearn.metrics import f1_score
    return float(f1_score(y, np.asarray(probs).argmax(1), average="macro"))


def evaluate_category_site(model, site, device, n_boot):
    """9-way PHQ-9 symptom-category classification (one record = one tweet)."""
    from sklearn.metrics import accuracy_score, f1_score
    te = predict_participants(model, site.splits["test"], device)
    y = np.array([p.y_cat for p in site.splits["test"]])
    pred = te["cat_probs"].argmax(1)
    per_class = f1_score(y, pred, average=None, labels=list(range(len(PHQ9_CATEGORIES))), zero_division=0)
    return {"task": "symptom_category", "n_test": int(len(y)),
            "category": {"accuracy": float(accuracy_score(y, pred)),
                         "macro_f1": float(f1_score(y, pred, average="macro")),
                         "macro_f1_ci95": bootstrap_ci(lambda a, b: float(f1_score(a, b, average="macro")),
                                                       y, pred, n_boot=n_boot),
                         "per_class_f1": {PHQ9_CATEGORIES[k]: float(v) for k, v in enumerate(per_class)},
                         "chance_macro_f1": 1.0 / len(PHQ9_CATEGORIES)}}


def symptom_transfer(cat_model, target_site, device):
    """Apply a symptom-category head trained on one language to another site's TEXT segments and
    correlate P(category k) with the true score of the matching PHQ item k (PHQ-8 = PHQ-9 items 1-8)."""
    from scipy.stats import spearmanr
    parts = []
    for p in target_site.splits["test"]:
        segs = [{"text": s["text"]} for s in p.segments if "text" in s]
        if segs and p.y_items is not None:
            q = copy.copy(p)
            q.segments = segs
            parts.append(q)
    if len(parts) < 10:
        return {"error": "fewer than 10 test participants with text and item scores"}
    probs = predict_participants(cat_model, parts, device)["cat_probs"]
    items = np.stack([p.y_items for p in parts])
    out = {"n": len(parts), "per_item": {}}
    rhos = []
    for k in range(min(items.shape[1], probs.shape[1])):
        if np.std(items[:, k]) == 0:
            continue
        rho, pval = spearmanr(probs[:, k], items[:, k])
        out["per_item"][PHQ9_CATEGORIES[k]] = {"spearman": float(rho), "p": float(pval)}
        rhos.append(rho)
    out["mean_spearman"] = float(np.mean(rhos)) if rhos else float("nan")
    # does the matching category rank higher than the others for that item? (diagonal vs off-diagonal)
    full = np.array([[spearmanr(probs[:, j], items[:, k])[0] if np.std(items[:, k]) > 0 else np.nan
                      for j in range(probs.shape[1])] for k in range(items.shape[1])])
    diag = np.nanmean(np.diag(full[:, :items.shape[1]]))
    off = np.nanmean(full[~np.eye(*full.shape, dtype=bool)])
    out["diag_minus_offdiag_spearman"] = float(diag - off)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", choices=["synthetic", "real", "mixed", "available"], default="synthetic")
    ap.add_argument("--target-eps", type=float, default=None, help="overrides dp.sigma; inf = no noise")
    ap.add_argument("--sigma", type=float, default=None,
                    help="fix the noise multiplier (shadow models reuse the attacked model's sigma)")
    ap.add_argument("--seed", type=int, default=0, help="training seed (init, sampling, noise)")
    ap.add_argument("--data-seed", type=int, default=0,
                    help="synthetic data / split seed; fixed across training seeds so runs share test participants")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--include", default=None,
                    help="JSON list of [site, pid]: train ONLY on these participants, drawn from the "
                         "train+test pool (LiRA shadow models). Evaluation metrics are then not meaningful.")
    ap.add_argument("--holdout-site", default=None,
                    help="leave-one-site-out transfer: train without this site, evaluate the global model on it")
    ap.add_argument("--only-site", default=None,
                    help="baseline: local-only training, the federation reduced to this one site (same DP)")
    ap.add_argument("--pool-sites", action="store_true",
                    help="baseline: centralised training, all screening sites merged into one data set; "
                         "evaluated on each original site's test split")
    ap.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE",
                    help="override a config value, e.g. --set fl.aggregation=fedavg --set loss.align=0")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    for kv in args.set:
        key, val = kv.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for k in path:
            node = node[k]
        if last not in node:
            raise KeyError(f"unknown config key {key}")
        node[last] = yaml.safe_load(val)
    if args.rounds:
        cfg["fl"]["rounds"] = args.rounds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sites = load_sites(cfg, args.data, args.data_seed)
    # LiRA targets = original train + test participants of each site (fixed before any filtering)
    lira_pool = {s.name: s.splits["train"] + s.splits["test"] for s in sites}
    if args.include:
        keep = {tuple(x) for x in json.load(open(args.include))}
        for s in sites:
            s.splits["train"] = [p for p in lira_pool[s.name] if (s.name, p.pid) in keep]
    if not cfg["model"].get("use_items", True):  # ablation: no item heads
        for s in sites:
            s.n_items = 0
    holdout = None
    if args.holdout_site:
        holdout = next(s for s in sites if s.name == args.holdout_site)
        sites = [s for s in sites if s.name != args.holdout_site]
    if args.only_site:
        sites = [s for s in sites if s.name == args.only_site]
        if not sites:
            raise SystemExit(f"--only-site {args.only_site}: no such site")
    pooled_from = None
    if args.pool_sites:
        scr = [s for s in sites if s.task == "screening"]
        pooled_from = scr
        # one site holding every screening participant; severity scales differ, so severity is dropped
        merged = {k: [] for k in scr[0].splits}
        for s0 in scr:
            for k, lst in s0.splits.items():
                merged[k] += [copy.copy(p) for p in lst]
        for lst in merged.values():
            for p in lst:
                p.y_sev, p.y_items = float("nan"), None
        sites = [Site("pooled", set().union(*[x.modalities for x in scr]), "DIAG", merged, 0)] + \
                [s for s in sites if s.task != "screening"]
    site_mods = {s.name: set(s.modalities) for s in sites}
    if cfg["fl"]["aggregation"] == "fedavg":  # ablation: every site averages every block
        block_of = lambda n: "fusion"  # noqa: E731
    else:
        block_of = default_block_of

    # ---- privacy calibration
    B, R = cfg["dp"]["expected_batch"], cfg["fl"]["rounds"]
    qs = {s.name: min(1.0, B / s.n("train")) for s in sites}
    delta = cfg["dp"]["delta"]
    target = args.target_eps if args.target_eps is not None else cfg["dp"].get("target_epsilon")
    if args.sigma is not None:
        sigma = args.sigma
    elif target is not None and math.isinf(target):
        sigma = 0.0
    elif target is not None:
        sigma = sigma_for_epsilon(target, max(qs.values()), R, delta)  # worst-case site meets target
    else:
        sigma = cfg["dp"]["sigma"]
    clip = cfg["dp"]["clip"] if sigma > 0 or cfg["dp"].get("clip_without_noise", True) else float("inf")
    dp = DPConfig(sigma=sigma, clip=clip, expected_batch=B,
                  batched_grads=cfg["dp"].get("batched_grads", True), grad_chunk=cfg["dp"].get("grad_chunk", 16))
    # Shared blocks use one multiplier, set by the site with the largest sampling rate (distributed
    # noise must protect every contributor). Personal parameters stay on their site, so each site may
    # use the smaller multiplier that gives it the same epsilon as the worst-case site
    # (sigma_s is a function of sigma and q_s only, so shadow runs given --sigma reproduce it).
    eps_shared = epsilon(max(qs.values()), sigma, R, delta) if sigma > 0 else float("inf")
    per_site = sigma > 0 and cfg["dp"].get("per_site_personal_sigma", True)
    sig_p = {s: (min(sigma, sigma_for_epsilon(eps_shared, q, R, delta)) if per_site else sigma)
             for s, q in qs.items()}
    eps_sites = {s: (epsilon(q, sig_p[s], R, delta) if sigma > 0 else float("inf")) for s, q in qs.items()}
    print(f"sigma={sigma:.3f} personal sigma={ {k: round(v, 3) for k, v in sig_p.items()} } clip={clip} "
          f"q={qs} eps per site={eps_sites}")

    # ---- models
    dims_all = modality_dims(sites + ([holdout] if holdout else []))
    base = build_model(dims_all, cfg["model"], n_items=0)
    server_model = copy.deepcopy(base).to(device)
    clients = []
    for k, s in enumerate(sites):
        m = build_model(dims_all, cfg["model"], n_items=s.n_items,
                        n_cat=len(PHQ9_CATEGORIES) if s.task == "symptom_category" else 0)
        m.load_state_dict({k2: v for k2, v in base.state_dict().items()
                           if not k2.startswith(("head_sev", "head_item", "head_cat"))}, strict=False)
        clients.append(SiteClient(s, m, site_mods, dp, cfg["loss"], cfg["fl"]["personal_lr"],
                                  cfg["fl"]["ditto_mu"], cfg["fl"]["ditto_lr"], cfg["fl"]["ditto_steps"],
                                  device, seed=args.seed * 100 + k,
                                  personal_optim=cfg["fl"].get("personal_optim", "sgd"),
                                  personal_momentum=cfg["fl"].get("personal_momentum", 0.0),
                                  personal_decay=cfg["fl"].get("personal_decay", 0.05),
                                  head_max_norm=cfg["fl"].get("head_max_norm", 1.0),
                                  sigma_personal=sig_p[s.name]))
    shared_names = sorted({n for c in clients for n in c.shared_names})
    sparams = dict(server_model.named_parameters())
    server_opt = torch.optim.Adam([sparams[n] for n in shared_names], lr=cfg["fl"]["server_lr"])
    seeds = [int(x) for x in np.random.default_rng(args.seed).integers(1, 2**31, len(sites))]

    log = []
    t0 = time.time()
    phase = {"dp_rounds": 0.0, "secagg": 0.0, "server": 0.0, "ditto": 0.0, "eval": 0.0}

    def tick(key, t_start):
        if device.type == "cuda":
            torch.cuda.synchronize()
        phase[key] += time.time() - t_start
        return time.time()

    # parameters grouped by the set of sites that send them: one secure sum per group per round
    send_groups: dict[tuple, list[str]] = {}
    for n in shared_names:
        senders = tuple(c.site.name for c in clients
                        if n in c.shared_names or cfg["fl"]["aggregation"] == "fedavg")
        send_groups.setdefault(senders, []).append(n)

    for r in range(R):
        t_ph = time.time()
        gstate = {n: sparams[n].detach() for n in shared_names}
        sums, infos = {}, {}
        for c in clients:
            c.load_shared(gstate)
            s_sum, info = c.dp_round()
            if cfg["fl"]["aggregation"] == "fedavg":  # non-holders send pure noise so the sum stays private
                std = sigma * clip / math.sqrt(len(clients)) if sigma > 0 else 0.0
                for n in shared_names:
                    if n not in s_sum:
                        s_sum[n] = torch.randn_like(sparams[n]) * std
            sums[c.site.name], infos[c.site.name] = s_sum, info
        t_ph = tick("dp_rounds", t_ph)
        # secure aggregation: one masked sum per group of parameters sharing the same senders
        agg_input = {}
        for senders, group in send_groups.items():
            vecs = [torch.cat([sums[s][n].reshape(-1) for n in group]).double().cpu().numpy() for s in senders]
            total = torch.tensor(secure_sum(vecs, cfg["fl"]["secagg_scale"], r, seeds[: len(senders)]),
                                 device=device)
            off = 0
            for n in group:
                k = sparams[n].numel()
                tot_n = total[off:off + k].to(sparams[n].dtype).view_as(sparams[n])
                off += k
                # securely computed total on the first sender, zeros elsewhere, then average per block
                for i, s in enumerate(senders):
                    agg_input.setdefault(s, {})[n] = tot_n if i == 0 else torch.zeros_like(sparams[n])
        t_ph = tick("secagg", t_ph)
        avg = modality_aware_average(agg_input, site_mods if block_of is default_block_of else
                                     {s: set() for s in site_mods}, B, block_of=block_of)
        server_opt.zero_grad(set_to_none=True)
        for n in shared_names:
            sparams[n].grad = avg[n]
        server_opt.step()
        t_ph = tick("server", t_ph)
        for c in clients:
            c.ditto_round({n: sparams[n].detach() for n in shared_names})
        t_ph = tick("ditto", t_ph)
        if (r + 1) % cfg["fl"]["eval_every"] == 0 or r == R - 1:
            row = {"round": r + 1, "time_s": round(time.time() - t0, 1),
                   "phase_s": {k: round(v, 1) for k, v in phase.items()}}
            for c in clients:
                c.load_shared({n: sparams[n].detach() for n in shared_names})
                val = predict_participants(c.model, c.site.splits["val"], device)
                if c.site.task == "symptom_category":
                    yc = np.array([p.y_cat for p in c.site.splits["val"]])
                    row[c.site.name] = {"val_macro_f1_cat": category_macro_f1(yc, val["cat_probs"]),
                                        "median_grad_norm": infos[c.site.name]["median_grad_norm"]}
                else:
                    yv = np.array([p.y_bin for p in c.site.splits["val"]])
                    row[c.site.name] = {"val_auc": auc(yv, val["p1"]) if len(np.unique(yv)) == 2 else None,
                                        "median_grad_norm": infos[c.site.name]["median_grad_norm"]}
            log.append(row)
            print(json.dumps(row))
            tick("eval", t_ph)

    # ---- final evaluation
    results = {"config": cfg, "seed": args.seed, "data": args.data, "sigma": sigma, "clip": clip,
               "delta": delta, "rounds": R, "sampling_rates": qs, "epsilon_per_site": eps_sites,
               "epsilon_reported": max(eps_sites.values()),
               "protected_unit": {s.name: s.unit for s in sites},
               "training_log": log, "sites": {}}
    ev = cfg["eval"]
    # true-label probability of every LiRA target under the global-track model (black-box view)
    lira_preds = {}
    for c in clients:
        c.load_shared({n: sparams[n].detach() for n in shared_names})
        if c.site.name not in lira_pool:  # pooled baseline: no per-site LiRA targets
            continue
        pool = lira_pool[c.site.name]
        pr = predict_participants(c.model, pool, device)
        if c.site.task == "symptom_category":
            lira_preds[c.site.name] = {p.pid: float(pr["cat_probs"][i][p.y_cat]) for i, p in enumerate(pool)}
        else:
            p1 = pr["p1"]
            lira_preds[c.site.name] = {p.pid: float(p1[i] if p.y_bin == 1 else 1 - p1[i])
                                       for i, p in enumerate(pool)}
    if args.include:  # shadow run: predictions are all that is needed
        ev = {**ev, "n_boot": 50, "mc_samples": 0}
    screening = [c for c in clients if c.site.task == "screening"]
    for c in [c for c in clients if c.site.task == "symptom_category"]:
        c.load_shared({n: sparams[n].detach() for n in shared_names})
        results["sites"][c.site.name] = {"global": evaluate_category_site(c.model, c.site, device, ev["n_boot"])}
        # cross-lingual symptom transfer: this site's symptom head, applied to transcripts of sites with items
        for t in [t for t in screening if t.site.n_items]:
            results.setdefault("cross_lingual_symptoms", {})[f"{c.site.name}->{t.site.name}"] = \
                symptom_transfer(c.model, t.site, device)
    for c in screening:
        c.load_shared({n: sparams[n].detach() for n in shared_names})
        if pooled_from is not None and c.site.name == "pooled":  # centralised baseline: score each original site
            for s0 in pooled_from:
                results["sites"][s0.name] = {"global": evaluate_site(c.model, s0, device, ev["alphas"], 0, ev["n_boot"])}
                results["sites"][s0.name]["global"].pop("severity", None)  # not trained when pooling
            continue
        results["sites"][c.site.name] = {
            "global": evaluate_site(c.model, c.site, device, ev["alphas"], ev["mc_samples"], ev["n_boot"],
                                    missing_modality=ev.get("missing_modality", True) and not args.include)}
        if c.ditto is not None:
            results["sites"][c.site.name]["ditto"] = evaluate_site(c.ditto, c.site, device, ev["alphas"], 0, ev["n_boot"])
    # ---- site-fingerprint audit (Sec. 5.7): site decodability and the site shortcut
    if ev.get("site_audit", True) and len(screening) >= 2 and not args.include:
        audit = {}
        # (a) as deployed: each site's global-track model on its own test split
        dep_z, scores, prev = {}, {}, {}
        for c in screening:
            c.load_shared({n: sparams[n].detach() for n in shared_names})
            pr = predict_participants(c.model, c.site.splits["test"], device)
            dep_z[c.site.name] = pr["z"]
            scores[c.site.name] = (np.array([p.y_bin for p in c.site.splits["test"]]), pr["p1"])
            prev[c.site.name] = float(np.mean([p.y_bin for p in c.site.splits["train"]]))
        audit["decodability_deployed"] = site_decodability(dep_z, seed=args.seed)
        # (b) controlled: one common model (shared params only) on the modalities every site holds,
        #     so modality availability cannot give the site away
        common = set.intersection(*[set(c.site.modalities) for c in screening])
        if common:
            cm = copy.deepcopy(base).to(device)
            cparams = dict(cm.named_parameters())
            with torch.no_grad():
                for n in shared_names:
                    cparams[n].copy_(sparams[n])
            ctrl_z = {}
            for c in screening:
                parts = c.site.splits["test"]
                for m in set(c.site.modalities) - common:
                    parts = drop_modality(parts, m)
                ctrl_z[c.site.name] = predict_participants(cm, parts, device)["z"]
            audit["common_modalities"] = sorted(common)
            audit["decodability_controlled"] = site_decodability(ctrl_z, seed=args.seed)
        audit["shortcut"] = shortcut_test(scores, prev, n_perm=ev.get("site_audit_perm", 1000), seed=args.seed)
        results["site_audit"] = audit
    # ---- federated vs local vs hybrid conformal calibration (global-track models, Sec. 4.5.1)
    fc = ev.get("fed_conformal", {})
    if fc and not args.include:
        preds = {}
        for c in screening:
            c.load_shared({n: sparams[n].detach() for n in shared_names})
            cal = predict_participants(c.model, c.site.splits["cal"], device)["p1"]
            te = predict_participants(c.model, c.site.splits["test"], device)["p1"]
            preds[c.site.name] = (cal, np.array([p.y_bin for p in c.site.splits["cal"]]),
                                  te, np.array([p.y_bin for p in c.site.splits["test"]]))
        out = {"tau": fc["tau"], "n_bins": fc["n_bins"], "beta": fc["beta"]}
        for a in ev["alphas"]:
            fed = FederatedMondrianConformal(a, fc["n_bins"], fc["tau"], fc["beta"], seed=args.seed,
                                             public_counts=fc.get("public_counts", True)).fit(
                {s: (v[0], v[1]) for s, v in preds.items()})
            out["epsilon_calibration"] = fed.epsilon(delta)
            out.setdefault("feasibility", {})[str(a)] = {"min_pooled_n": fed.min_pooled_n(),
                                                         "pooled_n_pos": fed.n_pooled[1],
                                                         "pooled_n_neg": fed.n_pooled[0]}
            per = {}
            for s, (pc, yc, pt, yt) in preds.items():
                n_pos = int(yc.sum())
                fed_rep = conformal_report(fed.predict_sets(pt), yt)
                try:
                    loc_rep = conformal_report(MondrianConformal(a).fit(pc, yc).predict_sets(pt), yt)
                except ValueError as e:
                    loc_rep = {"error": str(e)}
                mode = hybrid_mode(n_pos, a)
                per[s] = {"n_cal_pos": n_pos, "alpha_min_local": alpha_min(n_pos), "hybrid_mode": mode,
                          "local": loc_rep, "federated": fed_rep,
                          "hybrid": loc_rep if mode == "local" else fed_rep}
            out[str(a)] = per
        results["federated_conformal"] = out
    if holdout is not None:
        # unseen site: shared parameters from the federation; its personal layers stay at initialisation
        hm = copy.deepcopy(base).to(device)
        hparams = dict(hm.named_parameters())
        with torch.no_grad():
            for n in shared_names:
                hparams[n].copy_(sparams[n])
        results["holdout"] = {"site": holdout.name, "global": evaluate_site(
            hm, holdout, device, ev["alphas"], 0, ev["n_boot"], missing_modality=False)}
        results["holdout"]["global"].pop("severity", None)  # severity head never trained for this site
    run = args.run_name or f"{args.data}_eps{target if target is not None else 'sigma' + str(sigma)}_seed{args.seed}"
    out_dir = os.path.join(cfg.get("results_dir", "results"), run)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    with open(os.path.join(out_dir, "lira_preds.json"), "w") as f:
        json.dump(lira_preds, f)
    torch.save({"server": server_model.state_dict(),
                "clients": {c.site.name: c.model.state_dict() for c in clients}}, os.path.join(out_dir, "models.pt"))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
