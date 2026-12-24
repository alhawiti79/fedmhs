"""LiRA membership inference against a FedMHS configuration (online LiRA, Carlini et al. 2022).

1. Attacked model: one normal training run at the target epsilon (members = its training
   participants, non-members = its test participants).
2. N shadow runs with the SAME noise multiplier, each trained on a random half of the
   pooled train+test participants of every site (each target IN for exactly half).
3. Per-target Gaussians of logit(true-label probability) IN vs OUT -> likelihood ratio.
Reported: AUC and TPR at 0.1% / 1% FPR (participant level), pooled over sites and per site.

    python scripts/run_lira.py --config configs/default.yaml --target-eps 4 --n-shadow 16 --rounds 1000

Cost: N_shadow + 1 trainings. Report the number of shadows and rounds used.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from fedmhs.privacy.lira import lira_report, lira_scores, shadow_splits


def run(args, run_name, extra):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train_federated.py"), "--config", args.config,
           "--data", args.data, "--run-name", f"lira/{run_name}",
           "--set", f"results_dir={args.results_dir}"] + extra
    for kv in args.set:
        cmd += ["--set", kv]
    if args.rounds:
        cmd += ["--rounds", str(args.rounds)]
    subprocess.run(cmd, check=True)
    base = os.path.join(args.results_dir, "lira", run_name)
    return json.load(open(os.path.join(base, "lira_preds.json"))), json.load(open(os.path.join(base, "results.json")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", default="synthetic")
    ap.add_argument("--target-eps", type=float, default=float("inf"))
    ap.add_argument("--n-shadow", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--set", action="append", default=[], help="config overrides forwarded to every training run")
    args = ap.parse_args()
    out = os.path.join(args.results_dir, "lira")
    os.makedirs(out, exist_ok=True)

    # 1. attacked model
    tgt_preds, tgt_res = run(args, f"target_eps{args.target_eps}", ["--target-eps", str(args.target_eps)])
    sigma = tgt_res["sigma"]
    keys = [(s, pid) for s in sorted(tgt_preds) for pid in sorted(tgt_preds[s])]
    # members = participants in the attacked model's train split; the pool is train + test
    import yaml
    from scripts.train_federated import load_sites
    cfg = yaml.safe_load(open(args.config))
    sites = {s.name: s for s in load_sites(cfg, args.data, 0)}
    member = np.array([pid in {p.pid for p in sites[s].splits["train"]} for s, pid in keys])
    target_conf = np.array([tgt_preds[s][pid] for s, pid in keys])

    # 2. shadows
    keep = shadow_splits(len(keys), args.n_shadow, seed=1)
    shadow_conf = np.zeros((args.n_shadow, len(keys)))
    for k in range(args.n_shadow):
        manifest = os.path.join(out, f"shadow{k}_include.json")
        json.dump([list(keys[j]) for j in np.flatnonzero(keep[k])], open(manifest, "w"))
        preds, _ = run(args, f"shadow{k}", ["--include", manifest, "--sigma", str(sigma), "--seed", str(1000 + k)])
        shadow_conf[k] = [preds[s][pid] for s, pid in keys]

    # 3. score
    scores = lira_scores(shadow_conf, keep, target_conf, online=True)
    report = {"pooled": lira_report(member, scores), "sigma": sigma,
              "epsilon_reported": tgt_res["epsilon_reported"], "n_shadow": args.n_shadow,
              "rounds": tgt_res["rounds"], "per_site": {}}
    site_of = np.array([s for s, _ in keys])
    for s in sorted(set(site_of)):
        m = site_of == s
        if member[m].any() and (~member[m]).any():
            report["per_site"][s] = lira_report(member[m], scores[m])
    tag = "inf" if np.isinf(args.target_eps) else f"{args.target_eps:g}"  # matches run_all.sh names
    json.dump(report, open(os.path.join(out, f"lira_report_eps{tag}.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
