"""Build the paper's result tables from results/ (NumPy only; no PyTorch needed).

    python scripts/summarize.py --results results --out results/tables.md

Reads the run folders written by run_all.sh:
  main/eps{E}_seed{S}, ablation/{variant}_seed{S}, transfer/holdout_{site}_seed{S},
  lira/lira_report_eps{E}.json
Values are mean ± SD over seeds. DeLong tests compare seed-averaged participant predictions
(test splits are fixed across seeds for real data) and are Holm-corrected per table.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedmhs.metrics import delong_test, holm


def load_runs(results, group):
    runs = defaultdict(list)  # key (e.g. eps or variant) -> list of results dicts
    for path in sorted(glob.glob(os.path.join(results, group, "*", "results.json"))):
        name = os.path.basename(os.path.dirname(path))
        m = re.match(r"(.+)_seed(\d+)$", name)
        if not m:
            continue
        runs[m.group(1)].append(json.load(open(path)))
    return runs


def ms(vals, digits=3):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return "–"
    if all(np.isinf(v) for v in vals):
        return "∞"
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals, ddof=1):.{digits}f}"


def get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def eps_key(k):
    v = k.replace("eps", "")
    return float("inf") if v == "inf" else float(v)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def site_names(runs):
    for lst in runs.values():
        for r in lst:
            return sorted(r["sites"].keys())
    return []


def avg_preds(run_list, site, model="global"):
    """Seed-averaged p1 per participant id, plus labels."""
    acc, ys = defaultdict(list), {}
    for r in run_list:
        for pid, v in (get(r, "sites", site, model, "test_preds") or {}).items():
            acc[pid].append(v["p1"])
            ys[pid] = v["y"]
    return {pid: (ys[pid], float(np.mean(v))) for pid, v in acc.items()}


def referral_source(r, s, a):
    """Hybrid conformal result when available (usable for small sites), else local."""
    h = get(r, "federated_conformal", a, s, "hybrid")
    return h if h else get(r, "sites", s, "global", "conformal", a)


def price_of_privacy(main_runs, sites, eps_keys, out_png=None):
    """Review workload needed to keep the missed-case guarantee, as a function of epsilon.

    Returns table rows; optionally writes a line chart (review rate vs epsilon, one line per site).
    """
    alphas = sorted({a for lst in main_runs.values() for r in lst
                     for s in sites for a in (get(r, "sites", s, "global", "conformal") or {})}, key=float)
    rows, curves = [], {}
    base_key = "epsinf" if "epsinf" in main_runs else None
    for a in alphas:
        for s in sites:
            base = None
            if base_key:
                v = [get(referral_source(r, s, a) or {}, "review_rate") for r in main_runs[base_key]]
                v = [x for x in v if x is not None]
                base = float(np.mean(v)) if v else None
            for k in eps_keys:
                lst = main_runs[k]
                rev = [get(referral_source(r, s, a) or {}, "review_rate") for r in lst]
                mis = [get(referral_source(r, s, a) or {}, "missed_case_rate") for r in lst]
                rev_v = [x for x in rev if x is not None]
                extra = (100 * (np.mean(rev_v) - base)) if (base is not None and rev_v) else None
                rows.append([a, s, k.replace("eps", "ε="), ms(rev), ms(mis),
                             "–" if extra is None else f"{extra:+.1f}"])
                if rev_v:
                    curves.setdefault((a, s), []).append((eps_key(k), float(np.mean(rev_v))))
    if out_png and curves:
        _plot_price(curves, sites, out_png)
    return rows


def _plot_price(curves, sites, out_png, alpha_show="0.1"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    # categorical slots 1-4 of the validated default palette (fixed order, never cycled)
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    markers = ["o", "s", "^", "D"]  # secondary encoding: identity never by colour alone
    a = alpha_show if any(k[0] == alpha_show for k in curves) else sorted({k[0] for k in curves}, key=float)[0]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    finite = sorted({e for (aa, _), pts in curves.items() if aa == a for e, _ in pts if np.isfinite(e)})
    inf_x = (max(finite) * 2.5) if finite else 1.0
    ends = []
    for i, s in enumerate(sites):
        pts = sorted(curves.get((a, s), []), key=lambda t: t[0])
        if not pts:
            continue
        xs = [inf_x if not np.isfinite(e) else e for e, _ in pts]
        ys = [100 * y for _, y in pts]
        c = colors[i % len(colors)]
        ax.plot(xs, ys, color=c, lw=2, marker=markers[i % len(markers)], ms=6,
                markeredgecolor="white", markeredgewidth=1.5, label=s, solid_capstyle="round")
        ends.append([ys[-1], xs[-1], s])
    # direct labels at line ends, pushed apart so they never overlap
    ymax = max(100 * y for pts in curves.values() for _, y in pts)
    gap = 0.06 * max(ymax, 1)
    ends.sort()
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + gap)
    for y_lab, x_end, s in ends:
        ax.annotate(s, (x_end, y_lab), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color="#3d3d3d", annotation_clip=False)
    ax.set_xscale("log")
    ticks = finite + [inf_x]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in finite] + ["∞ (no DP)"])
    ax.minorticks_off()
    ax.set_xlabel("Participant-level privacy budget ε (log scale; smaller = stronger privacy)")
    ax.set_ylabel("Cases sent to clinician review (%)")
    ax.set_title(f"Price of privacy: review workload at a guaranteed missed-case rate ≤ {a}",
                 fontsize=10, loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors="#3d3d3d", labelsize=8)
    ax.set_ylim(bottom=0)
    # every line is named at its end, so no legend (identity also carried by marker shape)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    fig.savefig(out_png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/tables.md")
    ap.add_argument("--alpha", default="0.1", help="conformal level shown in the routing table")
    args = ap.parse_args()

    main_runs = load_runs(args.results, "main")
    abl_runs = load_runs(args.results, "ablation")
    tr_runs = load_runs(args.results, "transfer")
    sites = site_names(main_runs)
    eps_keys = sorted(main_runs, key=eps_key, reverse=True)
    md = ["# FedMHS results", "",
          f"Runs found: main {sum(map(len, main_runs.values()))}, ablation {sum(map(len, abl_runs.values()))}, "
          f"transfer {sum(map(len, tr_runs.values()))}. Mean ± SD over seeds.", ""]

    # ---- Table 6.1 screening
    md.append("## 6.1 Screening (depression, binary)\n")
    header = ["Model", "ε (reported)"] + [f"{s} {m}" for s in sites for m in ("F1", "AUC", "Sens@90%Spec")]
    rows = []
    for model in ("global", "ditto"):
        for k in eps_keys:
            lst = main_runs[k]
            if get(lst[0], "sites", sites[0], model) is None:
                continue
            row = [f"FedMHS {model}", ms([r["epsilon_reported"] for r in lst], 2)]
            for s in sites:
                for metric in ("macro_f1", "auc", "sens_at_90spec"):
                    row.append(ms([get(r, "sites", s, model, "screening", metric) for r in lst]))
            rows.append(row)
    md += [table(header, rows), ""]

    # ---- DeLong: each finite eps vs eps=inf (global model)
    if "epsinf" in main_runs:
        md.append("## AUC tests: each ε against no DP (DeLong on seed-averaged predictions, Holm-corrected)\n")
        pv, rows = {}, []
        for s in sites:
            ref = avg_preds(main_runs["epsinf"], s)
            for k in eps_keys:
                if k == "epsinf":
                    continue
                cur = avg_preds(main_runs[k], s)
                ids = sorted(set(ref) & set(cur))
                if len(ids) < 10:
                    continue
                y = np.array([ref[i][0] for i in ids])
                if len(np.unique(y)) < 2:
                    continue
                t = delong_test(y, np.array([cur[i][1] for i in ids]), np.array([ref[i][1] for i in ids]))
                key = f"{s}:{k}"
                pv[key] = t["p"]
                rows.append([s, k.replace("eps", "ε="), f"{t['auc_a']:.3f}", f"{t['auc_b']:.3f}",
                             f"{t['auc_a'] - t['auc_b']:+.3f}", f"{t['p']:.3g}", key])
        adj = holm(pv) if pv else {}
        rows = [r[:-1] + [f"{adj[r[-1]]:.3g}"] for r in rows]
        md += [table(["Site", "Setting", "AUC", "AUC no DP", "Δ", "p", "p (Holm)"], rows), ""]

    # ---- severity
    md.append("## Severity score (global model)\n")
    rows = []
    for k in eps_keys:
        for s in sites:
            lst = main_runs[k]
            rows.append([k.replace("eps", "ε="), s] + [ms([get(r, "sites", s, "global", "severity", m) for r in lst], 2)
                                                     for m in ("mae", "rmse", "ccc")])
    md += [table(["Setting", "Site", "MAE", "RMSE", "CCC"], rows), ""]

    # ---- Table 6.3 conformal
    md.append(f"## 6.3 Referral routing (global model)\n")
    rows = []
    for k in eps_keys:
        for s in sites:
            lst = main_runs[k]
            for a in sorted({a for r in lst for a in (get(r, "sites", s, "global", "conformal") or {})}, key=float):
                c = lambda m: ms([get(r, "sites", s, "global", "conformal", a, m) for r in lst])  # noqa: E731
                rows.append([k.replace("eps", "ε="), s, a,
                             ms([get(r, "sites", s, "global", "calibration_split", "n_pos") for r in lst], 0),
                             ms([get(r, "sites", s, "global", "calibration_split", "alpha_min_pos") for r in lst]),
                             c("coverage_pos"), c("coverage_neg"),
                             c("missed_case_rate"), c("review_rate"),
                             ms([get(r, "sites", s, "global", "ppxmda_threshold_routing", "missed_case_rate") for r in lst]),
                             ms([get(r, "sites", s, "global", "ppxmda_threshold_routing", "review_rate") for r in lst])])
    md += [table(["Setting", "Site", "α", "Cal. positives", "Smallest usable α", "Coverage +", "Coverage −", "Missed-case rate", "Review rate",
                  "Missed, PP-XMDA thresholds", "Review, PP-XMDA thresholds"], rows), ""]
    md.append("If α is below the smallest usable α, every positive gets the full set {0,1} (review rate near 1): "
              "the calibration split has too few positives for that α.\n")
    rows = [[k.replace("eps", "ε="), s, ms([get(r, "sites", s, "global", "screening", "ece") for r in main_runs[k]])]
            for k in eps_keys for s in sites]
    md += [table(["Setting", "Site", "ECE"], rows), ""]

    # ---- local vs federated vs hybrid calibration
    rows = []
    for k in eps_keys:
        lst = main_runs[k]
        fcs = [r.get("federated_conformal") for r in lst if r.get("federated_conformal")]
        if not fcs:
            continue
        for a in sorted({a for f in fcs for a in f if a[0].isdigit()}, key=float):
            for s in sites:
                g = lambda mode, m: ms([get(f, a, s, mode, m) for f in fcs])  # noqa: E731
                rows.append([k.replace("eps", "ε="), s, a, ms([get(f, a, s, "n_cal_pos") for f in fcs], 0),
                             fcs[0].get(a, {}).get(s, {}).get("hybrid_mode", "–"),
                             g("local", "missed_case_rate"), g("local", "review_rate"),
                             g("federated", "missed_case_rate"), g("federated", "review_rate"),
                             g("hybrid", "missed_case_rate"), g("hybrid", "review_rate")])
    if rows:
        eps_cal = next((r["federated_conformal"]["epsilon_calibration"] for lst in main_runs.values()
                        for r in lst if r.get("federated_conformal")), None)
        feas = next((r["federated_conformal"].get("feasibility") for lst in main_runs.values()
                     for r in lst if r.get("federated_conformal")), None) or {}
        feas_line = "; ".join(f"α={a}: pooled positives {v['pooled_n_pos']} vs needed {v['min_pooled_n']:.0f}"
                              for a, v in sorted(feas.items(), key=lambda kv: float(kv[0])))
        md += ["## 6.3b Local vs federated vs hybrid calibration\n",
               f"Feasibility of DP federated calibration: {feas_line}.\n" if feas_line else "",
               f"Federated calibration privacy: ε_cal = {eps_cal:.2f} (calibration participants are disjoint "
               "from training participants, so it composes in parallel with the training ε).\n" if eps_cal else "",
               table(["Setting", "Site", "α", "Cal. positives", "Hybrid uses", "Missed (local)", "Review (local)",
                      "Missed (federated)", "Review (federated)", "Missed (hybrid)", "Review (hybrid)"], rows), ""]

    # ---- Arabic symptom-category site and cross-lingual symptom transfer
    rows, rows_x = [], []
    for k in eps_keys:
        lst = main_runs[k]
        cat_sites = sorted({s for r in lst for s, v in r["sites"].items() if get(v, "global", "task") == "symptom_category"})
        for s in cat_sites:
            rows.append([k.replace("eps", "ε="), s,
                         ms([get(r, "sites", s, "global", "category", "accuracy") for r in lst]),
                         ms([get(r, "sites", s, "global", "category", "macro_f1") for r in lst]),
                         f"{1/9:.3f}"])
        pairs = sorted({pr for r in lst for pr in (r.get("cross_lingual_symptoms") or {})})
        for pr in pairs:
            rows_x.append([k.replace("eps", "ε="), pr,
                           ms([get(r, "cross_lingual_symptoms", pr, "mean_spearman") for r in lst]),
                           ms([get(r, "cross_lingual_symptoms", pr, "diag_minus_offdiag_spearman") for r in lst]),
                           ms([get(r, "cross_lingual_symptoms", pr, "n") for r in lst], 0)])
    if rows:
        md += ["## Arabic tweets: PHQ-9 symptom category (record-level DP)\n",
               table(["Setting", "Site", "Accuracy", "Macro-F1", "Chance macro-F1"], rows), ""]
    if rows_x:
        md += ["## Cross-lingual symptom transfer (Arabic symptom head → transcripts, Spearman with PHQ items)\n",
               "Mean ρ between P(category k) and the score of PHQ item k; 'matching minus other' > 0 means "
               "each category tracks its own item more than the others.\n",
               table(["Setting", "Source → target", "Mean ρ (matching item)", "Matching minus other ρ", "n"], rows_x), ""]

    # ---- price of privacy in referral workload
    png = os.path.join(os.path.dirname(args.out) or ".", "price_of_privacy.png")
    rows = price_of_privacy(main_runs, sites, eps_keys, out_png=png)
    if rows:
        md += ["## 6.3c Price of privacy in referral workload\n",
               "Review rate needed to keep the missed-case guarantee at each ε (hybrid calibration where "
               "available). 'Extra reviews' = additional cases per 100 screened relative to no DP. "
               f"Figure: `{os.path.basename(png)}`.\n",
               table(["α", "Site", "Setting", "Review rate", "Missed-case rate", "Extra reviews / 100 screened"], rows), ""]

    # ---- missing modality
    md.append("## 6.4a Modalities available at inference (global model, macro-F1)\n")
    rows = []
    for k in eps_keys:
        for s in sites:
            lst = main_runs[k]
            conds = sorted({c for r in lst for c in (get(r, "sites", s, "global", "missing_modality") or {})})
            full = ms([get(r, "sites", s, "global", "screening", "macro_f1") for r in lst])
            if conds:
                rows.append([k.replace("eps", "ε="), s, "all", full])
            for c in conds:
                rows.append([k.replace("eps", "ε="), s, c.replace("only_", ""),
                             ms([get(r, "sites", s, "global", "missing_modality", c, "macro_f1") for r in lst])])
    md += [table(["Setting", "Site", "Modalities used", "F1"], rows), ""]

    # ---- transfer
    if tr_runs:
        md.append("## 6.4b Leave-one-site-out transfer (global model on the unseen site)\n")
        rows = []
        for k in sorted(tr_runs):
            lst = tr_runs[k]
            rows.append([lst[0]["holdout"]["site"], ms([r["epsilon_reported"] for r in lst], 2),
                         ms([get(r, "holdout", "global", "screening", "macro_f1") for r in lst]),
                         ms([get(r, "holdout", "global", "screening", "auc") for r in lst]),
                         ms([get(r, "holdout", "global", "conformal", args.alpha, "missed_case_rate") for r in lst])])
        md += [table(["Held-out site", "ε", "F1", "AUC", f"Missed-case rate (α={args.alpha}, local calibration)"], rows), ""]

    # ---- subgroups and attribute inference
    md.append("## 6.4c Subgroups (global model)\n")
    rows = []
    for k in eps_keys:
        for s in sites:
            lst = main_runs[k]
            groups = sorted({g for r in lst for g in (get(r, "sites", s, "global", "subgroups") or {})})
            for g in groups:
                f = lambda m: ms([get(r, "sites", s, "global", "subgroups", g, m) for r in lst])  # noqa: E731
                rows.append([k.replace("eps", "ε="), s, g, f("n"), f("macro_f1"), f("fnr"), f("ece")])
    md += [table(["Setting", "Site", "Group", "n", "F1", "FNR", "ECE"], rows), ""]
    rows = []
    for k in eps_keys:
        for s in sites:
            lst = main_runs[k]
            for a in sorted({a for r in lst for a in (get(r, "sites", s, "global", "attribute_inference") or {})}):
                rows.append([k.replace("eps", "ε="), s, a,
                             ms([get(r, "sites", s, "global", "attribute_inference", a, "balanced_acc") for r in lst]),
                             ms([get(r, "sites", s, "global", "attribute_inference", a, "chance_balanced") for r in lst])])
    if rows:
        md += ["## Attribute inference from the fused representation\n",
               table(["Setting", "Site", "Attribute", "Balanced accuracy", "Chance"], rows), ""]

    # ---- baselines: local-only and centralised (Table 5.2)
    base_runs = load_runs(args.results, "baseline")
    if base_runs:
        md.append("## Baselines: local-only and centralised (AUC, mean ± SD over seeds)\n")
        rows = []
        for key in sorted(base_runs):
            lst = base_runs[key]
            if key.startswith("local_"):
                site = key[len("local_"):].rsplit("_eps", 1)[0]
                rows.append([key.rsplit("_eps", 1)[0], "ε=" + key.rsplit("_eps", 1)[1]] +
                            [ms([get(r, "sites", s, "global", "screening", "auc") for r in lst]) if s == site else ""
                             for s in sites])
            else:
                rows.append([key.rsplit("_eps", 1)[0], "ε=" + key.rsplit("_eps", 1)[1]] +
                            [ms([get(r, "sites", s, "global", "screening", "auc") for r in lst]) for s in sites])
        md += [table(["Baseline", "Setting"] + sites, rows), ""]

    # ---- site-fingerprint audit (Sec. 5.7)
    rows = []
    for k in eps_keys:
        lst = [r for r in main_runs[k] if "site_audit" in r]
        if not lst:
            continue
        A = lambda *p: ms([get(r, "site_audit", *p) for r in lst])
        rows.append([k.replace("eps", "ε="), A("decodability_deployed", "balanced_acc"),
                     A("decodability_controlled", "balanced_acc"), A("decodability_controlled", "chance_balanced"),
                     A("shortcut", "pooled_auc"), A("shortcut", "stratified_auc"), A("shortcut", "site_prior_auc"),
                     A("shortcut", "perm_null_95"), A("shortcut", "perm_p")])
    if rows:
        md += ["## 6.6 Site-fingerprint audit (site decodability and site shortcut)\n",
               table(["Setting", "Site probe (deployed)", "Site probe (shared modalities)", "Chance",
                      "Pooled AUC", "Stratified AUC", "Site-prior AUC", "Perm. null 95%", "Perm. p"], rows), ""]

    # ---- ablations
    if abl_runs:
        md.append("## 6.5 Ablations\n")
        abl_eps = None
        for lst in abl_runs.values():
            abl_eps = lst[0]["epsilon_reported"]
            break
        ref_key = min(eps_keys, key=lambda k: abs(eps_key(k) - abl_eps)) if eps_keys else None
        header = ["Variant"] + [f"{s} {m}" for s in sites for m in ("F1", "AUC", f"Missed (α={args.alpha})")]
        rows = []
        variants = ([("Full FedMHS", main_runs[ref_key])] if ref_key else []) + sorted(abl_runs.items())
        for name, lst in variants:
            row = [name]
            for s in sites:
                row += [ms([get(r, "sites", s, "global", "screening", "macro_f1") for r in lst]),
                        ms([get(r, "sites", s, "global", "screening", "auc") for r in lst]),
                        ms([get(r, "sites", s, "global", "conformal", args.alpha, "missed_case_rate") for r in lst])]
            rows.append(row)
        md += [table(header, rows), ""]

    # ---- LiRA
    reps = sorted(glob.glob(os.path.join(args.results, "lira", "lira_report_eps*.json")))
    if reps:
        md.append("## 6.2 Membership inference (LiRA, participant level)\n")
        rows = []
        for p in reps:
            r = json.load(open(p))
            rows.append([f"{r['epsilon_reported']:.2f}", f"{r['sigma']:.3f}", r["n_shadow"],
                         f"{r['pooled']['auc']:.3f}", f"{r['pooled']['tpr_at_0.1pct_fpr']:.4f}",
                         f"{r['pooled']['tpr_at_1pct_fpr']:.4f}", r["pooled"]["n_members"], r["pooled"]["n_nonmembers"]])
        md += [table(["ε", "σ", "Shadows", "AUC", "TPR@0.1%FPR", "TPR@1%FPR", "Members", "Non-members"], rows),
               "", "Chance level: TPR@0.1%FPR = 0.001, TPR@1%FPR = 0.01, AUC = 0.5.", ""]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
