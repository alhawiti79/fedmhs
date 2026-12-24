"""Prepare the Maghraby & Ali Arabic tweet dataset as a FedMHS symptom_category site.

Source: "Modern Standard Arabic Mood Changing and Depression Dataset", Mendeley Data,
DOI 10.17632/myrb2gky8w.1, licence CC BY 4.0 (Maghraby & Ali, Data in Brief 41:107999, 2022).
File: final_dataset.csv with columns `tweet`, `category` (one of nine PHQ-9 symptom categories).

What this site is, and is not:
  - one record = one tweet (median 6 words); there is NO user id, so DP protects records, not people
  - every tweet expresses a symptom; there is NO non-depressed class, so the site has no screening task
  - labels come from tweet content, not from a clinical assessment

Cleaning (clean_maghraby): lower-case and map labels to PHQ-9 item order, drop empty labels,
drop exact-duplicate tweets (and every copy of a tweet that carries conflicting labels) BEFORE
splitting, so no tweet appears in two splits.

    python scripts/prepare_arabic_tweets.py --csv final_dataset.csv --out data/features --site arabic_tw
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedmhs.data import MAGHRABY_LABELS, assign_splits


def clean_maghraby(rows: list[dict]) -> tuple[list[tuple[str, int]], dict]:
    """rows: dicts with 'tweet' and 'category'. Returns ([(text, cat)], report)."""
    report = {"raw": len(rows), "empty_label": 0, "unknown_label": 0, "empty_text": 0,
              "duplicate_copies_dropped": 0, "conflicting_texts_dropped": 0}
    by_text: dict[str, set[int]] = {}
    counts: dict[str, int] = {}
    for r in rows:
        text = " ".join(str(r.get("tweet", "")).split())
        lab = str(r.get("category", "")).strip().lower()
        if not lab or lab == "nan":
            report["empty_label"] += 1
            continue
        if lab not in MAGHRABY_LABELS:
            report["unknown_label"] += 1
            continue
        if not text:
            report["empty_text"] += 1
            continue
        by_text.setdefault(text, set()).add(MAGHRABY_LABELS[lab])
        counts[text] = counts.get(text, 0) + 1
    out = []
    for text, labs in by_text.items():
        if len(labs) > 1:
            report["conflicting_texts_dropped"] += 1
            continue
        report["duplicate_copies_dropped"] += counts[text] - 1
        out.append((text, next(iter(labs))))
    report["kept"] = len(out)
    return out, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--site", default="arabic_tw")
    ap.add_argument("--text-model", default="xlm-roberta-base", help="must match the other sites' text encoder")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data, report = clean_maghraby(rows)
    print("cleaning:", report)

    pids = [f"{args.site}_{i:05d}" for i in range(len(data))]
    split_of = assign_splits(pids, np.array([c for _, c in data]), seed=args.seed)

    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.text_model)
    enc = AutoModel.from_pretrained(args.text_model).to(device).eval()

    site_dir = os.path.join(args.out, args.site)
    os.makedirs(site_dir, exist_ok=True)
    with torch.no_grad():
        for pid, (text, _) in zip(pids, data):
            t = tok(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            h = enc(**t).last_hidden_state[0].cpu().numpy().astype(np.float16)
            np.savez_compressed(os.path.join(site_dir, f"{pid}.npz"), seg0_text=h)
    with open(os.path.join(site_dir, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pid", "split", "cat"])
        for pid, (_, cat) in zip(pids, data):
            w.writerow([pid, split_of[pid], cat])
    print("wrote", len(pids), "records to", site_dir)


if __name__ == "__main__":
    main()
