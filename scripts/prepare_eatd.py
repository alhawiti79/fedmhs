"""EATD-Corpus (Shen, Yang & Lin, ICASSP 2022) -> participants.csv + segments.csv for extract_features.py.

Each volunteer folder holds three answers (positive / negative / neutral question), each as raw audio
({x}.wav), preprocessed audio ({x}_out.wav: denoised, silences removed) and a Chinese transcript ({x}.txt),
plus label.txt (raw SDS) and new_label.txt (index SDS = raw x 1.25; >= 53 means depressed for Chinese adults).

Labels: y_bin = 1 if index SDS >= 53, y_sev = index SDS (scale 25-100). Segments: the three answers.
Audio: the raw recordings by default, so that silence and recording conditions are kept for the site and
silence audits; --audio out uses the preprocessed files instead.

    python scripts/prepare_eatd.py --root data/eatd --out data/eatd_csv
    python scripts/extract_features.py --site eatd --participants data/eatd_csv/participants.csv \
        --segments data/eatd_csv/segments.csv --modalities text audio --out data/features
"""
from __future__ import annotations

import argparse
import csv
import os

ANSWERS = ("positive", "negative", "neutral")


def read_float(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return float(f.read().strip().split()[0])


def read_text(path):
    for enc in ("utf-8", "gbk", "utf-16"):
        try:
            with open(path, encoding=enc) as f:
                return " ".join(f.read().split())
        except (UnicodeDecodeError, UnicodeError):
            continue
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audio", choices=["raw", "out"], default="raw")
    ap.add_argument("--cutoff", type=float, default=53.0)
    args = ap.parse_args()
    import soundfile as sf

    parts, segs, skipped = [], [], []
    for dirpath, _, files in sorted(os.walk(args.root)):
        if "new_label.txt" not in files or "__MACOSX" in dirpath:
            continue
        rel = os.path.relpath(dirpath, args.root)
        pid = rel.replace(os.sep, "_")
        try:
            sds = read_float(os.path.join(dirpath, "new_label.txt"))
        except (ValueError, IndexError):
            skipped.append(pid)
            continue
        k = 0
        for a in ANSWERS:
            wav = os.path.join(dirpath, f"{a}.wav" if args.audio == "raw" else f"{a}_out.wav")
            txt = os.path.join(dirpath, f"{a}.txt")
            if not os.path.isfile(wav):
                continue
            try:
                dur = sf.info(wav).duration
            except RuntimeError:
                continue
            segs.append({"pid": pid, "seg": k, "text": read_text(txt) if os.path.isfile(txt) else "",
                         "audio_path": wav, "start_s": 0.0, "end_s": round(dur, 3)})
            k += 1
        if k == 0:
            skipped.append(pid)
            continue
        parts.append({"pid": pid, "y_bin": int(sds >= args.cutoff), "y_sev": sds,
                      "source_split": "train" if rel.lower().startswith("t") else "validation"})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "participants.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "y_bin", "y_sev", "source_split"])
        w.writeheader()
        w.writerows(parts)
    with open(os.path.join(args.out, "segments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "seg", "text", "audio_path", "start_s", "end_s"])
        w.writeheader()
        w.writerows(segs)
    n_pos = sum(p["y_bin"] for p in parts)
    print(f"participants {len(parts)} (depressed {n_pos}); segments {len(segs)}; "
          f"with text {sum(1 for s in segs if s['text'])}; skipped {skipped[:10]}")


if __name__ == "__main__":
    main()
