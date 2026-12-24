"""Androids Corpus (Tao, Esposito & Vinciarelli, Interspeech 2023) -> participants.csv + segments.csv
for scripts/extract_features.py. Interview task only (spontaneous speech), audio only.

Corpus layout (README.txt of the corpus):
  Interview-Task/audio/{HC,PT}/nn_XGmm_t.wav           full interviews, one per speaker (52 HC, 64 PT)
  Interview-Task/audio_clip/nn_XGmm_t/nn_XGmm_t_k.wav  874 clips over 116 speakers
  nn = id unique within a condition group; X = P (depression, diagnosed by psychiatrists) or C (control);
  G = gender; mm = age; t = education level 1-4 (X when not given). A speaker is identified by nn_X.

Labels: y_bin = 1 for P, 0 for C (clinical diagnosis; no severity score, so y_sev is NaN).
Segments: the corpus's own clips, in clip order.

    python scripts/prepare_androids.py --root data/androids/Androids-Corpus --out data/androids
    python scripts/extract_features.py --site androids --participants data/androids/participants.csv \
        --segments data/androids/segments.csv --modalities audio --out data/features

Terms of use (corpus README): academic, non-commercial research only; no redistribution.
"""
from __future__ import annotations

import argparse
import csv
import os
import re

NAME = re.compile(r"^(\d+)_([PC])([MF])(\d{2})_([0-9Xx])$")


def age_band(a: int) -> str:
    return "18-30" if a <= 30 else ("31-50" if a <= 50 else "51+")


def parse(stem: str):
    m = NAME.match(stem)
    if not m:
        return None
    nn, cond, g, age, edu = m.groups()
    return {"pid": f"{nn}_{cond}", "y_bin": 1 if cond == "P" else 0, "y_sev": "nan",
            "demo_gender": g, "demo_age_band": age_band(int(age)), "demo_education": edu.upper()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the Androids-Corpus directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import soundfile as sf

    clip_root = os.path.join(args.root, "Interview-Task", "audio_clip")
    parts, segs, skipped = {}, [], []
    for spk in sorted(os.listdir(clip_root)):
        d = os.path.join(clip_root, spk)
        if not os.path.isdir(d) or spk.startswith("."):
            continue
        info = parse(spk)
        if info is None:
            skipped.append(spk)
            continue
        clips = [f for f in os.listdir(d) if f.endswith(".wav") and not f.startswith("._")]
        clips.sort(key=lambda f: int(re.search(r"_(\d+)\.wav$", f).group(1)))
        if not clips:
            skipped.append(spk)
            continue
        parts[info["pid"]] = info
        for k, f in enumerate(clips):
            path = os.path.join(d, f)
            dur = sf.info(path).duration
            # every clip is read whole (start 0); rows are written in clip order and the sort is stable
            segs.append({"pid": info["pid"], "seg": k, "text": "", "audio_path": path,
                         "start_s": 0.0, "end_s": round(dur, 3), "order": k})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "participants.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "y_bin", "y_sev", "demo_gender", "demo_age_band", "demo_education"])
        w.writeheader()
        w.writerows(parts.values())
    with open(os.path.join(args.out, "segments.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "seg", "text", "audio_path", "start_s", "end_s", "order"])
        w.writeheader()
        w.writerows(segs)
    n_pt = sum(p["y_bin"] for p in parts.values())
    durs = [s["end_s"] for s in segs]
    print(f"speakers {len(parts)} (PT {n_pt}, HC {len(parts) - n_pt}); clips {len(segs)}; "
          f"clip s: median {sorted(durs)[len(durs) // 2]:.1f}, max {max(durs):.1f}; skipped {skipped}")


if __name__ == "__main__":
    main()
