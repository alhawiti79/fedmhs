"""Turn raw corpora into the features-mode layout read by fedmhs.data.load_site_features.

Input per site: two CSVs you prepare once from the corpus files.
  participants.csv : pid, y_bin, y_sev, [split], [item_1..item_J], [demo_<field> ...]
                     split in {train,val,cal,test}; if absent, a stratified 60/10/15/15 split is drawn.
                     DAIC-WOZ: put the official train/dev/test here and carve 'cal' out of dev.
  segments.csv     : pid, seg, text, audio_path, start_s, end_s, [visual_path]
                     one row per segment (e.g. consecutive participant turns grouped to ~30 s).
                     visual_path: OpenFace-style CSV/TXT with a 'timestamp' column; rows inside
                     [start_s, end_s] are kept. Interviewer speech must already be excluded.

Output: <out>/<site>/labels.csv and <out>/<site>/<pid>.npz with arrays seg{k}_{text|audio|visual}.

Encoders are FROZEN here (features mode): text = XLM-R last hidden layer, audio = WavLM mean of
all hidden layers; both are average-pooled to at most --max-frames time steps. Visual = the
numeric OpenFace columns (action units, gaze, pose), excluding frame/timestamp/confidence/success.

    python scripts/extract_features.py --site daic --participants daic_participants.csv \
        --segments daic_segments.csv --modalities text audio visual --out data/features

Check the visual column filter against your corpus files: DAIC-WOZ ships CLNF/OpenFace
feature files whose exact column names should be confirmed before running.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedmhs.data import assign_splits

DROP_VISUAL = ("frame", "timestamp", "confidence", "success", "face_id")


def pool_time(x: np.ndarray, max_frames: int) -> np.ndarray:
    if len(x) <= max_frames:
        return x
    edges = np.linspace(0, len(x), max_frames + 1).astype(int)
    return np.stack([x[a:b].mean(0) for a, b in zip(edges[:-1], edges[1:])])


class TextEncoder:
    def __init__(self, name, device):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()

    def __call__(self, text: str) -> np.ndarray:
        with self.torch.no_grad():
            enc = self.tok(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            return self.model(**enc).last_hidden_state[0].cpu().numpy()


class AudioEncoder:
    def __init__(self, name, device):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        self.torch, self.device = torch, device
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, output_hidden_states=True).to(device).eval()

    def __call__(self, wav: np.ndarray, window_s: float = 30.0) -> np.ndarray:
        """Frame features for the whole recording, encoded in 30 s windows (memory is quadratic in length)."""
        step = int(window_s * 16000)
        out = []
        with self.torch.no_grad():
            for a in range(0, max(len(wav), 1), step):
                chunk = wav[a:a + step]
                if len(chunk) < 400:  # shorter than one WavLM frame
                    continue
                enc = self.fe(chunk, sampling_rate=16000, return_tensors="pt").to(self.device)
                hs = self.model(**enc).hidden_states
                out.append(self.torch.stack(hs, 0).mean(0)[0].cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((1, self.model.config.hidden_size), np.float32)


def load_wav(path, start, end):
    import soundfile as sf
    info = sf.info(path)
    a, b = int(start * info.samplerate), int(end * info.samplerate)
    wav, sr = sf.read(path, start=a, stop=b, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    return wav


_visual_cache: dict = {}


def load_visual(path, start, end):
    import pandas as pd
    if path not in _visual_cache:
        df = pd.read_csv(path, sep=None, engine="python")
        df.columns = [c.strip() for c in df.columns]
        _visual_cache.clear()
        _visual_cache[path] = df
    df = _visual_cache[path]
    seg = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
    if "success" in seg.columns:
        seg = seg[seg["success"] == 1]
    cols = [c for c in seg.columns if not any(c.lower().startswith(d) for d in DROP_VISUAL)
            and np.issubdtype(seg[c].dtype, np.number)]
    return seg[cols].to_numpy(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--participants", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--modalities", nargs="+", default=["text", "audio", "visual"])
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--text-model", default="xlm-roberta-base")
    ap.add_argument("--audio-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--silence-q", type=float, default=0.15,
                    help="also store each participant's mean audio feature over its quietest frames "
                         "(this energy quantile) as 'sil_audio', for silence-centred training [60]; 0 = off")
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc_t = TextEncoder(args.text_model, device) if "text" in args.modalities else None
    enc_a = AudioEncoder(args.audio_model, device) if "audio" in args.modalities else None

    parts = list(csv.DictReader(open(args.participants)))
    if not parts[0].get("split"):
        split_of = assign_splits([p["pid"] for p in parts], np.array([int(p["y_bin"]) for p in parts]), seed=args.seed)
        for p in parts:
            p["split"] = split_of[p["pid"]]
    segs: dict[str, list[dict]] = {}
    for row in csv.DictReader(open(args.segments)):
        segs.setdefault(row["pid"], []).append(row)

    site_dir = os.path.join(args.out, args.site)
    os.makedirs(site_dir, exist_ok=True)
    for p in parts:
        arrays = {}
        sil_feats, sil_energy = [], []
        for k, s in enumerate(sorted(segs.get(p["pid"], []), key=lambda r: float(r["start_s"]))):
            start, end = float(s["start_s"]), float(s["end_s"])
            if enc_t is not None and s.get("text", "").strip():
                arrays[f"seg{k}_text"] = pool_time(enc_t(s["text"]), args.max_frames).astype(np.float16)
            if enc_a is not None and s.get("audio_path"):
                wav = load_wav(s["audio_path"], start, end)
                feats = enc_a(wav)
                arrays[f"seg{k}_audio"] = pool_time(feats, args.max_frames).astype(np.float16)
                if args.silence_q > 0:  # frame energy on WavLM's 20 ms grid
                    n = min(len(feats), len(wav) // 320)
                    if n > 0:
                        e = np.log((wav[: n * 320].reshape(n, 320) ** 2).mean(1) + 1e-10)
                        sil_feats.append(feats[:n])
                        sil_energy.append(e)
            if "visual" in args.modalities and s.get("visual_path"):
                v = load_visual(s["visual_path"], start, end)
                if len(v):
                    arrays[f"seg{k}_visual"] = pool_time(v, args.max_frames).astype(np.float16)
        if sil_feats:
            F, E = np.concatenate(sil_feats), np.concatenate(sil_energy)
            arrays["sil_audio"] = F[E <= np.quantile(E, args.silence_q)].mean(0, keepdims=True).astype(np.float16)
        np.savez_compressed(os.path.join(site_dir, f"{p['pid']}.npz"), **arrays)
        print(p["pid"], len(arrays), "arrays")
    with open(os.path.join(site_dir, "labels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(parts[0].keys()))
        w.writeheader()
        w.writerows(parts)


if __name__ == "__main__":
    main()
