"""Participant-level data model, loaders and a synthetic generator (NumPy only).

Unit of everything (splits, DP sampling, clipping, metrics) = the PARTICIPANT.
A participant has several interview segments; each segment holds the inputs of
the modalities that participant's site collects.

Segment inputs
--------------
features mode (default):  {"text": (L, D_t) float32, "audio": (L, D_a), "visual": (L, D_v)}
    frozen-encoder hidden states / OpenFace features precomputed by
    scripts/extract_features.py. Missing modality = key absent.
raw mode (LoRA inside the encoders): {"text": str, "audio": (n_samples,) float32 at 16 kHz,
    "visual": (L, D_v) OpenFace features}

On-disk layout for a site (features mode), produced by extract_features.py:
    <root>/<site>/labels.csv       pid, split, y_bin, y_sev, [item_1..item_J], [demographic cols]
    <root>/<site>/<pid>.npz        arrays named  seg{k}_{modality}
Splits: train / val / cal / test, assigned per participant, never per segment.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

import numpy as np

# Maximum scale scores, used to normalise severity targets per site.
SCALE_MAX = {"DIAG": 1.0, "SDS": 100.0, "HAMD17": 52.0, "HAMA": 56.0, "PHQ9": 27.0, "PHQ8": 24.0, "GAD7": 21.0}
MODALITIES = ("text", "audio", "visual")
SPLITS = ("train", "val", "cal", "test")

# PHQ-9 symptom categories, in PHQ-9 item order (item j+1 <-> index j). Used by the Arabic tweet site.
PHQ9_CATEGORIES = (
    "anhedonia", "low mood", "sleep", "energy", "appetite/weight",
    "worthlessness", "concentration", "psychomotor", "suicidality",
)
# label strings in Maghraby & Ali (Data in Brief 2022), lower-cased
MAGHRABY_LABELS = {
    "losing interest or pleasure in activities": 0, "low mood": 1, "sleep disorder": 2, "loss of energy": 3,
    "weight disorder": 4, "feelings of worthlessness": 5, "diminished ability to think or concentrate": 6,
    "psychomotor agitation or retardation": 7, "suicidality": 8,
}


@dataclass
class Participant:
    pid: str
    site: str
    y_bin: int
    y_sev: float
    segments: list[dict]
    y_items: np.ndarray | None = None
    demographics: dict = field(default_factory=dict)
    y_cat: int | None = None  # PHQ-9 symptom category (symptom_category sites); y_bin = -1 there


@dataclass
class Site:
    name: str
    modalities: set[str]
    instrument: str
    splits: dict[str, list[Participant]]
    n_items: int = 0
    task: str = "screening"  # "screening" | "symptom_category"
    unit: str = "participant"  # privacy unit actually protected at this site ("participant" | "record")

    @property
    def sev_max(self) -> float:
        return SCALE_MAX[self.instrument]

    def n(self, split: str = "train") -> int:
        return len(self.splits[split])


# ---------------------------------------------------------------- loaders

def load_site_features(root: str, name: str, modalities: set[str], instrument: str,
                       silence_center: bool = False) -> Site:
    """Load a site written by scripts/extract_features.py.

    silence_center: subtract each participant's mean audio feature over its quietest frames
    ('sil_audio', written by extract_features --silence-q) from every audio frame, removing the
    recording-condition component that the silence audit detects (Sec. 5.7, [60]).
    """
    site_dir = os.path.join(root, name)
    splits: dict[str, list[Participant]] = {s: [] for s in SPLITS}
    n_items = 0
    with open(os.path.join(site_dir, "labels.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        item_cols = sorted([c for c in row if c.startswith("item_")], key=lambda c: int(c[5:]))
        items = None
        if item_cols and all(row[c] not in ("", "NA") for c in item_cols):
            items = np.array([float(row[c]) for c in item_cols], np.float32)
            n_items = len(item_cols)
        demo = {k[5:]: v for k, v in row.items() if k.startswith("demo_")}
        arrs = np.load(os.path.join(site_dir, f"{row['pid']}.npz"))
        segs: dict[int, dict] = {}
        sil = arrs["sil_audio"].astype(np.float32) if (silence_center and "sil_audio" in arrs.files) else None
        if silence_center and "audio" in modalities and sil is None:
            raise ValueError(f"{name}/{row['pid']}: no sil_audio; re-run extract_features.py with --silence-q > 0")
        for key in arrs.files:  # seg{k}_{modality}
            if not key.startswith("seg"):
                continue
            k, mod = key[3:].split("_", 1)
            if mod in modalities:
                x = arrs[key].astype(np.float32)
                if mod == "audio" and sil is not None:
                    x = x - sil
                segs.setdefault(int(k), {})[mod] = x
        p = Participant(
            pid=row["pid"], site=name, y_bin=int(row["y_bin"]), y_sev=float(row["y_sev"]),
            segments=[segs[k] for k in sorted(segs)], y_items=items, demographics=demo,
        )
        splits[row["split"]].append(p)
    return Site(name, set(modalities), instrument, splits, n_items)


def assign_splits(
    pids: list[str], y: np.ndarray, fracs=(0.60, 0.10, 0.15, 0.15), seed: int = 0
) -> dict[str, str]:
    """Stratified participant-level split into train/val/cal/test."""
    rng = np.random.default_rng(seed)
    out = {}
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        cuts = np.cumsum([int(round(f * len(idx))) for f in fracs[:-1]])
        for split, part in zip(SPLITS, np.split(idx, cuts)):
            for i in part:
                out[pids[i]] = split
    return out


def dirichlet_subsites(site: Site, n_sub: int, beta: float, seed: int = 0) -> list[Site]:
    """Split one corpus into n_sub sites by a Dirichlet(beta) draw per label (Sec. 3 of the paper).

    Each split (train/val/cal/test) is partitioned with the same per-class proportions,
    so every sub-site keeps its own calibration and test participants.
    """
    rng = np.random.default_rng(seed)
    props = {c: rng.dirichlet([beta] * n_sub) for c in (0, 1)}
    subs = [{s: [] for s in SPLITS} for _ in range(n_sub)]
    for split, parts in site.splits.items():
        for c in (0, 1):
            members = [p for p in parts if p.y_bin == c]
            rng.shuffle(members)
            cuts = (np.cumsum(props[c])[:-1] * len(members)).astype(int)
            for k, chunk in enumerate(np.split(np.arange(len(members)), cuts)):
                subs[k][split].extend(members[i] for i in chunk)
    return [
        Site(f"{site.name}_{k}", set(site.modalities), site.instrument, subs[k], site.n_items)
        for k in range(n_sub)
    ]


def standardize_site(site: Site, eps: float = 1e-6) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Z-score every feature-mode modality with mean/std from the site's TRAIN split only.

    Statistics stay at the site (never shared). Applied in place to all splits.
    Note: under DP these statistics are a non-private function of the training data; they
    are used only locally, and you may replace them with fixed public statistics if the
    site's released model must also be covered by the guarantee.
    """
    stats = {}
    for m in site.modalities:
        xs = [seg[m] for p in site.splits["train"] for seg in p.segments
              if m in seg and isinstance(seg[m], np.ndarray) and seg[m].ndim == 2]
        if not xs:
            continue
        cat = np.concatenate(xs, 0).astype(np.float64)
        mu, sd = cat.mean(0), cat.std(0) + eps
        stats[m] = (mu.astype(np.float32), sd.astype(np.float32))
        for parts in site.splits.values():
            for p in parts:
                for seg in p.segments:
                    if m in seg and isinstance(seg[m], np.ndarray) and seg[m].ndim == 2:
                        seg[m] = ((seg[m] - stats[m][0]) / stats[m][1]).astype(np.float32)
    return stats


# ---------------------------------------------------------------- synthetic

def synthetic_site(
    name: str,
    modalities: set[str],
    instrument: str,
    n_participants: int = 200,
    dims: dict[str, int] | None = None,
    n_items: int = 0,
    segs_per_participant: tuple[int, int] = (3, 8),
    seq_len: tuple[int, int] = (8, 24),
    signal: float = 0.8,
    prevalence: float = 0.3,
    seed: int = 0,
) -> Site:
    """Random features with a class signal, for smoke tests of the full pipeline.

    Each modality carries a weak label signal along a random direction, so a model
    that fuses modalities should beat any single one. Not a substitute for real data.
    """
    dims = dims or {"text": 32, "audio": 24, "visual": 16}
    rng = np.random.default_rng(seed)
    directions = {m: rng.normal(0, 1, dims[m]) / np.sqrt(dims[m]) for m in MODALITIES}
    y = (rng.random(n_participants) < prevalence).astype(int)
    pids = [f"{name}_{i:04d}" for i in range(n_participants)]
    split_of = assign_splits(pids, y, seed=seed)
    smax = SCALE_MAX[instrument]
    splits: dict[str, list[Participant]] = {s: [] for s in SPLITS}
    for i, pid in enumerate(pids):
        latent = rng.normal(0, 1) + 1.5 * y[i]
        sev = float(np.clip(smax * (0.25 + 0.15 * latent + rng.normal(0, 0.05)), 0, smax))
        items = None
        if n_items:
            w = rng.dirichlet(np.ones(n_items))
            items = (w * sev).astype(np.float32)
        segs = []
        for _ in range(rng.integers(*segs_per_participant)):
            seg = {}
            for m in modalities:
                L = int(rng.integers(*seq_len))
                x = rng.normal(0, 1, (L, dims[m])) + signal * latent * directions[m]
                seg[m] = x.astype(np.float32)
            segs.append(seg)
        demo = {"gender": rng.choice(["F", "M"]), "age_band": rng.choice(["18-30", "31-50", "51+"])}
        splits[split_of[pid]].append(
            Participant(pid, name, int(y[i]), sev, segs, items, demo)
        )
    return Site(name, set(modalities), instrument, splits, n_items)


def synthetic_category_site(name: str = "arabic_tw", n: int = 600, dim: int = 32, signal: float = 1.0,
                            seed: int = 0) -> Site:
    """Text-only site with one short segment per record and a 9-way PHQ-9 symptom category."""
    rng = np.random.default_rng(seed)
    protos = rng.normal(0, 1, (len(PHQ9_CATEGORIES), dim))
    cats = rng.integers(0, len(PHQ9_CATEGORIES), n)
    pids = [f"{name}_{i:05d}" for i in range(n)]
    split_of = assign_splits(pids, cats, seed=seed)
    splits: dict[str, list[Participant]] = {s: [] for s in SPLITS}
    for i, pid in enumerate(pids):
        L = int(rng.integers(3, 10))
        x = rng.normal(0, 1, (L, dim)) + signal * protos[cats[i]] / np.sqrt(dim) * 3
        splits[split_of[pid]].append(Participant(pid, name, -1, float("nan"), [{"text": x.astype(np.float32)}],
                                                 y_cat=int(cats[i])))
    return Site(name, {"text"}, "PHQ9", splits, 0, task="symptom_category", unit="record")


def load_category_site(root: str, name: str) -> Site:
    """Load a symptom_category site written by scripts/prepare_arabic_tweets.py."""
    site_dir = os.path.join(root, name)
    splits: dict[str, list[Participant]] = {s: [] for s in SPLITS}
    with open(os.path.join(site_dir, "labels.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            arrs = np.load(os.path.join(site_dir, f"{row['pid']}.npz"))
            seg = {"text": arrs["seg0_text"].astype(np.float32)}
            splits[row["split"]].append(Participant(row["pid"], name, -1, float("nan"), [seg],
                                                    y_cat=int(row["cat"])))
    return Site(name, {"text"}, "PHQ9", splits, 0, task="symptom_category", unit="record")


def synthetic_consortium(seed: int = 0, n: int = 200, include_arabic: bool = False) -> list[Site]:
    """Sites mirroring the paper's setting: modality sets, instruments and tasks differ."""
    sites = [
        # prevalence differs by site, as in the real consortium (clinic vs. community recruitment);
        # this is what makes a site shortcut possible, and what the site audit (Sec. 5.7) tests
        synthetic_site("mmda", {"text", "audio", "visual"}, "HAMD17", n, prevalence=0.45, seed=seed),
        synthetic_site("mmpsy", {"text", "audio"}, "PHQ9", n, prevalence=0.30, seed=seed + 1),
        synthetic_site("daic", {"text", "audio", "visual"}, "PHQ8", max(n // 2, 60), n_items=8,
                       prevalence=0.20, seed=seed + 2),
    ]
    if include_arabic:
        sites.append(synthetic_category_site("arabic_tw", n=3 * n, seed=seed + 3))
    return sites
