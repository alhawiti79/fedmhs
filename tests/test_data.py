"""Tests for the data layer (NumPy only)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fedmhs.data import (SPLITS, assign_splits, dirichlet_subsites, standardize_site,
                            synthetic_consortium)


def test_consortium_shapes():
    sites = synthetic_consortium(seed=0, n=120)
    assert [s.name for s in sites] == ["mmda", "mmpsy", "daic"]
    mmpsy = sites[1]
    assert all("visual" not in seg for p in mmpsy.splits["train"] for seg in p.segments)
    assert sites[2].n_items == 8 and sites[2].splits["train"][0].y_items.shape == (8,)


def test_splits_are_participant_level_and_disjoint():
    for s in synthetic_consortium(seed=1, n=150):
        ids = [p.pid for sp in SPLITS for p in s.splits[sp]]
        assert len(ids) == len(set(ids))
        assert all(len(s.splits[sp]) > 0 for sp in SPLITS)


def test_assign_splits_stratified():
    y = np.array([0] * 700 + [1] * 300)
    pids = [str(i) for i in range(1000)]
    sp = assign_splits(pids, y)
    for cls, n in ((0, 700), (1, 300)):
        train = sum(1 for i in range(1000) if y[i] == cls and sp[pids[i]] == "train")
        assert abs(train / n - 0.60) < 0.01


def test_standardize_uses_train_only():
    site = synthetic_consortium(seed=2, n=150)[0]
    standardize_site(site)
    x = np.concatenate([seg["audio"] for p in site.splits["train"] for seg in p.segments])
    assert np.allclose(x.mean(0), 0, atol=1e-4) and np.allclose(x.std(0), 1, atol=1e-3)


def test_dirichlet_subsites_partition():
    site = synthetic_consortium(seed=3, n=200)[0]
    subs = dirichlet_subsites(site, 4, beta=0.5)
    for sp in SPLITS:
        assert sum(len(s.splits[sp]) for s in subs) == len(site.splits[sp])


def test_clean_maghraby_rules():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from prepare_arabic_tweets import clean_maghraby
    rows = [
        {"tweet": "مشتت", "category": "Diminished ability to think or concentrate"},
        {"tweet": "مشتت ", "category": "diminished ability to think or concentrate"},  # duplicate, label case
        {"tweet": "تعبان", "category": "loss of energy"},
        {"tweet": "تعبان", "category": "low mood"},                                      # conflicting labels
        {"tweet": "x", "category": ""},                                                  # empty label
        {"tweet": "ما انام", "category": "sleep disorder"},
    ]
    data, rep = clean_maghraby(rows)
    assert sorted(data) == sorted([("مشتت", 6), ("ما انام", 2)])
    assert rep["duplicate_copies_dropped"] == 1 and rep["conflicting_texts_dropped"] == 1 and rep["empty_label"] == 1


def test_synthetic_category_site():
    from fedmhs.data import PHQ9_CATEGORIES, synthetic_consortium
    sites = synthetic_consortium(seed=0, n=100, include_arabic=True)
    ar = sites[-1]
    assert ar.task == "symptom_category" and ar.unit == "record" and ar.modalities == {"text"}
    p = ar.splits["train"][0]
    assert p.y_bin == -1 and 0 <= p.y_cat < len(PHQ9_CATEGORIES) and list(p.segments[0]) == ["text"]
    # text width matches the other sites so one shared text encoder serves all
    assert p.segments[0]["text"].shape[1] == sites[0].splits["train"][0].segments[0]["text"].shape[1]


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("ok", f.__name__)
    print(f"{len(fns)} tests passed")


def test_silence_center_loader(tmp_path):
    import csv
    from fedmhs.data import load_site_features
    os.makedirs(tmp_path / "a")
    rows = []
    for i in range(4):
        np.savez(tmp_path / "a" / f"p{i}.npz", seg0_audio=np.full((5, 4), 3, np.float16),
                 sil_audio=np.ones((1, 4), np.float16))
        rows.append({"pid": f"p{i}", "y_bin": i % 2, "y_sev": "nan", "split": "train"})
    with open(tmp_path / "a" / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    raw = load_site_features(str(tmp_path), "a", {"audio"}, "DIAG")
    cen = load_site_features(str(tmp_path), "a", {"audio"}, "DIAG", silence_center=True)
    assert np.allclose(raw.splits["train"][0].segments[0]["audio"], 3)
    assert np.allclose(cen.splits["train"][0].segments[0]["audio"], 2)
