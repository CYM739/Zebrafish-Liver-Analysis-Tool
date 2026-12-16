"""Train the H&E cell classifier of one profile (he-qupath or he-cpsam) on tile folders (see datasets.py) and
save it where the profile looks for it (config.yaml `classifier`, in models/).

Random forest with the paper's QuPath/OpenCV RTrees settings (100 trees, max depth 25, min 5 samples to split,
10 features tried per split). Training cells are the detected nuclei matched to a ground-truth nucleus, labelled
with its class (tilesets.CLASSES).

Usage: python scripts/he/train_classifier.py <profile> <tiles dir> [<tiles dir> ...] [--cache <dir>]
       e.g. he-qupath C:/datasets/tiles/pannuke_liver_fold1 C:/datasets/tiles/conic ...
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tilesets  # noqa: E402  (also puts the repo root on sys.path)

RF = dict(n_estimators=100, max_depth=25, min_samples_split=5, max_features=10)


def fit(X, y, weight=None):
    from sklearn.ensemble import RandomForestClassifier
    m = y >= 0
    return RandomForestClassifier(random_state=0, n_jobs=-1, **RF).fit(
        X[m], y[m], sample_weight=None if weight is None else weight[m])


CAP = 30000  # labelled training cells kept per tile folder


def stack(parts, cap=CAP, seed=0):
    """Labelled cells of several tile folders, at most `cap` from each (random), with per-cell weights so that
    each folder counts as much as the others in total: without them the largest set (CoNIC has ~200 times more
    cells than PanNuke liver) would decide the whole forest."""
    rng = np.random.default_rng(seed)
    X, y, w = [], [], []
    for d in parts:
        idx = np.flatnonzero(d["y"] >= 0)
        if len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        X.append(d["X"][idx]); y.append(d["y"][idx]); w.append(np.full(len(idx), 1.0 / max(len(idx), 1)))
    w = np.concatenate(w)
    return np.concatenate(X), np.concatenate(y), w * len(w) / w.sum()


def cache_path(cache, profile, folder):
    return Path(cache) / f"{profile}_{Path(folder).name}.npz" if cache else None


def main(profile, folders, cache=None):
    import joblib
    from config import profile_config
    from profiles.he.run import MODELS_DIR
    data = [tilesets.build(profile, f, cache_path(cache, profile, f)) for f in folders]
    X, y, w = stack(data)
    rf = fit(X, y, w)
    out = MODELS_DIR / profile_config(profile, "he")["classifier"]
    out.parent.mkdir(parents=True, exist_ok=True)
    k = len(tilesets.CLASSES)
    per_set = {Path(f).name: dict(zip(tilesets.CLASSES, np.bincount(d["y"][d["y"] >= 0], minlength=k).tolist()))
               for f, d in zip(folders, data)}
    licences = sorted({tilesets.meta(f)["licence"] for f in folders})
    joblib.dump({"model": rf, "features": [str(n) for n in data[0]["names"]], "classes": tilesets.CLASSES,
                 "info": {"profile": profile, "trained": str(date.today()), "data": [str(f) for f in folders],
                          "cells_per_class": per_set, "licences": licences,
                          "note": "non-commercial use only" if any("NC" in v for v in licences) else ""}}, out)
    print(f"saved {out}: training cells {per_set}")


if __name__ == "__main__":
    args = sys.argv[1:]
    cache = None
    if "--cache" in args:
        i = args.index("--cache"); cache = args[i + 1]; del args[i:i + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    main(args[0], args[1:], cache)
