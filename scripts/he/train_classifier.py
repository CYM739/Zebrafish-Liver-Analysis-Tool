"""Train the H&E cell classifier of one profile (he-qupath or he-cpsam) on PanNuke tiles and save it where the
profile looks for it (config.yaml `classifier`, in models/).

Random forest with the paper's QuPath/OpenCV RTrees settings (100 trees, max depth 25, min 5 samples to split,
10 features tried per split). Training cells are the detected nuclei that match a ground-truth nucleus
(IoU >= 0.5), labelled with its class (see pannuke.CLASSES).

Usage: python scripts/he/train_classifier.py <profile> <tiles dir> [<tiles dir> ...]
       e.g. he-qupath C:/datasets/PanNuke/liver_fold1 C:/datasets/PanNuke/liver_fold2 C:/datasets/PanNuke/liver_fold3
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pannuke  # noqa: E402  (also puts the repo root on sys.path)

RF = dict(n_estimators=100, max_depth=25, min_samples_split=5, max_features=10)


def fit(X, y):
    from sklearn.ensemble import RandomForestClassifier
    m = y >= 0
    return RandomForestClassifier(random_state=0, n_jobs=-1, **RF).fit(X[m], y[m])


def main(profile, folders):
    import joblib
    from config import profile_config
    from profiles.he.run import MODELS_DIR
    data = [pannuke.build(profile, f) for f in folders]
    X = np.concatenate([d["X"] for d in data]); y = np.concatenate([d["y"] for d in data])
    rf = fit(X, y)
    out = MODELS_DIR / profile_config(profile, "he")["classifier"]
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(y[y >= 0], minlength=len(pannuke.CLASSES)).tolist()
    joblib.dump({"model": rf, "features": [str(n) for n in data[0]["names"]], "classes": pannuke.CLASSES,
                 "info": {"profile": profile, "trained": str(date.today()), "data": [str(f) for f in folders],
                          "cells_per_class": dict(zip(pannuke.CLASSES, counts)),
                          "licence": "trained on PanNuke (CC BY-NC-SA 4.0): non-commercial use only"}}, out)
    print(f"saved {out}: {dict(zip(pannuke.CLASSES, counts))} training cells")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
