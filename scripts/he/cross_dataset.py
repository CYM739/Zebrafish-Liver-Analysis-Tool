"""Does training the H&E classifier on more public datasets help, and does it carry over to unseen tissue?

For he-qupath and he-cpsam:
  1. Detection vs ground truth on every tile folder with true outlines (precision / recall / F1 at IoU 0.5).
  2. PanNuke liver test fold (the last liver folder), classifier trained on
       liver    the other liver folders (the paper-style baseline),
       +public  the other liver folders and every public set,
       public   the public sets only (no liver at all: closest to a new tissue such as zebrafish liver).
  3. Leave one dataset out: train on every other folder (all liver folds included), test on the held-out set.
Scores: per-class recall and precision, macro F1, and (liver) per-tile TIL count correlation and error.

Usage: python scripts/he/cross_dataset.py <out dir> liver=<dir>,<dir>,<dir> <name>=<dir> [<name>=<dir> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tilesets  # noqa: E402
from train_classifier import cache_path, fit, stack  # noqa: E402

PROFILES = ("he-qupath", "he-cpsam")
K = len(tilesets.CLASSES)


def prf(tp, n_gt, n_pred):
    p, r = tp / max(n_pred, 1), tp / max(n_gt, 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3)}


def scores(rf, te):
    lab = te["y"] >= 0
    pred = rf.predict(te["X"]) if len(te["X"]) else np.zeros(0, int)
    cm = np.zeros((K, K), int)
    np.add.at(cm, (te["y"][lab], pred[lab]), 1)
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
    pre = cm.diagonal() / np.maximum(cm.sum(0), 1)
    f1 = 2 * rec * pre / np.maximum(rec + pre, 1e-9)
    present = cm.sum(1) > 0  # MoNuSAC has no stroma cells: leave that class out of its macro F1
    pred_til = np.bincount(te["tile"][pred == 1], minlength=len(te["gt_til"]))
    return {"n_cells": cm.sum(1).tolist(),
            "recall": dict(zip(tilesets.CLASSES, rec.round(3).tolist())),
            "precision": dict(zip(tilesets.CLASSES, pre.round(3).tolist())),
            "macro_f1": round(float(f1[present].mean()), 3),
            "til_per_tile_r": round(float(np.corrcoef(pred_til, te["gt_til"])[0, 1]), 3),
            "til_per_tile_mae": round(float(np.abs(pred_til - te["gt_til"]).mean()), 2),
            "til_total_pred_vs_gt": [int(pred_til.sum()), int(te["gt_til"].sum())]}


def main(out, sets, cache):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    report = {}
    for profile in PROFILES:
        data = {n: [tilesets.build(profile, f, cache_path(cache, profile, f)) for f in fs] for n, fs in sets.items()}
        r = report[profile] = {"detection": {}, "liver_test_fold": {}, "leave_one_dataset_out": {}}
        for n, ds in data.items():
            if all(str(d["match"]) == "iou" for d in ds):
                r["detection"][n] = prf(*(sum(int(d[k].sum()) for d in ds) for k in ("tp", "gt_n", "n_pred")))
        liver, public = data["liver"], [d for n, ds in data.items() if n != "liver" for d in ds]
        for name, train in (("liver", liver[:-1]), ("+public", liver[:-1] + public), ("public", public)):
            r["liver_test_fold"][name] = scores(fit(*stack(train)), liver[-1])
            print(profile, "liver", name, r["liver_test_fold"][name], flush=True)
        for n in data:
            if n == "liver":
                continue
            train = [d for m, ds in data.items() if m != n for d in ds]
            te = data[n][0]
            r["leave_one_dataset_out"][n] = scores(fit(*stack(train)), te)
            print(profile, "held out", n, r["leave_one_dataset_out"][n], flush=True)
        (out / "cross_dataset.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    args = sys.argv[1:]
    cache = None
    if "--cache" in args:
        i = args.index("--cache"); cache = args[i + 1]; del args[i:i + 2]
    sets = dict(a.split("=", 1) for a in args[1:])
    if len(args) < 3 or "liver" not in sets:
        sys.exit(__doc__)
    main(args[0], {n: v.split(",") for n, v in sets.items()}, cache or Path(args[0]) / "cache")
