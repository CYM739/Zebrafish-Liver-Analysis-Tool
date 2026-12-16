"""Compare he-qupath and he-cpsam on PanNuke liver tiles (folders from datasets.py pannuke).
For training on several public datasets and testing across them see cross_dataset.py.

1. Nucleus detection vs ground truth (IoU >= 0.5): precision, recall, F1 for each fold; with --qupath, also the
   real QuPath 0.5.0 outputs (<stem>_nuclei.tif, from scripts/he/qupath/detect.groovy) and the agreement of the
   Python port with them.
2. Classification: train on all folds but the last, test on the last (PanNuke's own split). Per-class recall
   and precision on matched cells, and per-tile TIL counts vs ground truth.

Usage: python scripts/he/benchmark.py <out_dir> <fold dir> <fold dir> <fold dir> [--qupath <dir> <dir> <dir>]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tilesets  # noqa: E402
from train_classifier import fit, stack  # noqa: E402

PROFILES = ("he-qupath", "he-cpsam")


def prf(tp, n_gt, n_pred):
    p, r = tp / max(n_pred, 1), tp / max(n_gt, 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3),
            "n_gt": int(n_gt), "n_pred": int(n_pred)}


def real_qupath(folds, qdirs):
    """Detection scores of QuPath's own label images, and agreement of the he-qupath port with them."""
    import tifffile
    from config import profile_config
    from profiles.he.run import detect
    cfg = profile_config("he-qupath", "he")
    s = np.zeros(6)
    for fold, qdir in zip(folds, qdirs):
        for p, img, gt, _ in tilesets.tiles(fold):
            q = tifffile.imread(Path(qdir) / f"{p.stem}_nuclei.tif").astype(np.int32)
            port = detect(img, tilesets.meta(fold)["pixel_um"], "qupath", cfg)[0]
            a, ng, nq = tilesets.match(gt, q)
            b, nq2, npt = tilesets.match(q, port)
            s += [len(a), ng, nq, len(b), nq2, npt]
    return {"qupath_vs_gt": prf(*s[:3]), "port_vs_qupath": prf(*s[3:])}


def main(out, folds, qdirs):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    report = {}
    for profile in PROFILES:
        data = [tilesets.build(profile, f, out / f"cache_{profile}_{Path(f).name}.npz") for f in folds]
        det = prf(sum(d["tp"].sum() for d in data), sum(d["gt_n"].sum() for d in data),
                  sum(d["n_pred"].sum() for d in data))
        det["sec_per_tile"] = round(float(np.mean([d["sec_per_tile"] for d in data])), 3)
        tr, te = data[:-1], data[-1]
        rf = fit(*stack(tr))
        pred = rf.predict(te["X"])
        lab = te["y"] >= 0
        k = len(tilesets.CLASSES)
        cm = np.zeros((k, k), int)
        np.add.at(cm, (te["y"][lab], pred[lab]), 1)
        pred_til = np.bincount(te["tile"][pred == 1], minlength=len(te["gt_til"]))
        report[profile] = {
            "detection": det,
            "classification_test_fold": {
                "confusion_rows_true_cols_pred": cm.tolist(), "classes": tilesets.CLASSES,
                "recall": dict(zip(tilesets.CLASSES, (cm.diagonal() / np.maximum(cm.sum(1), 1)).round(3).tolist())),
                "precision": dict(zip(tilesets.CLASSES, (cm.diagonal() / np.maximum(cm.sum(0), 1)).round(3).tolist()))},
            "til_per_tile_test_fold": {
                "pearson_r": round(float(np.corrcoef(pred_til, te["gt_til"])[0, 1]), 3),
                "mean_abs_error": round(float(np.abs(pred_til - te["gt_til"]).mean()), 2),
                "total_pred": int(pred_til.sum()), "total_gt": int(te["gt_til"].sum())},
        }
    if qdirs:
        report["real_qupath"] = real_qupath(folds, qdirs)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    args = sys.argv[1:]
    q = args.index("--qupath") if "--qupath" in args else len(args)
    if q < 2:
        sys.exit(__doc__)
    main(args[0], args[1:q], args[q + 1:])
