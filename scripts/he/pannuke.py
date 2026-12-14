"""PanNuke helpers for the H&E analysis: extract one tissue from the HuggingFace parquet folds, match predicted
nuclei to ground truth, and build per-cell training data with the app's own detection and features.

PanNuke (Gamper et al. 2019/2020) is CC BY-NC-SA 4.0: research use only, and a classifier trained on it
inherits that licence, so trained models stay in the gitignored models/ folder.
Data: https://huggingface.co/datasets/RationAI/PanNuke (data/fold{1,2,3}-00000-of-00001.parquet).
256x256 tiles at 40x (0.25 µm/px); classes neoplastic, inflammatory, connective, dead, epithelial.

Usage: python scripts/he/pannuke.py extract <fold.parquet> <out_dir> [tissue=9 (Liver)]
"""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PIXEL_UM = 0.25
PANNUKE_CLASSES = ["neoplastic", "inflammatory", "connective", "dead", "epithelial"]
# Paper's classes: tumour cells, tumour-infiltrating lymphocytes, stroma/other
CLASSES = ["epithelial_tumour", "TIL", "stroma_other"]
TO_CLASS = {0: 0, 1: 1, 2: 2, 3: 2, 4: 0}


def extract(parquet, out, tissue=9):
    """Write <out>/liver_XXXX.png, _inst.npy (instance ids) and _cls.npy (PanNuke class index + 1, 0 = none)."""
    import pyarrow.parquet as pq
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(parquet)
    rows = [r for r in table.to_pylist() if r["tissue"] == tissue]
    counts = np.zeros(5, int)
    for k, r in enumerate(rows):
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        inst = np.zeros(img.size[::-1], np.int32)
        cls = np.zeros(img.size[::-1], np.uint8)
        for i, (m, c) in enumerate(zip(r["instances"], r["categories"]), 1):
            mask = np.array(Image.open(io.BytesIO(m["bytes"]))) > 0
            inst[mask] = i
            cls[mask] = c + 1
            counts[c] += 1
        img.save(out / f"liver_{k:04d}.png")
        np.save(out / f"liver_{k:04d}_inst.npy", inst)
        np.save(out / f"liver_{k:04d}_cls.npy", cls)
    print(f"{len(rows)} tiles; nuclei per class {dict(zip(PANNUKE_CLASSES, counts.tolist()))}")


def match(gt, pred, thr=0.5):
    """One-to-one matching of instance labels at IoU >= thr. Returns ({gt id: pred id}, n_gt, n_pred)."""
    g_ids, p_ids = np.unique(gt)[1:], np.unique(pred)[1:]
    if not len(g_ids) or not len(p_ids):
        return {}, len(g_ids), len(p_ids)
    gi = {v: i for i, v in enumerate(g_ids)}
    pi = {v: i for i, v in enumerate(p_ids)}
    inter = np.zeros((len(g_ids), len(p_ids)))
    both = (gt > 0) & (pred > 0)
    pairs, cnt = np.unique(np.stack([gt[both], pred[both]]), axis=1, return_counts=True)
    for (g, p), c in zip(pairs.T, cnt):
        inter[gi[g], pi[p]] = c
    ga = np.bincount(gt.ravel())[g_ids][:, None]
    pa = np.bincount(pred.ravel())[p_ids][None, :]
    iou = inter / (ga + pa - inter)
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] >= thr
    return {int(g_ids[a]): int(p_ids[b]) for a, b in zip(r[ok], c[ok])}, len(g_ids), len(p_ids)


def tiles(folder):
    for p in sorted(Path(folder).glob("liver_*.png")):
        yield p, np.array(Image.open(p).convert("RGB")), np.load(p.with_name(p.stem + "_inst.npy")), \
            np.load(p.with_name(p.stem + "_cls.npy"))


def gt_classes(gt, cls):
    """{gt nucleus id: index in CLASSES} (majority PanNuke class of its pixels)."""
    return {int(g): TO_CLASS[int(np.bincount(cls[gt == g]).argmax()) - 1] for g in np.unique(gt)[1:]}


def build(profile, folder, cache=None):
    """Per-cell features of every detected nucleus in a folder of tiles, with its matched ground-truth class
    (-1 = no match), its tile index, and per-tile ground truth / detection statistics."""
    import time
    from config import profile_config
    from profiles.he import features
    from profiles.he.run import detect
    if cache and Path(cache).exists():
        return dict(np.load(cache, allow_pickle=True))
    detector = {"he-qupath": "qupath", "he-cpsam": "cpsam"}[profile]
    cfg = profile_config(profile, "he")
    X, y, tile, names = [], [], [], None
    gt_til, gt_n, tp, n_pred, secs = [], [], [], [], 0.0
    for ti, (_, img, gt, cls) in enumerate(tiles(folder)):
        t = time.perf_counter()
        nuc, nuc_lr, cells_lr, work, hed = detect(img, PIXEL_UM, detector, cfg)
        secs += time.perf_counter() - t
        ids, Xi, names = features.cell_features(work, hed, nuc_lr, cells_lr)
        pairs, ng, npred = match(gt, nuc)
        inv = {v: k for k, v in pairs.items()}
        gcls = gt_classes(gt, cls)
        gt_til.append(sum(c == 1 for c in gcls.values())); gt_n.append(ng); tp.append(len(pairs)); n_pred.append(npred)
        for k, i in enumerate(ids):
            X.append(Xi[k]); tile.append(ti)
            y.append(gcls[inv[int(i)]] if int(i) in inv else -1)
    d = {"X": np.array(X), "y": np.array(y, int), "tile": np.array(tile, int), "names": np.array(names or []),
         "gt_til": np.array(gt_til), "gt_n": np.array(gt_n), "tp": np.array(tp), "n_pred": np.array(n_pred),
         "sec_per_tile": secs / max(len(gt_n), 1)}
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **d)
    return d


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 9)
    else:
        print(__doc__)
