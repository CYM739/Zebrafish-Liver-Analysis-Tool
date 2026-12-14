"""Labelled H&E tile folders for training and benchmarking the H&E cell classifier.

A tile folder (written by scripts/he/datasets.py) holds, for each tile <stem>:
  <stem>.png        RGB image
  <stem>_inst.npy   ground-truth nucleus instance ids (int32, 0 = none)
  <stem>_cls.npy    ground-truth class code of each nucleus pixel, in the dataset's own classes (0 = none)
and meta.json: {"dataset", "classes" ({code: name}), "pixel_um", "match" ("iou" or "centroid"), "licence", ...}.
The dataset's classes are mapped to CLASSES only when training (CLASS_MAP), so the mapping can change without
extracting the tiles or computing the features again.

"iou" folders have true nucleus outlines: a detected nucleus is matched to a ground-truth one one-to-one at
IoU >= 0.5. "centroid" folders (NuCLS, where most nuclei are only bounding boxes and only part of each image is
annotated) match a detected nucleus to the ground-truth nucleus under its centroid; their detection scores are
not meaningful and are not reported.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Paper's classes: tumour cells, tumour-infiltrating lymphocytes, stroma/other.
CLASSES = ["epithelial_tumour", "TIL", "stroma_other"]
E, T, S = 0, 1, 2
# Dataset class name -> CLASSES index; a class left out is not used for training or scoring. TILs are
# lymphocytes and plasma cells (as in TIL scoring guidelines). Macrophages / histiocytes and granulocytes are
# left out rather than called stroma: PanNuke, the liver data, has only "inflammatory", which mixes them with
# lymphocytes, so they cannot be told apart there either; in a liver they are mostly lymphocytes.
CLASS_MAP = {
    "pannuke": {"neoplastic": E, "inflammatory": T, "connective": S, "dead": S, "epithelial": E},
    "conic": {"epithelial": E, "lymphocyte": T, "plasma": T, "connective": S},
    "monusac": {"epithelial": E, "lymphocyte": T},
    "nucls": {"tumor": E, "mitotic_figure": E, "myoepithelium": E, "ductal_epithelium": E, "lymphocyte": T,
              "plasma_cell": T, "fibroblast": S, "vascular_endothelium": S, "apoptotic_body": S},
    "puma": {"tumor": E, "epithelium": E, "lymphocyte": T, "plasma_cell": T, "stroma": S, "endothelium": S,
             "apoptosis": S},
}


def meta(folder):
    return json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))


def class_lut(m):
    """Array: dataset class code -> CLASSES index (-1 = not used), for a folder's meta."""
    lut = np.full(256, -1, np.int64)
    for code, name in m["classes"].items():
        lut[int(code)] = CLASS_MAP[m["dataset"]].get(name, -1)
    return lut


def labelled(d, m):
    """Cache from build() with training labels for the current CLASS_MAP: y (CLASSES index, -1 = unmatched or
    not used) and gt_til (ground-truth TILs per tile)."""
    lut = class_lut(m)
    d = dict(d)
    src = d["src"]
    d["y"] = np.where(src > 0, lut[np.clip(src, 0, 255)], -1)
    d["gt_til"] = d["gt_codes"][:, lut[:d["gt_codes"].shape[1]] == T].sum(1)
    return d


def write_meta(folder, **m):
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / "meta.json").write_text(json.dumps(m, indent=2), encoding="utf-8")


def save_tile(folder, stem, rgb, inst, cls):
    folder = Path(folder)
    Image.fromarray(np.asarray(rgb, np.uint8)).save(folder / f"{stem}.png")
    np.save(folder / f"{stem}_inst.npy", np.asarray(inst, np.int32))
    np.save(folder / f"{stem}_cls.npy", np.asarray(cls, np.uint8))


def tiles(folder):
    for p in sorted(Path(folder).glob("*.png")):
        yield p, np.array(Image.open(p).convert("RGB")), np.load(p.with_name(p.stem + "_inst.npy")), \
            np.load(p.with_name(p.stem + "_cls.npy"))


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


def match_centroid(gt, pred):
    """{gt id: pred id} for detected nuclei whose centroid lies in a ground-truth nucleus (first one wins)."""
    p_ids = np.unique(pred)[1:]
    pairs = {}
    if len(p_ids):
        for p, (r, c) in zip(p_ids, ndi.center_of_mass(pred > 0, pred, p_ids)):
            g = int(gt[int(round(r)), int(round(c))])
            if g and g not in pairs:
                pairs[g] = int(p)
    return pairs, len(np.unique(gt)) - 1, len(p_ids)


def gt_classes(gt, cls):
    """{gt nucleus id: dataset class code (0 = none)}: the most common code over its pixels."""
    ids = np.unique(gt)[1:]
    if not len(ids):
        return {}
    counts = np.zeros((int(gt.max()) + 1, 256), np.int64)
    np.add.at(counts, (gt.ravel(), cls.ravel().astype(np.int64)), 1)
    counts[:, 0] = 0
    return {int(g): int(counts[g].argmax()) for g in ids}


def _tile(job):
    """Features of one tile's detected nuclei with their matched ground-truth class."""
    from profiles.he import features
    img, gt, cls, px_um, how, det, detector, cfg = job
    if det is None:
        from profiles.he.run import detect
        det = detect(img, px_um, detector, cfg)
    nuc, nuc_lr, cells_lr, work, hed = det
    ids, X, names = features.cell_features(work, hed, nuc_lr, cells_lr)
    pairs, ng, npred = (match if how == "iou" else match_centroid)(gt, nuc)
    inv = {v: k for k, v in pairs.items()}
    gcls = gt_classes(gt, cls)
    src = [gcls[inv[int(i)]] if int(i) in inv else -1 for i in ids]
    return X, src, names, np.bincount(np.array(list(gcls.values()), int), minlength=256)[:256], ng, len(pairs), npred


def build(profile, folder, cache=None, workers=None):
    """Per-cell features of every detected nucleus in a tile folder, with the dataset class code of its matched
    ground-truth nucleus (src, -1 = no match), its tile index, and per-tile ground truth / detection statistics.
    Returned through labelled(), which adds the training labels.
    The QuPath detector runs in the worker processes; Cellpose runs here (one GPU) and only features go out."""
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor
    from config import profile_config
    m = meta(folder)
    if cache and Path(cache).exists():
        return labelled(np.load(cache, allow_pickle=True), m)
    detector = {"he-qupath": "qupath", "he-cpsam": "cpsam"}[profile]
    cfg = profile_config(profile, "he")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)

    def jobs():
        from profiles.he.run import detect
        for _, img, gt, cls in tiles(folder):
            det = detect(img, m["pixel_um"], detector, cfg) if detector == "cpsam" else None
            yield img, gt, cls, m["pixel_um"], m["match"], det, detector, cfg

    X, y, tile, names = [], [], [], None
    gt_codes, gt_n, tp, n_pred = [], [], [], []
    t = time.perf_counter()
    def results(pool):
        # Executor.map would submit (and, for Cellpose, detect) every tile before the first result; keep a window
        pending = []
        for job in jobs():
            pending.append(pool.submit(_tile, job))
            if len(pending) >= 4 * workers:
                yield pending.pop(0).result()
        for f in pending:
            yield f.result()

    with ProcessPoolExecutor(workers) as pool:
        for ti, (Xi, yi, ni, codes, ng, ntp, npred) in enumerate(results(pool)):
            X.extend(Xi); y.extend(yi); tile.extend([ti] * len(yi)); names = names or ni
            gt_codes.append(codes); gt_n.append(ng); tp.append(ntp); n_pred.append(npred)
    d = {"X": np.asarray(X, np.float32).reshape(len(y), -1), "src": np.array(y, int), "tile": np.array(tile, int),
         "names": np.array(names or []), "gt_codes": np.array(gt_codes).reshape(len(gt_n), 256),
         "gt_n": np.array(gt_n), "tp": np.array(tp),
         "n_pred": np.array(n_pred), "match": m["match"],
         "sec_per_tile": (time.perf_counter() - t) / max(len(gt_n), 1)}
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **d)
    return labelled(d, m)
