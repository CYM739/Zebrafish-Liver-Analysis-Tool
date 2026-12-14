"""H&E analysis shared by the he-qupath and he-cpsam profiles: detect nuclei, build cells, measure features,
classify each cell with the random forest and report counts and TIL density.

Only nucleus detection differs between the profiles; features and classifier are the same, so results
can be compared method against method. Features and cells are computed at QuPath's detection resolution
(0.5 µm/px) for both detectors.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import morphology, segmentation, transform

from model_cache import MODEL_CACHE
from profiles.base import ModelUnavailable, result
from profiles.he import features, qupath_watershed as qw
from tracker import report

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
TIL = "TIL"
# Outline colour (BGR) per class; classes come from the classifier file
CLASS_COLORS = {"epithelial_tumour": (60, 60, 230), TIL: (60, 200, 60), "stroma_other": (230, 160, 40)}
UNCLASSIFIED_COLOR = (0, 255, 255)
PX_AREA_UM2 = qw.DETECTION_UM ** 2


def qupath_params(cfg):
    return qw.Params(threshold=cfg["threshold"], min_area=cfg["min_area_um2"], max_area=cfg["max_area_um2"],
                     cell_expansion=cfg["cell_expansion_um"])


def _cellpose(name):
    def _load():
        from torch_runtime import import_torch
        torch = import_torch()
        from cellpose import models
        if (models.MODEL_DIR / name).exists() or Path(name).exists():
            report("stage_model_load", slow_ok=120)
        else:
            report("stage_model_download", slow_ok=900)
        try:
            return models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=name)
        except Exception as e:
            raise ModelUnavailable("warn_model_download_failed") from e
    return MODEL_CACHE.get_or_load(f"cpsam:{name}", _load)  # same key as the cpsam profiles: one copy


def detect(rgb, px_um, detector, cfg):
    """Full-resolution nuclei, plus nuclei/cells (same ids), RGB and H/E OD at detection resolution."""
    work = qw.resample(rgb, px_um)
    factor = qw.DETECTION_UM / px_um
    if detector == "qupath":
        report("stage_he_detect")
        nuc_lr, cells_lr, hed = qw.detect_lowres(work, qupath_params(cfg))
        nuc = qw.upsample_labels(nuc_lr, rgb.shape[:2], factor)
        return nuc, nuc_lr, cells_lr, work, hed
    model = _cellpose(cfg["model"])
    report("stage_he_detect")
    nuc, *_ = model.eval(rgb, channel_axis=2, diameter=cfg["diameter"] or None,
                         flow_threshold=cfg["flow_threshold"], cellprob_threshold=cfg["cellprob_threshold"])
    nuc = nuc.astype(np.int32)
    nuc_lr = transform.resize(nuc, work.shape[:2], order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
    cells_lr = segmentation.expand_labels(nuc_lr, distance=cfg["cell_expansion_um"] / qw.DETECTION_UM)
    return nuc, nuc_lr, cells_lr, work, qw.deconvolve(work)


def load_classifier(name):
    """{"model", "features", "classes", "info"} saved by scripts/he/train_classifier.py, or None if missing."""
    path = Path(name) if Path(name).is_absolute() else MODELS_DIR / name
    if not path.exists():
        return None

    def _load():
        import joblib
        return joblib.load(path)
    return MODEL_CACHE.get_or_load(f"he-classifier:{path}:{path.stat().st_mtime_ns}", _load)


def tissue_mask(work, od_threshold):
    """Tissue = smoothed total optical density above od_threshold, small holes and specks removed."""
    od = -np.log10(np.maximum(work.astype(np.float32), 1) / 255).sum(axis=2)
    mask = ndi.gaussian_filter(od, 2) > od_threshold
    min_px = int(100 / PX_AREA_UM2)  # 100 µm²
    return morphology.remove_small_holes(morphology.remove_small_objects(mask, min_px), min_px)


def _overlay(bgr, nuc, cls_of):
    out = bgr.copy()
    edges = segmentation.find_boundaries(nuc, mode="inner")
    ids = np.where(edges, nuc, 0)
    width = max(1, round(max(nuc.shape) / 1500))  # outline width grows with the image so it stays visible
    if width > 1:
        ids = ndi.grey_dilation(ids, size=(width, width))
        edges = ids > 0
    lut = np.zeros((nuc.max() + 1, 3), np.uint8)
    lut[1:] = UNCLASSIFIED_COLOR
    for i, c in cls_of.items():
        if i < len(lut):
            lut[i] = CLASS_COLORS.get(c, UNCLASSIFIED_COLOR)
    out[edges] = lut[ids[edges]]
    return out


def make_run(detector):
    def run(img, cfg):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        px_um = cfg["um_conversion"]
        nuc, nuc_lr, cells_lr, work, hed = detect(rgb, px_um, detector, cfg)
        report("stage_he_features")
        ids, X, names = features.cell_features(work, hed, nuc_lr, cells_lr)
        clf = load_classifier(cfg["classifier"])
        warning, classes, cls, prob = None, [], {}, {}
        if clf is None:
            warning = "warn_he_no_classifier"
        elif list(clf["features"]) != names:
            warning = "warn_he_classifier_mismatch"
        elif len(ids):
            report("stage_he_classify")
            classes = list(clf["classes"])
            p = clf["model"].predict_proba(X)
            best = p.argmax(1)
            cls = {int(i): classes[b] for i, b in zip(ids, best)}
            prob = {int(i): float(p[k, b]) for k, (i, b) in enumerate(zip(ids, best))}

        tissue_mm2 = float(tissue_mask(work, cfg["tissue_od_threshold"]).sum() * PX_AREA_UM2 / 1e6)
        scale = 1 / (qw.DETECTION_UM / px_um)  # detection px -> input px
        nuc_area = np.bincount(nuc_lr.ravel(), minlength=nuc_lr.max() + 1)
        cell_area = np.bincount(cells_lr.ravel(), minlength=cells_lr.max() + 1)
        centres = ndi.center_of_mass(np.ones_like(nuc_lr), nuc_lr, ids) if len(ids) else []
        h_col = names.index("nuc_H_mean") if names else None
        cells = []
        for k, (i, (cy, cx)) in enumerate(zip(ids, centres)):
            i = int(i)
            cells.append({"image": "he_classes", "cell_id": i, "cell_class": cls.get(i, ""),
                          "class_probability": round(prob[i], 3) if i in prob else None,
                          "x": round(float(cx * scale), 1), "y": round(float(cy * scale), 1),
                          "nuclear_area_um2": float(nuc_area[i] * PX_AREA_UM2),
                          "cell_area_um2": float(cell_area[i] * PX_AREA_UM2),
                          "nucleus_h_od": float(X[k, h_col])})
        summary = {"n_cells": len(ids), "tissue_area_mm2": round(tissue_mm2, 4)}
        for c in classes:
            summary[f"n_{c}"] = int(sum(v == c for v in cls.values()))
        if TIL in classes:
            n_til = summary[f"n_{TIL}"]
            summary["til_per_mm2"] = round(float(n_til / tissue_mm2), 1) if tissue_mm2 > 0 else None
            summary["til_percent"] = round(100 * n_til / len(ids), 2) if len(ids) else None
        overlay = _overlay(img, nuc, cls)
        caption = "cap_he_classes" if classes else "cap_he_nuclei"
        return result(images=[("he_classes", caption, overlay,
                               {"n": len(ids), "til": summary.get(f"n_{TIL}", 0)})],
                      cells=cells, summary=summary, warning=warning)
    return run
