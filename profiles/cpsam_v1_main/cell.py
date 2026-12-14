"""Nuclear-to-cytoplasmic ratio from Cellpose-SAM: the 2D method of cpsam-v1 as on main (79e35ca),
frozen for comparison with the multi-layer cpsam-v1. Only model loading changed (shared cache, idle unload).

Unlike dhcl8881 (cell/main.py), both areas come from segmented shapes instead of a fitted circle.
The N/C denominator follows config `nc_denominator` (see profiles.base.nc_ratio).
"""
import statistics
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from scipy import ndimage

from annotate import draw_labels
from model_cache import MODEL_CACHE
from profiles.base import ModelUnavailable, means, nc_ratio, result
from torch_runtime import import_torch
from tracker import report

_CHANNELS = {"blue": 0, "green": 1, "red": 2}  # BGR index of each stain
_EXCLUDED_COLOR = (128, 128, 128)
_CELL_COLOR = (0, 255, 0)
_NUCLEUS_COLOR = (0, 255, 255)
_CROP_MARGIN = 15
_BG_GAP = 8  # px between a nucleus and the background sampled around it
_MEASUREMENTS = ("cell_area_um2", "nuclear_area_um2", "cytoplasmic_area_um2", "nc_ratio")


def _model(name):
    def _load():
        torch = import_torch()  # thread limits before the first torch work
        from cellpose import models  # heavy import, only when this profile is used
        if (models.MODEL_DIR / name).exists() or Path(name).exists():
            report("stage_model_load", slow_ok=120)
        else:
            report("stage_model_download", slow_ok=900)
        try:
            return models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=name)
        except Exception as e:  # weights are downloaded on first use
            raise ModelUnavailable("warn_model_download_failed") from e
    return MODEL_CACHE.get_or_load(f"cpsam:{name}", _load)  # same key as cpsam-v1: one copy of the weights


def _channels_only(img, *stains):
    """Copy of the image keeping only these stains' channels."""
    out = np.zeros_like(img)
    for stain in stains:
        out[..., _CHANNELS[stain]] = img[..., _CHANNELS[stain]]
    return out


def _segment(model, bgr, cfg):
    masks, *_ = model.eval(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), channel_axis=2, diameter=cfg["diameter"] or None,
                           flow_threshold=cfg["flow_threshold"], cellprob_threshold=cfg["cellprob_threshold"])
    return masks


def _refine_nuclei(nuclei, stain, edge):
    """Shrink each Cellpose nucleus to its brightness edge, since Cellpose includes the blurred glow around it.
    Edge = background + edge × (peak − background); peak = 90th percentile inside the nucleus,
    background = median of nucleus-free pixels 8–16 px around it (edge 0.5 = half maximum)."""
    stain = cv2.GaussianBlur(stain, (3, 3), 0).astype(np.float32)
    refined = np.zeros_like(nuclei)
    h, w = nuclei.shape
    for label, box in enumerate(ndimage.find_objects(nuclei), 1):
        if box is None:
            continue
        win = tuple(slice(max(s.start - 2 * _BG_GAP, 0), min(s.stop + 2 * _BG_GAP, n)) for s, n in zip(box, (h, w)))
        nucleus, value = nuclei[win] == label, stain[win]
        around = (nuclei[win] == 0) & ~ndimage.binary_dilation(nucleus, iterations=_BG_GAP)
        peak = np.percentile(value[nucleus], 90)
        bg = np.median(value[around]) if around.any() else value.min()
        core, n = ndimage.label(nucleus & (value > bg + edge * (peak - bg)))
        if n:  # keep the largest piece
            refined[win][core == np.argmax(np.bincount(core.ravel())[1:]) + 1] = label
    return refined


def _nuclei_per_cell(cells, nuclei, overlap_min):
    """cell label -> [(nucleus label, nucleus pixels inside the cell)], each nucleus going to the cell
    that holds most of it, provided that is at least overlap_min of the nucleus."""
    both = (cells > 0) & (nuclei > 0)
    base = int(nuclei.max()) + 1
    keys, overlap = np.unique(cells[both].astype(np.int64) * base + nuclei[both], return_counts=True)
    nucleus_area = np.bincount(nuclei.ravel())
    best = {}
    for key, px in zip(keys, overlap):
        cell, nucleus = divmod(int(key), base)
        if px > best.get(nucleus, (0, 0))[1]:
            best[nucleus] = (cell, int(px))
    owned = defaultdict(list)
    for nucleus, (cell, px) in best.items():
        if px >= overlap_min * nucleus_area[nucleus]:
            owned[cell].append((nucleus, px))
    return owned


def _outline(img, labels, keep, color):
    edge = cv2.morphologyEx(np.where(np.isin(labels, keep), labels, 0).astype(np.uint16),
                            cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    img[edge] = color


def cell(img, cfg):
    model = _model(cfg["model"])
    # cell_membrane_only: where bright nuclei outshine faint membranes, Cellpose outlines nucleus + glow as the cell
    cells = _segment(model, _channels_only(img, cfg["cell_channel"]) if cfg["cell_membrane_only"] else img, cfg)
    nuclei = _refine_nuclei(_segment(model, _channels_only(img, cfg["nucleus_channel"]), cfg),
                            img[..., _CHANNELS[cfg["nucleus_channel"]]], cfg["nucleus_edge"])

    labels = np.unique(cells)[1:]
    if not len(labels):
        return result(images=[("segmentation", "cap_cells_nuclei", img.copy(), {"n": 0})],
                      summary={"n_segmented": 0, "n_cells": 0}, warning="warn_no_cells_found")

    border = set(np.unique(np.concatenate([cells[0], cells[-1], cells[:, 0], cells[:, -1]]))) if cfg["exclude_border"] else set()
    owned = _nuclei_per_cell(cells, nuclei, cfg["nucleus_overlap_min"])
    cell_px = np.bincount(cells.ravel())
    centres = ndimage.center_of_mass(np.ones_like(cells), cells, labels)
    boxes = ndimage.find_objects(cells)
    um2 = cfg["um_conversion"] ** 2

    records, kept, kept_nuclei = [], [], []
    excluded = dict.fromkeys(("n_excluded_edge", "n_excluded_dim", "n_excluded_nucleus", "n_excluded_nucleus_only"), 0)
    # Mean cell-stain brightness per cell; dim (out-of-focus) cells have unreliable outlines
    brightness = np.asarray(ndimage.mean(img[..., _CHANNELS[cfg["cell_channel"]]], cells, labels))
    min_brightness = cfg["min_relative_brightness"] * np.median(brightness)
    for label, (cy, cx), bright in zip(labels, centres, brightness):
        if label in border:
            excluded["n_excluded_edge"] += 1
            continue
        if bright < min_brightness:
            excluded["n_excluded_dim"] += 1
            continue
        if len(owned[label]) != 1:
            excluded["n_excluded_nucleus"] += 1
            continue
        nucleus, nuclear_px = owned[label][0]
        if nuclear_px > cfg["max_nucleus_fraction"] * cell_px[label]:  # outline drawn around the nucleus only
            excluded["n_excluded_nucleus_only"] += 1
            continue
        kept.append(label)
        kept_nuclei.append(nucleus)
        records.append({"image": "segmentation", "cell_id": len(records) + 1, "x": int(cx), "y": int(cy),
                        "cell_area_um2": cell_px[label] * um2, "nuclear_area_um2": nuclear_px * um2,
                        "cytoplasmic_area_um2": (cell_px[label] - nuclear_px) * um2,
                        "nc_ratio": nc_ratio(nuclear_px, cell_px[label], cfg["nc_denominator"])})

    vis = img.copy()
    _outline(vis, cells, [l for l in labels if l not in kept], _EXCLUDED_COLOR)
    _outline(vis, cells, kept, _CELL_COLOR)
    _outline(vis, nuclei, kept_nuclei, _NUCLEUS_COLOR)
    h, w = img.shape[:2]
    crops = []
    for label in kept:
        ys, xs = boxes[label - 1]
        crops.append(vis[max(ys.start - _CROP_MARGIN, 0):min(ys.stop + _CROP_MARGIN, h),
                         max(xs.start - _CROP_MARGIN, 0):min(xs.stop + _CROP_MARGIN, w)].copy())
    draw_labels(vis, [(r["cell_id"], (r["x"], r["y"])) for r in records])

    return result(
        images=[("segmentation", "cap_cells_nuclei", vis, {"n": len(records)})],
        cells=records, crops=crops,
        summary={"n_segmented": len(labels), "n_cells": len(records), **excluded, **means(records, _MEASUREMENTS),
                 "median_nc_ratio": statistics.median(r["nc_ratio"] for r in records) if records else None},
        warning=None if records else "warn_no_cells_passed_qc", n=len(labels))
